"""Models: loading, batched generation, one model copy per GPU in worker processes"""
from __future__ import annotations

import gc
import os
import re
import time
import traceback

import numpy as np
import pandas as pd

from .data import SEED
from .prompts import cot_messages


MODELS = {
    "gemma": "unsloth/gemma-3-4b-it",  # ungated copy of google/gemma-3-4b-it (same weights)
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}
GEN_STATS: dict = {}  # filled by generate(): prompts, new tokens, seconds, tokens/s


def load_model(name: str, max_seq_length: int = 4096, adapter: str | None = None):
    """Loads a model for generation on one GPU (Unsloth computes Gemma-3 in float32 on T4).

    adapter: folder with a LoRA adapter trained on top of `name`.
    """
    from unsloth import FastModel  # must be imported before transformers

    model, tok = FastModel.from_pretrained(
        model_name=adapter or name, max_seq_length=max_seq_length, load_in_4bit=False, full_finetuning=False)
    FastModel.for_inference(model)
    t = text_tokenizer(tok)
    t.padding_side = "left"
    if t.pad_token is None:
        t.pad_token = t.eos_token

    return model, tok


def cleanup():
    """Frees GPU memory; call after `del model, tok`"""
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass


def text_tokenizer(tok):
    return getattr(tok, "tokenizer", tok)


def render_chat(tok, messages: list[dict], add_generation_prompt: bool = True) -> str:
    """Chat messages -> prompt text in the model own chat template"""
    t = text_tokenizer(tok)
    src = t if getattr(t, "chat_template", None) else tok
    if src is not t:  # processor wants content as a list of parts
        messages = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]
    try:
        return src.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    except ValueError:  # no template shipped: Gemma-3 format written out
        flat = lambda c: c if isinstance(c, str) else "".join(p.get("text", "") for p in c)
        out = "<bos>" + "".join(
            f"<start_of_turn>{'model' if m['role'] == 'assistant' else 'user'}\n{flat(m['content']).strip()}<end_of_turn>\n"
            for m in messages)
        return out + ("<start_of_turn>model\n" if add_generation_prompt else "")


def _stop_ids(model, tok) -> list[int]:
    t = text_tokenizer(tok)
    ids = set()
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(eos, int):
        ids.add(eos)
    elif eos:
        ids.update(eos)
    if t.eos_token_id is not None:
        ids.add(t.eos_token_id)
    for s in ("<end_of_turn>", "<eos>"):
        i = t.convert_tokens_to_ids(s)
        if isinstance(i, int) and i >= 0 and i != t.unk_token_id:
            ids.add(i)
    return sorted(ids)


def generate(
    model,
    tok,
    prompts: list[str],
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 0.95, n: int = 1,
    max_batch_tokens: int = 28_000,
    max_batch: int = 64,
    desc: str = "gen",
    seed: int = SEED
) -> list[list[str]]:
    """Batched generation with left padding. Returns n completions per prompt.

    Prompts are sorted by length. Batch size comes from a token budget
    (KV cache of Gemma-3-4B is ~140 KB per token in fp16) and is halved on CUDA OOM.
    """
    import torch
    from tqdm.auto import tqdm

    t = text_tokenizer(tok)
    t.padding_side = "left"
    stop = _stop_ids(model, tok)
    lens = [len(t(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    order = np.argsort(lens)[::-1]
    out: list = [None] * len(prompts)
    torch.manual_seed(seed)
    t0, new_tokens, i, scale = time.time(), 0, 0, 1.0
    pbar = tqdm(total=len(prompts), desc=desc)
    while i < len(order):
        L = lens[order[i]] + max_new_tokens
        bs = max(1, min(max_batch, int(max_batch_tokens * scale // (L * n))))
        idx = order[i:i + bs]
        enc = t([prompts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=t.pad_token_id, eos_token_id=stop, use_cache=True)
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=64, num_return_sequences=n)
        else:
            kw.update(do_sample=False)
        try:
            with torch.inference_mode():
                gen = model.generate(**enc, **kw)
        except torch.cuda.OutOfMemoryError:
            del enc
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            scale /= 2
            continue
        new = gen[:, enc["input_ids"].shape[1]:]
        new_tokens += int((new != t.pad_token_id).sum())
        texts = t.batch_decode(new, skip_special_tokens=True)
        reps = n if temperature > 0 else 1
        for k, j in enumerate(idx):
            out[j] = texts[k * reps:(k + 1) * reps]
        i += len(idx)
        pbar.update(len(idx))
        del enc, gen
    pbar.close()
    sec = time.time() - t0
    GEN_STATS.update(prompts=len(prompts), new_tokens=new_tokens, sec=round(sec, 1),
                     tok_per_s=round(new_tokens / max(sec, 1e-6), 1), sec_per_prompt=round(sec / max(len(prompts), 1), 3))
    return out


def chat_generate(model, tok, chats: list[list[dict]], **kw) -> list[list[str]]:
    return generate(model, tok, [render_chat(tok, c) for c in chats], **kw)


def sanity_check(model, tok, rows: pd.DataFrame, max_new_tokens: int = 200) -> bool:
    """Gemma-3 in float16 can overflow and return empty text. Checks a batch vs one-by-one outputs"""
    chats = [cot_messages(r) for _, r in rows.iterrows()]
    batch = [o[0] for o in chat_generate(model, tok, chats, max_new_tokens=max_new_tokens, desc="batch")]
    single = [chat_generate(model, tok, [c], max_new_tokens=max_new_tokens, desc="single")[0][0] for c in chats]
    same = sum(b.strip() == s.strip() for b, s in zip(batch, single))
    ok = all(len(b.strip()) > 20 and re.search(r"[а-яіїєґ]", b.lower()) for b in batch)
    print(f"--- sample output ---\n{batch[0][:500]}\n---------------------")
    print(f"batch == single for {same}/{len(batch)} prompts (small fp16 differences are fine)")
    print("SANITY:", "OK" if ok else "FAILED - empty or garbled outputs")
    return ok


def _worker_main(gpu: int, name: str, load_kw: dict, inq, outq):
    """One process per GPU: loads its own copy of the model and serves generation jobs"""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # own working dir and compile cache per worker: Unsloth writes compiled code to the cwd
    wd = f"/tmp/mathslm_worker{gpu}"
    os.makedirs(wd, exist_ok=True)
    os.chdir(wd)
    os.environ["UNSLOTH_COMPILE_LOCATION"] = os.path.join(wd, "unsloth_compiled_cache")
    try:
        import unsloth  # noqa: F401  (before transformers)
        model, tok = load_model(name, **load_kw)
        outq.put(("ready", gpu, env_info()))
    except BaseException:  # noqa: BLE001
        outq.put(("error", gpu, traceback.format_exc()))
        return
    while True:
        job = inq.get()
        if job is None:
            break
        jid, chats, kw = job
        try:
            res = generate(model, tok, [render_chat(tok, c) for c in chats], **kw)
            outq.put((jid, gpu, (res, dict(GEN_STATS))))
        except BaseException:  # noqa: BLE001
            outq.put(("error", gpu, traceback.format_exc()))


class GPUPool:
    """Data parallel generation: one model copy per GPU (Kaggle T4 x2 -> 2x throughput).

    Workers are separate processes, so the notebook process never touches CUDA. A batch of chats is
    split round-robin between GPUs (similar lengths on both) and the outputs are put back in order.
    """

    def __init__(self, name: str, n_gpus: int | None = None, timeout: int = 1800,
                 adapter: str | None = None, **load_kw):
        import multiprocessing as mp

        self.name, self.timeout = name, timeout
        if n_gpus is None:
            import torch

            n_gpus = max(1, torch.cuda.device_count())
        n = n_gpus
        try:  # download once, before two processes try to do it at the same time
            from huggingface_hub import snapshot_download

            snapshot_download(name)
        except Exception as e:
            print("prefetch skipped:", e)

        if adapter:
            load_kw["adapter"] = adapter

        ctx = mp.get_context("spawn")
        self.outq = ctx.Queue()
        self.inqs = [ctx.Queue() for _ in range(n)]
        self.procs = [ctx.Process(target=_worker_main, args=(g, name, load_kw, self.inqs[g], self.outq))
                      for g in range(n)]
        for pr in self.procs:
            pr.start()
        self.info, self._jid = {}, 0
        t0 = time.time()
        while len(self.info) < n:
            kind, gpu, payload = self._get(t0)
            if kind == "error":
                self.close()
                raise RuntimeError(f"worker on GPU {gpu} failed to load:\n{payload}")
            self.info[gpu] = payload

        print(f"GPUPool: {name}{' + ' + adapter if adapter else ''} on {n} GPU(s), loaded in {(time.time() - t0) / 60:.1f} min", self.info.get(0, {}))

    def _get(self, t0):
        import queue

        while True:
            try:
                return self.outq.get(timeout=20)
            except queue.Empty:
                dead = [i for i, pr in enumerate(self.procs) if not pr.is_alive()]
                if dead:
                    raise RuntimeError(f"worker process on GPU {dead} died (out of memory?)")
                if time.time() - t0 > self.timeout:
                    raise TimeoutError("GPU workers did not answer in time")

    def chat_generate(self, chats: list[list[dict]], **kw) -> list[list[str]]:
        if not chats:
            return []
        n = len(self.procs)
        shards = [list(range(i, len(chats), n)) for i in range(n)]
        self._jid += 1
        t0 = time.time()
        busy = 0
        for g, idx in enumerate(shards):
            if idx:
                self.inqs[g].put((self._jid, [chats[i] for i in idx], kw))
                busy += 1
        out: list = [None] * len(chats)
        tokens = 0
        for _ in range(busy):
            kind, gpu, payload = self._get(t0)
            if kind == "error":
                raise RuntimeError(f"generation failed on GPU {gpu}:\n{payload}")
            res, stats = payload
            tokens += stats.get("new_tokens", 0)
            for i, r in zip(shards[gpu], res):
                out[i] = r
        sec = time.time() - t0
        GEN_STATS.update(prompts=len(chats), new_tokens=tokens, sec=round(sec, 1),
                         tok_per_s=round(tokens / max(sec, 1e-6), 1), sec_per_prompt=round(sec / len(chats), 3))

        print(f"  [{kw.get('desc', 'gen')}] {len(chats)} chats x{kw.get('n', 1)}: {sec / 60:.1f} min, "
              f"{GEN_STATS['tok_per_s']} tok/s")
        return out

    def close(self):
        for q, pr in zip(self.inqs, self.procs):
            if pr.is_alive():
                q.put(None)
        for pr in self.procs:
            pr.join(timeout=60)
            if pr.is_alive():
                pr.terminate()


class Timer:
    def __init__(self, name=""):
        self.name = name

    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.sec = time.time() - self.t
        print(f"[{self.name}] {self.sec / 60:.1f} min")


def env_info() -> dict:
    """Versions and GPU, to paste into the results"""
    import importlib.metadata as md

    from . import __version__

    info = {"mathslm": __version__}
    for mod in ("torch", "transformers", "unsloth", "trl", "peft"):
        try:
            info[mod] = md.version(mod)
        except Exception:
            pass
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = f"{torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}"
            info["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    except ImportError:
        pass
    return info
