"""LoRA fine-tuning on verified programs: training data filter, one training run per GPU"""
from __future__ import annotations

import json
import math
import os
import re
import time
import traceback

import numpy as np
import pandas as pd

from .data import SEED, read_jsonl
from .tool import is_hardcoded, run_code
from .prompts import code_block, pot_messages
from .model import render_chat, text_tokenizer


SYSTEM_SFT = ("Розв'яжи задачу з математики для 5 класу: напиши коротку програму на Python. "
              "Остаточну відповідь присвой змінній answer.")


def sft_messages(row, code: str, system: str = SYSTEM_SFT) -> list[dict]:
    """One training example: short prompt (rules are learned, not prompted) -> the verified program"""
    return pot_messages(row, (), system) + [{"role": "assistant", "content": code_block(code)}]


def program_ok(code: str, answer: str, statement: str) -> tuple[bool, str]:
    """Is a program good training data? Returns (ok, reason).

    It must give the gold answer, not hard-code it, and compute exactly: the result is int / Fraction /
    Decimal and there are no float literals or float() (a float that happens to round right is not kept).
    """
    if not code:
        return False, "no code"
    r = run_code(code)
    if r["answer"] != answer:
        return False, "wrong answer"
    if is_hardcoded(code, answer, statement):
        return False, "hard-coded answer"
    if r["type"] not in ("int", "Fraction", "Decimal"):
        return False, f"result type {r['type']}"
    if r["float_vars"]:
        return False, "float variable"
    no_strings = re.sub(r"\"[^\"]*\"|'[^']*'|#.*", "", code)
    if re.search(r"\d\.\d|float\(", no_strings):
        return False, "float in code"
    return True, "ok"


def _train_worker(gpu: int, cfg: dict, outq):
    """One LoRA run on one GPU (separate process). Writes the adapter and log, reports via outq"""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    wd = f"/tmp/mathslm_train{gpu}"
    os.makedirs(wd, exist_ok=True)
    os.chdir(wd)
    os.environ["UNSLOTH_COMPILE_LOCATION"] = os.path.join(wd, "unsloth_compiled_cache")
    name = cfg["name"]
    try:
        from unsloth import FastModel  # before transformers
        from unsloth.chat_templates import train_on_responses_only

        import torch
        from datasets import Dataset
        from transformers import TrainerCallback
        from trl import SFTConfig, SFTTrainer

        class TimeLimit(TrainerCallback):
            """Stops training after cfg['time_limit_min'] minutes (the same budget for every run)"""

            def __init__(self, minutes):
                self.t0, self.limit, self.hit = time.time(), (minutes or 0) * 60, False

            def on_step_end(self, args, state, control, **kw):
                if self.limit and time.time() - self.t0 > self.limit:
                    control.should_training_stop = True
                    self.hit = True

        out_dir = cfg["out_dir"]
        os.makedirs(out_dir, exist_ok=True)
        model, tok = FastModel.from_pretrained(model_name=cfg["base"], max_seq_length=cfg.get("max_len", 1024),
                                               load_in_4bit=cfg.get("load_in_4bit", True), full_finetuning=False)
        model = FastModel.get_peft_model(
            model, finetune_vision_layers=False, finetune_language_layers=True,
            finetune_attention_modules=True, finetune_mlp_modules=True,
            r=cfg.get("r", 16), lora_alpha=cfg.get("alpha", 16), lora_dropout=0, bias="none",
            random_state=cfg.get("seed", SEED))
        recs = read_jsonl(cfg["data"])
        system = cfg.get("system", SYSTEM_SFT)
        texts = [render_chat(tok, sft_messages(r, r["code"], system), add_generation_prompt=False).removeprefix("<bos>")
                 for r in recs]
        ds = Dataset.from_dict({"text": texts}).shuffle(seed=cfg.get("seed", SEED))
        bs, ga = cfg.get("batch", 4), cfg.get("grad_accum", 4)
        steps = cfg.get("max_steps") or max(1, math.ceil(len(ds) * cfg.get("epochs", 1) / (bs * ga)))
        limit = TimeLimit(cfg.get("time_limit_min"))
        trainer = SFTTrainer(
            model=model, tokenizer=tok, train_dataset=ds, eval_dataset=None, callbacks=[limit],
            args=SFTConfig(
                dataset_text_field="text", per_device_train_batch_size=bs, gradient_accumulation_steps=ga,
                warmup_steps=cfg.get("warmup", 10), max_steps=steps, learning_rate=cfg.get("lr", 2e-4),
                logging_steps=cfg.get("logging_steps", 5), optim="adamw_8bit", weight_decay=0.001,
                lr_scheduler_type="linear", seed=cfg.get("seed", SEED), report_to="none",
                output_dir=os.path.join(wd, "trainer"), save_strategy="no"))

        trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n",
                                          response_part="<start_of_turn>model\n")
        t = text_tokenizer(tok)
        ex = trainer.train_dataset[0]
        label_check = t.decode([x for x in ex["labels"] if x != -100])
        lens = [len(x) for x in trainer.train_dataset["input_ids"]]
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        trainer.train()
        sec = time.time() - t0
        hist = pd.DataFrame(trainer.state.log_history)
        hist.to_csv(os.path.join(out_dir, "log.csv"), index=False)
        adapter = os.path.join(out_dir, "adapter")
        model.save_pretrained(adapter)
        tok.save_pretrained(adapter)
        steps_done = int(trainer.state.global_step)
        losses = hist["loss"].dropna() if "loss" in hist else pd.Series(dtype=float)
        res = {"name": name, "base": cfg["base"], "n_train": len(ds), "max_steps": steps, "steps_done": steps_done,
               "epochs_done": round(steps_done * bs * ga / len(ds), 2), "time_limit_hit": limit.hit,
               "train_min": round(sec / 60, 1), "sec_per_step": round(sec / max(steps_done, 1), 2),
               "first_loss": round(float(losses.iloc[0]), 4) if len(losses) else None,
               "final_loss": round(float(losses.iloc[-1]), 4) if len(losses) else None,
               "tokens_mean": round(float(np.mean(lens)), 1), "tokens_max": int(max(lens)),
               "peak_mem_gb": round(torch.cuda.max_memory_reserved() / 2**30, 1),
               "adapter": adapter, "label_check": label_check[:400], "text_example": texts[0][-500:]}

        json.dump(res, open(os.path.join(out_dir, "train.json"), "w"), ensure_ascii=False, indent=1)
        outq.put(("done", name, res))
    except BaseException:  # noqa: BLE001
        outq.put(("error", name, traceback.format_exc()))


def train_parallel(cfgs: list[dict], n_gpus: int = 2, timeout_min: float = 600) -> dict:
    """Runs LoRA trainings, one per GPU at a time; returns {name: result dict}.

    cfg: name, base, data (jsonl), out_dir, and optional max_steps | epochs, time_limit_min, r, alpha,
    lr, batch, grad_accum, warmup, system, load_in_4bit.
    """
    import multiprocessing as mp
    import queue

    ctx = mp.get_context("spawn")
    outq = ctx.Queue()
    todo, results, running = list(cfgs), {}, {}
    t0 = time.time()
    while todo or running:
        free = [g for g in range(n_gpus) if g not in running]
        while todo and free:
            cfg, g = todo.pop(0), free.pop(0)
            pr = ctx.Process(target=_train_worker, args=(g, cfg, outq))
            pr.start()
            running[g] = (cfg["name"], pr)
            print(f"[train] {cfg['name']} started on GPU {g}")
        try:
            kind, name, payload = outq.get(timeout=30)
        except queue.Empty:
            for g, (name, pr) in list(running.items()):
                if not pr.is_alive():
                    raise RuntimeError(f"training process {name} on GPU {g} died (out of memory?)")
            if time.time() - t0 > timeout_min * 60:
                raise TimeoutError("training took too long")
            continue
        g = next(g for g, (n, _) in running.items() if n == name)
        running.pop(g)[1].join(timeout=120)
        if kind == "error":
            for _, (n, pr) in running.items():
                pr.terminate()
            raise RuntimeError(f"training {name} failed:\n{payload}")
        results[name] = payload
        print(f"[train] {name} done: {payload['steps_done']} steps in {payload['train_min']} min, "
              f"loss {payload['first_loss']} -> {payload['final_loss']}")
    return results
