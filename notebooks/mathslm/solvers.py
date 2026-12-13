"""Solvers: CoT baseline, Program-of-Thought agent (tool, reflection, voting), STaR"""
from __future__ import annotations

import json
from collections import Counter

import pandas as pd

from .data import SEED
from .eval import extract_cot_answer, raw_cot_answer
from .tool import extract_code, is_hardcoded, run_code
from .prompts import SYSTEM_POT, cot_messages, pot_messages
from .model import GEN_STATS, chat_generate


def solve_cot(model, tok, df: pd.DataFrame, max_new_tokens: int = 512, **kw) -> pd.DataFrame:
    """Chain-of-thought baseline: one greedy answer per problem"""
    chats = [cot_messages(r) for _, r in df.iterrows()]
    outs = chat_generate(model, tok, chats, max_new_tokens=max_new_tokens, **kw)
    texts = [o[0] for o in outs]
    return pd.DataFrame({"id": df["id"].values, "pred": [extract_cot_answer(t) for t in texts],
                         "raw": [raw_cot_answer(t) for t in texts], "text": texts})


def vote(answers: list, weights=None) -> tuple:
    """Majority vote over executed answers; ties go to the earliest answer (the greedy one)"""
    weights = weights or [1.0] * len(answers)
    score: Counter = Counter()
    first: dict = {}
    for i, (a, w) in enumerate(zip(answers, weights)):
        if a is None:
            continue
        score[a] += w
        first.setdefault(a, i)
    if not score:
        return None, 0.0
    best = max(score, key=lambda a: (score[a], -first[a]))
    return best, round(score[best] / sum(weights), 3)


REFLECT_MSG = ("Програма не дала числової відповіді. Помилка: {error}.\n"
               "Знайди помилку і напиши виправлену програму. Остаточну відповідь присвой змінній answer.")


def solve_pot(lm, df: pd.DataFrame, shots_fn=None, reflect_rounds: int = 0, n_samples: int = 0,
              temperature: float = 0.7, adaptive: bool = True, n_first: int = 2, max_new_tokens: int = 320,
              system: str = SYSTEM_POT, reuse: pd.DataFrame | None = None, **gen_kw) -> pd.DataFrame:
    """Program-of-Thought agent: greedy program -> run_code; a failed program gets its error back
    (`reflect_rounds`); optional voting over `n_samples` programs, the extra ones only where answers disagree.

    shots_fn(row) gives the solved examples; reuse: an earlier result with the same prompts replaces the
    greedy pass. Returns one row per problem; df.attrs['calls'] has the generation statistics.
    """
    rows = [r for _, r in df.iterrows()]
    chats = [pot_messages(r, shots_fn(r) if shots_fn else (), system) for r in rows]
    calls = []
    if reuse is not None:
        texts = list(df[["id"]].merge(reuse[["id", "text"]], on="id", how="left")["text"].fillna(""))
    else:
        texts = [o[0] for o in lm.chat_generate(chats, max_new_tokens=max_new_tokens, desc="greedy", **gen_kw)]
        calls.append(dict(GEN_STATS, step="greedy"))
    codes = [extract_code(t) for t in texts]
    runs = [run_code(c) for c in codes]
    rounds = [0] * len(rows)

    for rnd in range(reflect_rounds):
        bad = [i for i, r in enumerate(runs) if not r["ok"]]
        if not bad:
            break
        fix_chats = [chats[i] + [{"role": "assistant", "content": texts[i]},
                                 {"role": "user", "content": REFLECT_MSG.format(error=runs[i]["error"])}] for i in bad]
        fix = lm.chat_generate(fix_chats, max_new_tokens=max_new_tokens, desc=f"reflect{rnd + 1}", **gen_kw)
        calls.append(dict(GEN_STATS, step=f"reflect{rnd + 1}"))
        for i, o in zip(bad, fix):
            c2 = extract_code(o[0])
            texts[i], codes[i], runs[i] = o[0], c2, run_code(c2)
            rounds[i] = rnd + 1

    answers = [[r["answer"]] for r in runs]
    if n_samples > 0:
        todo = list(range(len(rows)))
        first = min(n_first, n_samples) if adaptive else n_samples
        for k, n in enumerate([first, n_samples - first]):
            if n <= 0 or not todo:
                break
            samp = lm.chat_generate([chats[i] for i in todo], max_new_tokens=max_new_tokens, temperature=temperature,
                                    n=n, desc=f"samples{k + 1}", seed=SEED + k, **gen_kw)
            calls.append(dict(GEN_STATS, step=f"samples{k + 1}"))
            for i, outs in zip(todo, samp):
                answers[i] += [run_code(extract_code(o))["answer"] for o in outs]
            todo = [i for i in todo if len(set(answers[i])) > 1]

    voted = [vote(a) for a in answers]
    out = pd.DataFrame({
        "id": df["id"].values, "pred": [v[0] for v in voted], "confidence": [v[1] for v in voted],
        "greedy": [r["answer"] for r in runs], "error": [r["error"] for r in runs],
        "n_votes": [len(a) for a in answers], "votes": [json.dumps(a) for a in answers],
        "reflect_rounds": rounds, "code": codes, "text": texts,
    })
    out.attrs["calls"] = calls
    return out


HINT_MSG = ("\n\n(Підказка для перевірки: правильна відповідь {answer}. Напиши програму, яка обчислює її з чисел "
            "умови, не записуючи відповідь напряму.)")


def star(lm, df: pd.DataFrame, shots_fn=None, n: int = 4, temperature: float = 0.8, rounds: int = 2,
         hint_round: bool = True, max_new_tokens: int = 320, source: str = "", greedy: pd.DataFrame | None = None) -> dict:
    """STaR rejection sampling on train problems: keeps programs whose executed answer equals the gold one.

    greedy -> `rounds` x n samples for the unsolved -> one round with the gold answer as a hint; hard-coded
    answers are rejected. greedy: an existing solve_pot result for df. Returns {id: record}.
    """
    rows = {r["id"]: r for _, r in df.iterrows()}
    solved: dict = {}

    def keep(r, code, how):
        if code and r["id"] not in solved and not is_hardcoded(code, r["answer"], r["statement"]):
            if run_code(code)["answer"] == r["answer"]:
                solved[r["id"]] = {"id": r["id"], "skill": r["skill"], "skill_title": r["skill_title"],
                                   "statement": r["statement"], "answer": r["answer"], "code": code,
                                   "source": f"{source}{how}"}

    g = greedy if greedy is not None else solve_pot(lm, df, shots_fn=shots_fn, max_new_tokens=max_new_tokens)
    for i, code in zip(g["id"], g["code"]):
        if i in rows:
            keep(rows[i], code, "greedy")
    stats = {"n": len(rows), "greedy": len(solved)}
    plan = [("sample", False)] * rounds + ([("hint", True)] if hint_round else [])
    for k, (how, hint) in enumerate(plan):
        todo = [r for i, r in rows.items() if i not in solved]
        if not todo:
            break
        chats = []
        for r in todo:
            c = pot_messages(r, shots_fn(r) if shots_fn else ())
            if hint:
                c[-1] = {"role": "user", "content": c[-1]["content"] + HINT_MSG.format(answer=r["answer"])}
            chats.append(c)
        outs = lm.chat_generate(chats, max_new_tokens=max_new_tokens, temperature=temperature, n=n,
                                desc=f"star-{how}{k + 1}", seed=SEED + 10 + k)
        for r, o in zip(todo, outs):
            for t in o:
                keep(r, extract_code(t), how)
        stats[f"{how}{k + 1}"] = len(solved)
    print("STaR, solved after each round:", stats)
    return solved
