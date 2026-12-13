"""Answers and evaluation: canonical answer format, CoT answer extraction, accuracy, submissions"""
from __future__ import annotations

import json
import math
import os
import re
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd


CANON_RE = re.compile(r"^-?(0|[1-9]\d*)(\.\d*[1-9])?$|^-?[1-9]\d*/[1-9]\d*$")
NUM_RE = re.compile(
    r"-?\d{1,3}(?:[ \u00a0\u202f\u2009]\d{3})+(?:[.,]\d+)?(?!\d)"  # 1 220 / 12 345,5; thousands separated by space
    r"|-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?"  # 17,7 / 9/10 / 42
)

PRED_NUM = {"confidence": float, "n_votes": int, "reflect_rounds": int}


def is_canonical(s) -> bool:
    """
    1220, 17.7, 9/10 - yes
    17,7 / 3.50 / 18/20 / '1 220' - no
    """
    if not isinstance(s, str) or not CANON_RE.match(s):
        return False
    if "/" in s:
        n, d = map(int, s.split("/"))
        return d > 1 and math.gcd(n, d) == 1
    return True


def _canon_decimal(d: Decimal) -> str | None:
    if not d.is_finite():
        return None
    if d == d.to_integral_value():
        return str(int(d))
    s = format(d.normalize(), "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def canon_value(v) -> str | None:
    """Python number -> canonical string. Fraction -> a/b in lowest terms, Decimal/float -> 17.7, int -> 1220"""
    if v is None or isinstance(v, (bool, np.bool_)):
        return None
    if isinstance(v, (list, tuple)) and len(v) == 1:
        return canon_value(v[0])
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, Fraction):
        return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"
    if isinstance(v, Decimal):
        return _canon_decimal(v)
    if isinstance(v, (float, np.floating)):
        return _canon_decimal(Decimal(repr(round(float(v), 9)))) if math.isfinite(v) else None
    if isinstance(v, str):
        return canon_str(v)
    return None


def canon_str(s: str) -> str | None:
    """First number in a text -> canonical: '1 220' -> 1220, '17,70 км' -> 17.7, '18/20' -> 9/10"""
    if s is None:
        return None
    m = NUM_RE.search(str(s).replace("−", "-"))
    if not m:
        return None
    t = re.sub(r"[ \u00a0\u202f\u2009]", "", m.group(0)).replace(",", ".")
    try:
        if "/" in t:
            n, d = t.split("/")
            if "." in n or "." in d or int(d) == 0:
                return None
            return canon_value(Fraction(int(n), int(d)))
        return canon_value(Decimal(t))
    except (ValueError, ArithmeticError):
        return None


def raw_cot_answer(text: str) -> str:
    """Text after the last 'Відповідь:' as the model wrote it (no normalisation)"""
    m = re.findall(r"[Вв]ідповідь\s*:?\s*\**\s*([^\n]*)", text or "")
    return m[-1].strip(" *.") if m else ""


def extract_cot_answer(text: str) -> str | None:
    """'... Відповідь: 1 220 м' -> '1220'; if there is no 'Відповідь:', the last number of the text"""
    if not text:
        return None
    text = text.replace("**", "")
    hits = list(re.finditer(r"[Вв]ідповідь\s*[:：]?", text))
    if hits:
        v = canon_str(text[hits[-1].end():][:80])
        if v is not None:
            return v
    nums = NUM_RE.findall(text)
    return canon_str(nums[-1]) if nums else None


def evaluate(df: pd.DataFrame, pred: pd.DataFrame, name: str = "") -> dict:
    m = df[["id", "answer"]].merge(pred[["id", "pred"]], on="id", how="left")
    ok = m["pred"] == m["answer"]
    res = {"name": name, "n": len(m), "accuracy": round(float(ok.mean()), 4),
           "no_answer": int(m["pred"].isna().sum())}
    print(f"{name:28s} acc={res['accuracy']:.4f} ({int(ok.sum())}/{len(m)}), no answer: {res['no_answer']}")
    return res


def per_skill(df: pd.DataFrame, preds: dict) -> pd.DataFrame:
    """Accuracy per skill; one column per run, sorted by the last run"""
    cols = {}
    for name, p in preds.items():
        m = df[["id", "skill", "answer"]].merge(p[["id", "pred"]], on="id", how="left")
        cols[name] = (m["pred"] == m["answer"]).groupby(m["skill"]).mean()
    t = pd.DataFrame(cols).round(3)
    t.insert(0, "n", df.groupby("skill").size())
    return t.sort_values(t.columns[-1])


def errors(df: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    m = df.merge(pred, on="id", how="left")
    return m[m["pred"] != m["answer"]]


def make_submission(sample: pd.DataFrame, pred: pd.DataFrame, path: str, fallback: str = "0") -> dict:
    p = dict(zip(pred["id"], pred["pred"]))
    ans, n_fb = [], 0
    for i in sample["id"]:
        a = p.get(i)
        a = a if isinstance(a, str) and is_canonical(a) else canon_str(a) if isinstance(a, str) else None
        if a is None or not is_canonical(a):
            a, n_fb = fallback, n_fb + 1
        ans.append(a)
    sub = pd.DataFrame({"id": sample["id"].values, "answer": ans})
    assert len(sub) == len(sample) and sub["id"].is_unique and sub["answer"].map(is_canonical).all()
    sub.to_csv(path, index=False)
    print(f"saved {path}: {len(sub)} rows, fallback '{fallback}' for {n_fb}")
    return {"file": os.path.basename(path), "rows": len(sub), "fallback": n_fb}


def results_frame(runs: dict) -> pd.DataFrame:
    t = pd.DataFrame.from_dict(runs, orient="index")
    is_num = lambda v: isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
    for c in t.columns:
        vals = t[c].dropna()
        if len(vals) and vals.map(is_num).all():  # only values that already are numbers ("02" stays a string)
            t[c] = pd.to_numeric(t[c])
    return t


def load_preds(path: str) -> pd.DataFrame:
    """Reads a saved solve_pot / solve_cot result back with the same types ('' -> None, numbers as numbers)"""
    p = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in p.columns:
        if c in PRED_NUM:
            p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0).astype(PRED_NUM[c])
        elif c != "id":
            p[c] = p[c].astype(object).where(p[c] != "", None)
    return p


def save_result(res: dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
