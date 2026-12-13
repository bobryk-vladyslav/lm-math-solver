"""Data: loading the competition files, the validation split, statement templates, jsonl files"""
from __future__ import annotations

import glob
import json
import os
import random
import re

import numpy as np
import pandas as pd


SEED = 42


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def find_data_dir() -> str:
    """Folder with train.csv / test.csv / sample_submission.csv (Kaggle input or local)"""
    cands = [os.environ.get("MATH_DATA_DIR", "")]
    cands += sorted(glob.glob("/kaggle/input/**/sample_submission.csv", recursive=True))
    cands += ["./data/sample_submission.csv", "../data/sample_submission.csv"]
    for c in cands:
        d = c if os.path.isdir(c) else os.path.dirname(c)
        if d and all(os.path.exists(os.path.join(d, f)) for f in ("train.csv", "test.csv", "sample_submission.csv")):
            return d
    raise FileNotFoundError("competition data not found; add it as an input or set MATH_DATA_DIR")


def load_data(data_dir: str | None = None):
    """train, test, sample as strings (answers stay exactly as written); json columns parsed"""
    d = data_dir or find_data_dir()
    rd = lambda f: pd.read_csv(os.path.join(d, f), dtype=str, keep_default_na=False)
    train, test, sample = rd("train.csv"), rd("test.csv"), rd("sample_submission.csv")
    for col in ("steps", "hints", "typical_errors"):
        if col in train:
            train[col] = train[col].map(lambda s: json.loads(s) if s else [])
    return train, test, sample


def make_split(train: pd.DataFrame, val_frac: float = 0.2, seed: int = SEED) -> pd.DataFrame:
    """Adds is_val: a holdout stratified by skill. The same split is used in every notebook"""
    from sklearn.model_selection import train_test_split

    _, val_idx = train_test_split(train.index, test_size=val_frac, random_state=seed, stratify=train["skill"])
    out = train.copy()
    out["is_val"] = out.index.isin(val_idx)
    return out


def mask_numbers(s: str, shape: bool = False) -> str:
    """'Обчисли: 5,7 + 9,5' -> 'Обчисли: 0 + 0' (the template of a statement).

    shape=True keeps the type of each number: integers -> '0', decimals -> '0,0'
    ('207 : 10' and '1,012 : 1000' are different problems: a fraction vs a decimal answer).
    """
    if shape:
        return re.sub(r"\d+", "0", re.sub(r"\d+[.,]\d+", "0,0", s))
    return re.sub(r"\d+(?:[.,]\d+)?", "0", s)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(records, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def find_file(name: str, roots=("/kaggle/input", "/kaggle/working", ".")) -> str | None:
    """Finds an output of a previous notebook attached as input (first match)"""
    for r in roots:
        hits = sorted(glob.glob(os.path.join(r, "**", name), recursive=True))
        if hits:
            return hits[0]
    return None
