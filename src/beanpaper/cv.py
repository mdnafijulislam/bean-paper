"""Grouped 5-fold cross-validation over the whole cleaned dataset (4,122 images).

The same 20 stratified group folds as the main split (``audit.grouped_split``,
seed 42) are regrouped: in CV fold k, folds 4k..4k+3 are the test part (20%),
the next 3 folds (cyclically) are validation (15%, early stopping and model
selection only) and the remaining 13 are training (65%). Every image is tested
exactly once, near-duplicate groups never cross parts, and each model is
trained with its original settings (seed 42, learning rate from the main runs).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .stress import RETRAIN_KEYS

K = 5
N_FOLDS = 20


def fold_ids(df: pd.DataFrame, seed: int = 42, n_folds: int = N_FOLDS) -> np.ndarray:
    from sklearn.model_selection import StratifiedGroupKFold

    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1)
    for k, (_, te) in enumerate(cv.split(df, df["label"], df["group"])):
        fold[te] = k
    return fold


def cv_manifests(manifest: pd.DataFrame, out_dir, k: int = K) -> list[Path]:
    """Write one manifest per CV fold (column ``split`` replaced). Returns their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = manifest.reset_index(drop=True).copy()
    f = fold_ids(m)
    per = N_FOLDS // k
    paths = []
    for i in range(k):
        test = set(range(i * per, (i + 1) * per))
        val = {(i * per + per + j) % N_FOLDS for j in range(3)}
        split = np.where(np.isin(f, list(test)), "test", np.where(np.isin(f, list(val)), "val", "train"))
        mi = m.assign(split=split, cv_fold=i)
        assert mi.groupby("group")["split"].nunique().max() == 1, "group leak"
        p = out_dir / f"manifest_fold{i}.csv"
        mi.to_csv(p, index=False)
        paths.append(p)
    return paths


def plan(models, config_dir, k: int = K) -> list[dict]:
    out = []
    for m in models:
        c = json.loads((Path(config_dir) / f"{m}_seed42.json").read_text())
        for i in range(k):
            out.append({"model": m, "fold": i, "seed": 42,
                        "overrides": {x: c[x] for x in RETRAIN_KEYS if x in c}})
    return out


def parts(models, minutes: dict, n: int = 2) -> list[list[str]]:
    """Split models into n notebooks of similar GPU time (longest first)."""
    groups, load = [[] for _ in range(n)], [0.0] * n
    for m in sorted(models, key=lambda m: -minutes[m]):
        i = int(np.argmin(load))
        groups[i].append(m)
        load[i] += minutes[m]
    return [sorted(g) for g in groups]


def collect(runs_root) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(runs_root).glob("fold*/*/seed*/summary.json")):
        s = json.loads(f.read_text())
        rows.append({"model": s["model"], "label": s["label"], "fold": int(f.parts[-4][4:]),
                     **{k: s[k] for k in ("test_n", "test_accuracy", "test_macro_f1", "test_balanced_accuracy",
                                          "test_mcc", "val_macro_f1", "final_best_epoch") if k in s}})
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby("label")[["test_accuracy", "test_macro_f1", "test_mcc"]]
    t = g.agg(["mean", "std", "min"]).mul(100).round(2)
    t[("folds", "n")] = runs.groupby("label").size()
    return t.sort_values(("test_macro_f1", "mean"), ascending=False)
