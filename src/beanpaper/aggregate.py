"""Turn the run folders into paper tables: seed mean +/- SD, bootstrap CIs, McNemar."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from .config import CLASSES
from .models import ZOO

MAIN_METRICS = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1",
                "weighted_f1", "mcc", "cohen_kappa", "macro_roc_auc_ovr", "log_loss", "ece_15"]


def collect(runs: str | Path) -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in sorted(Path(runs).glob("*/seed*/summary.json"))]
    return pd.DataFrame(rows)


def seed_table(df: pd.DataFrame, split: str = "test", metrics=MAIN_METRICS) -> pd.DataFrame:
    """mean +/- sample SD over seeds (ddof=1), one row per model."""
    cols = [f"{split}_{m}" for m in metrics if f"{split}_{m}" in df.columns]
    g = df.groupby("model")[cols]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd"))
    out["n_seeds"] = df.groupby("model").size()
    out["label"] = [ZOO[m][1] for m in out.index]
    return out.sort_values(f"{split}_macro_f1_mean", ascending=False)


def fmt_pm(t: pd.DataFrame, split="test", metrics=("accuracy", "macro_f1", "mcc"), pct=True):
    """Text table 'mean ± SD' for the manuscript."""
    out = pd.DataFrame(index=t.index)
    out["Model"] = t["label"]
    for m in metrics:
        mu, sd = t[f"{split}_{m}_mean"], t[f"{split}_{m}_sd"]
        k = 100 if (pct and m != "mcc") else 1
        d = 2 if k == 100 else 3
        out[m] = [f"{a * k:.{d}f} ± {b * k:.{d}f}" for a, b in zip(mu, sd.fillna(0))]
    return out


def load_preds(runs, model, split="test"):
    """Predictions of all seeds of one model, aligned on image_id."""
    fs = sorted(Path(runs, model).glob(f"seed*/predictions_{split}.csv"))
    dfs = [pd.read_csv(f).set_index("image_id").sort_index() for f in fs]
    return dfs


def _metric(y, pred, name):
    if name == "accuracy":
        return (y == pred).mean()
    if name == "macro_f1":
        return f1_score(y, pred, labels=list(range(len(CLASSES))), average="macro", zero_division=0)
    raise ValueError(name)


def bootstrap_ci(runs, model, split="test", metric="macro_f1", n_boot=2000, seed=0):
    """95% CI over test images (stratified by class), metric averaged over seeds."""
    dfs = load_preds(runs, model, split)
    y = dfs[0]["y"].to_numpy()
    preds = [d["pred"].to_numpy() for d in dfs]
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y == c) for c in np.unique(y)]
    point = np.mean([_metric(y, p, metric) for p in preds])
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in by_class])
        vals[b] = np.mean([_metric(y[idx], p[idx], metric) for p in preds])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"model": model, "metric": metric, "point": point, "ci_low": lo, "ci_high": hi,
            "n_seeds": len(dfs), "n_images": len(y)}


def mcnemar(runs, a, b, split="test"):
    """Exact McNemar on correctness, per seed (paired by seed index) and on the seed-majority vote."""
    A, B = load_preds(runs, a, split), load_preds(runs, b, split)
    rows = []
    for k, (da, db) in enumerate(zip(A, B)):
        ca, cb = da["correct"].to_numpy(), db.loc[da.index, "correct"].to_numpy()
        n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        rows.append({"pair": f"{a} vs {b}", "seed_index": k, "a_only_correct": n01,
                     "b_only_correct": n10, "p": p})
    va = np.mean([d["correct"].to_numpy() for d in A], 0) > 0.5
    vb = np.mean([d.loc[A[0].index, "correct"].to_numpy() for d in B], 0) > 0.5
    n01, n10 = int((va & ~vb).sum()), int((~va & vb).sum())
    rows.append({"pair": f"{a} vs {b}", "seed_index": "majority", "a_only_correct": n01,
                 "b_only_correct": n10,
                 "p": binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0})
    return pd.DataFrame(rows)


def holm(p: pd.Series) -> pd.Series:
    order = p.sort_values().index
    m = len(p)
    adj, running = pd.Series(index=p.index, dtype=float), 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[k]))
        adj[k] = running
    return adj


def best_vs_rest(runs, df, split="test"):
    t = seed_table(df, split)
    best = t.index[0]
    res = pd.concat([mcnemar(runs, best, m, split) for m in t.index[1:]], ignore_index=True)
    maj = res[res.seed_index == "majority"].copy()
    maj["p_holm"] = holm(maj.set_index("pair")["p"]).to_numpy()
    return best, res, maj


def paired_diff_ci(runs, a, b, split="test", metric="macro_f1", n_boot=2000, seed=0):
    """Bootstrap CI of (a - b), both averaged over seeds, same resampled images."""
    A, B = load_preds(runs, a, split), load_preds(runs, b, split)
    y = A[0]["y"].to_numpy()
    pa = [d["pred"].to_numpy() for d in A]
    pb = [d.loc[A[0].index, "pred"].to_numpy() for d in B]
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y == c) for c in np.unique(y)]
    diff = np.mean([_metric(y, p, metric) for p in pa]) - np.mean([_metric(y, p, metric) for p in pb])
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in by_class])
        vals[i] = (np.mean([_metric(y[idx], p[idx], metric) for p in pa])
                   - np.mean([_metric(y[idx], p[idx], metric) for p in pb]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"a": a, "b": b, "metric": metric, "diff": diff, "ci_low": lo, "ci_high": hi}


def before_after(df: pd.DataFrame) -> pd.DataFrame:
    """Stage 1 (head only) vs final (fine-tuned) test macro-F1, mean +/- SD over seeds."""
    d = df[df["mode"] == "finetune"]
    g = d.groupby("model")
    out = pd.DataFrame({
        "label": [ZOO[m][1] for m in g.size().index],
        "stage1_macro_f1_mean": g["stage1_test_macro_f1"].mean(),
        "stage1_macro_f1_sd": g["stage1_test_macro_f1"].std(ddof=1),
        "final_macro_f1_mean": g["test_macro_f1"].mean(),
        "final_macro_f1_sd": g["test_macro_f1"].std(ddof=1),
        "epoch1_val_acc_mean": g["epoch1_val_acc"].mean(),
    })
    out["gain"] = out["final_macro_f1_mean"] - out["stage1_macro_f1_mean"]
    return out.sort_values("final_macro_f1_mean", ascending=False)


def compute_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("model")
    return pd.DataFrame({
        "label": [ZOO[m][1] for m in g.size().index],
        "params_M": g["params_total"].first() / 1e6,
        "gmacs": g["gmacs"].first(),
        "cpu_ms_mean": g["cpu_ms"].mean(),
        "cpu_ms_sd": g["cpu_ms"].std(ddof=1),
        "gpu_img_s": g["gpu_img_s"].mean(),
        "train_min_mean": g["train_wall_s"].mean() / 60,
    })


def write_all(runs: str | Path, out: str | Path):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df = collect(runs)
    df.to_csv(out / "all_runs.csv", index=False)
    t = seed_table(df)
    t.to_csv(out / "table_test_seed_mean_sd.csv")
    fmt_pm(t).to_csv(out / "table_main_formatted.csv", index=False)
    before_after(df).to_csv(out / "table_before_after_finetune.csv")
    compute_table(df).to_csv(out / "table_compute.csv")
    cis = pd.DataFrame([bootstrap_ci(runs, m, metric=k) for m in t.index
                        for k in ("accuracy", "macro_f1")])
    cis.to_csv(out / "bootstrap_ci_test.csv", index=False)
    if len(t) > 1:
        best, res, maj = best_vs_rest(runs, df)
        res.to_csv(out / "mcnemar_per_seed.csv", index=False)
        maj.to_csv(out / "mcnemar_majority_holm.csv", index=False)
        pd.DataFrame([paired_diff_ci(runs, best, m) for m in t.index[1:]]).to_csv(
            out / "paired_diff_ci_macro_f1.csv", index=False)
    return df, t
