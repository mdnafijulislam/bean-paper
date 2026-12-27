"""Checks computed from saved predictions only (no model run): calibration, group-level intervals, leak-free stress test.

    python tools/extra_checks.py      # data/results/extra/*.csv

calibration.csv        test ECE before and after temperature scaling. No validation probabilities were saved for all
                       models, so the temperature is cross-fitted on the test set: five folds of same-object groups, fitted
                       on four and applied to the fifth. T = 1 leaves the probabilities as they are; T < 1 sharpens them.
external_confidence.csv  mean confidence, accuracy and ECE on the external photographs, unscaled probabilities.
external_ci.csv        group-weighted external accuracy with a 95% interval from resampling capture groups.
group_ci.csv           95% interval of test accuracy when same-object groups, not images, are resampled.
where_predictions_go.csv  classes predicted for the external photographs by the ten original models (the tables written by
                       notebooks 09 and 10 pool the three background-free models as well).
leakfree_conditions.csv  accuracy of the background and corruption tests on all and on leak-free test images.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
from beanpaper.config import CLASSES  # noqa: E402
from beanpaper.metrics import ece  # noqa: E402
from make_figures import NAME, ORDER  # noqa: E402

R = ROOT / "data" / "results"
OUT = R / "extra"
SEEDS = (42, 123, 2025)
COPY = pd.read_csv(ROOT / "data" / "audit" / "split_manifest.csv").set_index("image_id").copy_group


def scale(logp: np.ndarray, t: float) -> np.ndarray:
    z = logp / t
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def fit_t(logp: np.ndarray, y: np.ndarray) -> float:
    nll = lambda a: -np.log(np.maximum(scale(logp, np.exp(a))[np.arange(len(y)), y], 1e-12)).mean()  # noqa: E731
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 1.5), method="bounded").x))


def test_predictions(m: str, s: int) -> pd.DataFrame:
    return pd.read_csv(R / "main" / m / f"seed{s}" / "predictions_test.csv.gz")


def calibration() -> pd.DataFrame:
    rows = []
    for m in ORDER:
        for s in SEEDS:
            d = test_predictions(m, s)
            P = d[[f"p_{c}" for c in CLASSES]].to_numpy(); y = d.y.to_numpy(); logp = np.log(np.maximum(P, 1e-9))
            Q, ts = np.zeros_like(P), []
            for tr, te in GroupKFold(5).split(P, y, d.image_id.map(COPY)):
                ts.append(fit_t(logp[tr], y[tr])); Q[te] = scale(logp[te], ts[-1])
            rows.append({"model": m, "accuracy": (P.argmax(1) == y).mean() * 100, "confidence": P.max(1).mean() * 100,
                         "ece": ece(P, y) * 100, "temperature": np.mean(ts), "confidence_scaled": Q.max(1).mean() * 100,
                         "ece_scaled": ece(Q, y) * 100})
    return pd.DataFrame(rows).groupby("model").mean().loc[ORDER]


def external_confidence() -> pd.DataFrame:
    g = pd.read_csv(R / "external" / "external_predictions.csv.gz").assign(condition="raw")
    b = pd.read_csv(R / "external_bean" / "external_predictions.csv.gz")
    d = pd.concat([g, b])
    d = d[(d.training == "original") & (d.condition == "raw") & ~d.image_id.str.startswith("ibean")].copy()
    d[["set", "label"]] = d.image_id.str.split("__", expand=True)[[0, 1]]
    d["ok"] = d.pred == d.label
    d["bin"] = np.clip((d.conf * 15).astype(int), 0, 14)

    def one(x):
        e = sum(len(b) * abs(b.ok.mean() - b.conf.mean()) for _, b in x.groupby("bin")) / len(x)
        return pd.Series({"accuracy": x.ok.mean(), "confidence": x.conf.mean(), "ece": e,
                          "confidence_wrong": x.conf[~x.ok].mean()}) * 100
    r = d.groupby(["set", "model", "seed"])[["ok", "conf", "bin"]].apply(one)
    return r.groupby(["set", "model"]).mean().reset_index()


def group_ci(n: int = 2000) -> pd.DataFrame:
    rng, rows = np.random.default_rng(42), []
    for m in ORDER:
        ok = np.mean([test_predictions(m, s).set_index("image_id").correct.astype(float) for s in SEEDS], axis=0)
        ids = test_predictions(m, 42).image_id
        assert all((test_predictions(m, s).image_id == ids).all() for s in SEEDS)
        g = pd.DataFrame({"g": ids.map(COPY), "ok": ok}).groupby("g").ok.agg(["sum", "size"]).to_numpy()
        pick = rng.integers(0, len(g), (n, len(g)))
        a = g[pick, 0].sum(1) / g[pick, 1].sum(1) * 100
        i = ok[rng.integers(0, len(ok), (n, len(ok)))].mean(1) * 100
        rows.append({"model": m, "accuracy": ok.mean() * 100, "images": len(ok), "groups": len(g),
                     "image_low": np.quantile(i, .025), "image_high": np.quantile(i, .975),
                     "group_low": np.quantile(a, .025), "group_high": np.quantile(a, .975)})
    return pd.DataFrame(rows)


def external_ci(n: int = 2000) -> pd.DataFrame:
    """Mean of three seeds, every capture group counted once, groups resampled within each class."""
    rng, rows = np.random.default_rng(42), []
    for f in ("external", "external_bean"):
        g = pd.read_csv(R / f / "external_images.csv").set_index("image_id")[["set", "label", "group"]]
        d = pd.read_csv(R / f / "external_predictions.csv.gz")
        d = d.assign(condition=d.get("condition", "raw"))
        d = d[(d.training == "original") & (d.condition == "raw")].join(g, on="image_id")
        d = d[d.set != "ibean_healthy"]
        d["ok"] = (d.pred == d.label).astype(float)
        w = d.groupby(["set", "model", "label", "group"]).ok.mean().reset_index()
        for (st, m), x in w.groupby(["set", "model"]):
            parts = [y.ok.to_numpy() for _, y in x.groupby("label")]
            boot = sum(p[rng.integers(0, len(p), (n, len(p)))].sum(1) for p in parts) / len(x) * 100
            rows.append({"set": st, "model": m, "groups": len(x), "accuracy": x.ok.mean() * 100,
                         "low": np.quantile(boot, .025), "high": np.quantile(boot, .975)})
    return pd.DataFrame(rows)


def where_predictions_go() -> pd.DataFrame:
    rows = []
    for f in ("external", "external_bean"):
        g = pd.read_csv(R / f / "external_images.csv")[["image_id", "set", "label"]]
        d = pd.read_csv(R / f / "external_predictions.csv.gz")
        d = d.assign(condition=d.get("condition", "raw"))
        d = d[d.training == "original"].merge(g, on="image_id")
        t = pd.crosstab([d["set"], d.condition, d.label], d.pred, normalize="index").mul(100).reindex(columns=CLASSES, fill_value=0)
        rows.append(t.reset_index())
    t = pd.concat(rows, ignore_index=True)
    return t[t.set != "ibean_healthy"]


def leakfree_conditions() -> pd.DataFrame:
    d = pd.read_csv(R / "leakfree" / "stress_by_variant.csv")
    w = d.groupby("variant")[["full", "leak_free", "strict"]].mean().round(2)
    x = d.assign(a=d["diff"].abs()).groupby("variant").a.max()
    return w.assign(largest_change_of_a_model=x).reset_index()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (calibration, external_confidence, external_ci, group_ci, leakfree_conditions, where_predictions_go):
        t = f(); t.to_csv(OUT / f"{f.__name__}.csv", index=f is calibration, float_format="%.3f")
        print(f.__name__); print(t.round(2).to_string())
