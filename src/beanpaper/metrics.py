"""Metrics from saved probabilities, so any number in the paper can be recomputed."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics as M


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf = probs.max(1)
    pred = probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def summary(probs: np.ndarray, y: np.ndarray, n_classes: int) -> dict:
    pred = probs.argmax(1)
    labels = list(range(n_classes))
    present = np.unique(y)
    onehot = np.eye(n_classes)[y]
    out = {
        "n": int(len(y)),
        "accuracy": M.accuracy_score(y, pred),
        "balanced_accuracy": M.balanced_accuracy_score(y, pred),
        "macro_precision": M.precision_score(y, pred, labels=labels, average="macro", zero_division=0),
        "macro_recall": M.recall_score(y, pred, labels=labels, average="macro", zero_division=0),
        "macro_f1": M.f1_score(y, pred, labels=labels, average="macro", zero_division=0),
        "weighted_precision": M.precision_score(y, pred, labels=labels, average="weighted", zero_division=0),
        "weighted_recall": M.recall_score(y, pred, labels=labels, average="weighted", zero_division=0),
        "weighted_f1": M.f1_score(y, pred, labels=labels, average="weighted", zero_division=0),
        "mcc": M.matthews_corrcoef(y, pred),
        "cohen_kappa": M.cohen_kappa_score(y, pred),
        "log_loss": M.log_loss(y, np.clip(probs, 1e-12, 1), labels=labels),
        "brier": float(((probs - onehot) ** 2).sum(1).mean()),
        "ece_15": ece(probs, y),
        "top2_accuracy": M.top_k_accuracy_score(y, probs, k=2, labels=labels),
        "n_errors": int((pred != y).sum()),
    }
    if len(present) > 1:
        cols = [c for c in labels if c in present]
        p = probs[:, cols] / probs[:, cols].sum(1, keepdims=True)
        yy = np.searchsorted(cols, y)
        out["macro_roc_auc_ovr"] = M.roc_auc_score(yy, p, multi_class="ovr", average="macro") \
            if len(cols) > 2 else M.roc_auc_score(yy, p[:, 1])
        out["macro_pr_auc"] = float(np.mean([M.average_precision_score(y == c, probs[:, c])
                                             for c in cols]))
    return {k: float(v) for k, v in out.items()}


def per_class(probs: np.ndarray, y: np.ndarray, class_names: list[str]) -> pd.DataFrame:
    pred = probs.argmax(1)
    labels = list(range(len(class_names)))
    p, r, f, s = M.precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    return pd.DataFrame({"class": class_names, "precision": p, "recall": r, "f1": f,
                         "support": s})


def confusion(probs: np.ndarray, y: np.ndarray, class_names: list[str]) -> pd.DataFrame:
    cm = M.confusion_matrix(y, probs.argmax(1), labels=list(range(len(class_names))))
    return pd.DataFrame(cm, index=class_names, columns=class_names)
