"""Few-shot adaptation to other groups' bottle gourd photos (notebook 11).

Question: our gourd-leaf models do not transfer to Hasan et al. 2024 or BG-8 without retraining (notebook 09). How
many labelled outside photos are needed to close the gap, and does adapting on one outside source also help the
other one (real generalisation) or only that source?

Protocol (one Kaggle run):

* Models: ConvNeXt-T, Swin-T (best external results) and MobileNetV3-L (deployment model), our seed-42 checkpoints.
* Support set: for each outside source (Hasan, BG-8) and each of its two classes, ``k`` images (k = 5, 10, 20),
  each from a different duplicate/burst group (``external.overlap`` groups: hash + capture-time bursts), drawn at
  random; 3 draws. Query set: every image of that source whose group is not in the support set, so no burst or
  near duplicate of a support image is ever scored. k is skipped where a class would keep fewer than 10 groups.
* Fine-tuning: start from the checkpoint, all layers, 200 steps of AdamW (the run's own stage-2 backbone learning
  rate, cosine with 10% warm-up, weight decay and label smoothing as in training), each batch half our own
  training images (all 10 classes, drawn at random) and half support images (with replacement), both with the
  training augmentation. Mixing in our data keeps the other 8 classes alive.
* Controls: k = 0 (checkpoint as is) on the same query sets, and the same fine-tuning with our data only
  ("ours-only"), which separates the effect of the outside images from the effect of 200 more steps.
* Scored after each fine-tune: the query set of the same source (10-class accuracy, group-weighted accuracy,
  crop-known accuracy, per-class recall), all images of the *other* source (cross-source), and our own test split
  (accuracy, macro-F1: does adaptation cost accuracy on our data?).

The no-retraining figures of notebook 09 stay the main external result; this experiment is reported beside them.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from .config import CLASSES, CROP
from .data import ImageTable, eval_transform, train_transform
from .stress import load_run
from .train import freeze_bn, param_groups

MODELS = ["convnext_tiny", "swin_tiny", "mobilenetv3_large"]
SOURCES = ["hasan2024", "bg8"]
KS = [5, 10, 20]
DRAWS = [0, 1, 2]
STEPS = 200
MIN_QUERY_GROUPS = 10
IDX = {c: i for i, c in enumerate(CLASSES)}
GOURD = [IDX[c] for c in CLASSES if CROP[c] == "Gourd"]


def split_support(ext: pd.DataFrame, source: str, k: int, draw: int) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """(support, query) for one source: k images per class from k different groups; query = other groups."""
    d = ext[ext["set"] == source]
    rng = np.random.default_rng(1000 * draw + k)
    sup, used = [], set()
    for lab, g in d.groupby("label"):
        groups = sorted(g["group"].unique())
        if len(groups) - k < MIN_QUERY_GROUPS:
            return None
        pick = rng.choice(groups, size=k, replace=False)
        used |= set(pick)
        for gr in pick:
            rows = g[g["group"] == gr]
            sup.append(rows.iloc[rng.integers(len(rows))])
    support = pd.DataFrame(sup).reset_index(drop=True)
    query = d[~d["group"].isin(used)].reset_index(drop=True)
    return support, query


class _Mixed(torch.utils.data.IterableDataset):
    """Endless batches: half our training images, half support images (with replacement)."""

    def __init__(self, ours: ImageTable, support: ImageTable | None, batch: int, seed: int):
        self.ours, self.sup, self.batch, self.seed = ours, support, batch, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (info.id if info else 0))
        half = self.batch // 2 if self.sup is not None else self.batch
        while True:
            items = [self.ours[i] for i in rng.integers(0, len(self.ours), half)]
            if self.sup is not None:
                items += [self.sup[i] for i in rng.integers(0, len(self.sup), self.batch - half)]
            yield torch.stack([x for x, _, _ in items]), torch.tensor([y for _, y, _ in items])


@torch.no_grad()
def predict(model, df: pd.DataFrame, root, dcfg, device, batch: int = 64, workers: int = 2) -> np.ndarray:
    model.eval()
    dl = torch.utils.data.DataLoader(ImageTable(df, root, eval_transform(dcfg)), batch_size=batch,
                                     num_workers=workers, pin_memory=device.type == "cuda")
    P = []
    for x, _, _ in dl:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            P.append(torch.softmax(model(x.to(device)).float(), 1).cpu())
    return torch.cat(P).numpy()


def score_external(df: pd.DataFrame, probs: np.ndarray, prefix: str) -> dict:
    y = df["label"].map(IDX).to_numpy()
    ok = probs.argmax(1) == y
    ok_crop = np.array(GOURD)[probs[:, GOURD].argmax(1)] == y
    ga = pd.Series(ok).groupby(df["group"].to_numpy()).mean()
    out = {f"{prefix}_n": len(df), f"{prefix}_groups": len(ga), f"{prefix}_accuracy": float(ok.mean()),
           f"{prefix}_accuracy_group_weighted": float(ga.mean()), f"{prefix}_accuracy_same_crop": float(ok_crop.mean())}
    for c in sorted(df["label"].unique()):
        out[f"{prefix}_recall_{c}"] = float(ok[df["label"].to_numpy() == c].mean())
    return out


def score_ours(test: pd.DataFrame, probs: np.ndarray) -> dict:
    y = test["label"].map(IDX).to_numpy()
    p = probs.argmax(1)
    return {"ours_test_accuracy": float((p == y).mean()),
            "ours_test_macro_f1": float(f1_score(y, p, average="macro", labels=range(len(CLASSES))))}


def finetune(ckpt, cfg: dict, ours: pd.DataFrame, our_root, support: pd.DataFrame | None, ext_root, device,
             steps: int = STEPS, batch: int = 32, workers: int = 4, seed: int = 0):
    model, dcfg = load_run(ckpt, device)
    tf = train_transform(dcfg, aug=True)
    ds = _Mixed(ImageTable(ours, our_root, tf),
                None if support is None else ImageTable(support, ext_root, tf), batch, seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=workers, pin_memory=device.type == "cuda",
                                     persistent_workers=False)
    lr = cfg.get("lr_backbone") or cfg.get("scratch_lr") or 1e-4
    if cfg.get("mode") == "scratch":
        lr = lr * 0.1   # from-scratch runs trained at 1e-3; fine-tune gently
    opt = torch.optim.AdamW(param_groups(model, lr, lr, cfg.get("weight_decay", 0.05)))
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    crit = torch.nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.1))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    model.train()
    if cfg.get("mode") == "probe":
        freeze_bn(model)
    it = iter(dl)
    for _ in range(steps):
        x, y = next(it)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            loss = crit(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
    del dl, it
    return model.eval(), dcfg


def plan(ext: pd.DataFrame, models=MODELS, sources=SOURCES, ks=KS, draws=DRAWS) -> list[dict]:
    """All (model, source, k, draw) jobs whose split exists, plus the two controls per model and draw."""
    jobs = []
    for m in models:
        for s in sources:
            for d in draws:
                for k in [0] + list(ks):
                    sq = split_support(ext, s, max(k, min(ks)) if k == 0 else k, d)
                    if sq is None:
                        continue
                    jobs.append({"model": m, "source": s, "k": k, "draw": d})
        jobs += [{"model": m, "source": "ours-only", "k": 0, "draw": d} for d in draws]
    return jobs


def run_job(job: dict, ext: pd.DataFrame, ckpts: dict, cfgs: dict, ours_train: pd.DataFrame, our_root,
            ours_test: pd.DataFrame, ext_root, device) -> list[dict]:
    """One row per scored (query) source. k = 0 uses the k=5 split's query set, so it is scored on the same
    images as the smallest adapted case; 'ours-only' is scored on every source with the k=5 query sets."""
    t0 = time.time()
    m, s, k, d = job["model"], job["source"], job["k"], job["draw"]
    if s == "ours-only" or k == 0:
        if s == "ours-only":
            model, dcfg = finetune(ckpts[m], cfgs[m], ours_train, our_root, None, ext_root, device, seed=d)
        else:
            model, dcfg = load_run(ckpts[m], device)
        targets = SOURCES if s == "ours-only" else [s]
        rows = []
        po = predict(model, ours_test, our_root, dcfg, device)
        for t in targets:
            sup, q = split_support(ext, t, min(KS), d)
            other = [o for o in SOURCES if o != t][0]
            pq = predict(model, q, ext_root, dcfg, device)
            pc = predict(model, ext[ext["set"] == other].reset_index(drop=True), ext_root, dcfg, device)
            rows.append({"model": m, "adapted_on": s if s == "ours-only" else "none", "scored_source": t,
                         "k": 0, "draw": d, **score_external(q, pq, "query"),
                         **score_external(ext[ext["set"] == other].reset_index(drop=True), pc, "other_source"),
                         **score_ours(ours_test, po), "seconds": time.time() - t0})
        del model
        torch.cuda.empty_cache()
        return rows
    sup, q = split_support(ext, s, k, d)
    model, dcfg = finetune(ckpts[m], cfgs[m], ours_train, our_root, sup, ext_root, device, seed=d)
    other = [o for o in SOURCES if o != s][0]
    oth = ext[ext["set"] == other].reset_index(drop=True)
    row = {"model": m, "adapted_on": s, "scored_source": s, "k": k, "draw": d,
           **score_external(q, predict(model, q, ext_root, dcfg, device), "query"),
           **score_external(oth, predict(model, oth, ext_root, dcfg, device), "other_source"),
           **score_ours(ours_test, predict(model, ours_test, our_root, dcfg, device)),
           "support_ids": ";".join(sup["image_id"]), "seconds": time.time() - t0}
    del model
    torch.cuda.empty_cache()
    return [row]


def summarise(res: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in res.columns if c.startswith(("query_acc", "query_recall", "other_source_acc", "ours_test"))]
    t = res.groupby(["scored_source", "model", "adapted_on", "k"])[cols].agg(["mean", "std"]).mul(100).round(1)
    t[("draws", "n")] = res.groupby(["scored_source", "model", "adapted_on", "k"]).size()
    return t
