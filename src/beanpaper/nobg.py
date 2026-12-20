"""Background-free control experiment.

Every image (train, val and test) is replaced by "plant on white": the IS-Net
foreground mask from :func:`beanpaper.stress.make_masks` keeps the plant and
paints everything else white (the same compositing as the ``fg_white`` stress
variant). Models are then retrained from scratch on these images with exactly
the settings of the original runs (same split, seeds, learning rates, epochs).
If they still reach high accuracy, the class signal is in the plant; on
"background only" images they should fall towards chance.

Images whose mask covers < ``min_fg`` of the frame (segmentation failed) are
left out of every split and reported.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .stress import RETRAIN_KEYS, _apply

MODELS = ["vgg16", "mobilenetv3_large", "custom_cnn"]   # best test model, deployment model, from-scratch baseline
SEEDS = [42, 123, 2025]


def build_dataset(manifest: pd.DataFrame, image_root, mask_dir, out_root, min_fg: float = 0.02,
                  quality: int = 95) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write plant-on-white copies (same relative paths, JPEG q95 like the clean set).

    Returns (kept manifest, dropped rows with their mask fraction).
    """
    out_root = Path(out_root)
    keep, drop = [], []
    for r in manifest.itertuples():
        img = Image.open(Path(image_root) / r.clean_path).convert("RGB")
        m = np.asarray(Image.open(Path(mask_dir) / f"{r.image_id}.png")) > 127
        if m.shape != (img.height, img.width):
            m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(img.size)) > 127
        frac = float(m.mean())
        if frac < min_fg:
            drop.append({"image_id": r.image_id, "label": r.label, "split": r.split, "fg_frac": frac})
            continue
        f = out_root / r.clean_path
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            _apply(img, m, "fg_white", seed=0).save(f, "JPEG", quality=quality)
        keep.append(r.Index)
    dropped = pd.DataFrame(drop, columns=["image_id", "label", "split", "fg_frac"])
    return manifest.loc[keep].reset_index(drop=True), dropped


def run_plan(config_dir, models=MODELS, seeds=SEEDS) -> list[dict]:
    """Settings of the original runs for each model x seed (from data/results/run_configs)."""
    plan = []
    for m in models:
        for s in seeds:
            c = json.loads((Path(config_dir) / f"{m}_seed{s}.json").read_text())
            plan.append({"model": m, "seed": s, "overrides": {k: c[k] for k in RETRAIN_KEYS if k in c}})
    return plan


def split_gpus(plan: list[dict], n_gpu: int, minutes: dict) -> list[list[dict]]:
    """Greedy longest-first assignment of runs to GPUs using measured training minutes."""
    groups, load = [[] for _ in range(n_gpu)], [0.0] * n_gpu
    for p in sorted(plan, key=lambda p: -minutes.get(p["model"], 20)):
        i = int(np.argmin(load))
        groups[i].append(p)
        load[i] += minutes.get(p["model"], 20)
    return [g for g in groups if g]


def compare(nobg_summary: pd.DataFrame, orig_summary: pd.DataFrame,
            variants=("original", "fg_white", "fg_grey", "bg_only", "border_only")) -> pd.DataFrame:
    """Accuracy (mean ± SD over seeds) per model and variant, original vs background-free training."""
    a = orig_summary[orig_summary.model.isin(nobg_summary.model.unique())].assign(training="original")
    b = nobg_summary.assign(training="background-free")
    d = pd.concat([a, b])
    d = d[d.variant.isin(variants)]
    d["acc"] = (100 * d.accuracy_mean).round(1).astype(str) + " ± " + (100 * d.accuracy_std).round(1).astype(str)
    t = d.pivot_table(index=["label", "training"], columns="variant", values="acc", aggfunc="first")
    return t[[v for v in variants if v in t.columns]]
