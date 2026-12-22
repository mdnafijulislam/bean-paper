"""Public benchmark: iBean (Makerere AI Lab, Uganda; 3 classes, 1,295 field photos, MIT licence).

Two questions, both answered with the same 10 models and the same training settings as the main
experiments (no tuning on iBean):

1. **Does the training recipe hold on an independent, widely used bean dataset?** Train and test on
   the official iBean split (train 1,034 / validation 133 / test 128), which published work reports on.
2. **Does the official split leak?** The same near-duplicate audit as for our dataset (exact MD5
   duplicates + pHash/dHash/colour near duplicates, ``audit.near_duplicate_pairs``) is run on all of
   iBean. Test images with a near duplicate in the training split are flagged, the models are also
   trained on a grouped 70/15/15 re-split (``audit.grouped_split``, the method of the main experiments),
   and accuracy is reported on leaked and clean test images separately.

Source files: Hugging Face dataset ``AI-Lab-Makerere/beans`` (the original Google Cloud links in the
iBean GitHub README no longer serve the data). The SHA-256 of every downloaded file is written next to
the results so the exact data can be checked.
"""
from __future__ import annotations

import hashlib
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import audit

HF_REPO = "AI-Lab-Makerere/beans"
HF_FILES = {"train": "data/train-00000-of-00001.parquet",
            "val": "data/validation-00000-of-00001.parquet",
            "test": "data/test-00000-of-00001.parquet"}
CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]   # label ids 0, 1, 2 of the dataset card
OFFICIAL_N = {"train": 1034, "val": 133, "test": 128}
SEEDS = [42, 123, 2025]


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(out_dir, revision: str = "main") -> dict:
    """Download the three parquet files; returns {split: {"path", "sha256"}}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {}
    for split, f in HF_FILES.items():
        dst = out_dir / Path(f).name
        if not dst.exists():
            url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{revision}/{f}"
            with urllib.request.urlopen(url, timeout=300) as r, open(dst, "wb") as o:
                while chunk := r.read(1 << 20):
                    o.write(chunk)
        info[split] = {"path": str(dst), "sha256": _sha256(dst), "url": f"{HF_REPO}@{revision}/{f}"}
    return info


def _label_names(parquet_path) -> list[str]:
    """Class names from the parquet's Hugging Face metadata, if present (checked against CLASSES)."""
    import pyarrow.parquet as pq

    meta = pq.read_schema(parquet_path).metadata or {}
    raw = meta.get(b"huggingface")
    if not raw:
        return CLASSES
    feats = json.loads(raw).get("info", {}).get("features", {})
    for v in feats.values():
        if isinstance(v, dict) and v.get("names"):
            return list(v["names"])
    return CLASSES


def extract(files: dict, root) -> pd.DataFrame:
    """Write every image, byte for byte, to ``root/<class>/<split>_<n>.<ext>``.

    Returns the official manifest (image_id, label, split, clean_path relative to ``root``).
    """
    root = Path(root)
    rows = []
    for split, f in files.items():
        names = _label_names(f["path"])
        assert names == CLASSES, f"unexpected class names {names}"
        df = pd.read_parquet(f["path"])
        assert len(df) == OFFICIAL_N[split], f"{split}: {len(df)} images, expected {OFFICIAL_N[split]}"
        img_col = "image" if "image" in df.columns else [c for c in df.columns if "image" in c and c != "image_file_path"][0]
        lab_col = "labels" if "labels" in df.columns else "label"
        for n, (img, lab) in enumerate(zip(df[img_col], df[lab_col])):
            data = img["bytes"] if isinstance(img, dict) else img
            ext = ".png" if data[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
            cls = CLASSES[int(lab)]
            rel = Path(cls) / f"{split}_{n:04d}{ext}"
            (root / cls).mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(data)
            rows.append({"label": cls, "split": split, "clean_path": str(rel),
                         "md5": hashlib.md5(data).hexdigest()})
    man = pd.DataFrame(rows)
    man.insert(0, "image_id", [f"ibean_{s}_{Path(p).stem.split('_')[-1]}_{l}" for s, p, l in
                               zip(man["split"], man["clean_path"], man["label"])])
    assert man["image_id"].is_unique
    return man


def near_duplicates(man: pd.DataFrame, root) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Our duplicate audit on iBean.

    Returns (manifest + ``group`` + ``dup_in_train``, near-duplicate pairs with their splits, exact duplicates).
    """
    root = Path(root)
    inv, arrays = audit.scan(root)
    inv = inv.drop(columns=["image_id"]).assign(clean_path=lambda d: [str(Path(p).relative_to(root)) for p in d["path"]])
    inv = inv.merge(man[["image_id", "clean_path", "split"]], on="clean_path", how="left")
    assert inv["image_id"].notna().all() and inv["ok"].all(), "every iBean image must be readable"
    pairs = audit.near_duplicate_pairs(inv, arrays["thumb"])
    groups = audit.build_groups(inv, pairs, burst_seconds=0)   # no capture times in iBean file names
    g = dict(zip(inv["image_id"], groups))
    out = man.copy()
    out["group"] = out["image_id"].map(g)
    train_groups = set(out.loc[out["split"] == "train", "group"])
    out["dup_in_train"] = out["group"].isin(train_groups) & (out["split"] != "train")
    sp = dict(zip(out["image_id"], out["split"]))
    nd = pairs[pairs["is_near_dup"]].copy()
    nd["split_a"], nd["split_b"] = nd["a"].map(sp), nd["b"].map(sp)
    nd["cross_split"] = nd["split_a"] != nd["split_b"]
    exact = out[out.duplicated("md5", keep=False)].sort_values("md5")
    return out, nd, exact


def grouped_manifest(man: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Our 70/15/15 grouped split of all iBean images (near-duplicate groups never cross splits)."""
    g = man.copy()
    g["split"] = audit.grouped_split(g, group_col="group", label_col="label", seed=seed).to_numpy()
    return g


def plan(models, config_dir, manifests: dict, seeds=SEEDS) -> list[dict]:
    """One run per (split scheme, model, seed) with the main experiments' settings for that model."""
    from .stress import RETRAIN_KEYS

    out = []
    for scheme, path in manifests.items():
        for m in models:
            c = json.loads((Path(config_dir) / f"{m}_seed42.json").read_text())
            for s in seeds:
                out.append({"scheme": scheme, "manifest": str(path), "model": m, "seed": s,
                            "overrides": {k: c[k] for k in RETRAIN_KEYS if k in c}})
    return out


def collect(runs_root) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(runs_root).glob("*/*/seed*/summary.json")):
        s = json.loads(f.read_text())
        rows.append({"scheme": f.parts[-4], "model": s["model"], "label": s["label"], "seed": s["seed"],
                     **{k: s[k] for k in ("test_n", "test_accuracy", "test_macro_f1", "test_balanced_accuracy",
                                          "test_mcc", "val_macro_f1", "final_best_epoch", "train_wall_s") if k in s}})
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    t = runs.groupby(["scheme", "label"])[["test_accuracy", "test_macro_f1"]].agg(["mean", "std"]).mul(100).round(2)
    t[("runs", "n")] = runs.groupby(["scheme", "label"]).size()
    return t


def leak_accuracy(runs_root, official: pd.DataFrame) -> pd.DataFrame:
    """Official split: accuracy on test images with vs without a near duplicate in the training split."""
    flag = dict(zip(official["image_id"], official["dup_in_train"]))
    rows = []
    for f in sorted(Path(runs_root).glob("official/*/seed*/predictions_test.csv")):
        p = pd.read_csv(f)
        p["leak"] = p["image_id"].map(flag).fillna(False).astype(bool)
        for leak, g in p.groupby("leak"):
            rows.append({"model": f.parts[-3], "seed": int(f.parts[-2][4:]), "leaked": bool(leak),
                         "n": len(g), "accuracy": g["correct"].mean()})
    return pd.DataFrame(rows)


def figure_pairs(pairs: pd.DataFrame, man: pd.DataFrame, root, out_stem, n: int = 8):
    """Cross-split near-duplicate pairs side by side (closest first)."""
    import matplotlib.pyplot as plt
    from PIL import Image

    from . import plot_style as ps

    cs = pairs[pairs["cross_split"]].sort_values(["phash_d", "colour_d"]).head(n)
    if cs.empty:
        return None
    ps.apply()
    path = dict(zip(man["image_id"], man["clean_path"]))
    fig, axes = plt.subplots(len(cs), 2, figsize=(ps.SINGLE_COL, ps.SINGLE_COL / 2 * len(cs)), squeeze=False)
    for i, r in enumerate(cs.itertuples()):
        for j, (iid, sp) in enumerate(((r.a, r.split_a), (r.b, r.split_b))):
            axes[i, j].imshow(Image.open(Path(root) / path[iid]).convert("RGB"))
            axes[i, j].set_title(f"{sp}: {iid.split('_', 3)[-1]}", fontsize=5)
            axes[i, j].axis("off")
    fig.tight_layout()
    ps.save(fig, out_stem)
    plt.close(fig)
    return cs
