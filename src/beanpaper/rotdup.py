"""Rotation-, flip- and scale-invariant duplicate check (notebook 12).

Why: the main audit (``audit.near_duplicate_pairs``) compares pHash/dHash/colour of whole frames. A copy of the same
object that was rotated by an arbitrary angle, flipped or rescaled (classic offline augmentation) is not caught by
that, so such copies can sit in train and test at once. A look at Bacterial_Pathogen files 1-30 showed exactly
this: about five physical pods, each repeated at many angles and sizes, while the audit put all 414 images in
separate groups.

Method, per image:
1. Object mask: the IS-Net mask from notebook 06 (``nobg/masks/<image_id>.png``); if missing or under 2% of the
   frame, pixels that differ from the border median by more than 25 grey levels.
2. Orientation: rotate so the mask's major axis (PCA) is vertical, crop to the object, paint the rest white.
3. pHash (``audit._phash``, 64 bits) of the aligned crop resized to 32 x 32, for the 4 flips (none, left-right,
   up-down, both); the distance between two images is the minimum over the 4 flips of image B.
4. Pairs within a class with distance <= ``max_d`` (reported at 6, 8, 10, 12) plus a colour check (mean RGB of the
   object differs by < ``max_col``) are invariant duplicates.

Calibration on Bacterial_Pathogen 1-30: copies of the same pod 0-8, different pods 12-26.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .audit import _UF, _phash

THRESHOLDS = (4, 6, 8, 10)
MAX_D = 4   # main grouping threshold: on the real dataset copies are 0-4 bits apart, distinct leaves/pods from 6 bits (checked by eye)


def _mask(img: Image.Image, mask_path: Path | None) -> np.ndarray:
    if mask_path is not None and mask_path.exists():
        m = np.asarray(Image.open(mask_path).convert("L").resize(img.size)) > 127
        if m.mean() >= 0.02:
            return m
    a = np.asarray(img.convert("L")).astype(int)
    b = np.median(np.r_[a[0], a[-1], a[:, 0], a[:, -1]])
    return np.abs(a - b) > 25


def aligned(img: Image.Image, m: np.ndarray) -> Image.Image:
    ys, xs = np.nonzero(m)
    if len(xs) < 50:
        return img
    c = np.cov(np.vstack([xs - xs.mean(), ys - ys.mean()]))
    _, v = np.linalg.eigh(c)
    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    rgba = img.convert("RGBA")
    rgba.putalpha(Image.fromarray((m * 255).astype(np.uint8)))
    r = rgba.rotate(ang - 90, expand=True, resample=Image.Resampling.BICUBIC)
    bb = r.getchannel("A").point(lambda p: 255 if p > 128 else 0).getbbox()
    if bb:
        r = r.crop(bb)
    out = Image.new("RGB", r.size, "white")
    out.paste(r, mask=r.getchannel("A"))
    return out


def one(args) -> dict:
    image_id, path, mask_path = args
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((768, 768), Image.Resampling.LANCZOS)  # phone photos are 3060 x 4080; hashes need far less
    m = _mask(img, Path(mask_path) if mask_path else None)
    a = aligned(img, m)
    flips = [a, ImageOps.mirror(a), ImageOps.flip(a), ImageOps.flip(ImageOps.mirror(a))]
    hs = [_phash(np.asarray(x.convert("L").resize((32, 32), Image.Resampling.LANCZOS))) for x in flips]
    rgb = np.asarray(img)[m].mean(0) if m.any() else np.asarray(img).reshape(-1, 3).mean(0)
    return {"image_id": image_id, **{f"h{k}": int(h) for k, h in enumerate(hs)},
            "r": float(rgb[0]), "g": float(rgb[1]), "b": float(rgb[2]), "fg": float(m.mean())}


def hashes(manifest: pd.DataFrame, image_root, mask_dir=None, workers: int | None = None,
           path_col: str = "clean_path") -> pd.DataFrame:
    """Invariant hashes per image. ``mask_dir=None`` uses the border-colour mask (no other notebook needed).

    The IS-Net masks of notebook 06 gave unstable alignment (first notebook 12 run: copies that the
    border mask puts 0-4 bits apart came out 7-36 bits apart), so the audit uses the border mask.
    """
    root = Path(image_root) if image_root else None
    jobs = [(r.image_id, str(root / getattr(r, path_col)) if root else str(getattr(r, path_col)),
             str(Path(mask_dir) / f"{r.image_id}.png") if mask_dir else None) for r in manifest.itertuples()]
    with ProcessPoolExecutor(workers) as ex:
        recs = list(ex.map(one, jobs, chunksize=16))
    keep = [c for c in ["image_id", "label", "split"] if c in manifest.columns]
    out = manifest[keep].merge(pd.DataFrame(recs), on="image_id")
    if "split" not in out.columns:
        out["split"] = "none"
    return out


_BITS = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)


def _hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x = np.bitwise_xor(a[:, None], b[None, :])
    d = np.zeros(x.shape, dtype=np.int64)
    for s in range(0, 64, 8):
        d += _BITS[((x >> np.uint64(s)) & np.uint64(255)).astype(np.int64)]
    return d


def pairs(h: pd.DataFrame, max_d: int = max(THRESHOLDS), max_col: float = 25.0) -> pd.DataFrame:
    """All within-class pairs with invariant distance <= max_d and object colour distance < max_col."""
    out = []
    for lab, g in h.groupby("label"):
        g = g.reset_index(drop=True)
        h0 = g["h0"].astype(np.uint64).to_numpy()
        d = np.min([_hamming(h0, g[f"h{k}"].astype(np.uint64).to_numpy()) for k in range(4)], axis=0)
        d = np.minimum(d, d.T)
        col = np.sqrt(((g[["r", "g", "b"]].to_numpy()[:, None] - g[["r", "g", "b"]].to_numpy()[None]) ** 2).sum(-1))
        i, j = np.nonzero(np.triu((d <= max_d) & (col < max_col), 1))
        out.append(pd.DataFrame({"a": g["image_id"].to_numpy()[i], "b": g["image_id"].to_numpy()[j], "label": lab,
                                 "split_a": g["split"].to_numpy()[i], "split_b": g["split"].to_numpy()[j],
                                 "dist": d[i, j], "colour_dist": col[i, j].round(1)}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def groups(h: pd.DataFrame, p: pd.DataFrame, max_d: int, old_group: pd.Series | None = None) -> pd.Series:
    """Union of invariant pairs (<= max_d) and, if given, the main audit's groups."""
    uf = _UF(h["image_id"].tolist())
    for a, b in p.loc[p["dist"] <= max_d, ["a", "b"]].itertuples(index=False):
        uf.union(a, b)
    if old_group is not None:
        for _, g in old_group.groupby(old_group):
            xs = g.index.tolist()
            for x in xs[1:]:
                uf.union(xs[0], x)
    return pd.Series([uf.find(i) for i in h["image_id"]], index=h["image_id"].to_numpy())


def leak_table(h: pd.DataFrame, p: pd.DataFrame, thresholds=THRESHOLDS) -> pd.DataFrame:
    """Per class and threshold: invariant groups, and test images that have a twin in train or val."""
    rows = []
    for t in thresholds:
        q = p[p["dist"] <= t]
        cross = q[(q["split_a"] != q["split_b"]) & ((q["split_a"] == "test") | (q["split_b"] == "test"))]
        leaked = set(cross.loc[cross["split_a"] == "test", "a"]) | set(cross.loc[cross["split_b"] == "test", "b"])
        g = groups(h, p, t)
        for lab, hh in h.groupby("label"):
            test = hh[hh["split"] == "test"]
            rows.append({"threshold": t, "label": lab, "images": len(hh), "invariant_groups": g[hh["image_id"]].nunique(),
                         "test_images": len(test), "test_with_twin_in_train_or_val": int(test["image_id"].isin(leaked).sum())})
    return pd.DataFrame(rows)


def pair_sheet(p: pd.DataFrame, manifest: pd.DataFrame, image_root, out_png, per_bin: int = 6, thumb: int = 110,
               seed: int = 0, path_col: str = "clean_path"):
    """Random pairs per distance bin (0-4, 5-8, 9-12) for checking by eye."""
    from PIL import ImageDraw

    path = dict(zip(manifest["image_id"], manifest[path_col]))
    rng = np.random.default_rng(seed)
    picks = []
    for lo, hi in [(0, 4), (5, 6), (7, 8), (9, 10)]:
        q = p[(p["dist"] >= lo) & (p["dist"] <= hi)]
        if len(q):
            picks.append(q.iloc[rng.choice(len(q), min(per_bin, len(q)), replace=False)])
    if not picks:
        return
    q = pd.concat(picks)
    sheet = Image.new("RGB", (4 * thumb * 2, int(np.ceil(len(q) / 4)) * (thumb + 14)), "white")
    d = ImageDraw.Draw(sheet)
    for k, r in enumerate(q.itertuples()):
        x, y = (k % 4) * 2 * thumb, (k // 4) * (thumb + 14)
        for j, iid in enumerate([r.a, r.b]):
            im = Image.open(Path(image_root) / path[iid] if image_root else path[iid]).convert("RGB")
            im.thumbnail((thumb, thumb))
            sheet.paste(im, (x + j * thumb, y))
        d.text((x + 2, y + thumb), f"{r.label[:14]} d={r.dist}", fill="black")
    sheet.save(out_png)


def _sheet(rows, out_png, thumb=110, cols=8, header=None):
    from PIL import ImageDraw
    n = len(rows)
    if not n:
        return
    sheet = Image.new("RGB", (cols * thumb, int(np.ceil(n / cols)) * (thumb + 14) + (16 if header else 0)), "white")
    d = ImageDraw.Draw(sheet)
    y0 = 16 if header else 0
    if header:
        d.text((2, 2), header, fill="black")
    for k, (path, text) in enumerate(rows):
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        im.thumbnail((thumb, thumb))
        x, y = (k % cols) * thumb, y0 + (k // cols) * (thumb + 14)
        sheet.paste(im, (x, y))
        d.text((x + 2, y + thumb), text, fill="black")
    sheet.save(out_png)


def group_sheets(df: pd.DataFrame, group: pd.Series, out_dir, path_col: str = "path", per_class: int = 4,
                 per_group: int = 16, seed: int = 0):
    """Largest groups of each class, up to ``per_group`` random members each, to check by eye that a group is
    one physical object (not a chain of look-alikes)."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df = df.assign(_g=df["image_id"].map(group))
    for lab, g in df.groupby("label"):
        sizes = g.groupby("_g").size().sort_values(ascending=False)
        rows = []
        for gid, n in sizes.head(per_class).items():
            if n < 2:
                continue
            mem = g[g["_g"] == gid].sample(min(per_group, n), random_state=seed)
            rows += [(r[path_col], f"{str(gid)[-6:]} n={n}") for _, r in mem.iterrows()]
        _sheet(rows, out_dir / f"{lab}.png", header=f"{lab}: largest groups (each row block = one group)")


def embed(df: pd.DataFrame, path_col: str = "path", model_name: str = "vit_small_patch14_dinov2.lvd142m",
          batch: int = 32) -> np.ndarray:
    """L2-normalised mean embedding of the PCA-aligned object over its 4 flips (independent of the hashes)."""
    import timm
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = timm.create_model(model_name, pretrained=True, num_classes=0, img_size=224).eval().to(dev)
    cfg = timm.data.resolve_data_config({"input_size": (3, 224, 224)}, model=m)
    tf = timm.data.create_transform(**{**cfg, "crop_pct": 1.0})
    feats = []
    with torch.no_grad():
        for i in range(0, len(df), batch):
            xs = []
            for pth in df[path_col].iloc[i:i + batch]:
                img = ImageOps.exif_transpose(Image.open(pth)).convert("RGB")
                img.thumbnail((768, 768))
                a = aligned(img, _mask(img, None))
                side = max(a.size)
                sq = Image.new("RGB", (side, side), "white")
                sq.paste(a, ((side - a.width) // 2, (side - a.height) // 2))
                xs += [tf(v) for v in (sq, ImageOps.mirror(sq), ImageOps.flip(sq), ImageOps.flip(ImageOps.mirror(sq)))]
            f = m(torch.stack(xs).to(dev)).float()
            f = torch.nn.functional.normalize(f, dim=1).view(-1, 4, f.shape[1]).mean(1)
            feats.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
    return np.concatenate(feats)


def nearest_across_splits(df: pd.DataFrame, emb: np.ndarray) -> pd.DataFrame:
    """For every val/test image, its most similar train image of the same class (cosine)."""
    rows = []
    df = df.reset_index(drop=True)
    for lab, g in df.groupby("label"):
        tr = g.index[g["split"] == "train"].to_numpy()
        ev = g.index[g["split"] != "train"].to_numpy()
        if not len(tr) or not len(ev):
            continue
        sim = emb[ev] @ emb[tr].T
        j = sim.argmax(1)
        rows.append(pd.DataFrame({"label": lab, "eval_id": df.loc[ev, "image_id"].to_numpy(),
                                  "eval_split": df.loc[ev, "split"].to_numpy(),
                                  "train_id": df.loc[tr[j], "image_id"].to_numpy(), "cosine": sim[np.arange(len(ev)), j]}))
    return pd.concat(rows, ignore_index=True).sort_values("cosine", ascending=False)


def nearest_sheet(nn: pd.DataFrame, df: pd.DataFrame, out_png, n: int = 40, path_col: str = "path"):
    """Most similar val/test -> train pairs, side by side (eval image left)."""
    path = dict(zip(df["image_id"], df[path_col]))
    rows = []
    for r in nn.head(n).itertuples():
        rows += [(path[r.eval_id], f"{r.eval_split} {r.cosine:.3f}"), (path[r.train_id], f"train {r.label[:10]}")]
    _sheet(rows, out_png, header="Closest val/test (left) and train (right) images by DINOv2 on aligned objects")
