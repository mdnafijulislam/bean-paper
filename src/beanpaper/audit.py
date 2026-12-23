"""Data audit for the bean and gourd dataset.

Steps (each writes a CSV/PNG into the output folder):

1. ``scan``           one pass over every file: integrity, size, format, EXIF,
                      MD5, perceptual hashes, background colour features, thumbnail.
2. ``exact_duplicates``  identical files (MD5), within and across classes.
3. ``near_duplicate_pairs`` + ``build_groups``  pHash and dHash both within a
                      threshold, plus burst shots taken seconds apart, joined
                      into groups that must never be split across train/val/test.
4. ``confound_tests`` can the class be predicted WITHOUT looking at the plant?
                      (a) file metadata only, (b) image border (background) only.
5. ``standardize``    re-encode every image the same way so file format,
                      resolution and EXIF can no longer reveal the source.
6. ``grouped_split``  stratified 70/15/15 split that keeps each group together.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError
from scipy.fft import dctn

from .config import CLASSES, CONDITION, CROP, IMAGE_EXTS, PLANT_PART

Image.MAX_IMAGE_PIXELS = None

AUTHOR_NAME_RE = re.compile(r"^IMG_(\d{8})_(\d{6})(?:_(\d+))?$", re.IGNORECASE)
EXIF_TAGS = {v: k for k, v in ExifTags.TAGS.items()}
THUMB = 96
BORDER_FRAC = 0.06


# --------------------------------------------------------------------------- #
# 1. Scan
# --------------------------------------------------------------------------- #
def list_files(root: str | Path) -> pd.DataFrame:
    """List every file under ``root/<class>/``; non-image files are kept and flagged."""
    root = Path(root)
    rows = []
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(cls_dir.rglob("*")):
            if f.is_file():
                rows.append({"label": cls_dir.name, "path": str(f), "filename": f.name})
    df = pd.DataFrame(rows)
    unknown = sorted(set(df["label"]) - set(CLASSES))
    if unknown:
        print(f"WARNING: folders not in config.CLASSES: {unknown}")
    return df


def _phash(gray32: np.ndarray) -> int:
    d = dctn(gray32.astype(np.float64), norm="ortho")[:8, :8].flatten()
    bits = d[1:] > np.median(d[1:])
    bits = np.concatenate([[False], bits])  # 64 bits, DC bit fixed to 0
    return int("".join("1" if b else "0" for b in bits), 2)


def _dhash(gray: Image.Image) -> int:
    a = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _border_features(rgb: np.ndarray) -> np.ndarray:
    """Colour statistics of the outer border only (where the background is)."""
    h, w, _ = rgb.shape
    b = max(1, int(round(min(h, w) * BORDER_FRAC)))
    strip = np.concatenate(
        [rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3),
         rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)]
    ).astype(np.float32) / 255.0
    hsv = np.asarray(Image.fromarray((strip[None] * 255).astype(np.uint8)).convert("HSV"),
                     dtype=np.float32)[0] / 255.0
    feats = [strip.mean(0), strip.std(0), hsv.mean(0), hsv.std(0)]
    for ch in range(3):
        feats.append(np.histogram(strip[:, ch], bins=8, range=(0, 1))[0] / len(strip))
    return np.concatenate(feats).astype(np.float32)


def _exif_info(img: Image.Image) -> dict:
    out = {"exif_orientation": None, "exif_datetime": None, "exif_make": None, "exif_model": None}
    try:
        exif = img.getexif()
    except Exception:
        return out
    if not exif:
        return out
    out["exif_orientation"] = exif.get(EXIF_TAGS["Orientation"])
    out["exif_make"] = exif.get(EXIF_TAGS["Make"])
    out["exif_model"] = exif.get(EXIF_TAGS["Model"])
    dt = exif.get(EXIF_TAGS["DateTime"])
    try:
        sub = exif.get_ifd(0x8769)
        dt = sub.get(EXIF_TAGS["DateTimeOriginal"], dt)
    except Exception:
        pass
    out["exif_datetime"] = str(dt) if dt else None
    return out


def open_rgb(path: str | Path, max_side: int | None = None) -> Image.Image:
    """Open an image the way every later step should: EXIF-rotated, RGB, alpha on white."""
    img = Image.open(path)
    if max_side and img.format == "JPEG":
        img.draft("RGB", (max_side, max_side))  # fast JPEG decode at reduced size
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")


def scan_one(path: str) -> dict:
    p = Path(path)
    rec = {"path": path, "ext": p.suffix.lower(), "bytes": p.stat().st_size, "ok": False,
           "error": None}
    raw = p.read_bytes()
    rec["md5"] = hashlib.md5(raw).hexdigest()
    if p.suffix.lower() not in IMAGE_EXTS:
        rec["error"] = "not an image extension"
        return rec
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
        img = Image.open(io.BytesIO(raw))
        rec.update({"format": img.format, "mode": img.mode,
                    "width_raw": img.width, "height_raw": img.height,
                    "has_alpha": img.mode in ("RGBA", "LA", "PA")})
        rec.update(_exif_info(img))
        img.load()
        rgb = open_rgb(io.BytesIO(raw))
        rec["width"], rec["height"] = rgb.size
        small = rgb.copy()
        small.thumbnail((256, 256), Image.Resampling.LANCZOS)
        gray = small.convert("L")
        rec["phash"] = _phash(np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS)))
        rec["dhash"] = _dhash(gray)
        arr = np.asarray(small)
        rec["border_feat"] = _border_features(arr)
        rec["mean_rgb"] = arr.reshape(-1, 3).mean(0).astype(np.float32)
        th = rgb.copy()
        th.thumbnail((THUMB, THUMB), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (THUMB, THUMB), (255, 255, 255))
        canvas.paste(th, ((THUMB - th.width) // 2, (THUMB - th.height) // 2))
        rec["thumb"] = np.asarray(canvas)
        rec["ok"] = True
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def parse_filename(name: str) -> dict:
    stem = Path(name).stem
    m = AUTHOR_NAME_RE.match(stem)
    if m:
        ts = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        return {"name_pattern": "IMG_date_time", "name_time": ts,
                "burst_index": int(m.group(3)) if m.group(3) else 0}
    return {"name_pattern": re.sub(r"\d+", "N", stem), "name_time": pd.NaT, "burst_index": None}


def scan(root: str | Path, workers: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Return (inventory dataframe, arrays dict with border features + thumbnails)."""
    files = list_files(root)
    workers = workers or max(1, (os.cpu_count() or 2))
    with ProcessPoolExecutor(workers) as ex:
        recs = list(ex.map(scan_one, files["path"].tolist(), chunksize=16))
    arrays = {}
    for key in ("border_feat", "mean_rgb", "thumb"):
        arrays[key] = {r["path"]: r.pop(key) for r in recs if key in r}
    inv = files.merge(pd.DataFrame(recs), on="path", how="left")
    meta = inv["filename"].apply(parse_filename).apply(pd.Series)
    inv = pd.concat([inv, meta], axis=1)
    # Source by file evidence, not by what the paper says. Checked against Table 3 later.
    inv["source_guess"] = np.where(inv["name_pattern"] == "IMG_date_time",
                                   "authors_phone", "public_[37]")
    inv["crop"] = inv["label"].map(CROP)
    inv["condition"] = inv["label"].map(CONDITION)
    inv["plant_part"] = inv["label"].map(PLANT_PART)
    inv["aspect"] = inv["width"] / inv["height"]
    inv["bytes_per_px"] = inv["bytes"] / (inv["width_raw"] * inv["height_raw"])
    inv["name_date"] = pd.to_datetime(inv["name_time"]).dt.date
    inv = inv.sort_values(["label", "filename"]).reset_index(drop=True)
    inv.insert(0, "image_id", [f"{l}__{m[:12]}" for l, m in zip(inv["label"], inv["md5"])])
    return inv, arrays


# --------------------------------------------------------------------------- #
# 2-3. Duplicates and groups
# --------------------------------------------------------------------------- #
def exact_duplicates(inv: pd.DataFrame) -> pd.DataFrame:
    d = inv[inv.duplicated("md5", keep=False)].sort_values(["md5", "label"])
    out = d.groupby("md5").agg(n=("path", "size"), labels=("label", lambda s: sorted(set(s))),
                               paths=("path", list)).reset_index()
    out["cross_class"] = out["labels"].apply(len) > 1
    return out


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x = np.bitwise_xor(a[:, None], b[None, :])
    by = x.view(np.uint8).reshape(x.shape[0], x.shape[1], 8)
    return _POP8[by].sum(-1, dtype=np.uint16)


def _colour_vec(thumb: np.ndarray, side: int = 16) -> np.ndarray:
    return np.asarray(Image.fromarray(thumb).resize((side, side), Image.Resampling.BOX),
                      dtype=np.float32).ravel()


def _fg_colour_dist(a: np.ndarray, b: np.ndarray, bg: float = 235.0) -> np.ndarray:
    """Mean absolute RGB difference over pixels where either thumbnail is not background.

    Averaging over the whole thumbnail let a large white background dilute the
    difference between a small brown pod and a small green pod (audit re-run:
    191 false Bacterial_Pathogen / Bean_No_Disease matches). Only pixels that hold
    the plant in at least one of the two images count now.
    """
    a3 = a.reshape(len(a), -1, 3)
    b3 = b.reshape(len(b), -1, 3)
    fg = (a3.min(-1) < bg) | (b3.min(-1) < bg)
    d = np.abs(a3 - b3).mean(-1)
    n = fg.sum(1)
    out = (d * fg).sum(1) / np.maximum(n, 1)
    return np.where(n > 0, out, 0.0)


def near_duplicate_pairs(inv: pd.DataFrame, thumbs: dict, max_phash: int = 6, max_dhash: int = 8,
                         max_colour: float = 10.0, report_up_to: int = 14,
                         chunk: int = 512) -> pd.DataFrame:
    """Candidate pairs (pHash distance <= ``report_up_to``) with three distances.

    ``is_near_dup`` needs pHash, dHash AND colour to agree. Hashes are computed on
    grayscale shape, so on plain white backgrounds two different pods of similar shape
    (one green and healthy, one brown and diseased) can hash alike; the colour distance
    (mean absolute difference of 16 x 16 RGB thumbnails over plant pixels only, 0-255)
    separates them.
    """
    ok = inv[inv["ok"]].reset_index(drop=True)
    ph = ok["phash"].astype(np.uint64).to_numpy()
    dh = ok["dhash"].astype(np.uint64).to_numpy()
    col = np.stack([_colour_vec(thumbs[p]) for p in ok["path"]])
    rows = []
    for s in range(0, len(ok), chunk):
        dp = _hamming_matrix(ph[s:s + chunk], ph)
        ii, jj = np.nonzero(dp <= report_up_to)
        keep = (ii + s) < jj
        ii, jj = ii[keep], jj[keep]
        if len(ii) == 0:
            continue
        x = np.bitwise_xor(dh[ii + s], dh[jj])
        ddh = _POP8[x.view(np.uint8).reshape(-1, 8)].sum(-1, dtype=np.uint16)
        cd = _fg_colour_dist(col[ii + s], col[jj])
        rows.append(pd.DataFrame({"i": ii + s, "j": jj, "phash_d": dp[ii, jj], "dhash_d": ddh,
                                  "colour_d": cd.round(2)}))
    cols = ["a", "b", "label_a", "label_b", "phash_d", "dhash_d", "colour_d", "is_near_dup",
            "cross_class"]
    if not rows:
        return pd.DataFrame(columns=cols)
    pr = pd.concat(rows, ignore_index=True)
    pr["a"] = ok.loc[pr["i"], "image_id"].to_numpy()
    pr["b"] = ok.loc[pr["j"], "image_id"].to_numpy()
    pr["label_a"] = ok.loc[pr["i"], "label"].to_numpy()
    pr["label_b"] = ok.loc[pr["j"], "label"].to_numpy()
    pr["is_near_dup"] = ((pr["phash_d"] <= max_phash) & (pr["dhash_d"] <= max_dhash)
                         & (pr["colour_d"] <= max_colour))
    pr["cross_class"] = pr["label_a"] != pr["label_b"]
    return pr[cols].sort_values(["phash_d", "colour_d"]).reset_index(drop=True)


class _UF:
    def __init__(self, items):
        self.p = {x: x for x in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def build_groups(inv: pd.DataFrame, pairs: pd.DataFrame, burst_seconds: int = 3,
                 burst_max_phash: int = 16, extra_pairs: pd.DataFrame | None = None) -> pd.Series:
    """Group = exact duplicates + near duplicates + burst shots.

    Near duplicates across classes are grouped too (so they always land in the same
    split) and listed for a manual label check instead of being deleted. A burst is two
    phone shots of one class at most ``burst_seconds`` apart that also look broadly
    alike (pHash distance <= ``burst_max_phash``); the extra check stops a fast walk
    along a row of plants from chaining a whole session into one group. ``extra_pairs``
    (columns a, b) adds rotation/flip/scale-invariant copies from ``rotdup``.
    """
    uf = _UF(inv["image_id"])
    for _, g in inv.groupby("md5"):
        ids = g["image_id"].tolist()
        for x in ids[1:]:
            uf.union(ids[0], x)
    nd = pairs[pairs["is_near_dup"]]
    for a, b in zip(nd["a"], nd["b"]):
        uf.union(a, b)
    if extra_pairs is not None:
        for a, b in zip(extra_pairs["a"], extra_pairs["b"]):
            if a in uf.p and b in uf.p:
                uf.union(a, b)
    if burst_seconds and burst_seconds > 0:
        timed = inv.dropna(subset=["name_time"]).sort_values(["label", "name_time"])
        for _, g in timed.groupby("label"):
            t = pd.to_datetime(g["name_time"]).to_numpy()
            ids = g["image_id"].to_numpy()
            ph = g["phash"].astype(np.uint64).to_numpy()
            gaps = np.diff(t).astype("timedelta64[s]").astype(int)
            for k, gap in enumerate(gaps):
                alike = bin(int(ph[k]) ^ int(ph[k + 1])).count("1") <= burst_max_phash
                if gap <= burst_seconds and alike:
                    uf.union(ids[k], ids[k + 1])
    roots = inv["image_id"].map(uf.find)
    codes = {r: f"g{n:05d}" for n, r in enumerate(pd.unique(roots))}
    return roots.map(codes)


# --------------------------------------------------------------------------- #
# 4. Confound tests
# --------------------------------------------------------------------------- #
@dataclass
class ConfoundResult:
    name: str
    target: str
    balanced_accuracy: float
    accuracy: float
    chance_balanced: float
    n: int


def _grouped_cv_score(X, y, groups, model, n_splits=5, seed=42):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    from sklearn.model_selection import StratifiedGroupKFold

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred = np.empty_like(y)
    for tr, te in cv.split(X, y, groups):
        model.fit(X[tr], y[tr])
        pred[te] = model.predict(X[te])
    return accuracy_score(y, pred), balanced_accuracy_score(y, pred)


def confound_tests(inv: pd.DataFrame, arrays: dict, groups: pd.Series,
                   tag: str = "original") -> pd.DataFrame:
    """Predict class (and source) from things that are NOT the plant.

    High balanced accuracy here means a CNN can shortcut. Chance = 1 / n_classes.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ok = inv[inv["ok"]].copy()
    ok["group"] = groups[inv["ok"]].to_numpy()
    meta_cols = ["width_raw", "height_raw", "aspect", "bytes", "bytes_per_px"]
    Xm = ok[meta_cols].astype(float).to_numpy()
    Xm = np.column_stack([Xm, (ok["ext"] == ".png").astype(float),
                          ok["has_alpha"].astype(float),
                          ok["exif_orientation"].fillna(0).astype(float)])
    Xb = np.stack([arrays["border_feat"][p] for p in ok["path"]])
    tests = {
        "metadata_only (size, bytes, format, EXIF)": (
            Xm, lambda: RandomForestClassifier(300, random_state=0, n_jobs=-1)),
        "border_only (background colour)": (
            Xb, lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))),
    }
    out = []
    for target in ("label", "source_guess"):
        y = ok[target].astype("category").cat.codes.to_numpy()
        n_cls = len(np.unique(y))
        if n_cls < 2:
            continue
        for name, (X, mk) in tests.items():
            acc, bacc = _grouped_cv_score(X, y, ok["group"].to_numpy(), mk())
            out.append(ConfoundResult(name, target, round(bacc, 4), round(acc, 4),
                                      round(1 / n_cls, 4), len(y)).__dict__)
    res = pd.DataFrame(out)
    res.insert(0, "images", tag)
    return res


# --------------------------------------------------------------------------- #
# 5. Standardize
# --------------------------------------------------------------------------- #
def _std_one(args):
    src, dst, short_side, aspect, quality = args
    img = open_rgb(src)
    if img.width > img.height:  # all portrait: orientation must not reveal the source
        img = img.transpose(Image.Transpose.ROTATE_90)
    w, h = img.size
    scale = short_side / min(w, h)
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                     Image.Resampling.LANCZOS)
    w, h = img.size
    long_target = round(short_side * aspect)
    if w >= h:   # landscape: crop width
        tw, th = min(w, long_target), h
    else:        # portrait: crop height
        tw, th = w, min(h, long_target)
    left, top = (w - tw) // 2, (h - th) // 2
    img = img.crop((left, top, left + tw, top + th))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, "JPEG", quality=quality, subsampling=0, optimize=True)  # no EXIF written
    return dst


def standardize(inv: pd.DataFrame, out_root: str | Path, short_side: int = 768,
                aspect: float = 1.25, quality: int = 95, workers: int | None = None) -> pd.Series:
    """Same format, size, orientation, aspect and JPEG quality for every image.

    Returns the new paths.

    Public images are 768 x 960 already; phone images are 3060 x 4080. After this step
    both are 768 x 960 portrait JPEG q95 with no EXIF, so format and resolution
    no longer identify the source.
    """
    out_root = Path(out_root)
    ok = inv[inv["ok"]]
    jobs = [(p, str(out_root / l / f"{i}.jpg"), short_side, aspect, quality)
            for p, l, i in zip(ok["path"], ok["label"], ok["image_id"])]
    with ProcessPoolExecutor(workers or os.cpu_count()) as ex:
        dsts = list(ex.map(_std_one, jobs, chunksize=8))
    return pd.Series(dsts, index=ok.index)


# --------------------------------------------------------------------------- #
# 6. Grouped split
# --------------------------------------------------------------------------- #
def grouped_split(df: pd.DataFrame, group_col: str = "group", label_col: str = "label",
                  seed: int = 42, n_folds: int = 20, test_folds: int = 3,
                  val_folds: int = 3) -> pd.Series:
    """70/15/15 with defaults: 20 stratified group folds -> 3 test, 3 val, 14 train."""
    from sklearn.model_selection import StratifiedGroupKFold

    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1)
    for k, (_, te) in enumerate(cv.split(df, df[label_col], df[group_col])):
        fold[te] = k
    split = np.where(fold < test_folds, "test",
                     np.where(fold < test_folds + val_folds, "val", "train"))
    s = pd.Series(split, index=df.index, name="split")
    frac = pd.crosstab(df[label_col], s, normalize="index")
    off = frac[(frac.get("test", 0) < 0.08) | (frac.get("test", 0) > 0.25)]
    if len(off):
        print("WARNING: classes far from 15% test (large groups?):\n", off.round(3))
    assert df.assign(split=s).groupby(group_col)["split"].nunique().max() == 1, "group leak"
    return s


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
