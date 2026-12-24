"""External test: our trained models, unchanged, on other groups' public bottle gourd photos.

No retraining and no fine-tuning: every checkpoint (10 models x 3 seeds, plus the 3 background-free
models x 3 seeds) predicts on independently collected, label-matched images. Only classes whose
crop, plant part and condition match ours are used:

  ours                  Hasan et al. 2024 (Mendeley n67gctmjyj, CC BY 4.0)   BG-8 (Mendeley hvz9xh7c9t, CC BY 4.0)
  Gourd_Downy_Mildew    Bottle gourd / Downey mildew (684)                   Downy Mildew (286)
  Gourd_Healthy_Leaf    Bottle gourd / Fresh leaf (518)                      Healthy (260)

Our other gourd classes (fruit: Blossom Rot, Healthy fruit; leaf: Gray Mold) have no public
counterpart. External images go through the same standardisation as ours (EXIF orientation,
portrait 768 x 960, JPEG q95) and the same evaluation transform.

Checks before scoring: exact (MD5) and near duplicates (pHash/dHash/colour, ``audit``) between each
external set and our 4,122 images, and between the two external sets. Burst shots inside an
external set are grouped, and a group-weighted accuracy (each group counts once) is reported next
to the per-image accuracy.

Hyacinth bean (*Lablab purpureus*): East West University set (Rashid et al. 2024, Mendeley ykvcrjffzd, CC BY 4.0),
Bean / Fresh Leaf (554) -> Bean_Healthy and Bean / Mosaic Virus (562) -> Bean_Yellow_Mosaic; its Blight and Rust
folders and the whole Cowpea folder are not used (no matching class). Optional second bean source: Sirajganj
field set (Islam et al. 2025, Mendeley 6m8ms6ptd4, CC BY 4.0), Healthy Leaf (300) -> Bean_Healthy and Yellow
Mosaic Disease (300) -> Bean_Yellow_Mosaic; Leaf Spot and Pest Damage are not used. Notebook 10.

Burst shots: Hasan et al. and the EWU set name every file IMG_YYYYMMDD_HHMMSS_mmm (capture time to the ms) and
were shot in bursts of about ten frames a few hundredths of a second apart, often with zoom and rotation that
image hashes do not catch. Frames less than ``BURST_GAP`` seconds apart (same set and class) form one burst, and
bursts are merged into the duplicate groups, so the group-weighted accuracy counts each burst (about one leaf
pose) once.

Optional bean set: the healthy leaves of iBean (Uganda) against our Bean_Healthy, used only if our
bean leaves are the same species (common bean, Phaseolus vulgaris).

Metrics per run and set: accuracy over all 10 classes; accuracy within the same crop and plant part
(argmax over e.g. the 3 gourd-leaf classes only); share of predictions in that crop and part; recall
per matched class; group-weighted accuracy with a 95% bootstrap CI over groups.
"""
from __future__ import annotations

import hashlib
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import audit
from .config import CLASSES, CROP, IMAGE_EXTS
from .data import eval_transform
from .gradcam import find_runs
from .models import ZOO
from .stress import load_run

GOURD_LEAF = ["Gourd_Downy_Mildew", "Gourd_Gray_Mold", "Gourd_Healthy_Leaf"]
BEAN_LEAF = ["Bean_Halo_Blight", "Bean_Healthy", "Bean_Yellow_Mosaic"]
SETS = {
    "hasan2024": {"doi": "10.17632/n67gctmjyj.3", "part": GOURD_LEAF,
                  "expected": {"Gourd_Downy_Mildew": 684, "Gourd_Healthy_Leaf": 518}},
    "bg8": {"doi": "10.17632/hvz9xh7c9t.3", "part": GOURD_LEAF,
            "expected": {"Gourd_Downy_Mildew": 286, "Gourd_Healthy_Leaf": 260}},
    "ibean_healthy": {"doi": "huggingface.co/datasets/AI-Lab-Makerere/beans", "part": BEAN_LEAF,
                      "expected": {"Bean_Healthy": None}},
    "ewu2024": {"doi": "10.17632/ykvcrjffzd.1", "part": BEAN_LEAF,
                "expected": {"Bean_Healthy": 554, "Bean_Yellow_Mosaic": 562}},
    "sirajganj2025": {"doi": "10.17632/6m8ms6ptd4.1", "part": BEAN_LEAF,
                      "expected": {"Bean_Healthy": 300, "Bean_Yellow_Mosaic": 300}},  # count fixed by the official parquet; used only if the species matches
}
SEEDS = [42, 123, 2025]
BURST_GAP = 2.0   # seconds; within-burst gaps are 0.01-0.2 s, gaps between bursts are 3-30 s
OTHER_CROPS = {"bitter gourd", "cauliflower", "cucumber", "eggplant", "tomato"}   # Hasan et al. crops we do not use


def _label(path: str) -> tuple[str | None, str | None]:
    """(set, our label) from a file path, or (None, None). Augmented copies are skipped."""
    orig = Path(path).parts
    if len(orig) > 1 and orig[-2] in CLASSES:                 # our own images (audit / background-free inputs)
        return None, None
    p = path.lower()
    parts = Path(p).parts
    if any("aug" in x for x in parts) or any(x in OTHER_CROPS for x in parts):
        return None, None
    leaf = parts[-2] if len(parts) > 1 else ""
    # Sirajganj bean set (Kaggle dataset name must contain "sirajganj"): Healthy Leaf, Yellow Mosaic Disease
    if "sirajganj" in p:
        if "yellow mosaic" in leaf or "yellow_mosaic" in leaf:
            return "sirajganj2025", "Bean_Yellow_Mosaic"
        if "healthy" in leaf:
            return "sirajganj2025", "Bean_Healthy"
        return None, None
    # EWU bean set (Kaggle dataset name must contain "ewu", or the "Bean and Cowpea" top folder is kept)
    if "ewu" in p or "cowpea" in p or "bean" in parts[:-2]:
        if any("cowpea" == x for x in parts):
            return None, None
        if leaf == "fresh leaf":
            return "ewu2024", "Bean_Healthy"
        if leaf == "mosaic virus":
            return "ewu2024", "Bean_Yellow_Mosaic"
        return None, None
    # Hasan et al.: folder names "Downey mildew" (sic) and "Fresh leaf". Other crops are dropped above, so this
    # also works when only the "Bottle gourd" folder was uploaded and Kaggle removed that top folder.
    if leaf == "downey mildew":
        return "hasan2024", "Gourd_Downy_Mildew"
    if leaf == "fresh leaf":
        return "hasan2024", "Gourd_Healthy_Leaf"
    if "gourd" not in p:                                       # BG-8: bottle gourd only; "Train Augmented" dropped above
        return None, None
    leaf_dir = leaf
    if leaf_dir == "gdm" or re.search(r"downy", leaf_dir):      # BG-8 folders are class codes: GDM, GHE, ...
        return "bg8", "Gourd_Downy_Mildew"
    if leaf_dir == "ghe":
        return "bg8", "Gourd_Healthy_Leaf"
    if re.search(r"downy", leaf_dir):
        return "bg8", "Gourd_Downy_Mildew"
    if re.search(r"healthy", leaf_dir) and "early" not in leaf_dir:
        return "bg8", "Gourd_Healthy_Leaf"
    return None, None


_TS = re.compile(r"IMG_(\d{8}_\d{6}_\d{3})")


def capture_time(path: str) -> tuple[float | None, str]:
    """(capture time in s, source): from an IMG_YYYYMMDD_HHMMSS_mmm file name (ms), else from EXIF
    DateTimeOriginal / DateTime (1 s resolution; e.g. Sirajganj files are named "Healthy (1).jpg"), else None."""
    import datetime as dt

    m = _TS.search(Path(path).name)
    if m:
        return dt.datetime.strptime(m.group(1), "%Y%m%d_%H%M%S_%f").timestamp(), "filename"
    try:
        from PIL import Image
        with Image.open(path) as im:
            e = im.getexif()
            v = e.get_ifd(0x8769).get(36867) or e.get(306)
        if v:
            return dt.datetime.strptime(str(v).strip()[:19], "%Y:%m:%d %H:%M:%S").timestamp(), "exif"
    except Exception:
        pass
    return None, "none"


def bursts(df: pd.DataFrame, gap: float = BURST_GAP) -> list[str]:
    """Burst id per row: frames of the same set and class less than ``gap`` s apart share one id. Files whose
    name or EXIF carries no capture time get an id of their own (they still join groups through the hash check)."""
    t = df["capture_time"]
    out = pd.Series([f"{s}__file{i}" for s, i in zip(df["set"], range(len(df)))], index=df.index)
    for (s, lab), g in df[t.notna()].groupby(["set", "label"]):
        tt = t[g.index].sort_values()
        k = np.r_[0, np.cumsum(np.diff(tt.to_numpy()) > gap)]
        out[tt.index] = [f"{s}__{lab}__burst{j}" for j in k]
    return out.tolist()


def find_images(base="/kaggle/input") -> pd.DataFrame:
    """Every label-matched external image under ``base``; byte-identical copies (e.g. a split folder and a
    full folder) are kept once per set."""
    rows = []
    for f in Path(base).rglob("*"):
        if f.suffix.lower() not in IMAGE_EXTS or not f.is_file():
            continue
        s, lab = _label(str(f))
        if s is None:
            continue
        rows.append({"set": s, "label": lab, "path": str(f), "source_file": f.name,
                     "md5": hashlib.md5(f.read_bytes()).hexdigest()})
    df = pd.DataFrame(rows, columns=["set", "label", "path", "source_file", "md5"])
    ct = [capture_time(p) for p in df["path"]]
    df["capture_time"] = [c[0] for c in ct]
    df["time_source"] = [c[1] for c in ct]
    df["burst"] = bursts(df)
    df["image_id"] = [f"{s}__{l}__{m[:12]}" for s, l, m in zip(df["set"], df["label"], df["md5"])]
    return df


def unique(files: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct file content within a set (split copies or repeated uploads count once)."""
    u = files.drop_duplicates(["set", "md5"]).reset_index(drop=True)
    print(f"external images: {len(files)} files, {len(u)} unique within each set")
    return u


HINTS = {"hasan2024": "plant-leaf", "bg8": "bg8", "ewu2024": "ewu", "sirajganj2025": "sirajganj"}


def check_counts(files: pd.DataFrame, tol: float = 0.03, base="/kaggle/input") -> pd.DataFrame:
    """Files found (before removing byte-identical copies) vs the dataset description; a large gap means the
    folder layout was not recognised. BG-8 may also ship train/val/test copies, so 'found' counts distinct files."""
    got = files.drop_duplicates(["set", "path"]).groupby(["set", "label"])["md5"].nunique()
    rows = []
    for s, info in SETS.items():
        if s not in set(files["set"]):
            # an uploaded dataset whose folders were not recognised must show up as 0 found, not vanish
            if not (s in HINTS and any(HINTS[s] in str(x).lower() for x in Path(base).glob("**/*")
                                       if x.is_dir() and len(x.relative_to(base).parts) <= 3)):
                continue
        for lab, n in info["expected"].items():
            k = int(got.get((s, lab), 0))
            rows.append({"set": s, "label": lab, "expected": n, "found": k,
                         "ok": k > 0 if n is None else abs(k - n) <= max(3, tol * n)})
    return pd.DataFrame(rows)


def standardize(df: pd.DataFrame, out_root, workers: int | None = None) -> pd.DataFrame:
    """Same standardisation as our images (audit._std_one); returns df with ``clean_path``."""
    out_root = Path(out_root)
    jobs = [(p, str(out_root / s / l / f"{i}.jpg"), 768, 1.25, 95)
            for p, s, l, i in zip(df["path"], df["set"], df["label"], df["image_id"])]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(audit._std_one, jobs, chunksize=8))
    return df.assign(clean_path=[str(Path(j[1]).relative_to(out_root)) for j in jobs])


def _hashes(paths) -> pd.DataFrame:
    with ProcessPoolExecutor() as ex:
        recs = list(ex.map(audit.scan_one, list(paths), chunksize=16))
    return pd.DataFrame([{k: r.get(k) for k in ("path", "md5", "phash", "dhash", "thumb", "ok")} for r in recs])


def overlap(ext: pd.DataFrame, ext_root, ours: pd.DataFrame, our_root) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Near duplicates (same thresholds as the main audit) between external sets, ours, and within each set.

    Returns (pairs across datasets, ext with a ``group`` column for within-set burst/near-duplicate groups).
    """
    e = _hashes([str(Path(ext_root) / p) for p in ext["clean_path"]]).assign(
        image_id=ext["image_id"].to_numpy(), label=ext["label"].to_numpy(), src=ext["set"].to_numpy())
    o = _hashes([str(Path(our_root) / p) for p in ours["clean_path"]]).assign(
        image_id=ours["image_id"].to_numpy(), label=ours["label"].to_numpy(), src="ours")
    allh = pd.concat([e, o], ignore_index=True)
    allh = allh[allh["ok"].astype(bool)].reset_index(drop=True)
    thumbs = dict(zip(allh["path"], allh["thumb"]))
    pairs = audit.near_duplicate_pairs(allh, thumbs)
    src = dict(zip(allh["image_id"], allh["src"]))
    nd = pairs[pairs["is_near_dup"]].copy()
    nd["src_a"], nd["src_b"] = nd["a"].map(src), nd["b"].map(src)
    exact = allh[allh.duplicated("md5", keep=False)]
    across = nd[nd["src_a"] != nd["src_b"]]
    within = nd[nd["src_a"] == nd["src_b"]]
    within = within[within["src_a"] != "ours"]
    ids = ext["image_id"].tolist()
    uf = audit._UF(ids)
    for a, b in zip(within["a"], within["b"]):
        uf.union(a, b)
    for _, g in exact[exact["src"] != "ours"].groupby("md5"):
        xs = g["image_id"].tolist()
        for x in xs[1:]:
            uf.union(xs[0], x)
    hash_group = [uf.find(i) for i in ids]
    if "burst" in ext:                                         # frames of one burst = one group
        for _, g in ext.groupby("burst"):
            xs = g["image_id"].tolist()
            for x in xs[1:]:
                uf.union(xs[0], x)
    ext = ext.assign(group=[uf.find(i) for i in ids], hash_group=hash_group)
    ext_md5 = set(e["md5"])
    exact_ours = int(o["md5"].isin(ext_md5).sum())
    print(f"exact copies of our images in the external sets: {exact_ours}; near duplicates across datasets: {len(across)}")
    return across, ext


def runs(base="/kaggle/input", seeds=SEEDS) -> dict:
    """{(model, training, seed): best.pt} for all 10 models (original) and the 3 background-free models."""
    out = {}
    for s in seeds:
        for (m, kind), f in find_runs(base, seed=s).items():
            out[(m, kind, s)] = f
    return out


class _Table(torch.utils.data.Dataset):
    def __init__(self, df, root, tf):
        self.p = [str(Path(root) / x) for x in df["clean_path"]]
        self.tf = tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        from PIL import Image
        with Image.open(self.p[i]) as im:
            return self.tf(im.convert("RGB"))


@torch.no_grad()
def predict(ckpt, ext: pd.DataFrame, root, device, batch: int = 64, workers: int = 2) -> np.ndarray:
    model, dcfg = load_run(ckpt, device)
    dl = torch.utils.data.DataLoader(_Table(ext, root, eval_transform(dcfg)), batch_size=batch,
                                     num_workers=workers, pin_memory=device.type == "cuda")
    P = []
    for x in dl:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            P.append(torch.softmax(model(x.to(device)).float(), 1).cpu())
    del model
    return torch.cat(P).numpy()


def score(ext: pd.DataFrame, probs: np.ndarray, n_boot: int = 2000, seed: int = 0) -> list[dict]:
    """Per external set: accuracy over all 10 classes; accuracy within the same crop and plant part (argmax over
    those classes only, e.g. the 3 gourd-leaf classes); rate of predictions in that crop and part;
    group-weighted accuracy with a 95% bootstrap CI over groups; recall per matched class."""
    idx = {c: i for i, c in enumerate(CLASSES)}
    y = ext["label"].map(idx).to_numpy()
    pred = probs.argmax(1)
    rng = np.random.default_rng(seed)
    rows = []
    for s, g in ext.groupby("set"):
        ii = g.index.to_numpy()
        part = [idx[c] for c in SETS[s]["part"]]
        pred2 = np.array(part)[probs[ii][:, part].argmax(1)]
        crop = [idx[c] for c in CLASSES if CROP[c] == CROP[SETS[s]["part"][0]]]   # crop known (Mohanty et al. 2016)
        pred3 = np.array(crop)[probs[ii][:, crop].argmax(1)]
        ok, ok2, ok3 = pred[ii] == y[ii], pred2 == y[ii], pred3 == y[ii]
        leaf = np.isin(pred[ii], part)
        grp = g["group"].to_numpy()
        ug, inv = np.unique(grp, return_inverse=True)
        gacc = np.bincount(inv, ok) / np.bincount(inv)
        boot = [gacc[rng.integers(0, len(ug), len(ug))].mean() for _ in range(n_boot)]
        per_class = {f"recall_{c}": float(ok[g["label"].to_numpy() == c].mean()) for c in SETS[s]["expected"]}
        rows.append({"set": s, "n": len(ii), "groups": len(ug), "accuracy": float(ok.mean()),
                     "accuracy_group_weighted": float(gacc.mean()),
                     "ci95_low": float(np.percentile(boot, 2.5)), "ci95_high": float(np.percentile(boot, 97.5)),
                     "accuracy_same_crop": float(ok3.mean()), "accuracy_same_part": float(ok2.mean()), "same_part_rate": float(leaf.mean()), **per_class})
    return rows


def confusion(ext: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """Where the external images go: share of predictions per (set, true label) over all runs."""
    d = preds.merge(ext[["image_id", "set", "label"]], on="image_id")
    return pd.crosstab([d["set"], d["label"]], d["pred"], normalize="index").mul(100).round(1)


def summarise(res: pd.DataFrame) -> pd.DataFrame:
    res = res.assign(Model=res["model"].map(lambda m: ZOO[m][1]))
    cols = [c for c in ["accuracy", "accuracy_group_weighted", "accuracy_same_crop", "accuracy_same_part", "same_part_rate",
                        "recall_Gourd_Downy_Mildew", "recall_Gourd_Healthy_Leaf", "recall_Bean_Healthy",
                        "recall_Bean_Yellow_Mosaic"] if c in res]
    by = [c for c in ["set", "condition", "Model", "training"] if c in res]
    t = res.groupby(by)[cols].agg(["mean", "std"]).mul(100).round(1)
    t[("seeds", "n")] = res.groupby(by).size()
    return t


def ibean_healthy(out_root) -> pd.DataFrame:
    """iBean healthy leaves (all official splits) as an external Bean_Healthy set."""
    from . import benchmark as B

    files = B.download(Path(out_root) / "parquet")
    man = B.extract(files, Path(out_root) / "raw")
    h = man[man["label"] == "healthy"]
    return pd.DataFrame({"set": "ibean_healthy", "label": "Bean_Healthy",
                         "path": [str(Path(out_root) / "raw" / p) for p in h["clean_path"]], "md5": h["md5"].to_numpy(),
                         "image_id": [f"ibean_healthy__{m[:12]}" for m in h["md5"]]})


def plant_on_white(ext: pd.DataFrame, std_root, out_root, mask_dir, min_fg: float = 0.02) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Plant-on-white copies of the standardised external images, made exactly like the background-free
    training data (IS-Net general-use mask, everything else white, JPEG q95). Returns (kept rows with
    ``clean_path`` under ``out_root`` and ``fg_frac``, dropped rows whose mask covers < ``min_fg``)."""
    from PIL import Image

    from .stress import _apply, make_masks

    fg = make_masks(ext, std_root, mask_dir, progress_every=500)
    ext = ext.merge(fg[["image_id", "fg_frac"]], on="image_id")
    keep = ext["fg_frac"] >= min_fg
    for r in ext[keep].itertuples():
        f = Path(out_root) / r.clean_path
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            img = Image.open(Path(std_root) / r.clean_path).convert("RGB")
            m = np.asarray(Image.open(Path(mask_dir) / f"{r.image_id}.png")) > 127
            _apply(img, m, "fg_white", seed=0).save(f, "JPEG", quality=95)
    return ext[keep].reset_index(drop=True), ext[~keep].reset_index(drop=True)


def group_sheet(ext: pd.DataFrame, std_root, white_root, out_png, per_label: int = 48, thumb: int = 140):
    """One frame per duplicate/burst group, raw and plant-on-white side by side, per (set, label): for checking
    masks, leaf side and species by eye."""
    from PIL import Image, ImageDraw

    pick = ext.drop_duplicates("group").groupby(["set", "label"]).head(per_label)
    rows = list(pick.groupby(["set", "label"]))
    per_row = 8
    nrow = sum(int(np.ceil(len(g) / per_row)) for _, g in rows)
    sheet = Image.new("RGB", (per_row * 2 * thumb, nrow * (thumb + 14)), "white")
    d = ImageDraw.Draw(sheet)
    y = 0
    for (s, lab), g in rows:
        for k, r in enumerate(g.itertuples()):
            if k and k % per_row == 0:
                y += thumb + 14
            x = (k % per_row) * 2 * thumb
            for j, root in enumerate([std_root, white_root]):
                f = Path(root) / r.clean_path
                if f.exists():
                    im = Image.open(f).convert("RGB")
                    im.thumbnail((thumb, thumb))
                    sheet.paste(im, (x + j * thumb, y))
            if k == 0:
                d.text((x + 2, y + thumb), f"{s} / {lab}", fill="black")
        y += thumb + 14
    sheet.save(out_png)


def gap_sensitivity(ext: pd.DataFrame, preds: pd.DataFrame, gaps=(2, 5, 10, 20, 60), n_boot: int = 1000,
                    seed: int = 0) -> pd.DataFrame:
    """Group-weighted accuracy when frames up to ``gap`` s apart (same set and class) count as one leaf, joined
    with the hash groups. Where files carry only EXIF time (1 s), a leaf turned and shot again a few seconds
    later is not a burst at 2 s; larger gaps show how far the result depends on this. ``preds``: one row per
    image and run (image_id, model, training, seed, pred[, condition])."""
    rng = np.random.default_rng(seed)
    keys = [c for c in ["condition", "model", "training", "seed"] if c in preds]
    rows = []
    for gap in gaps:
        b = pd.Series(bursts(ext, gap), index=ext.index)
        uf = audit._UF(ext["image_id"].tolist())
        for col in (ext["hash_group"], b):
            for _, g in ext.groupby(col.to_numpy()):
                xs = g["image_id"].tolist()
                for x in xs[1:]:
                    uf.union(xs[0], x)
        grp = dict(zip(ext["image_id"], (uf.find(i) for i in ext["image_id"])))
        d = preds.merge(ext[["image_id", "set", "label"]], on="image_id")
        d["ok"] = d["pred"] == d["label"]
        d["grp"] = d["image_id"].map(grp)
        for k, g in d.groupby(keys + ["set"]):
            ga = g.groupby("grp")["ok"].mean().to_numpy()
            boot = [ga[rng.integers(0, len(ga), len(ga))].mean() for _ in range(n_boot)]
            rows.append({**dict(zip(keys + ["set"], k)), "gap_s": gap, "groups": len(ga),
                         "accuracy_group_weighted": float(ga.mean()),
                         "ci95_low": float(np.percentile(boot, 2.5)), "ci95_high": float(np.percentile(boot, 97.5))})
    return pd.DataFrame(rows)


def time_gaps(ext: pd.DataFrame) -> pd.DataFrame:
    """Distribution of gaps between consecutive capture times per set and class (for choosing/justifying the gap)."""
    rows = []
    for (s, lab), g in ext[ext["capture_time"].notna()].groupby(["set", "label"]):
        d = np.diff(np.sort(g["capture_time"].to_numpy()))
        if len(d):
            q = np.percentile(d, [10, 25, 50, 75, 90])
            rows.append({"set": s, "label": lab, "n": len(g), "time_source": g["time_source"].mode()[0],
                         "first": pd.to_datetime(g["capture_time"].min(), unit="s"),
                         "last": pd.to_datetime(g["capture_time"].max(), unit="s"),
                         **{f"gap_p{p}": round(float(v), 2) for p, v in zip([10, 25, 50, 75, 90], q)},
                         **{f"bursts_at_{t}s": int(1 + (d > t).sum()) for t in (2, 5, 10, 20, 60)}})
    return pd.DataFrame(rows)
