"""Stress tests on the frozen test split, using the trained checkpoints (no retraining).

Three questions a reviewer will ask about 99%+ accuracy:

1. Background shortcut: does the model still work when only the plant is left
   (background replaced by white or grey), and can it guess the class from the
   background alone (plant blanked out)? Masks come from a general-purpose
   salient-object segmenter (IS-Net general-use, onnxruntime), never trained on this data.
2. Robustness: accuracy under Gaussian noise, blur, brightness/contrast change and
   JPEG compression at increasing severity.
3. Sanity: the "original" variant goes through the same cache and must reproduce
   the training-time test accuracy.

Every variant is made once from the clean 768-px test image, then stored as a
lossless PNG at ``cache_short`` px (short side) so all 30 runs see identical inputs.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter

from .config import CLASSES
from .data import eval_transform
from .metrics import summary
from .models import ZOO, build_model

# --------------------------------------------------------------------------- #
# Variants
# --------------------------------------------------------------------------- #
BACKGROUND = ["fg_white", "fg_grey", "bg_only", "border_only"]
CORRUPTIONS = {
    "noise": [5, 10, 20, 40],          # Gaussian sigma, 0-255
    "blur": [1, 2, 4, 8],              # Gaussian blur radius, px at 768
    "bright_down": [0.8, 0.6, 0.4],    # brightness factor
    "bright_up": [1.2, 1.4, 1.6],
    "contrast": [0.8, 0.6, 0.4],
    "jpeg": [50, 20, 10],              # JPEG quality
}


def variant_names() -> list[str]:
    names = ["original"] + BACKGROUND
    for k, levels in CORRUPTIONS.items():
        names += [f"{k}_{v}" for v in levels]
    return names


def _apply(img: Image.Image, mask: np.ndarray | None, name: str, seed: int) -> Image.Image:
    if name == "original":
        return img
    if name in BACKGROUND:
        a = np.asarray(img).astype(np.float32)
        m = mask[..., None].astype(np.float32)
        if name == "fg_white":
            out = a * m + 255 * (1 - m)
        elif name == "fg_grey":
            out = a * m + 128 * (1 - m)
        elif name == "bg_only":
            # plant (dilated, so no outline is left) filled with the image's mean background colour
            from scipy.ndimage import binary_dilation

            grow = max(3, round(0.02 * min(mask.shape)))
            md = binary_dilation(mask, iterations=grow)
            bg = a[~md].mean(0) if (~md).any() else np.array([128, 128, 128])
            m2 = md[..., None].astype(np.float32)
            out = a * (1 - m2) + bg * m2
        else:  # border_only: outer 12% frame kept, centre grey (no plant shape at all)
            h, w = mask.shape
            bh, bw = round(0.12 * h), round(0.12 * w)
            out = a.copy()
            out[bh:h - bh, bw:w - bw] = 128
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    kind, lvl = name.rsplit("_", 1)
    lvl = float(lvl)
    if kind == "noise":
        rng = np.random.default_rng(seed)
        a = np.asarray(img).astype(np.float32) + rng.normal(0, lvl, (img.height, img.width, 3))
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(lvl))
    if kind in ("bright_down", "bright_up"):
        return ImageEnhance.Brightness(img).enhance(lvl)
    if kind == "contrast":
        return ImageEnhance.Contrast(img).enhance(lvl)
    if kind == "jpeg":
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=int(lvl))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(name)


def _small(img: Image.Image, short: int) -> Image.Image:
    w, h = img.size
    s = short / min(w, h)
    return img.resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)


ISNET_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx"
ISNET_MD5 = "fc16ebd8b0c10d971d3513d564d01e29"


def isnet_model(cache_dir="~/.u2net") -> Path:
    """Download the IS-Net general-use ONNX weights (as distributed by rembg), md5-checked."""
    import hashlib
    import urllib.request

    f = Path(cache_dir).expanduser() / "isnet-general-use.onnx"
    if not f.exists() or hashlib.md5(f.read_bytes()).hexdigest() != ISNET_MD5:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".part")
        urllib.request.urlretrieve(ISNET_URL, tmp)
        got = hashlib.md5(tmp.read_bytes()).hexdigest()
        if got != ISNET_MD5:
            raise RuntimeError(f"IS-Net download md5 {got} != {ISNET_MD5}")
        tmp.replace(f)
    return f


def isnet_mask(sess, img: Image.Image) -> Image.Image:
    """Soft foreground mask (L, image size), identical to rembg's IS-Net session.

    Pre-processing as rembg ``BaseSession.normalize``: LANCZOS resize to 1024x1024,
    divide by the image maximum, subtract 0.5 (std 1). Output channel 0 is
    min-max scaled to 0-255 and resized back with LANCZOS.
    """
    im = img.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    px = np.asarray(im)
    levels = np.arange(256) / max(px.max(), 1e-6)
    lut = (levels - 0.5).astype(np.float32)
    x = np.ascontiguousarray(lut[px].transpose(2, 0, 1)[None])
    pred = sess.run(None, {sess.get_inputs()[0].name: x})[0][:, 0, :, :]
    pred = (pred - pred.min()) / (pred.max() - pred.min())
    m = Image.fromarray((np.squeeze(pred) * 255).astype(np.uint8), mode="L")
    return m.resize(img.size, Image.Resampling.LANCZOS)


def make_masks(test: pd.DataFrame, image_root, out_dir, threshold: int = 127,
               model_path=None, progress_every: int | None = None) -> pd.DataFrame:
    """Foreground mask per test image (PNG, 0/255). Returns area fraction per image.

    Segmenter: IS-Net general-use (DIS), run with onnxruntime only; it was never
    trained on this data.
    """
    import onnxruntime as ort

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = ort.SessionOptions()
    sess = ort.InferenceSession(str(model_path or isnet_model()), opts,
                                providers=["CPUExecutionProvider"])
    rows = []
    for k, r in enumerate(test.itertuples()):
        if progress_every and k % progress_every == 0:
            print(f"  masks {k}/{len(test)}", flush=True)
        f = out_dir / f"{r.image_id}.png"
        if not f.exists():
            img = Image.open(Path(image_root) / r.clean_path).convert("RGB")
            m = np.asarray(isnet_mask(sess, img)) > threshold
            Image.fromarray((m * 255).astype(np.uint8)).save(f)
        m = np.asarray(Image.open(f)) > 127
        rows.append({"image_id": r.image_id, "label": r.label, "fg_frac": float(m.mean())})
    return pd.DataFrame(rows)


def build_cache(test: pd.DataFrame, image_root, mask_dir, cache_dir, cache_short: int = 320,
                min_fg: float = 0.02) -> pd.DataFrame:
    """Write every variant of every test image as PNG; returns the cache table.

    Images whose mask covers < ``min_fg`` of the frame (segmenter failed) are kept
    in the corruption variants but left out of the three background variants;
    the count is reported.
    """
    cache_dir = Path(cache_dir)
    rows = []
    for k, r in enumerate(test.itertuples()):
        img = Image.open(Path(image_root) / r.clean_path).convert("RGB")
        mf = Path(mask_dir) / f"{r.image_id}.png"
        mask = (np.asarray(Image.open(mf)) > 127) if mf.exists() else None
        if mask is not None and mask.shape != (img.height, img.width):
            mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(img.size)) > 127
        mask_ok = mask is not None and mask.mean() >= min_fg
        for name in variant_names():
            if name in BACKGROUND and not mask_ok:
                continue
            d = cache_dir / name
            d.mkdir(parents=True, exist_ok=True)
            f = d / f"{r.image_id}.png"
            if not f.exists():
                _small(_apply(img, mask, name, seed=k), cache_short).save(f)
            rows.append({"variant": name, "image_id": r.image_id, "label": r.label,
                         "source_guess": getattr(r, "source_guess", None),
                         "path": str(f)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
class _Cached(torch.utils.data.Dataset):
    def __init__(self, df, tf):
        self.p = df["path"].tolist()
        self.y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        self.tf = tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        with Image.open(self.p[i]) as im:
            return self.tf(im.convert("RGB")), int(self.y[i])


def load_run(ckpt: Path, device) -> tuple[torch.nn.Module, dict]:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck["model"], len(CLASSES), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck["data_config"]


@torch.no_grad()
def _predict(model, loader, device):
    P, Y = [], []
    for x, y in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        P.append(torch.softmax(logits.float(), 1).cpu())
        Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def evaluate_run(ckpt: Path, cache: pd.DataFrame, device, out_dir: Path, workers: int = 2,
                 batch: int = 64) -> pd.DataFrame:
    """All variants for one checkpoint; writes predictions + metrics; returns metric rows."""
    model, dcfg = load_run(ckpt, device)
    tf = eval_transform(dcfg)
    run = ckpt.parent
    key, seed = run.parent.name, run.name
    rows, preds = [], []
    for name, g in cache.groupby("variant", sort=False):
        g = g.reset_index(drop=True)
        dl = torch.utils.data.DataLoader(_Cached(g, tf), batch_size=batch, num_workers=workers,
                                         pin_memory=device.type == "cuda")
        probs, y = _predict(model, dl, device)
        m = summary(probs, y, len(CLASSES))
        rows.append({"model": key, "label": ZOO[key][1], "seed": seed, "variant": name,
                     "n": len(g), **{k: m[k] for k in ("accuracy", "balanced_accuracy",
                                                       "macro_f1", "ece_15", "log_loss")}})
        p = g[["image_id", "label"]].copy()
        p["variant"], p["pred"] = name, [CLASSES[i] for i in probs.argmax(1)]
        p["conf"] = probs.max(1)
        preds.append(p)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(preds).to_csv(out_dir / f"pred_{key}_{seed}.csv", index=False)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def find_checkpoints(bases=("/kaggle/input",), seed: int | None = None) -> list[Path]:
    """One best.pt per model/seed (several inputs may hold the same run)."""
    import glob

    if isinstance(bases, (str, Path)):
        bases = (bases,)
    seen = {}
    for base in bases:
        for p in sorted(glob.glob(f"{base}/**/runs/*/seed*/best.pt", recursive=True)):
            f = Path(p)
            if seed is not None and f.parent.name != f"seed{seed}":
                continue
            seen.setdefault((f.parent.parent.name, f.parent.name), f)
    return [seen[k] for k in sorted(seen)]


# Settings that decide a run; read from the committed config of the original run.
RETRAIN_KEYS = ["mode", "lr_backbone", "lr_head", "stage1_epochs", "stage1_lr", "stage2_epochs",
                "patience", "probe_epochs", "probe_lr", "scratch_epochs", "scratch_lr",
                "scratch_patience", "batch_size", "drop_rate", "label_smoothing", "weight_decay",
                "warmup_epochs", "class_weighting", "augment", "img_size"]


def retrain_plan(found: list[Path], config_dir, seed: int = 42) -> list[dict]:
    """Models with no checkpoint for ``seed``: settings copied from the original run's config.

    Used when a checkpoint is not reachable (Kaggle attaches only the latest version
    of a notebook as input). Same code, split, seed and hyper-parameters; GPU
    non-determinism means the copy is close to, not bit-identical with, the original.
    """
    have = {f.parent.parent.name for f in found}
    plan = []
    for f in sorted(Path(config_dir).glob(f"*_seed{seed}.json")):
        c = json.loads(f.read_text())
        if c["model"] in have:
            continue
        plan.append({"model": c["model"], "seed": seed,
                     "overrides": {k: c[k] for k in RETRAIN_KEYS if k in c}})
    return plan


# --------------------------------------------------------------------------- #
# Tables and figures
# --------------------------------------------------------------------------- #
def tables(metrics: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "stress_metrics_per_run.csv", index=False)
    agg = (metrics.groupby(["model", "label", "variant"])[["accuracy", "macro_f1", "balanced_accuracy"]]
           .agg(["mean", "std"]))
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    base = agg[agg.variant == "original"].set_index("model")["accuracy_mean"]
    agg["drop_pp"] = 100 * (agg["model"].map(base) - agg["accuracy_mean"])
    agg.to_csv(out_dir / "stress_summary.csv", index=False)
    wide = agg.pivot(index="label", columns="variant", values="accuracy_mean").mul(100).round(2)
    wide = wide[[v for v in variant_names() if v in wide.columns]]
    wide.to_csv(out_dir / "stress_accuracy_wide.csv")
    return agg


def plot(agg: pd.DataFrame, out_stem, chance: float = 0.1):
    import matplotlib.pyplot as plt

    from . import plot_style as ps

    ps.apply()
    labels = sorted(agg["label"].unique())
    from matplotlib.lines import Line2D

    # 8 Okabe-Ito colours; models 9-10 reuse a colour with a dashed line / hatched bar,
    # and every model has its own marker, so no two models look the same.
    colors = {l: ps.OKABE_ITO[i % 8] for i, l in enumerate(labels)}
    styles = {l: ("-" if i < 8 else "--") for i, l in enumerate(labels)}
    hatch = {l: (None if i < 8 else "//////") for i, l in enumerate(labels)}
    markers = "osD^v<>phX"
    fig, axes = plt.subplots(2, 4, figsize=(ps.DOUBLE_COL, 4.2))
    # panel a: background variants
    ax = axes[0, 0]
    vs = ["original"] + BACKGROUND
    x = np.arange(len(vs))
    w = 0.8 / len(labels)
    for i, l in enumerate(labels):
        g = agg[agg.label == l].set_index("variant").reindex(vs)
        ax.bar(x + (i - len(labels) / 2) * w + w / 2, 100 * g["accuracy_mean"], w,
               color=colors[l], hatch=hatch[l], edgecolor="white", linewidth=0)
    ax.axhline(100 * chance, color="black", lw=0.6, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(["Orig.", "Plant\nwhite", "Plant\ngrey", "BG\nonly", "Border\nonly"], fontsize=5.5)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("a  Background", loc="left", fontweight="bold")
    titles = {"noise": "Gaussian noise \u03c3", "blur": "Blur radius (px)",
              "bright_down": "Brightness \u00d7", "bright_up": "Brightness \u00d7",
              "contrast": "Contrast \u00d7", "jpeg": "JPEG quality"}
    for k, (ax, (kind, levels)) in enumerate(zip(axes.ravel()[1:], CORRUPTIONS.items())):
        for i, l in enumerate(labels):
            g = agg[agg.label == l].set_index("variant")
            ys = [g.loc["original", "accuracy_mean"]] + [g.loc[f"{kind}_{v:g}", "accuracy_mean"]
                                                         if f"{kind}_{v:g}" in g.index else np.nan
                                                         for v in levels]
            xs = list(range(len(levels) + 1))
            ax.plot(xs, 100 * np.array(ys), marker=markers[i % len(markers)], ms=2.5, lw=0.8,
                    color=colors[l], ls=styles[l])
        ax.set_xticks(range(len(levels) + 1))
        ax.set_xticklabels(["0" if kind in ("noise", "blur") else ("1" if kind != "jpeg" else "95")]
                           + [f"{v:g}" for v in levels], fontsize=6)
        ax.set_xlabel(titles[kind])
        ax.set_title(f"{'bcdefg'[k]}", loc="left", fontweight="bold")
        ax.axhline(100 * chance, color="black", lw=0.6, ls="--")
    axes[1, 3].axis("off")
    h = [Line2D([], [], color=colors[l], ls=styles[l], marker=markers[i % len(markers)], ms=3,
                lw=0.8) for i, l in enumerate(labels)]
    axes[1, 3].legend(h, labels, loc="center", frameon=False, fontsize=6)
    fig.tight_layout()
    ps.save(fig, out_stem)
    plt.close(fig)


def mask_sheet(test: pd.DataFrame, cache: pd.DataFrame, out_png, per_class: int = 3,
               thumb: int = 120):
    """Original | plant on white | background only, a few per class, to check masks by eye."""
    from PIL import ImageDraw

    pick = test.groupby("label").head(per_class)
    cols = ["original", "fg_white", "bg_only"]
    sheet = Image.new("RGB", (len(cols) * thumb * 2, int(np.ceil(len(pick) / 2)) * (thumb + 12)),
                      "white")
    d = ImageDraw.Draw(sheet)
    lut = cache.set_index(["variant", "image_id"])["path"]
    for k, r in enumerate(pick.itertuples()):
        x0 = (k % 2) * len(cols) * thumb
        y0 = (k // 2) * (thumb + 12)
        for j, v in enumerate(cols):
            if (v, r.image_id) in lut.index:
                im = Image.open(lut[(v, r.image_id)])
                im.thumbnail((thumb, thumb))
                sheet.paste(im, (x0 + j * thumb, y0))
        d.text((x0 + 2, y0 + thumb), r.label[:22], fill="black")
    sheet.save(out_png)


def per_class(pred_dir: Path, variants=("original", *BACKGROUND)) -> pd.DataFrame:
    """Accuracy per model x variant x class (mean over seeds), from the saved predictions."""
    import glob

    p = pd.concat([pd.read_csv(f).assign(run=Path(f).stem[5:])
                   for f in glob.glob(str(Path(pred_dir) / "pred_*.csv"))])
    p = p[p["variant"].isin(variants)]
    p["model"] = p["run"].str.rsplit("_seed", n=1).str[0]
    p["correct"] = p["pred"] == p["label"]
    t = p.groupby(["model", "variant", "label"])["correct"].mean().mul(100).round(1)
    return t.unstack("label")


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
