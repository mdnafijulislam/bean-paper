"""Image-quality measurements: noise, blur and exposure per image.

Purpose: back the statement "no denoising or deblurring was applied" with numbers,
per class and per source, and list the worst images for a check by eye.

Every image is measured the same way, at the same scale as training input is built
(EXIF-rotated, RGB on white, shorter side resized to ``short_side``), on the
luminance channel (0-255):

* ``noise_sigma``  Immerkaer (1996) fast noise estimate: the 3x3 Laplacian-difference
  mask M = [[1,-2,1],[-2,4,-2],[1,-2,1]] gives sigma = sqrt(pi/2) * mean|I*M| / 6.
  Edges and texture only ever inflate it, so it is computed per 16 x 16 block and
  the 10th percentile over blocks is taken (the flattest regions; block-based
  estimation as in Tai & Yang 2008 / Lee 1981). Clipped pixels (<= 5 or >= 250,
  e.g. the white cut-out background) are left out: they carry no noise and would
  pull the estimate down. Blocks need >= 90 % usable pixels.
* ``blur_lapvar``  variance of the 3x3 Laplacian over foreground pixels (Pech-Pacheco
  et al. 2000). Low = blurry.
* ``brightness``, ``contrast``  mean and SD of luminance over the foreground.
* ``clip_low``, ``clip_high``  fraction of foreground pixels at <= 5 / >= 250
  (under- or over-exposed leaf or pod; the white background is not counted).
* ``fg_frac``  fraction of the image that is not near-white background.

Foreground = pixels where any RGB channel < ``bg_level`` (245).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np
import pandas as pd
from PIL import Image

from .audit import open_rgb

_SQ = np.sqrt(np.pi / 2) / 6.0


def _conv3(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """'valid' 3x3 correlation with plain slicing (no extra dependency)."""
    h, w = a.shape
    out = np.zeros((h - 2, w - 2), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            if k[dy, dx]:
                out += k[dy, dx] * a[dy:dy + h - 2, dx:dx + w - 2]
    return out


_M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
_LAP = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)


def _block_noise(m: np.ndarray, usable: np.ndarray, block: int = 16, pct: float = 10.0,
                 min_usable: float = 0.9) -> float:
    """Immerkaer sigma from the flattest blocks: texture and edges only ever raise the
    local estimate, so a low percentile over blocks tracks sensor noise."""
    h, w = (m.shape[0] // block) * block, (m.shape[1] // block) * block
    if h == 0 or w == 0:
        return np.nan
    mb = m[:h, :w].reshape(h // block, block, w // block, block)
    ub = usable[:h, :w].reshape(h // block, block, w // block, block)
    cnt = ub.sum((1, 3))
    ok = cnt >= min_usable * block * block
    if ok.sum() < 10:
        return np.nan
    local = (mb * ub).sum((1, 3))[ok] / cnt[ok]
    return float(_SQ * np.percentile(local, pct))


def measure_array(rgb: np.ndarray, bg_level: int = 245) -> dict:
    """All metrics for one RGB uint8 array."""
    rgb = rgb.astype(np.float32)
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    fg = (rgb < bg_level).any(-1)
    fg_in = fg[1:-1, 1:-1]
    yin = y[1:-1, 1:-1]

    lap = _conv3(y, _LAP)
    m = np.abs(_conv3(y, _M))
    usable = (yin > 5) & (yin < 250)
    noise = _block_noise(m, usable)

    yf = y[fg]
    n_fg = max(int(fg.sum()), 1)
    return {
        "noise_sigma": noise,
        "blur_lapvar": float(lap[fg_in].var()) if fg_in.sum() > 100 else np.nan,
        "brightness": float(yf.mean()) if yf.size else np.nan,
        "contrast": float(yf.std()) if yf.size else np.nan,
        "clip_low": float((yf <= 5).sum() / n_fg),
        "clip_high": float((yf >= 250).sum() / n_fg),
        "fg_frac": float(fg.mean()),
    }


def _resize_short(img: Image.Image, short_side: int) -> Image.Image:
    w, h = img.size
    s = short_side / min(w, h)
    if abs(s - 1) < 1e-6:
        return img
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)


def measure_file(path: str, short_side: int = 768) -> dict:
    try:
        img = _resize_short(open_rgb(path, max_side=2 * short_side), short_side)
        rec = measure_array(np.asarray(img))
        rec["ok"] = True
    except Exception as e:  # noqa: BLE001 - recorded, never fatal
        rec = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    rec["path"] = path
    return rec


def _measure_star(args):
    return measure_file(*args)


def measure_all(paths: list[str], short_side: int = 768, workers: int | None = None) -> pd.DataFrame:
    workers = workers or max(1, os.cpu_count() or 2)
    with ProcessPoolExecutor(workers) as ex:
        recs = list(ex.map(_measure_star, [(p, short_side) for p in paths], chunksize=8))
    return pd.DataFrame(recs)


METRICS = ["noise_sigma", "blur_lapvar", "brightness", "contrast", "clip_low", "clip_high",
           "fg_frac"]


def summarize(q: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Median [IQR] per group, one row per group."""
    rows = []
    for key, g in q.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key))
        r["n"] = len(g)
        for m in METRICS:
            v = g[m].dropna()
            if len(v):
                r[m] = f"{v.median():.2f} [{v.quantile(.25):.2f}-{v.quantile(.75):.2f}]"
        rows.append(r)
    return pd.DataFrame(rows)


def flag(q: pd.DataFrame, noise_max: float = 5.0, blur_min: float = 100.0,
         clip_max: float = 0.05) -> pd.DataFrame:
    """Absolute flags plus a robust within-class outlier flag (> 3.5 robust z)."""
    out = q.copy()
    out["flag_noisy"] = out["noise_sigma"] > noise_max
    out["flag_blurry"] = out["blur_lapvar"] < blur_min
    out["flag_exposure"] = (out["clip_low"] > clip_max) | (out["clip_high"] > clip_max)

    def rz(s):
        med = s.median()
        mad = (s - med).abs().median() * 1.4826
        return (s - med) / mad if mad > 0 else s * 0

    out["z_noise"] = out.groupby("label")["noise_sigma"].transform(rz)
    out["z_blur"] = out.groupby("label")["blur_lapvar"].transform(lambda s: rz(np.log10(s + 1)))
    out["flag_outlier"] = (out["z_noise"] > 3.5) | (out["z_blur"] < -3.5)
    return out


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_metrics(q: pd.DataFrame, out_stem, noise_max: float = 5.0, blur_min: float = 100.0):
    """Four panels (noise, blur, brightness, clipped): one strip per class, coloured by source."""
    import matplotlib.pyplot as plt

    from . import plot_style as ps

    ps.apply()
    panels = [("noise_sigma", "Noise \u03c3 (0-255)", noise_max, False),
              ("blur_lapvar", "Laplacian variance (log)", blur_min, True),
              ("brightness", "Foreground brightness", None, False),
              ("clip_any", "Clipped foreground (%)", 5.0, False)]
    q = q.assign(clip_any=100 * (q["clip_low"] + q["clip_high"]))
    labels = sorted(q["label"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(ps.DOUBLE_COL, 4.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (col, title, ref, logx) in zip(axes.ravel(), panels):
        for i, lab in enumerate(labels):
            g = q[q["label"] == lab]
            for src, gs in g.groupby("source_guess"):
                v = gs[col].dropna().to_numpy()
                ax.scatter(v, i + rng.uniform(-0.25, 0.25, len(v)), s=1.5, alpha=0.5,
                           color=ps.SOURCE_COLORS.get(src, "grey"), linewidths=0,
                           label=ps.SOURCE_LABELS.get(src, src))
            med = g[col].median()
            ax.plot([med, med], [i - 0.35, i + 0.35], color="black", lw=1)
        if ref is not None:
            ax.axvline(ref, color="black", lw=0.6, ls="--")
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(title)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels([l.replace("_", " ") for l in labels])
    uniq = {}
    for ax in axes.ravel():
        for h, l in zip(*ax.get_legend_handles_labels()):
            uniq.setdefault(l, h)
    fig.legend(uniq.values(), uniq.keys(), loc="upper center", ncol=len(uniq), frameon=False,
               markerscale=6, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    ps.save(fig, out_stem)
    plt.close(fig)


def worst_sheet(q: pd.DataFrame, col: str, out_png, n: int = 24, ascending: bool = False,
                thumb: int = 160):
    """Contact sheet of the n most extreme images for one metric (check by eye)."""
    from PIL import ImageDraw

    sel = q.dropna(subset=[col]).sort_values(col, ascending=ascending).head(n)
    if not len(sel):
        return
    cols = 6
    rows = int(np.ceil(len(sel) / cols))
    sheet = Image.new("RGB", (cols * thumb, rows * (thumb + 14)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for k, r in enumerate(sel.itertuples()):
        im = open_rgb(r.path, max_side=thumb * 2)
        im.thumbnail((thumb, thumb))
        x, y = (k % cols) * thumb, (k // cols) * (thumb + 14)
        sheet.paste(im, (x + (thumb - im.width) // 2, y))
        d.text((x + 2, y + thumb), f"{r.label[:14]} {getattr(r, col):.1f}", fill=(0, 0, 0))
    sheet.save(out_png)
