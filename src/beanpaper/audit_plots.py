"""Figures for the data audit."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from . import plot_style as ps


def class_source_bar(inv: pd.DataFrame, out_stem):
    ps.apply()
    t = inv.groupby(["label", "source_guess"]).size().unstack(fill_value=0)
    t = t.loc[t.sum(1).sort_values().index]
    fig, ax = plt.subplots(figsize=(ps.SINGLE_COL, 2.6))
    left = np.zeros(len(t))
    for src in t.columns:
        ax.barh(t.index.str.replace("_", " "), t[src], left=left,
                color=ps.SOURCE_COLORS.get(src, "#999999"), label=ps.SOURCE_LABELS.get(src, src),
                height=0.7)
        left += t[src].to_numpy()
    ax.set_xlabel("Images")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3)
    ps.save(fig, out_stem)
    plt.close(fig)
    return t


def split_bar(df: pd.DataFrame, out_stem):
    ps.apply()
    t = df.groupby(["label", "split"]).size().unstack(fill_value=0)[["train", "val", "test"]]
    t = t.loc[t.sum(1).sort_values().index]
    fig, ax = plt.subplots(figsize=(ps.SINGLE_COL, 2.6))
    left = np.zeros(len(t))
    for sp in t.columns:
        ax.barh(t.index.str.replace("_", " "), t[sp], left=left,
                color=ps.SPLIT_COLORS[sp], label=sp, height=0.7)
        left += t[sp].to_numpy()
    ax.set_xlabel("Images")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3)
    ps.save(fig, out_stem)
    plt.close(fig)
    return t


def size_scatter(inv: pd.DataFrame, out_stem):
    ps.apply()
    fig, ax = plt.subplots(figsize=(ps.SINGLE_COL, 2.4))
    for src, g in inv[inv["ok"]].groupby("source_guess"):
        ax.scatter(g["width_raw"] * g["height_raw"] / 1e6, g["bytes"] / 1e6, s=4, alpha=0.5,
                   color=ps.SOURCE_COLORS.get(src, "#999999"), label=ps.SOURCE_LABELS.get(src, src),
                   linewidths=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Resolution (megapixels)")
    ax.set_ylabel("File size (MB)")
    ax.legend(frameon=False, markerscale=3)
    ps.save(fig, out_stem)
    plt.close(fig)


def hamming_hist(pairs: pd.DataFrame, max_phash: int, out_stem):
    ps.apply()
    fig, ax = plt.subplots(figsize=(ps.SINGLE_COL, 2.0))
    if len(pairs):
        bins = np.arange(-0.5, pairs["phash_d"].max() + 1.5)
        ax.hist(pairs.loc[~pairs["cross_class"], "phash_d"], bins=bins, color=ps.OKABE_ITO[0],
                label="same class")
        ax.hist(pairs.loc[pairs["cross_class"], "phash_d"], bins=bins, color=ps.OKABE_ITO[3],
                label="different class")
    ax.axvline(max_phash + 0.5, color="black", lw=0.8, ls="--")
    ax.set_xlabel("pHash Hamming distance")
    ax.set_ylabel("Image pairs")
    ax.legend(frameon=False)
    ps.save(fig, out_stem)
    plt.close(fig)


def colour_hist(pairs: pd.DataFrame, max_phash: int, max_colour: float, out_stem):
    """Colour distance of shape-alike pairs: true duplicates sit near 0."""
    ps.apply()
    d = pairs[pairs["phash_d"] <= max_phash]
    fig, ax = plt.subplots(figsize=(ps.SINGLE_COL, 2.0))
    bins = np.linspace(0, max(40, float(d["colour_d"].max()) if len(d) else 40), 41)
    ax.hist(d.loc[~d["cross_class"], "colour_d"], bins=bins, color=ps.OKABE_ITO[0],
            label="same class")
    ax.hist(d.loc[d["cross_class"], "colour_d"], bins=bins, color=ps.OKABE_ITO[3], alpha=0.8,
            label="different class")
    ax.axvline(max_colour, color="black", lw=0.8, ls="--")
    ax.set_xlabel(f"Colour distance (pairs with pHash distance \u2264 {max_phash})")
    ax.set_ylabel("Image pairs")
    ax.legend(frameon=False)
    ps.save(fig, out_stem)
    plt.close(fig)


def _label(img: Image.Image, text: str) -> Image.Image:
    d = ImageDraw.Draw(img)
    d.rectangle([0, img.height - 12, img.width, img.height], fill=(255, 255, 255))
    d.text((2, img.height - 12), text, fill=(0, 0, 0))
    return img


def pair_sheet(pairs: pd.DataFrame, inv: pd.DataFrame, thumbs: dict, out_png, n=40):
    """Side-by-side thumbnails of the closest pairs, for checking by eye."""
    if not len(pairs):
        return
    path_of = dict(zip(inv["image_id"], inv["path"]))
    sel = pairs.head(n)
    T = next(iter(thumbs.values())).shape[0]
    cols = 4
    rows = int(np.ceil(len(sel) / cols))
    sheet = Image.new("RGB", (cols * (2 * T + 8), rows * (T + 4)), (255, 255, 255))
    for k, r in enumerate(sel.itertuples()):
        x, y = (k % cols) * (2 * T + 8), (k // cols) * (T + 4)
        for m, iid in enumerate((r.a, r.b)):
            im = Image.fromarray(thumbs[path_of[iid]]).copy()
            tag = f"p{r.phash_d} c{getattr(r, 'colour_d', float('nan')):.0f}"
            sheet.paste(_label(im, tag + (" X" if r.cross_class else "")),
                        (x + m * T, y))
    sheet.save(out_png)


def class_sheets(inv: pd.DataFrame, thumbs: dict, out_dir, per_class=48, seed=0):
    """Random sample per class, labelled by source, to confirm plant part and labels."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    T = next(iter(thumbs.values())).shape[0]
    for lab, g in inv[inv["ok"]].groupby("label"):
        g = g.sample(min(per_class, len(g)), random_state=seed)
        cols = 8
        rows = int(np.ceil(len(g) / cols))
        sheet = Image.new("RGB", (cols * T, rows * T), (255, 255, 255))
        for k, r in enumerate(g.itertuples()):
            im = Image.fromarray(thumbs[r.path]).copy()
            tag = "P" if r.source_guess.startswith("public") else "A"
            sheet.paste(_label(im, tag), ((k % cols) * T, (k // cols) * T))
        sheet.save(out_dir / f"{lab}.png")
