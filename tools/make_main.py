"""Main-paper display items: 14 figures + 8 tables, designed draft.

    python tools/make_main.py           # figures/main/Fig{1..14}.{pdf,png} and the table CSVs
    python tools/make_main.py --pdf OUT # also a review PDF with legends

Figs. 1-4 and 15: make_method.py (draw.io files); Figs. 6-11: make_main_extra.py; Tables 1-3: lit_tables.py. Everything else is drawn here
from committed results. Photo panels read the notebook 13 export (FIG_PHOTOS).
"""
from __future__ import annotations

import html
import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from PIL import Image
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from beanpaper import plot_style as S  # noqa: E402
from beanpaper.config import CLASSES, PLANT_PART  # noqa: E402
from make_figures import NAME, ORDER, disp  # noqa: E402

R, A, M = ROOT / "data" / "results", ROOT / "data" / "audit", ROOT / "data" / "results" / "main"
OUT = ROOT / "figures" / "main"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = ["seed42", "seed123", "seed2025"]
S.apply()
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.bf": "Liberation Sans:bold",
                     "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
                     "ytick.major.width": 1.0, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.edgecolor": "#444444", "axes.labelcolor": "#222222", "xtick.color": "#444444",
                     "ytick.color": "#444444", "grid.color": "#ececec", "grid.linewidth": 1.0,
                     "lines.solid_capstyle": "round"})
INK, MUTED, GRID = "#222222", "#666666", "#ececec"
# Text sizes for a figure printed 17 cm wide: main labels about 9 pt, notes 8 pt, numbers inside dense cells 7-8 pt
F_LAB, F_NOTE, F_CELL = 9, 8, 7.8

# ---- palette ---------------------------------------------------------------------------------------------
FAMILY = {"vgg16": "Classic CNN", "resnet50v2": "Classic CNN", "efficientnet_b0": "Efficient CNN",
          "efficientnetv2_b0": "Efficient CNN", "mobilenetv2": "Efficient CNN", "mobilenetv3_large": "Efficient CNN",
          "convnext_tiny": "Modern CNN", "swin_tiny": "Transformer", "dinov2_small": "Transformer",
          "custom_cnn": "Custom CNN (scratch)"}
# Okabe-Ito based, colour-blind safe (validated: tools/../dataviz validator, adjacent CVD dE >= 11)
FAM_COL = {"Classic CNN": "#0072B2", "Efficient CNN": "#009E73", "Modern CNN": "#D55E00",
           "Transformer": "#8E44AD", "Custom CNN (scratch)": "#E69F00"}
MCOL = {m: FAM_COL[FAMILY[m]] for m in ORDER}


def dark(c, f=0.72):
    """Darker shade of a colour for text (keeps the hue, reaches text contrast)."""
    r, g, b = mpl.colors.to_rgb(c)
    return (r * f, g * f, b * f)


TCOL = {m: dark(MCOL[m]) for m in ORDER}
# classes: bean = blue-green family, gourd = warm family
CLS_COL = dict(zip(CLASSES, ["#1F5F9E", "#3FA0E0", "#6A51A3", "#1A9850", "#7FC97F",
                             "#9C3A0A", "#E6550D", "#F4A320", "#C51B7D", "#B8860B"]))
CTXT = {c: dark(CLS_COL[c], 0.8) for c in CLASSES}
ABBR = {"Bacterial_Pathogen": "BBP", "Bean_Halo_Blight": "BHB", "Bean_Healthy": "BH", "Bean_No_Disease": "BND",
        "Bean_Yellow_Mosaic": "BYM", "Gourd_Blossom_Rot": "GBR", "Gourd_Downy_Mildew": "GDM",
        "Gourd_Gray_Mold": "GGM", "Gourd_Healthy": "GH", "Gourd_Healthy_Leaf": "GHL"}
AB = [ABBR[c] for c in CLASSES]
BLUES = LinearSegmentedColormap.from_list("b", ["#ffffff", "#d6e9f8", "#7fb8e6", "#0072B2", "#003a63"])
SHORT = {"Bacterial_Pathogen": "Bacterial pathogen", "Bean_Halo_Blight": "Halo blight", "Bean_Healthy": "Healthy",
         "Bean_No_Disease": "No disease", "Bean_Yellow_Mosaic": "Yellow mosaic", "Gourd_Blossom_Rot": "Blossom rot",
         "Gourd_Downy_Mildew": "Downy mildew", "Gourd_Gray_Mold": "Gray mold", "Gourd_Healthy": "Healthy",
         "Gourd_Healthy_Leaf": "Healthy leaf"}
PLACE = dict(fontsize=5.5, color="#B03A2E", style="italic")


def lab(ax, letter, title="", x=-0.02, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="right", color=INK)
    if title:
        ax.text(x + 0.03, y, title, transform=ax.transAxes, fontsize=9.5, fontweight="semibold", va="bottom", ha="left", color=INK)


def clean(ax, grid="x"):
    ax.grid(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=1.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def model_ticks(ax, y, ms=ORDER):
    ax.set_yticks(y, [NAME[m] for m in ms])
    for t, m in zip(ax.get_yticklabels(), ms):
        t.set_color(TCOL[m])


def fam_legend(fig, y=1.0, x=0.5):
    h = [Patch(color=c, label=f) for f, c in FAM_COL.items()]
    fig.legend(handles=h, ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(x, y), handlelength=1,
               handleheight=0.8, columnspacing=1.2, fontsize=F_LAB)


def preds(m, s):
    return pd.read_csv(M / m / s / "predictions_test.csv.gz")


PHOTOS = Path(os.environ.get("FIG_PHOTOS", "/mnt/project-files/figures/photos"))  # notebook 13 output (figure_photos.zip)
PICK = {"Bacterial_Pathogen": 0, "Bean_Halo_Blight": 1, "Bean_Healthy": 0, "Bean_No_Disease": 3, "Bean_Yellow_Mosaic": 3,
        "Gourd_Blossom_Rot": 1, "Gourd_Downy_Mildew": 4, "Gourd_Gray_Mold": 3, "Gourd_Healthy": 3, "Gourd_Healthy_Leaf": 5}


def fit(im, aspect):
    """Bring a photo to the given width/height ratio: crop up to a third of the long side, then extend the plain
    backdrop by repeating and softening its edge pixels (no new content is drawn)."""
    from PIL import ImageFilter
    w, h = im.size
    if w / h > aspect:  # too wide: crop width (at most 1/3), pad height
        cw = max(int(h * aspect), int(w * 2 / 3)); im = im.crop(((w - cw) // 2, 0, (w - cw) // 2 + cw, h))
    else:
        ch = max(int(w / aspect), int(h * 2 / 3)); im = im.crop((0, (h - ch) // 2, w, (h - ch) // 2 + ch))
    w, h = im.size
    a = np.asarray(im)
    if w / h > aspect:
        p = int(round(w / aspect)) - h; pad = ((p // 2, p - p // 2), (0, 0), (0, 0))
    else:
        p = int(round(h * aspect)) - w; pad = ((0, 0), (p // 2, p - p // 2), (0, 0))
    (t, bt), (l, r), _ = pad
    big = np.zeros((h + t + bt, w + l + r, 3), np.uint8)
    sides = {"t": np.median(a[:3].reshape(-1, 3), 0), "b": np.median(a[-3:].reshape(-1, 3), 0),
             "l": np.median(a[:, :3].reshape(-1, 3), 0), "r": np.median(a[:, -3:].reshape(-1, 3), 0)}
    big[:t] = sides["t"]; big[t + h:] = sides["b"]; big[:, :l] = sides["l"]; big[:, l + w:] = sides["r"]
    big[t:t + h, l:l + w] = a
    soft = np.asarray(Image.fromarray(big).filter(ImageFilter.GaussianBlur(4)))
    seam = np.zeros(big.shape[:2], bool)  # soften only a thin band at the joins
    for y in (t, t + h):
        if 0 < y < big.shape[0]:
            seam[max(0, y - 4):y + 4] = True
    for x in (l, l + w):
        if 0 < x < big.shape[1]:
            seam[:, max(0, x - 4):x + 4] = True
    big[seam] = soft[seam]
    return big


def thumbs(aspect=0.64):
    """One photo per class from notebook 13; falls back to the audit contact sheets (placeholder)."""
    out, real = {}, True
    for c in CLASSES:
        fs = sorted((PHOTOS / "samples" / c).glob("*.jpg"))
        if fs:
            out[c] = fit(Image.open(fs[min(PICK[c], len(fs) - 1)]).convert("RGB"), aspect)
            continue
        real = False
        f = Path("/tmp/a5/class_sheets") / f"{c}.png"
        if f.exists():
            out[c] = np.asarray(Image.open(f).convert("RGB"))[:86, :96]
    return out, real


# ============================================================================ Fig 3 model comparison
def fig_compare():
    ci = pd.read_csv(R / "bootstrap_ci_test.csv"); ci = ci[ci.metric == "accuracy"].set_index("model")
    lf = pd.read_csv(R / "leakfree" / "test_accuracy_by_model.csv").set_index("model")
    comp = pd.read_csv(R / "table_compute.csv").set_index("model")

    fig = plt.figure(figsize=(S.DOUBLE_COL, 8.3))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 0.95, 1.35], width_ratios=[1, 1], hspace=0.62, wspace=0.42,
                          left=0.185, right=0.975, top=0.925, bottom=0.04)
    y = np.arange(len(ORDER))[::-1]
    # a: test accuracy
    ax = fig.add_subplot(gs[0, 0]); clean(ax)
    for yi, m in zip(y, ORDER):
        p, lo, hi = ci.loc[m, ["point", "ci_low", "ci_high"]] * 100
        ax.plot([lo, hi], [yi, yi], color=MCOL[m], lw=2.2, alpha=0.35, solid_capstyle="round")
        ax.plot(p, yi, "o", ms=4.2, color=MCOL[m], mec="white", mew=0.5, zorder=3)
        ax.plot(lf.loc[m, "leak_free"], yi + 0.3, "v", ms=3, color=INK, zorder=3)
        ax.plot(lf.loc[m, "dino_strict"], yi - 0.3, "^", ms=3, color=MUTED, zorder=3)
    model_ticks(ax, y); ax.set_xlim(98.5, 100.2); ax.set_xlabel("Test accuracy (%)")
    ax.legend(handles=[Line2D([], [], marker="o", color="#888", lw=2, alpha=0.6, ms=4, label="full test, 95% CI (n = 590)"),
                       Line2D([], [], marker="v", ls="", color=INK, ms=3, label="leak-free (n = 499)"),
                       Line2D([], [], marker="^", ls="", color=MUTED, ms=3, label="DINOv2-strict (n = 344)")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.3, -0.19), fontsize=F_NOTE, ncol=1, labelspacing=0.25)
    lab(ax, "a", "Held-out test, 3 seeds")
    # c: accuracy vs latency
    ax = fig.add_subplot(gs[0, 1]); clean(ax, "both")
    for m in ORDER:
        ax.scatter(comp.loc[m, "cpu_ms_mean"], ci.loc[m, "point"] * 100, s=12 + comp.loc[m, "params_M"] * 1.6,
                   color=MCOL[m], alpha=0.8, edgecolor="white", lw=1.0, zorder=3)
    off = {"vgg16": (-38, -3), "resnet50v2": (6, -3), "efficientnet_b0": (6, -3), "efficientnetv2_b0": (-16, 9),
           "mobilenetv2": (6, -4), "mobilenetv3_large": (-4, -14), "convnext_tiny": (8, -5), "swin_tiny": (8, 2),
           "dinov2_small": (8, -8), "custom_cnn": (-18, 20)}
    for m in ORDER:
        ax.annotate(NAME[m].replace(" ViT-S/14", ""), (comp.loc[m, "cpu_ms_mean"], ci.loc[m, "point"] * 100), xytext=off[m],
                    textcoords="offset points", fontsize=F_NOTE, color=TCOL[m])
    ax.set_xscale("log"); ax.set_xlabel("CPU latency (ms / image, log)"); ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(99.25, 100.15); ax.set_xlim(18, 1100)
    ax.xaxis.set_major_locator(mpl.ticker.FixedLocator([30, 100, 300])); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.xaxis.set_major_formatter(mpl.ticker.FixedFormatter(["30", "100", "300"]))
    ax.text(0.98, 0.04, "bubble area ~ parameters", transform=ax.transAxes, ha="right", fontsize=F_NOTE, color=MUTED)
    lab(ax, "b", "Accuracy vs cost")
    # e ROC (log FPR) all models
    ax = fig.add_subplot(gs[1, 0]); clean(ax, "both")
    for m in ORDER:
        p = pd.concat([preds(m, s) for s in SEEDS])
        P = p[[f"p_{c}" for c in CLASSES]].values; Y = np.eye(10)[p.y.values]
        f, tp, _ = roc_curve(Y.ravel(), P.ravel())
        ax.plot(np.maximum(f, 1e-5), tp, color=MCOL[m], lw=1.0, alpha=0.9)
    ax.set_xscale("log"); ax.set_xlim(1e-5, 1); ax.set_ylim(0.9, 1.003)
    ax.set_xlabel("False-positive rate (log)"); ax.set_ylabel("True-positive rate")
    ax.text(0.97, 0.12, "micro-averaged, one-vs-rest\nall models: AUC ≥ 0.9999", transform=ax.transAxes, ha="right", fontsize=F_NOTE, color=MUTED)
    lab(ax, "c", "ROC, all 10 models")
    # f F1 heatmap
    ax = fig.add_subplot(gs[2, :])
    f1 = np.array([[np.mean([pd.read_csv(M / m / s / "per_class_test.csv").set_index("class").loc[c, "f1"] for s in SEEDS]) * 100
                    for c in CLASSES] for m in ORDER])
    cmap = LinearSegmentedColormap.from_list("f", ["#D55E00", "#F9C98B", "#ffffff", "#b9d9f2", "#0072B2"])
    im = ax.imshow(f1, cmap=cmap, vmin=96, vmax=100, aspect="auto")
    for i in range(f1.shape[0]):
        for j in range(f1.shape[1]):
            v = f1[i, j]
            ax.text(j, i, "100" if v > 99.995 else f"{v:.1f}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 99.6 else INK)
    ax.set_xticks(range(10), AB); ax.set_yticks(range(10), [NAME[m] for m in ORDER])
    for t, m in zip(ax.get_yticklabels(), ORDER):
        t.set_color(TCOL[m])
    ax.axvline(4.5, color="white", lw=2); ax.tick_params(length=0); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015); cb.ax.tick_params(labelsize=F_NOTE); cb.outline.set_visible(False)
    cb.set_label("F1 (%)", fontsize=F_LAB)
    ax.text(2, 11.0, "hyacinth bean", ha="center", fontsize=F_LAB, color=CTXT["Bacterial_Pathogen"], style="italic")
    ax.text(7, 11.0, "bottle gourd", ha="center", fontsize=F_LAB, color=CTXT["Gourd_Blossom_Rot"], style="italic")
    lab(ax, "d", "Per-class F1, every model (mean of 3 seeds)")
    for k, (crop, cs) in enumerate([("Hyacinth bean", CLASSES[:5]), ("Bottle gourd", CLASSES[5:])]):
        x0, y0 = 0.60, gs[1, 1].get_position(fig).y1 + 0.02 - 0.108 * k
        fig.text(x0, y0, crop, va="top", fontsize=F_LAB, fontweight="semibold", color=CTXT[cs[0]])
        fig.text(x0, y0 - 0.017, "\n".join(ABBR[c] for c in cs), va="top", fontsize=F_NOTE, linespacing=1.3, color=INK)
        fig.text(x0 + 0.065, y0 - 0.017, "\n".join(f"{SHORT[c].lower()} ({PLANT_PART[c].lower()})" for c in cs), va="top",
                 fontsize=F_NOTE, linespacing=1.3, color=INK)
    fam_legend(fig, 1.0)
    S.save(fig, OUT / "Fig5"); plt.close(fig)


# ============================================================================ Fig 5 background + robustness
def fig_shortcuts():
    st = pd.read_csv(R / "stress" / "stress_summary.csv"); nb = pd.read_csv(R / "nobg" / "stress_summary.csv")
    bpc = pd.read_csv(R / "stress" / "stress_background_per_class.csv")
    nbpc = pd.read_csv(R / "nobg" / "nobg_background_per_class.csv")
    fig = plt.figure(figsize=(S.DOUBLE_COL, 7.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1], hspace=0.56, left=0.245, right=0.975, top=0.955, bottom=0.115)
    top = gs[0].subgridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.68)
    low = gs[1].subgridspec(1, 2, width_ratios=[0.72, 1.9], wspace=0.3)
    # a heatmap
    ax = fig.add_subplot(top[0])
    var = ["original", "fg_white", "fg_grey", "border_only", "bg_only"]
    rows, yl, cols = [], [], []
    for m in ORDER:
        d = st[st.model == m].set_index("variant").accuracy_mean * 100; rows.append([d[v] for v in var]); yl.append(NAME[m]); cols.append(TCOL[m])
    for m in ["vgg16", "mobilenetv3_large", "custom_cnn"]:
        d = nb[nb.model == m].set_index("variant").accuracy_mean * 100; rows.append([d[v] for v in var]); yl.append(NAME[m] + " · bg-free"); cols.append(TCOL[m])
    a = np.array(rows)
    ax.imshow(a, cmap=BLUES, vmin=0, vmax=100, aspect="auto")
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            ax.text(j, i, f"{a[i, j]:.0f}", ha="center", va="center", fontsize=8.5, color="white" if a[i, j] > 60 else INK)
    ax.set_xticks(range(5), ["original", "plant on white", "plant on grey", "border only", "background only"], fontsize=8.5, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(yl)), yl)
    for t, c in zip(ax.get_yticklabels(), cols):
        t.set_color(c)
    ax.axhline(9.5, color="white", lw=2.5); ax.tick_params(length=0); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    lab(ax, "a", "Accuracy (%) on edited test images", x=0.0, y=1.03)
    # b per class background-only
    ax = fig.add_subplot(top[1]); clean(ax, "x")
    orig = bpc[bpc.variant == "bg_only"].set_index("model")[CLASSES]
    free = nbpc[nbpc.variant == "bg_only"].set_index("model")[CLASSES]
    yy = np.arange(10)[::-1]
    for yi, c in zip(yy, CLASSES):
        o, f = orig[c].mean(), free[c].mean()
        ax.plot([f, o], [yi, yi], color="#cccccc", lw=1.4)
        ax.plot(o, yi, "o", ms=3.6, color=CLS_COL[c], mec="white", mew=0.4)
        ax.plot(f, yi, "o", ms=3.6, mfc="white", mec=CLS_COL[c], mew=0.9)
    ax.axvline(10, color=MUTED, lw=1.0, ls=":"); ax.text(13, 9.45, "chance (10%)", fontsize=F_NOTE, color=MUTED, va="center")
    ax.set_yticks(yy, [SHORT[c] for c in CLASSES]); ax.set_ylim(-0.6, 9.8)
    for t, c in zip(ax.get_yticklabels(), CLASSES):
        t.set_color(CTXT[c])
    ax.set_xlabel("Accuracy, background only (%)"); ax.set_xlim(-2, 102)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#555", ms=3.6, label="original models (mean of 10)"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec="#555", ms=3.6, label="background-free (mean of 3)")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.35, -0.19), fontsize=F_NOTE, ncol=1, labelspacing=0.25)
    ax.axhline(4.5, color="#bbbbbb", lw=1.0); ax.text(101, 7, "bean", fontsize=F_NOTE, color=MUTED, rotation=90, va="center")
    ax.text(101, 2, "gourd", fontsize=F_NOTE, color=MUTED, rotation=90, va="center")
    lab(ax, "b", "Background only, per class", x=-0.02, y=1.03)
    # c original vs bg-free on raw photos
    ax = fig.add_axes([0.085, 0.215, 0.235, gs[1].get_position(fig).y1 - 0.215]); clean(ax, "y")
    o = pd.read_csv(R / "nobg" / "original_vs_nobg.csv")
    val = lambda s: float(s.split(" ")[0])  # noqa: E731
    xs = {"original": 0, "fg_white": 1, "bg_only": 2}
    for lbl, g in o.groupby("label", sort=False):
        m = [k for k, v in NAME.items() if v == lbl][0]
        for tr, ls, mk in [("original", "-", "o"), ("background-free", "--", "s")]:
            r = g[g.training == tr].iloc[0]
            ax.plot(list(xs.values()), [val(r[k]) for k in xs], ls=ls, marker=mk, ms=2.8, lw=1.0, color=MCOL[m],
                    mfc=MCOL[m] if tr == "original" else "white")
    ax.set_xticks(range(3), ["original", "plant on\nwhite", "backgr.\nonly"], fontsize=8.5); ax.set_xlim(-0.25, 2.3); ax.set_ylabel("Test accuracy (%)")
    ax.legend(handles=[Line2D([], [], color="#555", marker="o", ms=2.8, label="trained on original"),
                       Line2D([], [], color="#555", ls="--", marker="s", mfc="white", ms=2.8, label="trained background-free")],
              frameon=False, fontsize=F_NOTE, loc="upper center", bbox_to_anchor=(0.4, -0.2), labelspacing=0.25)
    lab(ax, "c", "Retraining on plants only", x=-0.1)
    # d-i corruption curves
    bot = low[1].subgridspec(2, 3, wspace=0.12, hspace=0.62)
    fams = [("noise", [0, 5, 10, 20, 40], "Gaussian noise σ"), ("blur", [0, 1, 2, 4, 8], "Blur radius (px)"),
            ("jpeg", [100, 50, 20, 10], "JPEG quality"), ("bright_down", [1, 0.8, 0.6, 0.4], "Darker ×"),
            ("bright_up", [1, 1.2, 1.4, 1.6], "Brighter ×"), ("contrast", [1, 0.8, 0.6, 0.4], "Contrast ×")]
    for k, (f, lv, xl) in enumerate(fams):
        ax = fig.add_subplot(bot[k]); clean(ax, "y")
        for m in ORDER:
            d = st[st.model == m].set_index("variant").accuracy_mean * 100
            ys = [d["original"] if v in (0, 1, 100) else d[f"{f}_{v:g}"] for v in lv]
            hl = m in ("custom_cnn", "dinov2_small", "mobilenetv3_large")
            ax.plot(range(len(lv)), ys, color=MCOL[m], lw=1.1 if hl else 0.6, alpha=1 if hl else 0.45,
                    marker="o" if hl else None, ms=1.8)
        ax.set_xticks(range(len(lv)), [f"{v:g}" for v in lv], fontsize=8.5); ax.set_xlabel(xl, fontsize=F_LAB, labelpad=1)
        ax.set_ylim(20, 102)
        if k % 3:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Test accuracy (%)")
        if k == 0:
            lab(ax, "d", "Image corruptions", x=0.0, y=1.05)
    fig.legend(handles=[Line2D([], [], color=MCOL[m], marker="o", ms=2.2, lw=1.2, label=NAME[m]) for m in ("dinov2_small", "mobilenetv3_large", "custom_cnn")]
               + [Line2D([], [], color="#999999", lw=0.7, label="other seven models")],
               ncol=2, frameon=False, fontsize=F_NOTE, loc="lower center", bbox_to_anchor=(0.71, 0.0), labelspacing=0.25)
    S.save(fig, OUT / "Fig12"); plt.close(fig)


# ============================================================================ Fig 6 explanations
TWO = {"vgg16": "VGG16", "resnet50v2": "ResNet\n50V2", "efficientnet_b0": "EffNet\nB0", "efficientnetv2_b0": "EffNet\nV2-B0",
       "mobilenetv2": "MobileNet\nV2", "mobilenetv3_large": "MobileNet\nV3-L", "convnext_tiny": "ConvNeXt\nT", "swin_tiny": "Swin-T",
       "dinov2_small": "DINOv2", "custom_cnn": "Custom\nCNN"}


def fig_xai():
    src = np.asarray(Image.open(R / "gradcam" / "fig_layercam_all_models.png").convert("RGB"))
    rows = [(191, 471), (494, 774), (797, 1077), (1100, 1380), (1403, 1683), (1706, 1986), (2009, 2289), (2312, 2592),
            (2615, 2895), (2918, 3198)]
    cols = [(534, 815)] + [(823 + i * 288, 823 + i * 288 + 281) for i in range(10)]
    src_models = ["custom_cnn", "mobilenetv2", "vgg16", "resnet50v2", "efficientnet_b0", "mobilenetv3_large",
                  "efficientnetv2_b0", "convnext_tiny", "swin_tiny", "dinov2_small"]
    pick = ["Bean_Halo_Blight", "Bean_Yellow_Mosaic", "Bacterial_Pathogen", "Gourd_Downy_Mildew", "Gourd_Gray_Mold", "Gourd_Blossom_Rot"]
    fig = plt.figure(figsize=(S.DOUBLE_COL, 7.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.62, 1], hspace=0.2, left=0.105, right=0.99, top=0.92, bottom=0.105)
    g = gs[0].subgridspec(len(pick), 11, wspace=0.03, hspace=0.05)
    for i, c in enumerate(pick):
        r0, r1 = rows[CLASSES.index(c)]
        for j in range(11):
            ax = fig.add_subplot(g[i, j]); ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.imshow(src[r0:r1, cols[0][0]:cols[0][1]])
                ax.set_ylabel(SHORT[c].replace(" ", "\n") + f"\n({PLANT_PART[c].lower()})", rotation=0, ha="right", va="center", fontsize=8.5,
                              color=CTXT[c])
            else:
                m = ORDER[j - 1]; k = src_models.index(m)
                ax.imshow(src[r0:r1, cols[k + 1][0]:cols[k + 1][1]])
                if i == 0:
                    ax.set_title(TWO[m], fontsize=7.8, color=TCOL[m], pad=3, linespacing=1.0)
            for s in ax.spines.values():
                s.set_visible(False)
        if i == 0:
            fig.axes[-11].set_title("Photo", fontsize=8.5, pad=3)
    fig.text(0.015, 0.975, "a", fontsize=11, fontweight="bold", color=INK); fig.text(0.04, 0.975, "LayerCAM maps of all 10 models (6 of 10 classes; all in the supplement)", fontsize=9.5, fontweight="semibold", color=INK)
    e = pd.read_csv(R / "gradcam" / "energy_ratio.csv"); f = pd.read_csv(R / "gradcam" / "faithfulness_deletion.csv")
    for d in (e, f):
        d["m"] = d.Model.map({v: k for k, v in NAME.items()})
    bot = gs[1].subgridspec(1, 3, width_ratios=[0.16, 1, 1], wspace=0.1)
    meth = [("gradcam", "Grad-CAM", "o"), ("layercam", "LayerCAM", "D"), ("scorecam", "Score-CAM", "s")]
    for k, (d, fmt, xl, letter, title) in enumerate([
            (e, "{}_ratio_median", "Energy on plant ÷ plant area (median)", "b", "Do maps fall on the plant?"),
            (f, "deletion_{}", "Deletion AUC (lower = more faithful)", "c", "Are maps faithful? (vs random)")]):
        ax = fig.add_subplot(bot[k + 1]); clean(ax, "x")
        d = d[d.training == "original"].set_index("m").loc[ORDER]
        y = np.arange(len(ORDER))[::-1]
        for (mt, ml, mk), dy, col in zip(meth, (0.22, 0, -0.22), ("#0072B2", "#009E73", "#8E44AD")):
            ax.scatter(d[fmt.format(mt)], y + dy, marker=mk, s=16, color=col, label=ml, lw=0, zorder=3)
        if letter == "b":
            ax.axvline(1, color=MUTED, lw=1.0, ls=":"); ax.text(1.012, -0.55, "no preference", fontsize=F_NOTE, color=MUTED, va="center")
        else:
            ax.scatter(d["deletion_random"], y, marker="|", s=40, color=INK, lw=1, label="random map", zorder=3)
        model_ticks(ax, y) if k == 0 else ax.set_yticks(y, [])
        ax.set_xlabel(xl); ax.set_ylim(-0.9, 9.6)
        if letter == "c":
            fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=F_LAB, loc="lower center", bbox_to_anchor=(0.58, 0.0), ncol=4)
        lab(ax, letter, title)
    S.save(fig, OUT / "Fig13"); plt.close(fig)


# ============================================================================ Fig 7 external + few-shot
def fig_external():
    g = pd.read_csv(R / "external" / "external_runs.csv"); g["condition"] = "raw"
    b = pd.read_csv(R / "external_bean" / "external_runs.csv")
    d = pd.concat([g, b], ignore_index=True); d = d[d.training == "original"]
    fig = plt.figure(figsize=(S.DOUBLE_COL, 7.9))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.3, 0.62, 1.05], hspace=0.5, left=0.185, right=0.98, top=0.91, bottom=0.065)
    sets = [("hasan2024", "raw", "Hasan 2024", "gourd"), ("bg8", "raw", "BG-8", "gourd"),
            ("ewu2024", "raw", "EWU 2024", "bean"), ("ewu2024", "plant_on_white", "EWU,\non white", "bean"),
            ("sirajganj2025", "raw", "Sirajganj\n2025", "bean"), ("sirajganj2025", "plant_on_white", "Sirajganj,\non white", "bean")]
    top = gs[0].subgridspec(1, 6, wspace=0.1)
    y = np.arange(len(ORDER))[::-1]
    for k, (s, cnd, title, crop) in enumerate(sets):
        ax = fig.add_subplot(top[k]); clean(ax, "x")
        q = d[(d.set == s) & (d.condition == cnd)]
        ax.axvspan(0, 100, color="#fbf3ea" if crop == "gourd" else "#eef4fa", lw=0, zorder=0)
        for yi, m in zip(y, ORDER):
            r = q[q.model == m]
            ax.plot([r.accuracy_group_weighted.min() * 100, r.accuracy_group_weighted.max() * 100], [yi] * 2, color=MCOL[m], lw=1.6, alpha=0.4)
            ax.plot(r.accuracy_group_weighted.mean() * 100, yi, "o", ms=3.4, color=MCOL[m], mec="white", mew=0.4, zorder=3)
            if crop == "gourd":
                ax.plot(r.accuracy_same_crop.mean() * 100, yi, "|", ms=5, mew=1, color=INK, zorder=3)
        ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100], ["0", "50", "100" if k == 5 else ""]); ax.set_title(title, fontsize=F_LAB, color=INK)
        if k == 0:
            model_ticks(ax, y)
        else:
            ax.set_yticks(y, [])
        ax.set_xlabel("Accuracy (%)")
    fig.text(0.31, 0.968, "bottle gourd, 2 classes scored", ha="center", fontsize=F_LAB, color=CTXT["Gourd_Blossom_Rot"], style="italic")
    fig.text(0.715, 0.968, "hyacinth bean, 2 classes scored", ha="center", fontsize=F_LAB, color=CTXT["Bacterial_Pathogen"], style="italic")
    fig.text(0.015, 0.968, "a", fontsize=11, fontweight="bold", color=INK)
    bot = gs[2].subgridspec(1, 2, wspace=0.12)
    # b where predictions go (gourd)
    ax = fig.add_axes([0.255, gs[1].get_position(fig).y0, 0.42, gs[1].get_position(fig).height]); clean(ax, "x")
    w = pd.read_csv(R / "extra" / "where_predictions_go.csv")
    w = w[w.set.isin(["hasan2024", "bg8"])]
    w["row"] = w.set.map({"hasan2024": "Hasan", "bg8": "BG-8"}) + ": " + w.label.map(SHORT).str.lower()
    yy = np.arange(len(w))[::-1]; left = np.zeros(len(w))
    for c in CLASSES:
        v = w[c].fillna(0).values
        ax.barh(yy, v, left=left, color=CLS_COL[c], height=0.7, edgecolor="white", lw=0.4)
        left += v
    for yi, (_, r) in zip(yy, w.iterrows()):
        ax.text(101, yi, f"{r[r.label]:.0f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(yy, w.row); ax.set_xlim(0, 100); ax.set_xlabel("Share of predictions (%)")
    ax.legend(handles=[Patch(color=CLS_COL[c], label=ABBR[c]) for c in CLASSES], ncol=2, frameon=False, fontsize=8.5,
              loc="center left", bbox_to_anchor=(1.12, 0.45), handlelength=0.9, columnspacing=1.0)
    lab(ax, "b", "Predicted class (right: % correct)")
    # c,d few-shot
    r = pd.read_csv(R / "adapt" / "adapt_runs.csv")
    models = ["convnext_tiny", "swin_tiny", "mobilenetv3_large"]
    for k, (srcset, col, title) in enumerate([("bg8", "query_accuracy_group_weighted", "BG-8 → unseen BG-8"),
                                              ("bg8", "other_source_accuracy_group_weighted", "BG-8 → Hasan 2024")]):
        ax = fig.add_subplot(bot[k]); clean(ax, "y")
        for m in models:
            q = r[(r.model == m) & (r.scored_source == srcset)]
            k0 = q[q.adapted_on == "none"][col].mean() * 100
            ad = q[q.adapted_on == srcset].groupby("k")[col].agg(["mean", "std"]) * 100
            ax.errorbar(range(4), [k0] + list(ad["mean"]), yerr=[0] + list(ad["std"].fillna(0)), color=MCOL[m], marker="o",
                        ms=2.6, lw=1, capsize=1.5, label=NAME[m])
            ax.plot(0, q[q.adapted_on == "ours-only"][col].mean() * 100, "x", color=MCOL[m], ms=3.5)
        ax.set_xticks(range(4), ["0", "5", "10", "20"]); ax.set_xlabel("Labelled photos per class (k)")
        ax.set_ylim(0, 102)
        if k == 0:
            ax.set_ylabel("Accuracy (%)"); ax.legend(frameon=False, fontsize=8.5, loc="lower right")
        else:
            ax.set_yticklabels([])
            ax.text(0.1, 8, "× = control: same steps,\n    our data only", fontsize=8.5, color=MUTED)
        lab(ax, "cd"[k], title)
    S.save(fig, OUT / "Fig14"); plt.close(fig)


# ============================================================================ Tables
def tables():
    t1 = pd.read_csv(ROOT / "figures" / "tables" / "T1.csv")
    t1.to_csv(OUT / "Table4_dataset.csv", index=False)
    main = pd.read_csv(R / "table_test_seed_mean_sd.csv").set_index("model")
    comp = pd.read_csv(R / "table_compute.csv").set_index("model")
    lf = pd.read_csv(R / "leakfree" / "test_accuracy_by_model.csv").set_index("model")
    cv = pd.read_csv(R / "cv" / "cv_summary.csv").set_index("label")
    st = pd.read_csv(R / "stress" / "stress_summary.csv")
    ex = pd.read_csv(R / "external" / "external_runs.csv"); eb = pd.read_csv(R / "external_bean" / "external_runs.csv")
    rows = []
    for m in ORDER:
        s = st[st.model == m].set_index("variant").accuracy_mean * 100
        e = ex[(ex.model == m) & (ex.training == "original")].groupby("set").accuracy_group_weighted.mean() * 100
        b = eb[(eb.model == m) & (eb.training == "original") & (eb.condition == "raw")].groupby("set").accuracy_group_weighted.mean() * 100
        rows.append({
            "Model": NAME[m], "Params (M)": f"{comp.loc[m, 'params_M']:.1f}", "CPU (ms)": f"{comp.loc[m, 'cpu_ms_mean']:.0f}",
            "Accuracy": f"{main.loc[m, 'test_accuracy_mean'] * 100:.2f} ± {main.loc[m, 'test_accuracy_sd'] * 100:.2f}",
            "Macro-F1": f"{main.loc[m, 'test_macro_f1_mean'] * 100:.2f}", "MCC": f"{main.loc[m, 'test_mcc_mean']:.3f}",
            "ECE (%)": f"{main.loc[m, 'test_ece_15_mean'] * 100:.1f}",
            "Leak-free": f"{lf.loc[m, 'leak_free']:.2f}", "Strict": f"{lf.loc[m, 'dino_strict']:.2f}",
            "5-fold CV": f"{cv.loc[NAME[m], 'test_accuracy_mean']:.2f} ± {cv.loc[NAME[m], 'test_accuracy_std']:.2f}",
            "Plant on white": f"{s['fg_white']:.1f}", "Bg. only": f"{s['bg_only']:.1f}",
            "Noise σ40": f"{s['noise_40']:.1f}",
            "Hasan": f"{e.get('hasan2024', np.nan):.1f}", "BG-8": f"{e.get('bg8', np.nan):.1f}",
            "EWU": f"{b.get('ewu2024', np.nan):.1f}", "Sirajganj": f"{b.get('sirajganj2025', np.nan):.1f}",
            })
    t2 = pd.DataFrame(rows); t2.to_csv(OUT / "Table5_7_models.csv", index=False)
    return t1, t2


LEG = {
    'Fig1': "<b>Figure 1. Workflow of the study.</b> (<b>1</b>) Images come from two sources: the public dataset of Mojumdar et al. (three hyacinth bean classes and most of the healthy bean class) and the authors' own phone photos. (<b>2</b>) The audit removes exact duplicates and joins near-duplicates and phone bursts into groups, and the 70/15/15 split keeps each group in one part. A later same-object audit finds repeat photos of the same leaf or pod and gives the leak-free test subset (Fig. 2). (<b>3</b>) All images are standardised; random augmentation is used only for training (Fig. 3). (<b>4</b>) Ten architectures are trained with three seeds: seven CNNs and Swin-T are fine-tuned in two stages, DINOv2 is kept frozen with a trained linear head, and the Custom CNN is trained from scratch (Supplementary Fig. S34). (<b>5–8</b>) Every model is evaluated on the same held-out images and subsets, tested for shortcuts and corruptions, explained with three attribution methods, and tested on four datasets of other groups without retraining. (<b>9</b>) For the web app, ConvNeXt-T is trained again with photos of three other groups added; it runs in the browser of the phone (Fig. 15, Table 9).",
    'Fig2': '<b>Figure 2. Dataset, audit and grouped split.</b> (<b>a</b>) One photo of each class with plant part, number of images, source, number of distinct objects and the split. (<b>b</b>) Audit and split: exact duplicates are removed, near-duplicates and phone bursts are joined into groups, and no group is in two splits. (<b>c</b>) Same-object audit, made after the split. Top: eight photos of one halo blight leaf in the source data, taken in slightly different positions; the frame shows the split of each photo. Bottom: test images with a photo of the same object in training or validation are left out of the leak-free subset; the DINOv2-strict subset is smaller still. pHash and dHash, perceptual and difference hash.',
    'Fig3': '<b>Figure 3. Preprocessing and augmentation.</b> (<b>a</b>) Standardisation gives every image the same orientation, size, shape and file format. (<b>b</b>) Training images pass four random steps in every epoch: the top row shows one photo after each step, the row below eight random versions of the same photo, all made with the training code. Validation and test images are only resized and cropped. (<b>c</b>) Balanced accuracy of a classifier that sees only file metadata, before and after standardisation (5-fold grouped cross-validation). (<b>d</b>) IS-Net plant mask, and the plant-on-white and background-only images used in the shortcut tests (Fig. 12).',
    'Fig4': '<b>Figure 4. Models and training.</b> (<b>a</b>) Custom CNN. (<b>b</b>) Shared head of the pretrained models. (<b>c</b>) Training stages. (<b>d</b>) Learning-rate schedule, and best and last epoch of every run.',
    'Fig5': '<b>Figure 5. All ten models reach 99.4–100% on the held-out test set.</b> (<b>a</b>) Test accuracy with 95% bootstrap confidence interval (590 images, three seeds), and accuracy on the 499 leak-free and 344 DINOv2-strict images. (<b>b</b>) Accuracy against CPU latency per image; bubble area is proportional to the number of parameters. (<b>c</b>) Micro-averaged ROC curves of all models on a logarithmic false-positive axis. (<b>d</b>) F1 per class and model, mean of three seeds. Pairwise McNemar tests are in Table 6. Colours mark the model family; class abbreviations are given under the figure.',
    'Fig6': '<b>Figure 6. Grouped five-fold cross-validation.</b> (<b>a</b>) Test accuracy of each fold for every model; folds are built from the same near-duplicate and burst groups as the main split, so no group is in two folds. Mean ± SD over folds is in Table 5. (<b>b</b>) Confusion matrix of the model with the lowest cross-validation accuracy (Custom CNN), five folds pooled; colour is the row percentage, numbers are images, off-diagonal counts in red.',
    'Fig7': '<b>Figure 7. Training and validation accuracy of all models.</b> Three seeds per model (seed 42 bold). The grey band is stage 1, in which the pretrained backbone is frozen and only the new head is trained; the dip at the start of stage 2 is the warm-up after the backbone is unfrozen. DINOv2 is trained as a linear probe only, and the Custom CNN from scratch in one stage of up to 60 epochs. Each run stops when validation macro-F1 has not improved for 7 epochs (12 for the Custom CNN).',
    'Fig8': '<b>Figure 8. Training and validation loss of all models.</b> Same runs and layout as Fig. 7. The training loss is class-weighted cross-entropy with label smoothing 0.1, so it stays above zero even when every image is classified correctly; the validation loss is plain cross-entropy. Validation loss follows training loss in every model, with no late rise.',
    'Fig9': '<b>Figure 9. Gain from fine-tuning.</b> Test macro-F1 after stage 1 (pretrained backbone frozen, open circle) and after stage 2 (all layers fine-tuned, arrow head), mean of three seeds, with the gain in percentage points. DINOv2 (linear probe) and the Custom CNN (from scratch) have no second stage. Per-seed values are in Supplementary Table S15.',
    'Fig10': '<b>Figure 10. Test confusion matrices of all ten models.</b> Three seeds pooled (1,770 predictions per model); rows are the true class and columns the predicted class, colour is the row percentage. The number of errors is given with each model.',
    'Fig11': '<b>Figure 11. t-SNE of the penultimate-layer features of the test images, all ten models (seed 42).</b> Each point is one test image, coloured by class. Bean classes are in blue, green and purple, gourd classes in red, orange and yellow.',
    'Fig12': '<b>Figure 12. Background shortcuts and robustness.</b> (<b>a</b>) Test accuracy when only the plant is kept (on white or grey), or only the image border or background is kept; chance is 10%. The bottom three rows are models retrained on plant-on-white images. (<b>b</b>) Accuracy from background only, per class, for the original models (filled) and the background-free models (open). (<b>c</b>) Effect of background-free retraining on original photos, plant-on-white photos and background-only images. (<b>d</b>) Test accuracy under increasing noise, blur, JPEG compression, brightness and contrast change (mean of three seeds); all 25 levels are in Supplementary Table S3.',
    'Fig13': "<b>Figure 13. What the models look at.</b> (<b>a</b>) LayerCAM maps of all ten models on one test photo of six classes; the other classes and Grad-CAM and Score-CAM maps are in Supplementary Figs. S23–S25. (<b>b</b>) Share of map energy on the plant divided by the plant's share of the image (median over test images); values above 1 mean the map concentrates on the plant. (<b>c</b>) Deletion AUC when pixels are removed in the order of the map, compared with a random map; lower is more faithful.",
    'Fig14': '<b>Figure 14. Out-of-dataset test and few-shot adaptation.</b> (<b>a</b>) Accuracy on four public datasets from other groups without retraining, weighted by capture group (mean and range of three seeds). Bottle gourd: Hasan 2024 and BG-8 (downy mildew and healthy leaf); hyacinth bean: EWU 2024 and Sirajganj 2025 (healthy and yellow mosaic), raw and with the plant placed on white. Vertical marks give gourd accuracy when the crop is known. (<b>b</b>) Classes predicted for the external gourd photos (all models and seeds). (<b>c,d</b>) Accuracy after fine-tuning on k labelled BG-8 photos per class, on unseen BG-8 groups and on the Hasan set; crosses are the control that repeats the same steps on our data only. Error bars: SD over three draws.',
    'Fig15': '<b>Figure 15. Web app.</b> Screenshots of the finished app (English version; Bangla is the default). (<b>a</b>) The user takes or chooses a photo. The button “Install” puts the app on the home screen; it is not shown once the app is installed. (<b>b</b>) Result for one of our test photos: one class with its crop and plant part, and the probability of the class (“sure”). The slider uncovers the LayerCAM map, here over the left half. The map has only 7 × 7 cells and can also light up background, so the app presents it as a hint. (<b>c</b>) Symptoms, remedy and prevention for the class, with their sources; the report can be previewed and saved as a PDF file. (<b>d</b>) Answer for one of our test photos, a pod without disease that has brown marks: no class reaches a probability of 0.81, so the app shows no class and no advice and asks for the plant. (<b>e</b>) Processing steps. The plant score tells bean and gourd from other plants and objects. Measurements are in Table 9.',
}




def grouped(t2):
    """Table 3 as two stacked blocks with the same model rows, so it fits a portrait page."""
    blocks = [[("", ["Model"]), ("Held-out test (590 images)", ["Accuracy", "Macro-F1", "MCC", "ECE (%)"]),
               ("Leak-free subsets", ["Leak-free", "Strict"]), ("Grouped CV", ["5-fold CV"])],
              [("", ["Model"]), ("Stress tests", ["Plant on white", "Bg. only", "Noise σ40"]),
               ("External sets, no retraining", ["Hasan", "BG-8", "EWU", "Sirajganj"])]]
    out = []
    for k, blk in enumerate(blocks):
        cols = [c for _, cs in blk for c in cs]
        top = "".join(f"<th colspan={len(cs)} class=grp>{g}</th>" for g, cs in blk)
        sub = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
        rows = "".join("<tr>" + "".join(f"<td>{html.escape(str(r[c]))}</td>" for c in cols) + "</tr>" for _, r in t2.iterrows())
        out.append(f"<table><thead><tr>{top}</tr><tr>{sub}</tr></thead><tbody>{rows}</tbody></table>")
    return out


def html_table(df):
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>" for r in df.itertuples(index=False))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


TLEG = {
    1: "<b>Table 1. Published image-based disease classifiers for bean and gourd.</b> Values as reported by each study; "
       "&ldquo;not in abstract&rdquo; means only the abstract could be read and it gives no figure. The last column says how each "
       "row was checked. Searched: Google Scholar, IEEE Xplore, Crossref, Consensus (Semantic Scholar, OpenAlex, PubMed) and "
       "PubMed and Mendeley Data, 17–27 December 2026; Scopus was not searched.",
    2: "<b>Table 3. Research gaps and how this study addresses them.</b> Statements refer to the studies in Table 1, as far as each source "
       "reports. Results are from this study (ranges over the ten models).",
    3: "<b>Table 4. Dataset.</b> Classes, plant part, source, grouped split and number of distinct objects (same-object groups; a "
       "lower bound, because look-alike pods can be joined).",
    4: "<b>Table 5. All models on the held-out test, leak-free subsets and grouped cross-validation.</b> Held-out test: 590 "
       "images, mean ± SD of three seeds; leak-free (499) and DINOv2-strict (344) subsets; grouped five-fold CV, mean ± SD over "
       "folds. All values in %, except MCC. Size and CPU latency: Fig. 5b and Supplementary Table S21.",
    5: "<b>Table 6. Pairwise comparison of all 45 model pairs.</b> Exact McNemar test on the 590 test images, majority vote of the "
       "three seeds. &ldquo;A only&rdquo; and &ldquo;B only&rdquo; are the images that only one of the two models classifies "
       "correctly. p-values are Holm-adjusted over the 45 pairs.",
    6: "<b>Table 7. All models under stress tests and on data of other groups.</b> Stress tests: plant on white, background "
       "only, Gaussian noise σ = 40 (mean of three seeds). External sets: group-weighted accuracy without retraining (2 classes "
       "each). All values in %.",
    7: "<b>Table 8. Public benchmark: iBean (common bean), the same ten models and training recipe.</b> Official split as "
       "published, and a grouped split after removing near-duplicates; mean ± SD of three seeds.",
    8: "<b>Table 9. Measurements of the web app.</b> Xiaomi Redmi Note 11: Android 13; iPhone 14 Plus: iOS 26.5.2; "
       "Windows PC: 4 cores, 8 GB memory. These three ran the speed test of the app in Chrome 159, 50 runs each (on the iPhone, Chrome "
       "uses the WebKit engine of Safari). Test computer: Intel Xeon 2.10 GHz, "
       "4 cores, Chromium 159, 100 runs. One thread, no GPU. Times per photo are median (95th percentile). –: measured on the test "
       "computer only. Model cost in the notebook is in Supplementary Table S21.",
}


def review(out):
    import lit_tables
    import make_supplement as SUPPL
    t3, t2 = tables()
    tlit, tgap = lit_tables.lit_table(), lit_tables.gap_table()
    tlit.to_csv(OUT / "Table1_literature.csv", index=False); tgap.to_csv(OUT / "Table3_gaps.csv", index=False)
    lit_tables.transfer_table().to_csv(OUT / "Table2_transfer.csv", index=False)
    mc = pd.read_csv(ROOT / "figures" / "tables" / "mcnemar_all_pairs.csv")
    t5 = pd.DataFrame({"Model A": mc.a.map(NAME), "Model B": mc.b.map(NAME), "A only": mc.a_only_correct,
                       "B only": mc.b_only_correct, "p": mc.p.map(lambda v: f"{v:.3f}"),
                       "p (Holm)": mc.p_holm.map(lambda v: f"{v:.2f}")})
    t5.to_csv(OUT / "Table6_mcnemar.csv", index=False)
    t7 = pd.read_csv(ROOT / "figures" / "tables" / "T13.csv"); t8 = pd.read_csv(ROOT / "figures" / "tables" / "T14.csv")
    css = """@page{size:A4;margin:14mm}body{font-family:Arial,Helvetica,sans-serif;font-size:8.5pt;color:#222}
h1{font-size:14pt;margin:0 0 4pt}h2{font-size:11pt}.item{page-break-inside:avoid;page-break-after:always}
img{max-width:174mm;max-height:225mm;display:block;margin:4pt 0}.leg{font-size:8pt;line-height:1.35;max-width:174mm}
table{border-collapse:collapse;font-size:6.6pt;width:100%}th{border-top:1.2pt solid #222;border-bottom:0.6pt solid #222;
padding:2pt 3pt;text-align:left;font-weight:bold;background:#fff;vertical-align:bottom}td{padding:1.5pt 3pt;
border-bottom:0.3pt solid #e3e3e3;vertical-align:top}tr:last-child td{border-bottom:1.2pt solid #222}.note{font-size:7pt;color:#555}
.grp{text-align:center;border-bottom:0.6pt solid #222}.ph{color:#B03A2E;font-style:italic}.small td{font-size:6.2pt}"""
    parts = [f"""<div class=item><h1>Main display items, designed draft</h1>
<p>14 figures and 8 tables, as decided for the first submission; they can be reduced later if the journal asks.
Every table is one single part and plain (no shaded cells, no images), as the Scientific Reports revised-submission checklist
asks. Every other result is in the supplement and is cited in the text with its number.</p></div>"""]
    for k in range(1, 16):
        img = OUT / f"Fig{k}.png"
        small = Path("/tmp") / f"_main_Fig{k}.jpg"
        im = Image.open(img).convert("RGB"); im.thumbnail((2600, 3400)); im.save(small, quality=92)
        sty = " style='width:110mm'" if k == 9 else ""
        parts.append(f"<div class=item><img{sty} src='{small.as_uri()}'><p class=leg>{SUPPL.renum(LEG[f'Fig{k}'])}</p></div>")
    ta, tb = grouped(t2)
    tabs = {1: html_table(tlit).replace("<table>", "<table class=small>"), 2: html_table(tgap).replace("<table>", "<table class=small>"),
            3: t3.to_html(index=False, border=0, na_rep=""), 4: ta, 5: html_table(t5), 6: tb, 7: html_table(t7), 8: html_table(t8)}
    for k in range(1, 9):
        parts.append(f"<div class=item><p class=leg>{SUPPL.renum(TLEG[k])}</p>{tabs[k]}</div>")
    page = OUT / "_review.html"
    page.write_text(f"<html><head><meta charset=utf-8><style>{css}</style></head><body>{''.join(parts)}</body></html>")
    import subprocess
    subprocess.run(["/opt/pw-browsers/chromium", "--headless", "--no-sandbox", "--no-pdf-header-footer", f"--print-to-pdf={out}",
                    page.as_uri()], check=True, capture_output=True, timeout=600)
    page.unlink()
    print("wrote", out)


def build():
    import make_main_extra as X
    import make_method
    make_method.fig_overview(); make_method.fig_data(); make_method.fig_prep(); make_method.fig_models()  # Figs 1-4
    fig_compare()                                                     # Fig 5
    X.cv(OUT / "Fig6"); X.curves("acc", OUT / "Fig7"); X.curves("loss", OUT / "Fig8"); X.finetune(OUT / "Fig9")
    X.confusions(OUT / "Fig10"); X.tsne(OUT / "Fig11")
    fig_shortcuts(); fig_xai(); fig_external()                        # Figs 12-14
    make_method.fig_webapp()                                          # Fig 15
    tables()


if __name__ == "__main__":
    build()
    if "--pdf" in sys.argv:
        review(sys.argv[sys.argv.index("--pdf") + 1])
