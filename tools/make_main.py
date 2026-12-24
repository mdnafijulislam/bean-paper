"""Main-paper display items (Scientific Reports: 8 items = 6 figures + 2 tables), designed draft.

    python tools/make_main.py           # figures/main/Fig{1..6}.{pdf,png}, figures/main/Table{1,2}.csv
    python tools/make_main.py --pdf OUT # also a review PDF with legends

Everything comes from committed results. Photo panels that need notebook 13 use the small audit contact
sheets (/tmp/a5/class_sheets) and are marked as placeholders.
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
                     "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
                     "ytick.major.width": 1.0, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.edgecolor": "#444444", "axes.labelcolor": "#222222", "xtick.color": "#444444",
                     "ytick.color": "#444444", "grid.color": "#ececec", "grid.linewidth": 1.0,
                     "lines.solid_capstyle": "round"})
INK, MUTED, GRID = "#222222", "#777777", "#ececec"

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
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right", color=INK)
    if title:
        ax.text(x + 0.03, y, title, transform=ax.transAxes, fontsize=7.2, fontweight="semibold", va="bottom", ha="left", color=INK)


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
               handleheight=0.8, columnspacing=1.2, fontsize=6)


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


# ============================================================================ Fig 1 workflow + classes
def fig1():
    man = pd.read_csv(A / "split_manifest.csv")
    th, real = thumbs(aspect=(0.088 * S.DOUBLE_COL) / (0.25 * 3.75))
    W, H = S.DOUBLE_COL, 3.75
    fig = plt.figure(figsize=(W, H))
    # a: class photos, explicit layout in figure fractions
    tw, gap, crop_gap, x0, y0, th_h = 0.088, 0.008, 0.03, 0.025, 0.60, 0.25
    for k, c in enumerate(CLASSES):
        x = x0 + k * (tw + gap) + (crop_gap if k >= 5 else 0)
        ax = fig.add_axes([x, y0, tw, th_h]); ax.set_xticks([]); ax.set_yticks([])
        if c in th:
            ax.imshow(th[c], interpolation="lanczos", aspect="auto")
        for sp in ax.spines.values():
            sp.set_color(CLS_COL[c]); sp.set_linewidth(1.4)
        ax.text(0.5, 1.04, SHORT[c], transform=ax.transAxes, ha="center", va="bottom", fontsize=5.9, color=INK)
        ax.text(0.5, -0.05, f"{PLANT_PART[c].lower()} · n = {(man.label == c).sum()}", transform=ax.transAxes,
                ha="center", va="top", fontsize=5.2, color=MUTED)
    xb = x0 + 2.5 * (tw + gap) - gap / 2; xg = x0 + 7.5 * (tw + gap) + crop_gap - gap / 2
    fig.text(xb, 0.955, "Hyacinth bean (Lablab purpureus)", ha="center", fontsize=6.8, fontweight="bold",
             color=CTXT["Bacterial_Pathogen"], style="italic")
    fig.text(xg, 0.955, "Bottle gourd (Lagenaria siceraria)", ha="center", fontsize=6.8, fontweight="bold",
             color=CTXT["Gourd_Blossom_Rot"], style="italic")
    fig.text(0.005, 0.955, "a", fontsize=8.5, fontweight="bold")
    if not real:
        fig.text(0.995, 0.515, "placeholder thumbnails (audit sheets); final photos from notebook 13", ha="right", **PLACE)
    # b: pipeline
    ax = fig.add_axes([0.0, 0.0, 1.0, 0.48]); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
    ax.text(0.5, 39.5, "b", fontsize=8.5, fontweight="bold", va="top")
    steps = [
        ("Audit & split", "#3D4B5C", ["4,154 files, 4,122 kept", "near-duplicates and", "rotated/flipped copies", "grouped 70/15/15 split", "source-confound tests"]),
        ("Training", "#0072B2", ["10 architectures", "× 3 seeds", "two-stage fine-tuning", "custom CNN from scratch", "macro-F1 selection"]),
        ("Evaluation", "#009E73", ["test set (590)", "leak-free (499)", "DINOv2-strict (344)", "grouped 5-fold CV", "McNemar, latency"]),
        ("Shortcuts & XAI", "#8E44AD", ["background / border", "25 corruption levels", "background-free retrain", "Grad-, Layer-, Score-CAM", "deletion faithfulness"]),
        ("Other datasets", "#D55E00", ["4 public sets from", "other groups", "no retraining", "few-shot k = 5/10/20", "iBean benchmark"]),
        ("Web app", "#B87500", ["MobileNetV3-L", "photo upload", "diagnosis + LayerCAM", "app measurements", "(supplement)"]),
    ]
    w, gp = 14.6, 1.9
    for i, (head, col, lines) in enumerate(steps):
        x = 1.6 + i * (w + gp)
        ax.add_patch(FancyBboxPatch((x, 1.5), w, 33, boxstyle="round,pad=0,rounding_size=1.0", fc="#fbfbfb", ec=col, lw=1.0))
        ax.add_patch(FancyBboxPatch((x, 28.5), w, 6, boxstyle="round,pad=0,rounding_size=1.0", fc=col, ec=col, lw=1.0))
        ax.add_patch(plt.Rectangle((x, 28.5), w, 2.2, fc=col, ec="none"))
        ax.text(x + 1.0, 31.6, str(i + 1), ha="left", va="center", fontsize=7, color="white", fontweight="bold")
        ax.text(x + w / 2 + 0.8, 31.6, head, ha="center", va="center", fontsize=6.0, color="white", fontweight="bold")
        for j, t in enumerate(lines):
            ax.text(x + 1.0, 24.6 - j * 4.9, t, ha="left", va="center", fontsize=5.5, color=INK)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gp - 0.2, 18), xytext=(x + w + 0.2, 18),
                        arrowprops=dict(arrowstyle="-|>", color="#9a9a9a", lw=1.0, mutation_scale=6))
    fig.savefig(OUT / "Fig1.pdf"); fig.savefig(OUT / "Fig1.png", dpi=600); plt.close(fig)


# ============================================================================ Fig 2 model comparison
def fig2():
    ci = pd.read_csv(R / "bootstrap_ci_test.csv"); ci = ci[ci.metric == "accuracy"].set_index("model")
    lf = pd.read_csv(R / "leakfree" / "test_accuracy_by_model.csv").set_index("model")
    cv = pd.read_csv(R / "cv" / "cv_per_fold_accuracy.csv").set_index("label")
    comp = pd.read_csv(R / "table_compute.csv").set_index("model")
    ft = pd.read_csv(R / "table_before_after_finetune.csv").set_index("model")
    mc = pd.read_csv(ROOT / "figures" / "tables" / "mcnemar_all_pairs.csv")

    fig = plt.figure(figsize=(S.DOUBLE_COL, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[1.2, 1, 1], hspace=0.75, wspace=0.42,
                          left=0.12, right=0.98, top=0.9, bottom=0.08)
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
              frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.2), fontsize=5.4, ncol=2, columnspacing=0.8)
    lab(ax, "a", "Held-out test, 3 seeds")
    # b: CV folds
    ax = fig.add_subplot(gs[0, 1]); clean(ax)
    for yi, m in zip(y, ORDER):
        v = cv.loc[NAME[m]].values
        ax.scatter(v, yi + np.linspace(-0.18, 0.18, len(v)), s=7, color=MCOL[m], alpha=0.75, lw=0)
        ax.plot([v.mean()] * 2, [yi - 0.32, yi + 0.32], color=INK, lw=1)
    ax.set_yticks(y, []); ax.set_xlabel("Fold accuracy (%)"); ax.set_xlim(96.4, 100.2)
    lab(ax, "b", "Grouped 5-fold CV (bar = mean)")
    # c: accuracy vs latency
    ax = fig.add_subplot(gs[0, 2]); clean(ax, "both")
    for m in ORDER:
        ax.scatter(comp.loc[m, "cpu_ms_mean"], ci.loc[m, "point"] * 100, s=12 + comp.loc[m, "params_M"] * 1.6,
                   color=MCOL[m], alpha=0.8, edgecolor="white", lw=1.0, zorder=3)
    off = {"vgg16": (4, 3), "resnet50v2": (5, -7), "efficientnet_b0": (-28, -9), "efficientnetv2_b0": (4, 4),
           "mobilenetv2": (-30, 2), "mobilenetv3_large": (3, -10), "convnext_tiny": (5, -4), "swin_tiny": (5, 2),
           "dinov2_small": (5, -6), "custom_cnn": (-20, 6)}
    for m in ORDER:
        ax.annotate(NAME[m], (comp.loc[m, "cpu_ms_mean"], ci.loc[m, "point"] * 100), xytext=off[m],
                    textcoords="offset points", fontsize=5.5, color=TCOL[m])
    ax.set_xscale("log"); ax.set_xlabel("CPU latency (ms / image, log)"); ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(99.45, 100.08)
    ax.xaxis.set_major_locator(mpl.ticker.FixedLocator([30, 100, 300])); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.xaxis.set_major_formatter(mpl.ticker.FixedFormatter(["30", "100", "300"]))
    ax.text(0.98, 0.04, "bubble area ~ parameters", transform=ax.transAxes, ha="right", fontsize=5, color=MUTED)
    lab(ax, "c", "Accuracy vs cost")
    # d: fine-tuning gain
    ax = fig.add_subplot(gs[1, 0]); clean(ax)
    ms = [m for m in ORDER if m in ft.index]; yy = np.arange(len(ms))[::-1]
    for yi, m in zip(yy, ms):
        a0, a1 = ft.loc[m, "stage1_macro_f1_mean"] * 100, ft.loc[m, "final_macro_f1_mean"] * 100
        ax.annotate("", xy=(a1, yi), xytext=(a0, yi), arrowprops=dict(arrowstyle="-|>", color=MCOL[m], lw=1, mutation_scale=6))
        ax.plot(a0, yi, "o", ms=3, mfc="white", mec=MCOL[m], mew=0.8)
        ax.text(a0 - 0.4, yi, f"+{a1 - a0:.1f}", ha="right", va="center", fontsize=5, color=MUTED)
    model_ticks(ax, yy, ms); ax.set_xlabel("Validation macro-F1 (%)"); ax.set_xlim(78, 101)
    lab(ax, "d", "Frozen backbone → fine-tuned")
    # e: McNemar
    ax = fig.add_subplot(gs[1, 1:])
    n = len(ORDER); D = np.full((n, n), np.nan)
    for r in mc.itertuples():
        i, j = ORDER.index(r.a), ORDER.index(r.b)
        D[max(i, j), min(i, j)] = r.a_only_correct + r.b_only_correct
    im = ax.imshow(D, cmap=BLUES, vmin=0, vmax=np.nanmax(D) * 1.1)
    for i in range(n):
        for j in range(i):
            ax.text(j, i, f"{int(D[i, j])}", ha="center", va="center", fontsize=5.2,
                    color="white" if D[i, j] > 0.6 * np.nanmax(D) else INK)
    short = [NAME[m].replace("EfficientNet", "EffNet").replace("MobileNet", "MNet").replace(" ViT-S/14", "") for m in ORDER]
    ax.set_xticks(range(n), short, rotation=40, ha="right"); ax.set_yticks(range(n), short)
    for t, m in zip(ax.get_xticklabels(), ORDER):
        t.set_color(TCOL[m])
    for t, m in zip(ax.get_yticklabels(), ORDER):
        t.set_color(TCOL[m])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(False); ax.tick_params(length=0)
    ax.text(0.98, 0.95, f"45 pairs, exact McNemar\nHolm-adjusted p ≥ {mc.p_holm.min():.2f}\nno pair differs",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.6, color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.ax.tick_params(labelsize=5); cb.outline.set_visible(False)
    cb.set_label("discordant images", fontsize=5.5)
    lab(ax, "e", "Pairwise disagreement (majority vote of seeds)", x=0.1)
    fam_legend(fig, 1.0)
    S.save(fig, OUT / "Fig2"); plt.close(fig)


# ============================================================================ Fig 3 best model + per class
def fig3():
    best = "convnext_tiny"
    fig = plt.figure(figsize=(S.DOUBLE_COL, 5.0))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.08], width_ratios=[1, 1, 1.15, 1.15], hspace=0.6, wspace=0.55,
                          left=0.08, right=0.98, top=0.93, bottom=0.08)
    # a/b curves
    for k, (col, yl, letter) in enumerate([("acc", "Accuracy (%)", "a"), ("loss", "Loss", "b")]):
        ax = fig.add_subplot(gs[0, k]); clean(ax, "y")
        for si, s in enumerate(SEEDS):
            h = pd.read_csv(M / best / s / "history.csv"); x = np.arange(1, len(h) + 1)
            mul = 100 if col == "acc" else 1
            ax.plot(x, h[f"train_{col}"] * mul, color="#0072B2", lw=1.0 if si == 0 else 0.5, alpha=1 if si == 0 else 0.35)
            ax.plot(x, h[f"val_{col}"] * mul, color="#E69F00", lw=1.0 if si == 0 else 0.5, alpha=1 if si == 0 else 0.35)
            if si == 0:
                n1 = (h.stage == "stage1").sum(); ax.axvspan(0.5, n1 + 0.5, color="#f2f2f2", lw=0)
        ax.set_xlabel("Epoch"); ax.set_ylabel(yl)
        if col == "acc":
            ax.set_ylim(50, 101); ax.text(1.2, 52, "frozen", fontsize=5, color=MUTED)
            ax.legend(handles=[Line2D([], [], color="#0072B2", label="train"), Line2D([], [], color="#E69F00", label="validation")],
                      frameon=False, loc="lower right", fontsize=5.5)
        lab(ax, letter, "ConvNeXt-T, " + ("accuracy" if col == "acc" else "loss"))
    # c confusion (row-normalised)
    ax = fig.add_subplot(gs[0, 2])
    cm = sum(pd.read_csv(M / best / s / "confusion_test.csv", index_col=0).reindex(index=CLASSES, columns=CLASSES).values for s in SEEDS)
    pct = cm / cm.sum(1, keepdims=True) * 100
    ax.imshow(pct, cmap=BLUES, vmin=0, vmax=100)
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=4.6, color="white" if pct[i, j] > 60 else INK)
    ax.set_xticks(range(10), AB, rotation=90); ax.set_yticks(range(10), AB)
    for tl in (ax.get_xticklabels(), ax.get_yticklabels()):
        for t, c in zip(tl, CLASSES):
            t.set_color(CTXT[c])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.tick_params(length=0); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    lab(ax, "c", "Confusion, 3 seeds (n = 1,770)", x=0.05)
    # d t-SNE
    ax = fig.add_subplot(gs[0, 3])
    t = pd.read_csv(M / "tsne_test_seed42.csv.gz"); t = t[t.model == best]
    for c in CLASSES:
        e = t[t.label == c]
        ax.scatter(e.x, e.y, s=2.2, color=CLS_COL[c], lw=0, label=ABBR[c])
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_color("#cccccc")
    ax.legend(ncol=2, frameon=False, fontsize=4.8, loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=2.5,
              handletextpad=0.1, columnspacing=0.4)
    lab(ax, "d", "t-SNE of test features", x=0.05)
    # e ROC (log FPR) all models
    ax = fig.add_subplot(gs[1, 0:2]); clean(ax, "both")
    for m in ORDER:
        p = pd.concat([preds(m, s) for s in SEEDS])
        P = p[[f"p_{c}" for c in CLASSES]].values; Y = np.eye(10)[p.y.values]
        f, tp, _ = roc_curve(Y.ravel(), P.ravel())
        ax.plot(np.maximum(f, 1e-5), tp, color=MCOL[m], lw=1.0, alpha=0.9)
    ax.set_xscale("log"); ax.set_xlim(1e-5, 1); ax.set_ylim(0.9, 1.003)
    ax.set_xlabel("False-positive rate (log)"); ax.set_ylabel("True-positive rate")
    ax.text(0.6, 0.3, "micro-averaged, one-vs-rest\nall models: AUC ≥ 0.9999", transform=ax.transAxes, ha="center", fontsize=5.4, color=MUTED)
    lab(ax, "e", "ROC, all 10 models")
    # f F1 heatmap
    ax = fig.add_subplot(gs[1, 2:])
    f1 = np.array([[np.mean([pd.read_csv(M / m / s / "per_class_test.csv").set_index("class").loc[c, "f1"] for s in SEEDS]) * 100
                    for c in CLASSES] for m in ORDER])
    cmap = LinearSegmentedColormap.from_list("f", ["#D55E00", "#F9C98B", "#ffffff", "#b9d9f2", "#0072B2"])
    im = ax.imshow(f1, cmap=cmap, vmin=96, vmax=100, aspect="auto")
    for i in range(f1.shape[0]):
        for j in range(f1.shape[1]):
            v = f1[i, j]
            ax.text(j, i, "100" if v > 99.995 else f"{v:.1f}", ha="center", va="center", fontsize=4.8,
                    color="white" if v > 99.6 else INK)
    ax.set_xticks(range(10), AB); ax.set_yticks(range(10), [NAME[m] for m in ORDER])
    for t, m in zip(ax.get_yticklabels(), ORDER):
        t.set_color(TCOL[m])
    ax.axvline(4.5, color="white", lw=2); ax.tick_params(length=0); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01); cb.ax.tick_params(labelsize=5); cb.outline.set_visible(False)
    cb.set_label("F1 (%)", fontsize=5.5)
    ax.text(2, 10.75, "hyacinth bean", ha="center", fontsize=5.8, color=CTXT["Bacterial_Pathogen"], style="italic")
    ax.text(7, 10.75, "bottle gourd", ha="center", fontsize=5.8, color=CTXT["Gourd_Blossom_Rot"], style="italic")
    lab(ax, "f", "", x=-0.02, y=1.06)
    ax.text(0.03, 1.06, "Per-class F1, every model (mean of 3 seeds)", transform=ax.transAxes, fontsize=6.8, va="bottom")
    fig.text(0.5, 0.005, "   ".join(f"{ABBR[c]} {SHORT[c].lower()} ({PLANT_PART[c].lower()})" for c in CLASSES),
             ha="center", fontsize=5, color=MUTED)
    S.save(fig, OUT / "Fig3"); plt.close(fig)


# ============================================================================ Fig 4 background + robustness
def fig4():
    st = pd.read_csv(R / "stress" / "stress_summary.csv"); nb = pd.read_csv(R / "nobg" / "stress_summary.csv")
    bpc = pd.read_csv(R / "stress" / "stress_background_per_class.csv")
    nbpc = pd.read_csv(R / "nobg" / "nobg_background_per_class.csv")
    fig = plt.figure(figsize=(S.DOUBLE_COL, 4.7))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1], hspace=0.62, left=0.13, right=0.98, top=0.94, bottom=0.09)
    top = gs[0].subgridspec(1, 3, width_ratios=[1.05, 1.0, 0.85], wspace=1.0)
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
            ax.text(j, i, f"{a[i, j]:.0f}", ha="center", va="center", fontsize=5, color="white" if a[i, j] > 60 else INK)
    ax.set_xticks(range(5), ["original", "plant on white", "plant on grey", "border only", "background only"], fontsize=5.3, rotation=35, ha="right")
    ax.set_yticks(range(len(yl)), yl, fontsize=5.5)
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
    ax.axvline(10, color=MUTED, lw=1.0, ls=":"); ax.text(11, 4.75, "chance", fontsize=5, color=MUTED, va="center")
    ax.set_yticks(yy, [SHORT[c] for c in CLASSES], fontsize=5.5)
    for t, c in zip(ax.get_yticklabels(), CLASSES):
        t.set_color(CTXT[c])
    ax.set_xlabel("Accuracy from background only (%)"); ax.set_xlim(-2, 102)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#555", ms=3.6, label="original models (mean of 10)"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec="#555", ms=3.6, label="background-free (mean of 3)")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.2), fontsize=5.2, ncol=1)
    ax.axhline(4.5, color="#bbbbbb", lw=1.0); ax.text(101, 7, "bean", fontsize=5, color=MUTED, rotation=90, va="center")
    ax.text(101, 2, "gourd", fontsize=5, color=MUTED, rotation=90, va="center")
    lab(ax, "b", "Background-only accuracy per class")
    # c original vs bg-free on raw photos
    ax = fig.add_subplot(top[2]); clean(ax, "y")
    o = pd.read_csv(R / "nobg" / "original_vs_nobg.csv")
    val = lambda s: float(s.split(" ")[0])  # noqa: E731
    xs = {"original": 0, "fg_white": 1, "bg_only": 2}
    for lbl, g in o.groupby("label", sort=False):
        m = [k for k, v in NAME.items() if v == lbl][0]
        for tr, ls, mk in [("original", "-", "o"), ("background-free", "--", "s")]:
            r = g[g.training == tr].iloc[0]
            ax.plot(list(xs.values()), [val(r[k]) for k in xs], ls=ls, marker=mk, ms=2.8, lw=1.0, color=MCOL[m],
                    mfc=MCOL[m] if tr == "original" else "white")
    ax.set_xticks(range(3), ["original", "plant on\nwhite", "background\nonly"], fontsize=5.3); ax.set_ylabel("Test accuracy (%)")
    ax.legend(handles=[Line2D([], [], color="#555", marker="o", ms=2.8, label="trained on original"),
                       Line2D([], [], color="#555", ls="--", marker="s", mfc="white", ms=2.8, label="trained background-free")],
              frameon=False, fontsize=5.2, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    lab(ax, "c", "Background-free retraining")
    # d-i corruption curves
    bot = gs[1].subgridspec(1, 6, wspace=0.12)
    fams = [("noise", [0, 5, 10, 20, 40], "Gaussian noise σ"), ("blur", [0, 1, 2, 4, 8], "Blur σ (px)"),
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
        ax.set_xticks(range(len(lv)), [f"{v:g}" for v in lv], fontsize=5.3); ax.set_xlabel(xl, fontsize=5.8)
        ax.set_ylim(20, 102)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Test accuracy (%)")
        if k == 0:
            lab(ax, "d", "Image corruptions (bold: Custom CNN, DINOv2, MobileNetV3-L)", x=0.0, y=1.05)
    S.save(fig, OUT / "Fig4"); plt.close(fig)


# ============================================================================ Fig 5 explanations
def fig5():
    src = np.asarray(Image.open(R / "gradcam" / "fig_layercam_all_models.png").convert("RGB"))
    rows = [(191, 471), (494, 774), (797, 1077), (1100, 1380), (1403, 1683), (1706, 1986), (2009, 2289), (2312, 2592),
            (2615, 2895), (2918, 3198)]
    cols = [(534, 815)] + [(823 + i * 288, 823 + i * 288 + 281) for i in range(10)]
    src_models = ["custom_cnn", "mobilenetv2", "vgg16", "resnet50v2", "efficientnet_b0", "mobilenetv3_large",
                  "efficientnetv2_b0", "convnext_tiny", "swin_tiny", "dinov2_small"]
    pick = ["Bean_Halo_Blight", "Bean_Yellow_Mosaic", "Bacterial_Pathogen", "Gourd_Downy_Mildew", "Gourd_Gray_Mold", "Gourd_Blossom_Rot"]
    fig = plt.figure(figsize=(S.DOUBLE_COL, 5.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1], hspace=0.28, left=0.1, right=0.98, top=0.92, bottom=0.08)
    g = gs[0].subgridspec(len(pick), 11, wspace=0.03, hspace=0.05)
    for i, c in enumerate(pick):
        r0, r1 = rows[CLASSES.index(c)]
        for j in range(11):
            ax = fig.add_subplot(g[i, j]); ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.imshow(src[r0:r1, cols[0][0]:cols[0][1]])
                ax.set_ylabel(SHORT[c] + f"\n({PLANT_PART[c].lower()})", rotation=0, ha="right", va="center", fontsize=5.6,
                              color=CTXT[c])
            else:
                m = ORDER[j - 1]; k = src_models.index(m)
                ax.imshow(src[r0:r1, cols[k + 1][0]:cols[k + 1][1]])
                if i == 0:
                    ax.set_title(NAME[m].replace("EfficientNet", "EffNet").replace(" ViT-S/14", ""), fontsize=5.6, color=TCOL[m], pad=2)
            for s in ax.spines.values():
                s.set_visible(False)
        if i == 0:
            fig.axes[-11].set_title("Photo", fontsize=5.4, pad=2)
    fig.text(0.015, 0.975, "a", fontsize=8.5, fontweight="bold"); fig.text(0.035, 0.975, "LayerCAM maps of all 10 models (6 of 10 classes; all classes in the supplement)", fontsize=6.8)
    e = pd.read_csv(R / "gradcam" / "energy_ratio.csv"); f = pd.read_csv(R / "gradcam" / "faithfulness_deletion.csv")
    for d in (e, f):
        d["m"] = d.Model.map({v: k for k, v in NAME.items()})
    bot = gs[1].subgridspec(1, 2, wspace=0.35)
    meth = [("gradcam", "Grad-CAM", "o"), ("layercam", "LayerCAM", "D"), ("scorecam", "Score-CAM", "s")]
    for k, (d, fmt, xl, letter, title) in enumerate([
            (e, "{}_ratio_median", "Energy on plant ÷ plant area (median)", "b", "Do maps fall on the plant?"),
            (f, "deletion_{}", "Deletion AUC (lower = more faithful)", "c", "Are maps faithful? (vs random)")]):
        ax = fig.add_subplot(bot[k]); clean(ax, "x")
        d = d[d.training == "original"].set_index("m").loc[ORDER]
        y = np.arange(len(ORDER))[::-1]
        for (mt, ml, mk), dy, col in zip(meth, (0.22, 0, -0.22), ("#0072B2", "#009E73", "#8E44AD")):
            ax.scatter(d[fmt.format(mt)], y + dy, marker=mk, s=10, color=col, label=ml, lw=0, zorder=3)
        if letter == "b":
            ax.axvline(1, color=MUTED, lw=1.0, ls=":"); ax.text(1.02, 9.6, "= plant area", fontsize=5, color=MUTED)
        else:
            ax.scatter(d["deletion_random"], y, marker="|", s=40, color=INK, lw=1, label="random map", zorder=3)
        model_ticks(ax, y) if k == 0 else ax.set_yticks(y, [])
        ax.set_xlabel(xl); ax.legend(frameon=False, fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, columnspacing=0.8)
        lab(ax, letter, title)
    S.save(fig, OUT / "Fig5"); plt.close(fig)


# ============================================================================ Fig 6 external + few-shot
def fig6():
    g = pd.read_csv(R / "external" / "external_runs.csv"); g["condition"] = "raw"
    b = pd.read_csv(R / "external_bean" / "external_runs.csv")
    d = pd.concat([g, b], ignore_index=True); d = d[d.training == "original"]
    fig = plt.figure(figsize=(S.DOUBLE_COL, 4.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1], hspace=0.6, left=0.1, right=0.98, top=0.92, bottom=0.09)
    sets = [("hasan2024", "raw", "Hasan 2024", "gourd"), ("bg8", "raw", "BG-8", "gourd"),
            ("ewu2024", "raw", "EWU 2024", "bean"), ("ewu2024", "plant_on_white", "EWU, on white", "bean"),
            ("sirajganj2025", "raw", "Sirajganj 2025", "bean"), ("sirajganj2025", "plant_on_white", "Sirajganj, on white", "bean")]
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
        ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100], ["0", "50", "100" if k == 5 else ""]); ax.set_title(title, fontsize=6.2, color=INK)
        if k == 0:
            model_ticks(ax, y)
        else:
            ax.set_yticks(y, [])
        if k in (0, 2):
            ax.set_xlabel("Accuracy (%)")
    fig.text(0.19, 0.955, "bottle gourd, 2 classes scored", ha="center", fontsize=6, color=CTXT["Gourd_Blossom_Rot"], style="italic")
    fig.text(0.68, 0.955, "hyacinth bean, 2 classes scored", ha="center", fontsize=6, color=CTXT["Bacterial_Pathogen"], style="italic")
    fig.text(0.015, 0.955, "a", fontsize=8.5, fontweight="bold")
    bot = gs[1].subgridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.55)
    # b where predictions go (gourd)
    ax = fig.add_subplot(bot[0]); clean(ax, "x")
    w = pd.read_csv(R / "external" / "external_where_predictions_go.csv")
    w = w[w.set.isin(["hasan2024", "bg8"])]
    w["row"] = w.set.map({"hasan2024": "Hasan", "bg8": "BG-8"}) + ": " + w.label.map(SHORT).str.lower()
    yy = np.arange(len(w))[::-1]; left = np.zeros(len(w))
    for c in CLASSES:
        v = w[c].fillna(0).values
        ax.barh(yy, v, left=left, color=CLS_COL[c], height=0.7, edgecolor="white", lw=0.4)
        left += v
    for yi, (_, r) in zip(yy, w.iterrows()):
        ax.text(101, yi, f"{r[r.label]:.0f}%", va="center", fontsize=5, color=INK)
    ax.set_yticks(yy, w.row); ax.set_xlim(0, 100); ax.set_xlabel("Share of predictions (%)")
    ax.legend(handles=[Patch(color=CLS_COL[c], label=ABBR[c]) for c in CLASSES], ncol=5, frameon=False, fontsize=4.8,
              loc="upper center", bbox_to_anchor=(0.5, -0.32), handlelength=0.8, columnspacing=0.6)
    lab(ax, "b", "Where external gourd photos go (right: % correct)")
    # c,d few-shot
    r = pd.read_csv(R / "adapt" / "adapt_runs.csv")
    models = ["convnext_tiny", "swin_tiny", "mobilenetv3_large"]
    for k, (srcset, col, title) in enumerate([("bg8", "query_accuracy_group_weighted", "Adapt on BG-8 → unseen BG-8"),
                                              ("bg8", "other_source_accuracy_group_weighted", "Adapt on BG-8 → Hasan")]):
        ax = fig.add_subplot(bot[1 + k]); clean(ax, "y")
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
            ax.set_ylabel("Accuracy (%)"); ax.legend(frameon=False, fontsize=5, loc="lower right")
        else:
            ax.set_yticklabels([])
            ax.text(0.1, 8, "× = control: same steps,\n    our data only", fontsize=5, color=MUTED)
        lab(ax, "cd"[k], title)
    S.save(fig, OUT / "Fig6"); plt.close(fig)


# ============================================================================ Tables
def tables():
    t1 = pd.read_csv(ROOT / "figures" / "tables" / "T1.csv")
    t1.to_csv(OUT / "Table1.csv", index=False)
    main = pd.read_csv(R / "table_test_seed_mean_sd.csv").set_index("model")
    comp = pd.read_csv(R / "table_compute.csv").set_index("model")
    lf = pd.read_csv(R / "leakfree" / "test_accuracy_by_model.csv").set_index("model")
    cv = pd.read_csv(R / "cv" / "cv_summary.csv").set_index("label")
    st = pd.read_csv(R / "stress" / "stress_summary.csv")
    ib = pd.read_csv(R / "benchmark" / "benchmark_summary.csv", header=[0, 1], index_col=[0, 1])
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
            "iBean": f"{ib.loc[('official', NAME[m]), ('test_accuracy', 'mean')]:.1f}"})
    t2 = pd.DataFrame(rows); t2.to_csv(OUT / "Table2.csv", index=False)
    return t1, t2


LEG = {
    "Fig1": "<b>Figure 1. Dataset and study design.</b> (<b>a</b>) One photo of each of the ten classes, five of hyacinth bean "
            "(<i>Lablab purpureus</i>) and five of bottle gourd (<i>Lagenaria siceraria</i>), with the plant part and the number of "
            "images kept after removing exact duplicates. Frame colours are used for the classes in all figures. (<b>b</b>) The six "
            "stages of the study. The audit removes duplicates and groups near-duplicates and rotated or flipped copies so that no "
            "group is split between training, validation and test. Every model is trained with three seeds and tested on the same "
            "held-out images, on subsets that exclude any image with a copy in the training data, and by grouped five-fold "
            "cross-validation. Shortcut tests, corruptions and attribution maps check what the models use. Four public datasets "
            "from other groups test the models without retraining.",
    "Fig2": "<b>Figure 2. All ten models reach 99.4–100% on the held-out test set and do not differ from each other.</b> "
            "(<b>a</b>) Test accuracy with 95% bootstrap confidence interval (590 images, three seeds), and accuracy on the "
            "499 leak-free and 344 DINOv2-strict images. (<b>b</b>) Accuracy of each fold of grouped five-fold cross-validation. "
            "(<b>c</b>) Accuracy against CPU latency per image; bubble area is proportional to the number of parameters. "
            "(<b>d</b>) Validation macro-F1 with the pretrained backbone frozen (open circle) and after fine-tuning (arrow head). "
            "(<b>e</b>) Number of test images on which two models disagree (majority vote of seeds); no pair differs after Holm "
            "correction (exact McNemar test). Colours mark the model family.",
    "Fig3": "<b>Figure 3. Learning behaviour of the best model and per-class performance of all models.</b> (<b>a,b</b>) Training "
            "and validation accuracy and loss of ConvNeXt-T for the three seeds (seed 42 bold); the grey band is the stage with "
            "the backbone frozen. Loss stays above zero because of label smoothing. (<b>c</b>) Test confusion matrix of ConvNeXt-T, "
            "three seeds pooled; colour is the row percentage and numbers are images. (<b>d</b>) t-SNE of the penultimate-layer "
            "features of the test images. (<b>e</b>) Micro-averaged ROC curves of all models on a logarithmic false-positive axis. "
            "(<b>f</b>) F1 per class and model, mean of three seeds. Class abbreviations are given under the figure.",
    "Fig4": "<b>Figure 4. Background shortcuts and robustness.</b> (<b>a</b>) Test accuracy when only the plant is kept (on white or "
            "grey), or only the image border or background is kept; chance is 10%. The bottom three rows are models retrained on "
            "plant-on-white images. (<b>b</b>) Accuracy from background only, per class, for the original models (filled) and "
            "the background-free models (open). (<b>c</b>) Effect of background-free retraining on original photos, plant-on-white "
            "photos and background-only images. (<b>d</b>) Test accuracy under increasing noise, blur, JPEG compression, "
            "brightness and contrast change (mean of three seeds); all 25 levels are in Supplementary Table S3.",
    "Fig5": "<b>Figure 5. What the models look at.</b> (<b>a</b>) LayerCAM maps of all ten models on one test photo of six classes; "
            "the other classes and Grad-CAM and Score-CAM maps are in Supplementary Figs. S23–S25. (<b>b</b>) Share of map "
            "energy on the plant divided by the plant's share of the image (median over test images); values above 1 mean the "
            "map concentrates on the plant. (<b>c</b>) Deletion AUC when pixels are removed in the order of the map, compared "
            "with a random map; lower is more faithful.",
    "Fig6": "<b>Figure 6. Out-of-dataset test and few-shot adaptation.</b> (<b>a</b>) Accuracy on four public datasets from other "
            "groups without retraining, weighted by capture group (mean and range of three seeds). Bottle gourd: Hasan 2024 and "
            "BG-8 (downy mildew and healthy leaf); hyacinth bean: EWU 2024 and Sirajganj 2025 (healthy and yellow mosaic), raw and "
            "with the plant placed on white. Vertical marks give gourd accuracy when the crop is known. (<b>b</b>) Classes "
            "predicted for the external gourd photos (all models and seeds). (<b>c,d</b>) Accuracy after fine-tuning on k labelled "
            "BG-8 photos per class, on unseen BG-8 groups and on the Hasan set; crosses are the control that repeats the "
            "same steps on our data only. Error bars: SD over three draws.",
}


def grouped(t2):
    """Table 2 as two stacked blocks with the same model rows, so it fits a portrait page."""
    blocks = [[("", ["Model"]), ("Held-out test (590 images)", ["Accuracy", "Macro-F1", "MCC", "ECE (%)"]),
               ("Copy-free subsets", ["Leak-free", "Strict"]), ("Grouped CV", ["5-fold CV"])],
              [("", ["Model"]), ("Stress tests", ["Plant on white", "Bg. only", "Noise σ40"]),
               ("External sets, no retraining", ["Hasan", "BG-8", "EWU", "Sirajganj"]), ("Benchmark", ["iBean"])]]
    out = ""
    for k, blk in enumerate(blocks):
        cols = [c for _, cs in blk for c in cs]
        top = "".join(f"<th colspan={len(cs)} class=grp>{g}</th>" for g, cs in blk)
        sub = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
        rows = "".join("<tr>" + "".join(f"<td>{html.escape(str(r[c]))}</td>" for c in cols) + "</tr>" for _, r in t2.iterrows())
        out += f"<p class=blk>{'a' if k == 0 else 'b'}</p><table><thead><tr>{top}</tr><tr>{sub}</tr></thead><tbody>{rows}</tbody></table>"
    return out


def review(out):
    t1, t2 = tables()
    css = """@page{size:A4;margin:14mm}body{font-family:Arial,Helvetica,sans-serif;font-size:8.5pt;color:#222}
h1{font-size:14pt;margin:0 0 4pt}h2{font-size:11pt}.item{page-break-inside:avoid;page-break-after:always}
img{width:174mm;display:block;margin:4pt 0}.leg{font-size:8pt;line-height:1.35;max-width:174mm}
table{border-collapse:collapse;font-size:7pt;width:100%}th{border-top:1.2pt solid #222;border-bottom:0.6pt solid #222;
padding:2pt 3pt;text-align:left;font-weight:bold;background:#fff}td{padding:1.6pt 3pt;border-bottom:0.3pt solid #e3e3e3}
tr:last-child td{border-bottom:1.2pt solid #222}.land{width:267mm}.note{font-size:7pt;color:#555}
.grp{text-align:center;border-bottom:0.6pt solid #222}.blk{font-weight:bold;margin:8pt 0 2pt}.ph{color:#B03A2E;font-style:italic}"""
    parts = [f"""<div class=item><h1>Main display items, designed draft</h1>
<p>Scientific Reports allows 8 display items (figures and tables together). This draft uses 6 figures and 2 tables.
Every other result is in the supplement and is cited in the text with its key number.</p>
<p class=ph>Placeholder: web app (supplement, after the app is built).</p></div>"""]
    for k in range(1, 7):
        parts.append(f"<div class=item><img src='{(OUT / f'Fig{k}.png').as_uri()}'><p class=leg>{LEG[f'Fig{k}']}</p></div>")
    parts.append("<div class=item><p class=leg><b>Table 1. Dataset.</b> Classes, plant part, source, grouped split and number of "
                 "distinct objects (copy groups; a lower bound).</p>" + t1.to_html(index=False, border=0, na_rep="") + "</div>")
    parts.append("<div class=item><p class=leg><b>Table 2. All models on every test.</b> (<b>a</b>) Held-out test: 590 images, mean ± SD of "
                 "three seeds; leak-free (499) and DINOv2-strict (344) subsets; grouped five-fold CV, mean ± SD over folds. (<b>b</b>) Stress "
                 "tests (plant on white, background only, Gaussian noise σ = 40); external sets: group-weighted accuracy without retraining "
                 "(2 classes each); iBean: official test split after retraining with the same recipe. All values in %, except MCC. "
                 "Size and CPU latency: Fig. 2c and Supplementary Table S21.</p>"
                 + grouped(t2) + "</div>")
    page = OUT / "_review.html"
    page.write_text(f"<html><head><meta charset=utf-8><style>{css}</style></head><body>{''.join(parts)}</body></html>")
    import subprocess
    subprocess.run(["/opt/pw-browsers/chromium", "--headless", "--no-sandbox", "--no-pdf-header-footer", f"--print-to-pdf={out}",
                    page.as_uri()], check=True, capture_output=True, timeout=600)
    page.unlink()
    print("wrote", out)


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f(); print("ok", f.__name__)
    tables()
    if "--pdf" in sys.argv:
        review(sys.argv[sys.argv.index("--pdf") + 1])
