"""Paper figures built from the committed result tables (no images, no GPU).

    python tools/make_figures.py        # writes figures/*.pdf + 600 dpi *.png

Image panels (example photos, copy examples) come from notebook 13 on Kaggle; Grad-CAM/LayerCAM panels
are in data/results/gradcam/. Style: src/beanpaper/plot_style.py (Springer widths, Okabe-Ito).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beanpaper import plot_style as S  # noqa: E402
from beanpaper.config import CLASSES  # noqa: E402

R = ROOT / "data" / "results"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
S.apply()
BLUE, ORANGE, GREEN, VERM, PINK, SKY = S.OKABE_ITO[:6]
GREY = "#8c8c8c"

NAME = dict(pd.read_csv(R / "table_compute.csv")[["model", "label"]].values)
# fixed order: classic CNNs, mobile CNNs, modern CNN, transformers, own
ORDER = ["vgg16", "resnet50v2", "efficientnet_b0", "efficientnetv2_b0", "mobilenetv2", "mobilenetv3_large",
         "convnext_tiny", "swin_tiny", "dinov2_small", "custom_cnn"]
LABELS = [NAME[m] for m in ORDER]
try:
    from beanpaper.config import DISPLAY_NAMES
except ImportError:
    DISPLAY_NAMES = {}


def disp(c: str) -> str:
    return DISPLAY_NAMES.get(c, c).replace("_", " ")


def panel(ax, letter, title=""):
    ax.set_title(f"$\\bf{{{letter}}}$   {title}", loc="left", fontsize=plt.rcParams["axes.titlesize"])


# --------------------------------------------------------------------------- data
def test_preds():
    """Saved per-image test predictions are not in the repo; use the leak-free summary tables."""
    return pd.read_csv(R / "leakfree" / "test_accuracy_by_model.csv").set_index("model")


# --------------------------------------------------------------------------- Fig. results
def fig_results():
    ci = pd.read_csv(R / "bootstrap_ci_test.csv")
    ci = ci[ci.metric == "accuracy"].set_index("model")
    lf = test_preds()
    cv = pd.read_csv(R / "cv" / "cv_per_fold_accuracy.csv").set_index("label")
    comp = pd.read_csv(R / "table_compute.csv").set_index("model")
    OFF = {"custom_cnn": (-30, 6), "efficientnetv2_b0": (3, 6), "swin_tiny": (2, -9), "mobilenetv3_large": (-10, 6),
           "dinov2_small": (5, -2), "mobilenetv2": (5, -2), "resnet50v2": (6, 1), "convnext_tiny": (6, -3),
           "efficientnet_b0": (6, -2), "vgg16": (-26, -10)}

    fig, axes = plt.subplots(1, 3, figsize=(S.DOUBLE_COL, 2.6), gridspec_kw={"width_ratios": [1.15, 1, 1.1]})
    y = np.arange(len(ORDER))[::-1]
    ax = axes[0]
    for yi, m in zip(y, ORDER):
        p, lo, hi = ci.loc[m, ["point", "ci_low", "ci_high"]] * 100
        ax.plot([lo, hi], [yi + 0.12] * 2, color=BLUE, lw=1.2)
        ax.plot(p, yi + 0.12, "o", ms=4, color=BLUE)
        ax.plot(lf.loc[m, "leak_free"], yi - 0.12, "D", ms=3.5, color=ORANGE)
        ax.plot(lf.loc[m, "dino_strict"], yi - 0.12, "|", ms=6, mew=1.2, color=VERM)
    ax.set_yticks(y, LABELS)
    ax.set_xlabel("Test accuracy (%)")
    ax.set_xlim(98.6, 100.15)
    ax.plot([], [], "o-", color=BLUE, ms=4, label="Full test (n = 590), 95% CI")
    ax.plot([], [], "D", color=ORANGE, ms=3.5, label="Leak-free (n = 499)")
    ax.plot([], [], "|", color=VERM, ms=6, mew=1.2, label="DINOv2-strict (n = 344)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.27), frameon=False, fontsize=6, ncol=1)
    panel(ax, "a", "Held-out test set (3 seeds)")

    ax = axes[1]
    for yi, m in zip(y, ORDER):
        v = cv.loc[NAME[m]].values
        ax.plot(v, [yi] * len(v), "o", ms=3, color=GREEN, alpha=0.7, mec="none")
        ax.plot(v.mean(), yi, "|", ms=8, mew=1.5, color="black")
    ax.plot([], [], "o", ms=3, color=GREEN, label="Fold"); ax.plot([], [], "|", ms=8, mew=1.5, color="black", label="Mean")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), frameon=False, fontsize=6, ncol=2)
    ax.set_yticks(y, [""] * len(y))
    ax.set_xlabel("Test accuracy (%)")
    panel(ax, "b", "Grouped 5-fold CV")

    ax = axes[2]
    lat = [comp.loc[m, "cpu_ms_mean"] for m in ORDER]
    ax.barh(y, lat, color=[ORANGE if m == "custom_cnn" else BLUE for m in ORDER], height=0.6)
    for yi, m, v in zip(y, ORDER, lat):
        ax.text(v * 1.08, yi, f"{comp.loc[m, 'params_M']:.1f} M", va="center", fontsize=5.5)
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
    ax.xaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500]))
    ax.xaxis.set_major_formatter(FixedFormatter(["20", "50", "100", "200", "500"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(15, 1500)
    ax.set_yticks(y, [""] * len(y))
    ax.set_xlabel("CPU latency per image (ms, log)")
    ax.grid(axis="y", visible=False)
    panel(ax, "c", "Cost (label = parameters)")
    fig.tight_layout(w_pad=1.2)
    S.save(fig, OUT / "fig_results")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. copies / leakage
def fig_leak():
    lt = pd.read_csv(R / "leakfree" / "old_split_invariant_leak.csv")
    cl = pd.read_csv(R / "leakfree" / "test_accuracy_by_class.csv").set_index("label")
    gp = pd.read_csv(R / "leakfree" / "groups_per_class.csv").set_index("label")
    fig, axes = plt.subplots(1, 3, figsize=(S.DOUBLE_COL, 2.7), gridspec_kw={"width_ratios": [1, 1.05, 0.8]})

    ax = axes[0]
    order = [c for c in CLASSES if c in gp.index]
    y = np.arange(len(order))[::-1]
    ax.barh(y, gp.loc[order, "images"], color="#d9d9d9", height=0.7, label="Images")
    ax.barh(y, gp.loc[order, "objects"], color=BLUE, height=0.7, label="Distinct objects (lower bound)")
    ax.set_yticks(y, [disp(c) for c in order])
    ax.set_xlabel("Count")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.3, -0.18), fontsize=6)
    panel(ax, "a", "Images vs distinct objects")

    ax = axes[1]
    cls = ["Bean_Halo_Blight", "Bean_Healthy", "Bean_No_Disease", "Bacterial_Pathogen"]
    cols = [VERM, BLUE, GREEN, PINK]
    for c, col in zip(cls, cols):
        d = lt[lt.label == c].sort_values("threshold")
        ax.plot(d.threshold, 100 * d.test_with_twin_in_train_or_val / d.test_images, "o-", color=col, ms=3, lw=1.2)
        yv = 100 * d.test_with_twin_in_train_or_val.iloc[-1] / d.test_images.iloc[-1]
        ax.annotate(disp(c).replace("Bean ", ""), (10, yv), textcoords="offset points",
                    xytext=(4, {"Bean_Healthy": 4, "Bacterial_Pathogen": -4}.get(c, 0)), fontsize=6, va="center")
    other = lt[~lt.label.isin(cls)].groupby("threshold")[["test_with_twin_in_train_or_val", "test_images"]].sum()
    ax.plot(other.index, 100 * other.iloc[:, 0] / other.iloc[:, 1], "o--", color=GREY, ms=3, lw=1)
    ax.annotate("6 other classes", (other.index[-1], 100 * other.iloc[-1, 0] / other.iloc[-1, 1]),
                textcoords="offset points", xytext=(4, 0), fontsize=6, va="center", color=GREY)
    ax.axvline(4, color="black", lw=0.6, ls=":")
    ax.text(4.1, 3, "used", fontsize=6, va="bottom")
    ax.set_xticks([4, 6, 8, 10])
    ax.set_xlim(3.5, 12.8)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Invariant hash distance (bits)")
    ax.set_ylabel("Test images with a repeat\nin train/val (%)")
    panel(ax, "b", "Repeats across the split (direct pairs)")

    ax = axes[2]
    order2 = [c for c in CLASSES if c in cl.index]
    y = np.arange(len(order2))[::-1]
    for yi, c in zip(y, order2):
        ax.plot(cl.loc[c, "full"], yi + 0.18, "o", color=BLUE, ms=3.5)
        ax.plot(cl.loc[c, "leak_free"], yi, "D", color=ORANGE, ms=3.2)
        ax.plot(cl.loc[c, "strict"], yi - 0.18, "|", color=VERM, ms=6, mew=1.2)
        ax.text(100.35, yi, f"{int(cl.loc[c, 'n_full'])}/{int(cl.loc[c, 'n_lf'])}/{int(cl.loc[c, 'n_strict'])}",
                fontsize=5.5, va="center")
    ax.set_yticks(y, [""] * len(y))
    ax.set_xlim(94.5, 100.2)
    ax.set_xlabel("Accuracy, 30 runs pooled (%)")
    ax.plot([], [], "o", color=BLUE, label="Full")
    ax.plot([], [], "D", color=ORANGE, label="Leak-free")
    ax.plot([], [], "|", color=VERM, mew=1.2, label="DINOv2-strict")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.18), fontsize=6, ncol=3)
    ax.text(100.35, len(order2) - 0.4, "n", fontsize=5.5, fontweight="bold")
    panel(ax, "c", "Per class (n = full/leak-free/strict)")
    fig.tight_layout(w_pad=0.8)
    S.save(fig, OUT / "fig_copies_leakage")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. shortcut tests
def fig_shortcut():
    st = pd.read_csv(R / "stress" / "stress_summary.csv")
    nb = pd.read_csv(R / "nobg" / "stress_summary.csv")
    var = ["original", "fg_white", "fg_grey", "border_only", "bg_only"]
    vlab = ["Original", "Plant on white", "Plant on grey", "Border only", "Background only"]
    rows, ylab = [], []
    for m in ORDER:
        d = st[st.model == m].set_index("variant")["accuracy_mean"] * 100
        rows.append([d.get(v, np.nan) for v in var]); ylab.append(NAME[m])
    for m in ["vgg16", "mobilenetv3_large", "custom_cnn"]:
        d = nb[nb.model == m].set_index("variant")["accuracy_mean"] * 100
        rows.append([d.get(v, np.nan) for v in var]); ylab.append(NAME[m] + " (bg-free)")
    a = np.array(rows)
    fig, ax = plt.subplots(figsize=(S.SINGLE_COL * 1.35, 3.2))
    im = ax.imshow(a, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            ax.text(j, i, f"{a[i, j]:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if a[i, j] > 60 else "black")
    ax.set_xticks(range(len(var)), vlab, rotation=30, ha="right")
    ax.set_yticks(range(len(ylab)), ylab)
    ax.axhline(len(ORDER) - 0.5, color="white", lw=2)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Test accuracy (%)")
    ax.set_title("Shortcut tests (chance = 10%); bottom: background-free retrain", fontsize=7)
    fig.tight_layout()
    S.save(fig, OUT / "fig_shortcut")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. robustness
def fig_robust():
    st = pd.read_csv(R / "stress" / "stress_summary.csv")
    fams = [("noise", [0, 5, 10, 20, 40], "Gaussian noise σ"), ("blur", [0, 1, 2, 4, 8], "Gaussian blur σ (px)"),
            ("bright_down", [1, 0.8, 0.6, 0.4], "Brightness × (darker)"), ("bright_up", [1, 1.2, 1.4, 1.6], "Brightness × (brighter)"),
            ("contrast", [1, 0.8, 0.6, 0.4], "Contrast ×"), ("jpeg", [100, 50, 20, 10], "JPEG quality")]
    fig, axes = plt.subplots(1, 6, figsize=(S.DOUBLE_COL, 1.9), sharey=True)
    for ax, (f, levels, xl) in zip(axes, fams):
        def acc(m, lv):
            if lv in (0, 1, 100):
                v = "original"
            else:
                v = f"{f}_{lv:g}"
            r = st[(st.model == m) & (st.variant == v)]
            return float(r.accuracy_mean.iloc[0]) * 100 if len(r) else np.nan
        pre = np.array([[acc(m, lv) for lv in levels] for m in ORDER if m != "custom_cnn"])
        x = np.arange(len(levels))
        ax.fill_between(x, pre.min(0), pre.max(0), color=BLUE, alpha=0.18, lw=0)
        ax.plot(x, np.median(pre, 0), color=BLUE, lw=1.5)
        ax.plot(x, [acc("custom_cnn", lv) for lv in levels], color=ORANGE, lw=1.5, marker="o", ms=2.5)
        ax.plot(x, [acc("dinov2_small", lv) for lv in levels], color=GREEN, lw=1, ls="--")
        ax.set_xticks(x, [f"{lv:g}" for lv in levels])
        ax.set_xlabel(xl, fontsize=6)
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("Test accuracy (%)")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig.legend(handles=[Patch(color=BLUE, alpha=0.25, label="Pretrained models: range"),
                        Line2D([], [], color=BLUE, lw=1.5, label="Pretrained: median"),
                        Line2D([], [], color=GREEN, lw=1, ls="--", label="DINOv2 ViT-S/14"),
                        Line2D([], [], color=ORANGE, lw=1.5, marker="o", ms=2.5, label="Custom CNN")],
               loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.08), fontsize=6)
    fig.tight_layout(w_pad=0.4)
    S.save(fig, OUT / "fig_robustness")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. external test
def fig_external():
    g = pd.read_csv(R / "external" / "external_runs.csv")
    b = pd.read_csv(R / "external_bean" / "external_runs.csv")
    g["condition"] = "raw"
    d = pd.concat([g, b], ignore_index=True)
    d = d[d.training == "original"]
    sets = [("hasan2024", "raw", "Bottle gourd\nHasan 2024"), ("bg8", "raw", "Bottle gourd\nBG-8"),
            ("ewu2024", "raw", "Hyacinth bean\nEWU 2024"), ("ewu2024", "plant_on_white", "Hyacinth bean, EWU\nplant on white"),
            ("sirajganj2025", "raw", "Hyacinth bean\nSirajganj 2025"), ("sirajganj2025", "plant_on_white", "Hyacinth bean, Sirajganj\nplant on white")]
    fig, axes = plt.subplots(1, len(sets), figsize=(S.DOUBLE_COL, 2.7), sharey=True)
    y = np.arange(len(ORDER))[::-1]
    for ax, (s, cnd, title) in zip(axes, sets):
        q = d[(d.set == s) & (d.condition == cnd)]
        for yi, m in zip(y, ORDER):
            r = q[q.model == m]
            ax.plot(r.accuracy_group_weighted * 100, [yi] * len(r), "o", ms=2.5, color=BLUE, alpha=0.6, mec="none")
            ax.plot(r.accuracy_group_weighted.mean() * 100, yi, "|", ms=7, mew=1.4, color="black")
            if "accuracy_same_crop" in r and r.accuracy_same_crop.notna().any() and s in ("hasan2024", "bg8"):
                ax.plot(r.accuracy_same_crop.mean() * 100, yi, "D", ms=2.8, color=ORANGE)
        ax.axvline(50, color=GREY, lw=0.6, ls=":")
        ax.set_xlim(0, 100)
        ax.set_title(title, fontsize=6.5)
        ax.set_xlabel("Accuracy (%)", fontsize=6.5)
    axes[0].set_yticks(y, LABELS)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], ls="", marker="o", color=BLUE, ms=3, label="Seed (group-weighted)"),
                        Line2D([], [], ls="", marker="|", color="black", ms=7, mew=1.4, label="Mean"),
                        Line2D([], [], ls="", marker="D", color=ORANGE, ms=3, label="Crop known (5 classes)")],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06), fontsize=6)
    fig.tight_layout(w_pad=0.3)
    S.save(fig, OUT / "fig_external")
    plt.close(fig)


def fig_where():
    w = pd.read_csv(R / "external" / "external_where_predictions_go.csv")
    b = [pd.read_csv(R / "external_bean" / f"external_where_predictions_go_{c}.csv").assign(cond=c)
         for c in ("raw", "plant_on_white")]
    w["cond"] = "raw"
    w = pd.concat([w] + b, ignore_index=True)
    w["row"] = w["set"].map({"hasan2024": "Hasan", "bg8": "BG-8", "ewu2024": "EWU", "sirajganj2025": "Sirajganj",
                             "ibean_healthy": "iBean"}) + ": " + w["label"].map(disp) + np.where(w.cond == "plant_on_white", " (on white)", "")
    w = w[w["set"] != "ibean_healthy"]
    cls = [c for c in CLASSES if c in w.columns]
    col = {"Bacterial_Pathogen": "#CC79A7", "Bean_Halo_Blight": "#D55E00", "Bean_Healthy": "#009E73", "Bean_No_Disease": "#56B4E9",
           "Bean_Yellow_Mosaic": "#F0E442", "Gourd_Blossom_Rot": "#000000", "Gourd_Downy_Mildew": "#0072B2",
           "Gourd_Gray_Mold": "#8c8c8c", "Gourd_Healthy": "#bdbdbd", "Gourd_Healthy_Leaf": "#E69F00"}
    fig, ax = plt.subplots(figsize=(S.DOUBLE_COL, 2.6))
    y = np.arange(len(w))[::-1]
    left = np.zeros(len(w))
    for c in cls:
        v = w[c].fillna(0).to_numpy()
        ax.barh(y, v, left=left, color=col[c], edgecolor="white", linewidth=0.5, height=0.75, label=disp(c))
        left += v
    ax.set_yticks(y, w["row"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of predictions, 10 models × 3 seeds (%)")
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, 1.25), fontsize=6)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    S.save(fig, OUT / "fig_external_where")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. few-shot
def fig_adapt():
    r = pd.read_csv(R / "adapt" / "adapt_runs.csv")
    models = [("convnext_tiny", BLUE), ("swin_tiny", GREEN), ("mobilenetv3_large", ORANGE)]
    panels = [("bg8", "query_accuracy_group_weighted", "Adapt on BG-8\ntest on unseen BG-8 groups"),
              ("bg8", "other_source_accuracy_group_weighted", "Adapt on BG-8\ntest on Hasan"),
              ("hasan2024", "other_source_accuracy_group_weighted", "Adapt on Hasan\ntest on BG-8"),
              ("hasan2024", "query_accuracy_group_weighted", "Adapt on Hasan, test on Hasan\n(one session per class)")]
    fig, axes = plt.subplots(1, 4, figsize=(S.DOUBLE_COL, 2.1), sharey=True)
    for ax, (src, col, title) in zip(axes, panels):
        for m, c in models:
            q = r[(r.model == m) & (r.scored_source == src)]
            k0 = q[q.adapted_on == "none"][col].mean() * 100
            ad = q[q.adapted_on == src].groupby("k")[col].agg(["mean", "std"]) * 100
            ks = [0] + list(ad.index)
            ax.errorbar(range(len(ks)), [k0] + list(ad["mean"]), yerr=[0] + list(ad["std"].fillna(0)),
                        color=c, marker="o", ms=2.5, lw=1.2, capsize=1.5, label=NAME[m])
            oo = q[q.adapted_on == "ours-only"][col].mean() * 100
            ax.plot(0, oo, "x", color=c, ms=4)
        ax.set_xticks(range(4), ["0", "5", "10", "20"])
        ax.set_xlabel("Labelled images per class (k)", fontsize=6.5)
        ax.set_title(title, fontsize=6.5)
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("Accuracy (%), group-weighted")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker="o", ms=2.5, lw=1.2, label=NAME[m]) for m, c in models]
    h.append(Line2D([], [], color="black", marker="x", ls="", ms=4, label="Control: same steps, our data only"))
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.1), fontsize=6)
    fig.tight_layout(w_pad=0.4)
    S.save(fig, OUT / "fig_fewshot")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. XAI quantitative
def fig_xai():
    e = pd.read_csv(R / "gradcam" / "energy_ratio.csv")
    f = pd.read_csv(R / "gradcam" / "faithfulness_deletion.csv")
    e["row"] = e.Model + np.where(e.training == "background-free", " (bg-free)", "")
    f["row"] = f.Model + np.where(f.training == "background-free", " (bg-free)", "")
    order = [NAME[m] for m in ORDER] + [NAME[m] + " (bg-free)" for m in ["vgg16", "mobilenetv3_large", "custom_cnn"]]
    e, f = e.set_index("row").loc[order], f.set_index("row").loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE_COL, 2.7), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, df, cols, xl, ref in [
        (axes[0], e, ["gradcam_ratio_median", "layercam_ratio_median", "scorecam_ratio_median"], "Energy on plant / plant area (median)", 1.0),
        (axes[1], f, ["deletion_gradcam", "deletion_layercam", "deletion_scorecam"], "Deletion AUC (lower = more faithful)", None)]:
        for c, col, mk in zip(cols, [BLUE, ORANGE, GREEN], ["o", "D", "s"]):
            ax.plot(df[c], y, mk, color=col, ms=3, ls="", label=c.split("_")[1 if c.startswith("deletion") else 0].replace("gradcam", "Grad-CAM").replace("layercam", "LayerCAM").replace("scorecam", "Score-CAM"))
        if ref:
            ax.axvline(ref, color=GREY, lw=0.6, ls=":")
        else:
            ax.plot(df["deletion_random"], y, "|", color="black", ms=6, mew=1.2, ls="", label="Random")
        ax.set_xlabel(xl)
    axes[0].set_yticks(y, order)
    axes[0].legend(frameon=False, fontsize=6, loc="lower right")
    axes[1].legend(frameon=False, fontsize=6, loc="lower right")
    panel(axes[0], "a", "Attribution on the plant"); panel(axes[1], "b", "Deletion faithfulness")
    fig.tight_layout(w_pad=0.6)
    S.save(fig, OUT / "fig_xai_metrics")
    plt.close(fig)


# --------------------------------------------------------------------------- Supplement: iBean
def fig_ibean():
    r = pd.read_csv(R / "benchmark" / "benchmark_runs.csv")
    fig, ax = plt.subplots(figsize=(S.DOUBLE_COL, 3.4))
    y = np.arange(len(ORDER))[::-1]
    for sch, col, dy in [("official", BLUE, 0.12), ("grouped", ORANGE, -0.12)]:
        q = r[r.scheme == sch]
        for yi, m in zip(y, ORDER):
            v = q[q.model == m].test_accuracy * (100 if q.test_accuracy.max() <= 1 else 1)
            ax.plot(v, [yi + dy] * len(v), "o", color=col, ms=4, alpha=0.7, mec="none")
            ax.plot(v.mean(), yi + dy, "|", color=col, ms=9, mew=1.6)
        ax.plot([], [], "o", color=col, ms=3, label=f"{sch.capitalize()} split")
    ax.set_yticks(y, LABELS)
    ax.set_xlabel("iBean test accuracy (%)")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    S.save(fig, OUT / "figS_ibean")
    plt.close(fig)


def fig_workflow():
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(S.DOUBLE_COL, 2.3))
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")

    def box(x, y, w, h, title, body, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=col + "22", ec=col, lw=0.9))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=6.5, fontweight="bold")
        ax.text(x + w / 2, y + h - 5.2, body, ha="center", va="top", fontsize=5.4, linespacing=1.25)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black", mutation_scale=7))

    box(0.5, 4, 15, 32, "Data", "4,154 photos (4,122 kept)\n10 classes: hyacinth bean\n(Lablab purpureus), bottle gourd; leaf, pod, fruit\n\nauthors' phone photos\n+ public dataset (PNG)", BLUE)
    box(19, 4, 18, 32, "Audit", "exact / near duplicates\nrotated, flipped, rescaled\ncopies (invariant hash)\nburst shots \u2192 groups\nmetadata and background\nconfound tests\nstandardise format\ngrouped 70/15/15 split", ORANGE)
    box(40.5, 4, 15, 32, "Training", "9 pretrained models\n+ 1 custom CNN\n3 seeds each\nclass-weighted loss\ntwo-stage fine-tuning\nmacro-F1 selection\n\n+ background-free\nretrain (3 models)", GREEN)
    box(59, 21, 40.5, 15, "In-dataset evaluation", "held-out test (full and leak-free), bootstrap CI, McNemar\ngrouped 5-fold CV, shortcut and robustness tests\nGrad-CAM / LayerCAM / Score-CAM with faithfulness", VERM)
    box(59, 4, 40.5, 14.5, "Out-of-dataset evaluation", "4 public sets from other groups, no retraining\n(bottle gourd: Hasan, BG-8; hyacinth bean: EWU, Sirajganj)\nfew-shot adaptation (k = 5/10/20) | iBean benchmark", PINK)
    arrow(16.3, 20, 18.6, 20); arrow(37.8, 20, 40.1, 20); arrow(56.3, 25, 58.6, 28); arrow(56.3, 15, 58.6, 11)
    fig.tight_layout(pad=0.2)
    S.save(fig, OUT / "fig_workflow")
    plt.close(fig)


def main():
    for f in [fig_workflow, fig_results, fig_leak, fig_shortcut, fig_robust, fig_external, fig_where, fig_adapt, fig_xai, fig_ibean]:
        f()
        print("ok", f.__name__)


if __name__ == "__main__":
    main()
