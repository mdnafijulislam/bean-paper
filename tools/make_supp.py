"""Draft of every remaining paper figure (main + supplementary) from committed results.

    python tools/make_supp.py           # writes figures/fig_*.{pdf,png} and figures/figS*_*.{pdf,png}

Works offline from data/results (no GPU, no photos). Panels that need the full-resolution photos
(notebook 13) use the small audit contact sheets as a stand-in and say so on the panel.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from sklearn.metrics import auc, precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from beanpaper import plot_style as S  # noqa: E402
from beanpaper.config import CLASSES, PLANT_PART  # noqa: E402
from make_figures import LABELS, NAME, ORDER, disp, panel  # noqa: E402

R = ROOT / "data" / "results"
A = ROOT / "data" / "audit"
M = R / "main"
OUT = ROOT / "figures"
S.apply()
BLUE, ORANGE, GREEN, VERM, PINK, SKY = S.OKABE_ITO[:6]
GREY = "#8c8c8c"
# same look as the main figures (tools/make_main.py)
import make_main as MM  # noqa: E402
from cycler import cycler  # noqa: E402
SHADE = dict(zip(ORDER, ["#0072B2", "#56B4E9", "#00664A", "#009E73", "#4CC3A0", "#93DCC4", "#D55E00",
                         "#8E44AD", "#C39BD3", "#E69F00"]))
plt.rcParams["axes.prop_cycle"] = cycler(color=[SHADE[m] for m in ORDER])
SEEDS = ["seed42", "seed123", "seed2025"]
ABBR = MM.ABBR
AB = [ABBR[c] for c in CLASSES]
# two colour families: bean = blues/greens, gourd = oranges/reds
CLS_COL = MM.CLS_COL
SEQ = MM.BLUES
DRAFT = dict(fontsize=6, color=VERM, style="italic")


def preds(m, seed="seed42"):
    return pd.read_csv(M / m / seed / "predictions_test.csv.gz")


def conf(m, seed):
    c = pd.read_csv(M / m / seed / "confusion_test.csv", index_col=0)
    return c.reindex(index=CLASSES, columns=CLASSES).values


def heat(ax, mat, fmt="{:.0f}", vmax=None, cmap=SEQ, xt=AB, yt=AB, rot=90, thr=0.6):
    vmax = vmax or np.nanmax(mat)
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isfinite(v) and v != 0:
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=5,
                        color="white" if v > thr * vmax else "black")
    ax.set_xticks(range(len(xt)), xt, rotation=rot, fontsize=5.5)
    ax.set_yticks(range(len(yt)), yt, fontsize=5.5)
    ax.grid(False)


def class_key(fig, y=0.0):
    fig.text(0.5, y, "   ".join(f"{ABBR[c]} = {disp(c)} ({PLANT_PART[c].lower()})" for c in CLASSES[:5]) + "\n" +
             "   ".join(f"{ABBR[c]} = {disp(c)} ({PLANT_PART[c].lower()})" for c in CLASSES[5:]),
             ha="center", va="top", fontsize=5.5, color="#444")


# =========================================================================== MAIN
def fig_dataset():
    """Fig. 2: example photos per class + images per class by source and split."""
    man = pd.read_csv(A / "split_manifest.csv")
    fig = plt.figure(figsize=(S.DOUBLE_COL, 5.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=0.35)
    top = gs[0].subgridspec(2, 15, wspace=0.05, hspace=0.45)
    sheets = Path("/tmp/a5/class_sheets")
    for k, c in enumerate(CLASSES):
        r, col = divmod(k, 5)
        f = sheets / f"{c}.png"
        for t in range(3):
            ax = fig.add_subplot(top[r, col * 3 + t]); ax.axis("off")
            if f.exists():
                im = np.asarray(Image.open(f).convert("RGB"))
                tile = im[(t * 2) * 96:(t * 2) * 96 + 86, (t * 3 + 1) * 96:(t * 3 + 1) * 96 + 96]
                ax.imshow(tile)
            if t == 1:
                ax.set_title(f"{disp(c).replace('_', ' ')}\n{PLANT_PART[c].lower()}, n = {(man.label == c).sum()}",
                             fontsize=5.5, color=CLS_COL[c])
    fig.text(0.02, 0.985, r"$\bf{a}$   Example photos (3 per class)", fontsize=7, va="top")
    fig.text(0.98, 0.985, "DRAFT thumbnails from audit sheets; final 900 px photos from notebook 13", ha="right",
             va="top", **DRAFT)
    sub = gs[1].subgridspec(1, 2, wspace=0.35, width_ratios=[1.3, 1])
    ax = fig.add_subplot(sub[0])
    tab = man.groupby(["label", "source_guess"]).size().unstack(fill_value=0).reindex(CLASSES)
    left = np.zeros(len(CLASSES))
    for s in ["authors_phone", "public_[37]"]:
        v = tab.get(s, pd.Series(0, index=CLASSES)).values
        ax.barh(range(len(CLASSES)), v, left=left, color=S.SOURCE_COLORS[s], label=S.SOURCE_LABELS[s],
                edgecolor="white", linewidth=0.6)
        left += v
    for i, t in enumerate(left):
        ax.text(t + 10, i, f"{int(t)}", va="center", fontsize=5.5)
    ax.set_yticks(range(len(CLASSES)), [disp(c) for c in CLASSES], fontsize=6)
    ax.invert_yaxis(); ax.set_xlabel("Images kept"); ax.legend(frameon=False, loc="lower right")
    panel(ax, "b", "Images per class by source")
    ax = fig.add_subplot(sub[1])
    sp = man.groupby(["label", "split"]).size().unstack().reindex(CLASSES)[["train", "val", "test"]]
    frac = sp.div(sp.sum(1), axis=0) * 100
    left = np.zeros(len(CLASSES))
    for s in ["train", "val", "test"]:
        ax.barh(range(len(CLASSES)), frac[s], left=left, color=S.SPLIT_COLORS[s], label=s, edgecolor="white",
                linewidth=0.6)
        for i, (l, v, n) in enumerate(zip(left, frac[s], sp[s])):
            ax.text(l + v / 2, i, str(n), ha="center", va="center", fontsize=5, color="white")
        left += frac[s].values
    ax.set_yticks(range(len(CLASSES)), AB, fontsize=6); ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("% of class (numbers = images)"); ax.legend(frameon=False, ncol=3, loc="upper center",
                                                           bbox_to_anchor=(0.5, -0.18))
    panel(ax, "c", "Grouped 70/15/15 split")
    S.save(fig, OUT / "fig_dataset"); plt.close(fig)


def fig_confusion_perclass():
    """Fig.: confusion matrix of the best model (3 seeds pooled) + per-class F1 of all models."""
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE_COL, 3.2), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.3})
    cm = sum(conf("convnext_tiny", s) for s in SEEDS)
    heat(axs[0], cm, vmax=cm.max())
    axs[0].set_xlabel("Predicted"); axs[0].set_ylabel("True")
    panel(axs[0], "a", "ConvNeXt-T, test set, 3 seeds pooled (n = 1,770)")
    f1 = np.array([[np.mean([pd.read_csv(M / m / s / "per_class_test.csv").set_index("class").loc[c, "f1"]
                             for s in SEEDS]) * 100 for c in CLASSES] for m in ORDER])
    heat(axs[1], f1, fmt="{:.1f}", vmax=100, cmap=LinearSegmentedColormap.from_list("f", ["#fdd49e", "#ffffff", "#c6dbef", "#2171b5"]),
         xt=AB, yt=LABELS, thr=2)
    axs[1].images[0].set_clim(95, 100)
    panel(axs[1], "b", "Per-class F1 (%), mean of 3 seeds")
    class_key(fig, -0.1)
    S.save(fig, OUT / "fig_confusion_perclass"); plt.close(fig)


def fig_xai_maps():
    """Fig.: LayerCAM maps for all models (image panel made by notebook 07)."""
    im = Image.open(R / "gradcam" / "fig_layercam_all_models.png").convert("RGB")
    fig, ax = plt.subplots(figsize=(S.DOUBLE_COL, S.DOUBLE_COL * im.height / im.width))
    ax.imshow(im); ax.axis("off")
    S.save(fig, OUT / "fig_xai_maps"); plt.close(fig)


# =========================================================================== SUPPLEMENT
def figS_quality():
    q = pd.read_csv(A / "quality_by_class_source.csv")
    cols = [("noise_sigma", "Noise σ (grey levels)"), ("blur_lapvar", "Sharpness (Laplacian var.)"),
            ("brightness", "Brightness (0–255)"), ("contrast", "Contrast (RMS)"), ("fg_frac", "Plant area fraction")]
    fig, axs = plt.subplots(1, 5, figsize=(S.DOUBLE_COL, 2.6), sharey=True, gridspec_kw={"wspace": 0.15})
    q["row"] = q.label.map(ABBR) + np.where(q.source_guess == "authors_phone", " (phone)", " (public)")
    q = q.sort_values(["label", "source_guess"]).reset_index(drop=True)
    for k, (ax, (c, t)) in enumerate(zip(axs, cols)):
        med = q[c].str.extract(r"^([\d.]+)").astype(float)[0]
        lo = q[c].str.extract(r"\[([\d.]+)-")[0].astype(float)
        hi = q[c].str.extract(r"-([\d.]+)\]")[0].astype(float)
        col = q.source_guess.map(S.SOURCE_COLORS)
        ax.hlines(range(len(q)), lo, hi, color=col, lw=1.5)
        ax.scatter(med, range(len(q)), c=col, s=10, zorder=3)
        ax.set_title(t, fontsize=6.5); panel(ax, "abcde"[k]) if False else None
    axs[0].set_yticks(range(len(q)), q.row, fontsize=5.5); axs[0].invert_yaxis()
    fig.suptitle("Image-quality statistics per class and source: median and IQR (standardised images)", fontsize=7, y=1.02)
    S.save(fig, OUT / "figS_quality"); plt.close(fig)


def figS_image(src, stem, title, note=""):
    if not Path(src).exists():
        return
    im = Image.open(src).convert("RGB")
    h = min(S.DOUBLE_COL * im.height / im.width, 9)
    fig, ax = plt.subplots(figsize=(S.DOUBLE_COL, h))
    ax.imshow(im); ax.axis("off"); ax.set_title(title, fontsize=7, loc="left")
    if note:
        ax.text(1, 1.01, note, transform=ax.transAxes, ha="right", **DRAFT)
    S.save(fig, OUT / stem); plt.close(fig)


def figS_curves():
    fig, axs = plt.subplots(2, 5, figsize=(S.DOUBLE_COL, 3.6), sharey=True, gridspec_kw={"hspace": 0.55, "wspace": 0.1})
    for ax, m in zip(axs.flat, ORDER):
        for k, s in enumerate(SEEDS):
            h = pd.read_csv(M / m / s / "history.csv").reset_index(drop=True)
            x = np.arange(1, len(h) + 1)
            ax.plot(x, h.train_acc * 100, color=BLUE, lw=0.8, alpha=0.9 if k == 0 else 0.35, label="train" if k == 0 else None)
            ax.plot(x, h.val_acc * 100, color=ORANGE, lw=0.8, alpha=0.9 if k == 0 else 0.35, label="validation" if k == 0 else None)
            n1 = (h.stage == "stage1").sum()
            if k == 0 and 0 < n1 < len(h):
                ax.axvline(n1 + 0.5, color=GREY, lw=0.5, ls="--")
        ax.set_title(NAME[m], fontsize=6.5); ax.set_ylim(40, 101)
    axs[0, 0].legend(frameon=False, fontsize=5.5, loc="lower right")
    for ax in axs[1]:
        ax.set_xlabel("Epoch")
    for ax in axs[:, 0]:
        ax.set_ylabel("Accuracy (%)")
    fig.suptitle("Training curves (seed 42 solid, seeds 123/2025 faint); dashed line = end of frozen-backbone stage",
                 fontsize=7, y=1.0)
    S.save(fig, OUT / "figS_training_curves"); plt.close(fig)
    # loss
    fig, axs = plt.subplots(2, 5, figsize=(S.DOUBLE_COL, 3.6), sharey=True, gridspec_kw={"hspace": 0.55, "wspace": 0.1})
    for ax, m in zip(axs.flat, ORDER):
        h = pd.read_csv(M / m / "seed42" / "history.csv")
        x = np.arange(1, len(h) + 1)
        ax.plot(x, h.train_loss, color=BLUE, lw=0.8, label="train"); ax.plot(x, h.val_loss, color=ORANGE, lw=0.8, label="validation")
        ax.set_title(NAME[m], fontsize=6.5)
    axs[0, 0].legend(frameon=False, fontsize=5.5)
    for ax in axs[1]:
        ax.set_xlabel("Epoch")
    fig.suptitle("Loss curves (seed 42; label smoothing 0.1 keeps the loss above 0)", fontsize=7, y=1.0)
    S.save(fig, OUT / "figS_loss_curves"); plt.close(fig)


def figS_confusions():
    fig, axs = plt.subplots(4, 3, figsize=(S.DOUBLE_COL, 9.0), gridspec_kw={"hspace": 0.5, "wspace": 0.3})
    for ax, m in zip(axs.flat, ORDER):
        cm = sum(conf(m, s) for s in SEEDS)
        heat(ax, cm, vmax=cm.max())
        err = int(cm.sum() - np.trace(cm))
        ax.set_title(f"{NAME[m]}: {err} errors / {int(cm.sum())}", fontsize=6.5)
    for ax in axs.flat[len(ORDER):]:
        ax.axis("off")
    class_key(fig, 0.06)
    fig.suptitle("Test confusion matrices, 3 seeds pooled (rows = true, columns = predicted)", fontsize=7, y=0.95)
    S.save(fig, OUT / "figS_confusion_all"); plt.close(fig)


def figS_roc_pr():
    fig, axs = plt.subplots(1, 3, figsize=(S.DOUBLE_COL, 2.4), gridspec_kw={"wspace": 0.35})
    rows = []
    for m in ORDER:
        p = pd.concat([preds(m, s) for s in SEEDS])
        P = p[[f"p_{c}" for c in CLASSES]].values
        Y = np.eye(len(CLASSES))[p.y.values]
        fpr, tpr, _ = roc_curve(Y.ravel(), P.ravel())
        pr, rc, _ = precision_recall_curve(Y.ravel(), P.ravel())
        rows.append((m, auc(fpr, tpr), auc(rc, pr)))
        axs[0].plot(fpr, tpr, lw=0.8, label=NAME[m]); axs[1].plot(rc, pr, lw=0.8)
    axs[0].set_xscale("log"); axs[0].set_xlim(1e-4, 1); axs[0].set_xlabel("False positive rate (log)")
    axs[0].set_ylabel("True positive rate"); panel(axs[0], "a", "ROC, micro-average")
    axs[1].set_xlabel("Recall"); axs[1].set_ylabel("Precision"); axs[1].set_ylim(0.9, 1.002); panel(axs[1], "b", "Precision–recall, micro")
    axs[0].legend(frameon=False, fontsize=4.8, loc="lower right")
    # per-class ROC for the hardest model by errors (Custom CNN)
    p = pd.concat([preds("custom_cnn", s) for s in SEEDS])
    for c in CLASSES:
        yc = (p.label == c).values.astype(int)
        f, t, _ = roc_curve(yc, p[f"p_{c}"])
        axs[2].plot(f, t, lw=0.8, color=CLS_COL[c], label=f"{ABBR[c]} {auc(f, t):.4f}")
    axs[2].set_xscale("log"); axs[2].set_xlim(1e-4, 1); axs[2].set_xlabel("False positive rate (log)")
    axs[2].legend(frameon=False, fontsize=4.8, loc="lower right"); panel(axs[2], "c", "Per class, Custom CNN")
    S.save(fig, OUT / "figS_roc_pr"); plt.close(fig)
    pd.DataFrame(rows, columns=["model", "micro_roc_auc", "micro_pr_auc"]).to_csv(OUT / "tables" / "roc_pr_auc.csv", index=False)


def figS_reliability():
    fig, axs = plt.subplots(2, 5, figsize=(S.DOUBLE_COL, 3.5), sharex=True, sharey=True, gridspec_kw={"hspace": 0.5, "wspace": 0.1})
    bins = np.linspace(0, 1, 16)
    for ax, m in zip(axs.flat, ORDER):
        p = pd.concat([preds(m, s) for s in SEEDS])
        b = np.clip(np.digitize(p.confidence, bins) - 1, 0, 14)
        g = p.assign(b=b).groupby("b").agg(conf=("confidence", "mean"), acc=("correct", "mean"), n=("correct", "size"))
        ece = (g.n * (g.acc - g.conf).abs()).sum() / g.n.sum()
        ax.plot([0, 1], [0, 1], color=GREY, lw=0.5, ls="--")
        ax.bar(bins[g.index] + 1 / 30, g.acc, width=1 / 15 * 0.9, color=BLUE, alpha=0.8)
        ax.plot(g.conf, g.acc, "o", ms=2, color=ORANGE)
        ax.set_title(f"{NAME[m]}\nECE = {ece * 100:.1f}%", fontsize=6)
    for ax in axs[1]:
        ax.set_xlabel("Confidence")
    for ax in axs[:, 0]:
        ax.set_ylabel("Accuracy")
    fig.suptitle("Reliability diagrams (15 bins, test, 3 seeds). Models are under-confident: label smoothing 0.1 caps confidence",
                 fontsize=7, y=1.02)
    S.save(fig, OUT / "figS_reliability"); plt.close(fig)


def figS_tsne():
    t = pd.read_csv(M / "tsne_test_seed42.csv.gz")
    fig, axs = plt.subplots(2, 5, figsize=(S.DOUBLE_COL, 3.4), gridspec_kw={"hspace": 0.3, "wspace": 0.05})
    for ax, m in zip(axs.flat, ORDER):
        d = t[t.model == m]
        for c in CLASSES:
            e = d[d.label == c]
            ax.scatter(e.x, e.y, s=1.2, color=CLS_COL[c], label=ABBR[c], linewidths=0)
        ax.set_title(NAME[m], fontsize=6.5); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    axs[0, 0].figure.legend(*axs[0, 0].get_legend_handles_labels(), ncol=10, frameon=False, fontsize=5.5,
                            loc="lower center", bbox_to_anchor=(0.5, -0.02), markerscale=4)
    fig.suptitle("t-SNE of penultimate-layer features, test set (seed 42); bean classes blue/green, gourd orange/red",
                 fontsize=7, y=0.99)
    S.save(fig, OUT / "figS_tsne"); plt.close(fig)


def figS_stats():
    # all 45 pairs: exact McNemar on the majority vote of the 3 seeds, Holm-corrected
    from scipy.stats import binomtest
    ok = {}
    for m in ORDER:
        ps = [preds(m, s).set_index("image_id").pred for s in SEEDS]
        y = preds(m).set_index("image_id").y
        maj = pd.concat(ps, axis=1).mode(axis=1)[0].reindex(y.index)
        ok[m] = (maj == y).values
    n = len(ORDER); P = np.full((n, n), np.nan); D = np.full((n, n), np.nan); rows = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = ok[ORDER[i]], ok[ORDER[j]]
            b01, b10 = int((a & ~b).sum()), int((~a & b).sum())
            p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
            rows.append([ORDER[i], ORDER[j], b01, b10, p])
    t = pd.DataFrame(rows, columns=["a", "b", "a_only_correct", "b_only_correct", "p"]).sort_values("p")
    k = len(t); t["p_holm"] = np.minimum(1, np.maximum.accumulate((k - np.arange(k)) * t.p.values))
    t.to_csv(OUT / "tables" / "mcnemar_all_pairs.csv", index=False)
    for r in t.itertuples():
        i, j = ORDER.index(r.a), ORDER.index(r.b)
        P[i, j] = P[j, i] = r.p_holm
        D[i, j] = r.a_only_correct - r.b_only_correct; D[j, i] = -D[i, j]
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE_COL, 3.0), gridspec_kw={"wspace": 0.6})
    heat(axs[0], P, fmt="{:.2f}", vmax=1, cmap=LinearSegmentedColormap.from_list("p", ["#d94801", "#ffffff"]),
         xt=LABELS, yt=LABELS, thr=2)
    panel(axs[0], "a", "McNemar p (Holm), majority vote of seeds")
    heat(axs[1], D, fmt="{:+.0f}", vmax=max(1, np.nanmax(np.abs(D))),
         cmap=LinearSegmentedColormap.from_list("d", ["#ffffff", "#c6dbef"]), xt=LABELS, yt=LABELS, thr=2)
    panel(axs[1], "b", "Images only row model gets right − only column model")
    S.save(fig, OUT / "figS_mcnemar"); plt.close(fig)


def figS_finetune():
    t = pd.read_csv(R / "table_before_after_finetune.csv").set_index("model")
    ms = [m for m in ORDER if m in t.index]
    fig, ax = plt.subplots(figsize=(S.SINGLE_COL, 2.4))
    y = np.arange(len(ms))
    ax.hlines(y, t.loc[ms, "stage1_macro_f1_mean"] * 100, t.loc[ms, "final_macro_f1_mean"] * 100, color=GREY, lw=1)
    ax.scatter(t.loc[ms, "stage1_macro_f1_mean"] * 100, y, color=ORANGE, s=12, label="frozen backbone (stage 1)", zorder=3)
    ax.scatter(t.loc[ms, "final_macro_f1_mean"] * 100, y, color=BLUE, s=12, label="after fine-tuning", zorder=3)
    ax.set_yticks(y, [NAME[m] for m in ms]); ax.invert_yaxis(); ax.set_xlabel("Validation macro-F1 (%)")
    ax.legend(frameon=False, fontsize=5.5, loc="lower left")
    ax.set_title("Two-stage transfer learning: gain from fine-tuning", fontsize=7, loc="left")
    S.save(fig, OUT / "figS_finetune_gain"); plt.close(fig)


def figS_cv():
    cv = pd.read_csv(R / "cv" / "cv_per_fold_accuracy.csv").set_index("label").reindex(LABELS)
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE_COL, 3.0), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.35})
    heat(axs[0], cv.values, fmt="{:.2f}", vmax=100, cmap=LinearSegmentedColormap.from_list("f", ["#fdd49e", "#ffffff", "#2171b5"]),
         xt=[f"fold {i}" for i in range(5)], yt=LABELS, rot=0, thr=2)
    axs[0].images[0].set_clim(96.5, 100)
    panel(axs[0], "a", "Grouped 5-fold CV, test accuracy (%) per fold")
    cm = 0
    for f in sorted(glob.glob(str(R / "cv" / "per_run" / "fold*" / "custom_cnn" / "confusion_test.csv"))):
        cm = cm + pd.read_csv(f, index_col=0).reindex(index=CLASSES, columns=CLASSES).values
    heat(axs[1], cm, vmax=cm.max())
    panel(axs[1], "b", "Custom CNN (weakest), 5 folds pooled")
    axs[1].set_xlabel("Predicted"); axs[1].set_ylabel("True")
    S.save(fig, OUT / "figS_cv"); plt.close(fig)


def figS_stress_all():
    st = pd.read_csv(R / "stress" / "stress_summary.csv")
    fams = [("blur", [0, 1, 2, 4, 8], "Gaussian blur σ (px)"), ("noise", [0, 5, 10, 20, 40], "Gaussian noise σ"),
            ("jpeg", [100, 50, 20, 10], "JPEG quality"), ("bright_down", [1, 0.8, 0.6, 0.4], "Brightness ×"),
            ("bright_up", [1, 1.2, 1.4, 1.6], "Brightness ×"), ("contrast", [1, 0.8, 0.6, 0.4], "Contrast ×")]
    fig, axs = plt.subplots(2, 3, figsize=(S.DOUBLE_COL, 3.6), sharey=True, gridspec_kw={"hspace": 0.5, "wspace": 0.1})
    for k, (ax, (f, levels, xl)) in enumerate(zip(axs.flat, fams)):
        for m in ORDER:
            d = st[st.model == m].set_index("variant").accuracy_mean
            ys = [d["original"] if lv in (0, 100, 1) else d.get(f"{f}_{lv}", np.nan) for lv in levels]
            ax.plot(range(len(levels)), np.array(ys) * 100, marker="o", ms=2, lw=0.8, label=NAME[m])
        ax.set_xticks(range(len(levels)), [str(l) for l in levels]); ax.set_xlabel(xl)
        panel(ax, "abcdef"[k])
    for ax in axs[:, 0]:
        ax.set_ylabel("Test accuracy (%)")
    axs[0, 0].legend(frameon=False, fontsize=4.8, ncol=2, loc="lower left")
    fig.suptitle("Robustness to image corruptions, every model (mean of 3 seeds; first point = clean)", fontsize=7, y=1.0)
    S.save(fig, OUT / "figS_stress_all"); plt.close(fig)


def figS_nobg():
    ma = pd.read_csv(R / "nobg" / "mask_area_all.csv")
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE_COL, 2.4), gridspec_kw={"wspace": 0.35, "width_ratios": [1.3, 1]})
    data = [ma[ma.label == c].fg_frac.values for c in CLASSES]
    b = axs[0].boxplot(data, vert=False, widths=0.6, patch_artist=True, showfliers=False)
    for p, c in zip(b["boxes"], CLASSES):
        p.set_facecolor(CLS_COL[c]); p.set_alpha(0.7)
    axs[0].set_yticks(range(1, 11), AB); axs[0].invert_yaxis(); axs[0].set_xlabel("Plant mask area (fraction of image)")
    panel(axs[0], "a", "IS-Net plant mask area per class")
    o = pd.read_csv(R / "nobg" / "original_vs_nobg.csv")
    cols = ["original", "fg_white", "fg_grey", "bg_only", "border_only"]
    val = o[cols].apply(lambda s: s.str.extract(r"^([\d.]+)")[0].astype(float))
    x = np.arange(len(cols)); w = 0.13
    for i, r in o.iterrows():
        axs[1].bar(x + (i - 2.5) * w, val.loc[i], w, color=[BLUE, SKY, ORANGE, "#fdd49e", GREEN, "#a1d99b"][i],
                   label=f"{r.label}, {r.training}")
    axs[1].set_xticks(x, ["original", "plant on\nwhite", "plant on\ngrey", "background\nonly", "border\nonly"], fontsize=5.5)
    axs[1].set_ylabel("Test accuracy (%)"); axs[1].legend(frameon=False, fontsize=5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    panel(axs[1], "b", "Original vs background-free training")
    S.save(fig, OUT / "figS_nobg"); plt.close(fig)


def figS_cam_energy():
    e = pd.read_csv(R / "gradcam" / "layercam_energy_per_class.csv", header=[0, 1], index_col=0)
    e = e.drop(index=[i for i in e.index if not isinstance(i, str) or i in ("label",)], errors="ignore")
    e = e.loc[[c for c in CLASSES if c in e.index]]
    area = e.iloc[:, 0].astype(float)
    vals = e.iloc[:, 1:].astype(float)
    ratio = vals.div(area, axis=0)
    fig, ax = plt.subplots(figsize=(S.DOUBLE_COL, 2.8))
    heat(ax, ratio.values.T, fmt="{:.2f}", vmax=3, cmap=LinearSegmentedColormap.from_list("r", ["#fdae6b", "#ffffff", "#2171b5"]),
         xt=[ABBR[c] for c in ratio.index], yt=[f"{a} ({b})" for a, b in ratio.columns], rot=0, thr=2)
    ax.images[0].set_clim(0, 2)
    ax.set_title("LayerCAM energy on plant ÷ plant area, per class (>1 = map concentrates on the plant)", fontsize=7, loc="left")
    S.save(fig, OUT / "figS_cam_energy"); plt.close(fig)


def figS_gap():
    g = pd.read_csv(R / "external_bean" / "gap_sensitivity.csv")
    g = g.groupby(["set", "condition", "model", "gap_s"]).accuracy_group_weighted.mean().reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE_COL, 2.3), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, s in zip(axs, ["ewu2024", "sirajganj2025"]):
        for m in ORDER:
            d = g[(g.set == s) & (g.model == m) & (g.condition == "raw")]
            if len(d):
                ax.plot(d.gap_s, d.accuracy_group_weighted * 100, lw=0.8, marker="o", ms=1.5, label=NAME[m])
        ax.set_xlabel("Burst gap used for grouping (s)"); ax.set_title(f"{s}, raw photos", fontsize=7, loc="left")
    axs[0].set_ylabel("Group-weighted accuracy (%)"); axs[0].legend(frameon=False, fontsize=4.8, ncol=2)
    fig.suptitle("External hyacinth bean test: sensitivity to the burst-grouping gap", fontsize=7, y=1.03)
    S.save(fig, OUT / "figS_gap_sensitivity"); plt.close(fig)


def figS_source():
    b = pd.read_csv(R / "source" / "bean_healthy_by_source_per_model.csv").set_index("model").reindex(ORDER)
    fig, ax = plt.subplots(figsize=(S.SINGLE_COL, 2.5))
    y = np.arange(len(ORDER))[::-1]
    for col, c, mk, lab in [("Mojumdar (PNG)", S.SOURCE_COLORS["public_[37]"], "o", "Mojumdar et al. photos (PNG)"),
                            ("authors (JPG)", S.SOURCE_COLORS["authors_phone"], "D", "authors' phone photos (JPG)")]:
        ax.scatter(b[col], y, marker=mk, s=14, color=c, label=lab, zorder=3)
    ax.set_yticks(y, [NAME[m] for m in ORDER]); ax.set_xlim(93, 100.5)
    ax.set_xlabel("Bean healthy test accuracy (%)")
    ax.legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.4, -0.22), ncol=1)
    ax.set_title("Bean healthy accuracy by photo source", fontsize=7, loc="left")
    S.save(fig, OUT / "figS_source"); plt.close(fig)


def figS_leakfree_class():
    t = pd.read_csv(R / "leakfree" / "test_accuracy_by_class.csv").set_index("label").reindex(CLASSES)
    fig, ax = plt.subplots(figsize=(S.DOUBLE_COL, 2.4))
    x = np.arange(len(CLASSES))
    for k, (c, n, lab, col, mk) in enumerate([("full", "n_full", "full test", "#2C5AA0", "o"), ("leak_free", "n_lf", "leak-free", "#1B9E8F", "D"),
                                              ("strict", "n_strict", "DINOv2-strict", "#8250A8", "s")]):
        ax.scatter(x + (k - 1) * 0.22, t[c], marker=mk, s=16, color=col, label=lab, zorder=3)
        for xi, v, nn in zip(x, t[c], t[n]):
            ax.text(xi + (k - 1) * 0.22, v - 0.35, f"{int(nn)}", ha="center", va="top", fontsize=4.6, color=col)
    ax.set_ylim(93.5, 100.6); ax.set_xticks(x, AB); ax.set_ylabel("Accuracy (%), mean of 30 runs")
    ax.legend(frameon=False, ncol=3, fontsize=6, loc="lower left")
    ax.set_title("Per-class accuracy on the full, leak-free and DINOv2-strict test subsets (numbers = images)", fontsize=7, loc="left")
    S.save(fig, OUT / "figS_leakfree_class"); plt.close(fig)


def figS_group_sheets():
    fig, axs = plt.subplots(2, 5, figsize=(S.DOUBLE_COL, 3.6), gridspec_kw={"hspace": 0.2, "wspace": 0.04})
    for ax, c in zip(axs.flat, CLASSES):
        f = R / "leakfree" / "sheets" / f"{c}.png"
        if f.exists():
            ax.imshow(Image.open(f).convert("RGB"))
        ax.axis("off"); ax.set_title(disp(c), fontsize=6, color=CLS_COL[c])
    fig.suptitle("Same-object groups per class (each row = one group of photos of the same leaf or pod)", fontsize=7, y=0.98)
    S.save(fig, OUT / "figS_group_sheets"); plt.close(fig)


def fig_webapp():
    """Fig. 13 placeholder: web app (screenshots come from the finished app; nothing invented here)."""
    fig, axs = plt.subplots(1, 4, figsize=(S.DOUBLE_COL, 2.6), gridspec_kw={"wspace": 0.12})
    boxes = [("a", "Upload / camera screen", "screenshot of the app\n(phone browser)"),
             ("b", "Result screen", "screenshot: top-3 classes with\nconfidence, crop and plant part"),
             ("c", "Explanation screen", "screenshot: LayerCAM overlay\non the uploaded photo"),
             ("d", "How it works", "photo -> resize 224 px ->\nMobileNetV3-L (ONNX) -> softmax\n-> low-confidence warning\n(out-of-scope photo)")]
    for ax, (l, t, body) in zip(axs, boxes):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linestyle("--"); sp.set_color(GREY)
        ax.text(0.5, 0.5, "PLACEHOLDER\n\n" + body, ha="center", va="center", fontsize=6, color="#555")
        panel(ax, l, t)
    fig.text(0.5, -0.02, "To be replaced by real screenshots once the web app is built (no numbers or screens invented).",
             ha="center", **DRAFT)
    S.save(fig, OUT / "fig_webapp"); plt.close(fig)


def _sq(f, side=400):
    im = Image.open(f).convert("RGB"); im.thumbnail((side, side))
    c = Image.new("RGB", (side, side), tuple(int(v) for v in np.median(np.asarray(im).reshape(-1, 3), 0)))
    c.paste(im, ((side - im.width) // 2, (side - im.height) // 2)); return np.asarray(c)


def figS_external_examples():
    base = MM.PHOTOS / "external"
    sets = [("hasan2024", "Hasan 2024"), ("bg8", "BG-8"), ("ewu2024", "EWU 2024"), ("sirajganj2025", "Sirajganj 2025")]
    if not base.exists():
        return
    fig, axs = plt.subplots(4, 8, figsize=(S.DOUBLE_COL, 3.9), gridspec_kw={"wspace": 0.04, "hspace": 0.12})
    for i, (st, name) in enumerate(sets):
        cls = sorted(p.name for p in (base / st).iterdir())
        for k, c in enumerate(cls):
            fs = sorted((base / st / c).glob("*.jpg"))[:4]
            for j in range(4):
                ax = axs[i, k * 4 + j]; ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True); sp.set_color(CLS_COL[c]); sp.set_linewidth(1.2)
                if j < len(fs):
                    ax.imshow(_sq(fs[j]))
                if j == 0:
                    ax.text(0.03, 0.95, MM.SHORT[c].lower(), transform=ax.transAxes, fontsize=5.8, va="top",
                            color="white", bbox=dict(boxstyle="round,pad=0.2", fc=MM.CTXT[c], ec="none"))
            if k == 0:
                axs[i, 0].set_ylabel(name, fontsize=6.5)
    fig.suptitle("Example photos of the four external test sets (other groups; not used for training)", fontsize=7.5, y=0.97)
    S.save(fig, OUT / "figS_external_examples"); plt.close(fig)


def figS_copy_examples():
    base = MM.PHOTOS / "copies"
    if not base.exists():
        return
    cls = ["Bean_Halo_Blight", "Bean_Healthy", "Bean_No_Disease"]
    fig, axs = plt.subplots(3, 8, figsize=(S.DOUBLE_COL, 2.9), gridspec_kw={"wspace": 0.04, "hspace": 0.25})
    for i, c in enumerate(cls):
        g = sorted((base / c).iterdir())[0]
        fs = sorted(g.glob("*.jpg"))[:8]
        for j in range(8):
            ax = axs[i, j]; ax.set_xticks([]); ax.set_yticks([])
            if j < len(fs):
                ax.imshow(_sq(fs[j]))
                sp = fs[j].stem.split("_")[-1]
                for e in ax.spines.values():
                    e.set_visible(True); e.set_color({"train": "#0072B2", "val": "#E69F00", "test": "#009E73"}.get(sp, GREY)); e.set_linewidth(1.6)
                ax.set_xlabel(sp, fontsize=5.5, labelpad=1)
        axs[i, 0].set_ylabel(SHORT_[c], fontsize=6.5)
    fig.suptitle("One same-object group per class: repeat photos of the same leaf, and a pod group that joins look-alike pods "
                 "(frame = split)", fontsize=7, y=0.99)
    S.save(fig, OUT / "figS_copy_examples"); plt.close(fig)


SHORT_ = {"Bean_Halo_Blight": "Halo blight", "Bean_Healthy": "Bean healthy", "Bean_No_Disease": "No disease"}


def main():
    (OUT / "tables").mkdir(exist_ok=True)
    for f in [fig_webapp, fig_dataset, fig_confusion_perclass, fig_xai_maps, figS_quality, figS_curves, figS_confusions, figS_roc_pr,
              figS_reliability, figS_tsne, figS_stats, figS_finetune, figS_cv, figS_stress_all, figS_nobg,
              figS_cam_energy, figS_gap, figS_source, figS_leakfree_class, figS_group_sheets, figS_external_examples, figS_copy_examples]:
        try:
            f(); print("ok", f.__name__)
        except Exception as e:  # keep going; report at the end
            print("FAIL", f.__name__, type(e).__name__, e)
    imgs = [("/tmp/a5/fig_phash_distance.png", "figS_audit_phash", "Near-duplicate audit: pHash distance of candidate pairs"),
            ("/tmp/a5/fig_colour_distance.png", "figS_audit_colour", "Near-duplicate audit: colour distance of candidate pairs"),
            ("/tmp/a5/fig_size_by_source.png", "figS_audit_size", "Image size and format by source (source-confound check)"),
            (R / "leakfree" / "sheets" / "invariant_pairs.png", "figS_invariant_pairs", "Same-object pairs found by the invariant hash (closest pairs)"),
            (R / "leakfree" / "sheets" / "nearest_across_splits.png", "figS_nearest", "DINOv2 nearest training image for leak-free test images"),
            (R / "stress" / "mask_check.png", "figS_mask_check", "Plant masks used for the background stress tests"),
            (R / "nobg" / "nobg_examples.png", "figS_nobg_examples", "Background-free training images (plant on white)"),
            (R / "gradcam" / "fig_gradcam_all_models.png", "figS_gradcam", "Grad-CAM maps, all models"),
            (R / "gradcam" / "fig_scorecam_all_models.png", "figS_scorecam", "Score-CAM maps, all models"),
            (R / "gradcam" / "fig_layercam_original_vs_nobg.png", "figS_layercam_nobg", "LayerCAM: original vs background-free models"),
            (R / "external_bean" / "group_sheet.jpg", "figS_external_bean_groups", "External hyacinth bean sets: capture bursts"),
            (R / "gradcam" / "fig_layercam_all_models.png", "figS_layercam_all", "LayerCAM maps, all models, all 10 classes")]
    for src, stem, title in imgs:
        figS_image(src, stem, title)
    print("copy sheets:", sorted(p.name for p in (R / "leakfree" / "sheets").glob("*"))[:12])


if __name__ == "__main__":
    main()
