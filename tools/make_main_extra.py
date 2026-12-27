"""Main-paper figures promoted from the supplement (user, 24 Dec): learning curves, loss curves, fine-tuning gain,
grouped CV, confusion matrices of all models, t-SNE of all models. Same data as the old Figs. S9-S12, S15, S17,
redrawn in the main-figure style.  Called by make_main.py; output names are set there.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_main as MM  # noqa: E402
from make_main import (AB, F_CELL, F_LAB, F_NOTE, ABBR, BLUES, CLASSES, CLS_COL, CTXT, FAMILY, INK, MCOL, MUTED, NAME, ORDER, PLANT_PART,  # noqa: E402
                       SEEDS, SHORT, TCOL, M, R, S, clean, lab, model_ticks)

TRAIN, VAL = "#0072B2", "#E69F00"
MODE = {"dinov2_small": "linear probe (frozen)", "custom_cnn": "from scratch"}


def _hist(m, s):
    return pd.read_csv(M / m / s / "history.csv").reset_index(drop=True)


def _title(ax, m):
    ax.set_title(NAME[m].replace(" ViT-S/14", ""), fontsize=F_LAB, color=TCOL[m], pad=12 if m in MODE else 4, fontweight="bold")
    if m in MODE:
        ax.text(0.5, 1.015, MODE[m], transform=ax.transAxes, ha="center", va="bottom", fontsize=F_NOTE, color=MUTED)


def curves(col, out):
    """col = 'acc' or 'loss': train and validation per epoch, all models, 3 seeds (seed 42 bold)."""
    fig, axs = plt.subplots(2, 5, figsize=(S.DOUBLE_COL, 3.95), sharey=True,
                            gridspec_kw={"hspace": 0.52, "wspace": 0.12, "left": 0.085, "right": 0.99, "top": 0.86, "bottom": 0.115})
    mul = 100 if col == "acc" else 1
    for ax, m in zip(axs.flat, ORDER):
        clean(ax, "y")
        for k, s in enumerate(SEEDS):
            h = _hist(m, s); x = np.arange(1, len(h) + 1)
            a = 1 if k == 0 else 0.35; lw = 1.1 if k == 0 else 0.6
            ax.plot(x, h[f"train_{col}"] * mul, color=TRAIN, lw=lw, alpha=a)
            ax.plot(x, h[f"val_{col}"] * mul, color=VAL, lw=lw, alpha=a)
            n1 = (h.stage == "stage1").sum()
            if k == 0 and 0 < n1 < len(h):
                ax.axvspan(0.5, n1 + 0.5, color="#efefef", lw=0, zorder=0)
        _title(ax, m)
        if col == "acc":
            ax.set_ylim(40, 101.5)
    for ax in axs[1]:
        ax.set_xlabel("Epoch")
    for ax in axs[:, 0]:
        ax.set_ylabel("Accuracy (%)" if col == "acc" else "Cross-entropy loss")
    fig.legend(handles=[Line2D([], [], color=TRAIN, lw=1.2, label="training"), Line2D([], [], color=VAL, lw=1.2, label="validation"),
                        Line2D([], [], color="#bbbbbb", lw=5, alpha=0.5, label="stage 1: backbone frozen"),
                        Line2D([], [], color="#777", lw=1.1, label="seed 42"), Line2D([], [], color="#777", lw=0.6, alpha=0.4,
                                                                                    label="seeds 123, 2025")],
               ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.52, 1.01), fontsize=8.5, handlelength=1.4, columnspacing=1.2)
    S.save(fig, out); plt.close(fig)


def finetune(out):
    ft = pd.read_csv(R / "table_before_after_finetune.csv").set_index("model")
    ms = [m for m in ORDER if m in ft.index]
    fig, ax = plt.subplots(figsize=(S.DOUBLE_COL, 2.6))
    fig.subplots_adjust(left=0.19, right=0.97, top=0.9, bottom=0.17); clean(ax)
    y = np.arange(len(ms))[::-1]
    for yi, m in zip(y, ms):
        a0, a1 = ft.loc[m, "stage1_macro_f1_mean"] * 100, ft.loc[m, "final_macro_f1_mean"] * 100
        ax.annotate("", xy=(a1, yi), xytext=(a0, yi), arrowprops=dict(arrowstyle="-|>", color=MCOL[m], lw=1.2, mutation_scale=7))
        ax.plot(a0, yi, "o", ms=4, mfc="white", mec=MCOL[m], mew=1.0)
        ax.text(a0 - 0.35, yi, f"+{a1 - a0:.1f} points", ha="right", va="center", fontsize=8.5, color=TCOL[m],
                bbox=dict(fc="white", ec="none", pad=0.8), zorder=3)
    model_ticks(ax, y, ms); ax.set_xlabel("Test macro-F1 (%), mean of 3 seeds"); ax.set_xlim(76, 101)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec="#555", ms=4, label="stage 1: backbone frozen"),
                       Line2D([], [], marker=">", ls="", color="#555", ms=4, label="stage 2: all layers fine-tuned")],
              frameon=False, fontsize=F_LAB, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    S.save(fig, out); plt.close(fig)


def cv(out):
    cvf = pd.read_csv(R / "cv" / "cv_per_fold_accuracy.csv").set_index("label").reindex([NAME[m] for m in ORDER])
    fig = plt.figure(figsize=(S.DOUBLE_COL, 3.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.85, 1.0], wspace=0.24, left=0.18, right=0.99, top=0.9, bottom=0.14)
    ax = fig.add_subplot(gs[0])
    cmap = LinearSegmentedColormap.from_list("f", ["#D55E00", "#F9C98B", "#ffffff", "#b9d9f2", "#0072B2"])
    v = cvf.values
    ax.imshow(v, cmap=cmap, vmin=96.5, vmax=100, aspect="auto")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i, f"{v[i, j]:.2f}", ha="center", va="center", fontsize=F_NOTE, color="white" if v[i, j] > 99.7 else INK)
    ax.set_xticks(range(5), [f"{i + 1}" for i in range(5)]); ax.set_xlabel("Fold"); model_ticks(ax, range(len(ORDER)))
    ax.tick_params(length=0); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    lab(ax, "a", "Test accuracy (%) of each fold", x=-0.02)
    ax = fig.add_subplot(gs[1])
    cm = 0
    for f in sorted(glob.glob(str(R / "cv" / "per_run" / "fold*" / "custom_cnn" / "confusion_test.csv"))):
        cm = cm + pd.read_csv(f, index_col=0).reindex(index=CLASSES, columns=CLASSES).values
    _cm(ax, cm, fs=F_CELL)
    lab(ax, "b", f"Custom CNN, 5 folds ({int(cm.sum() - np.trace(cm))} errors)", x=0.02)
    S.save(fig, out); plt.close(fig)


def _cm(ax, cm, fs=F_CELL, ticks=True, tick_fs=8.5):
    pct = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
    ax.imshow(pct, cmap=BLUES, vmin=0, vmax=100)
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=fs,
                        color="white" if pct[i, j] > 60 else ("#B03A2E" if i != j else INK))
    if ticks:
        ax.set_xticks(range(10), AB, rotation=90); ax.set_yticks(range(10), AB)
        for tl in (ax.get_xticklabels(), ax.get_yticklabels()):
            for t, c in zip(tl, CLASSES):
                t.set_color(CTXT[c]); t.set_fontsize(tick_fs)
    else:
        ax.set_xticks([]); ax.set_yticks([])
    ax.tick_params(length=0); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def confusions(out):
    fig, axs = plt.subplots(4, 3, figsize=(S.DOUBLE_COL, 8.2),
                            gridspec_kw={"hspace": 0.17, "wspace": 0.05, "left": 0.05, "right": 0.995, "top": 0.973, "bottom": 0.02})
    for k, ax in enumerate(axs.flat):
        if k >= len(ORDER):
            ax.axis("off"); continue
        m = ORDER[k]
        cm = sum(pd.read_csv(M / m / s / "confusion_test.csv", index_col=0).reindex(index=CLASSES, columns=CLASSES).values
                 for s in SEEDS)
        _cm(ax, cm, fs=7, tick_fs=F_NOTE)
        if k % 3:
            ax.set_yticklabels([])
        if k < 7:
            ax.set_xticklabels([])
        err = int(cm.sum() - np.trace(cm))
        ax.set_title(f"{NAME[m].replace(' ViT-S/14', '')}  ·  {err} errors", fontsize=F_LAB, color=TCOL[m], pad=3, fontweight="bold")
    key = axs.flat[-2]
    key.text(0.12, 0.9, "rows = true class, columns = predicted class\n3 seeds pooled (1,770 predictions per model)\nerrors in red\n\n" +
             "\n".join(f"{ABBR[c]}  {'bean' if not c.startswith('Gourd') else 'gourd'} {SHORT[c].lower()} ({PLANT_PART[c].lower()})"
                       for c in CLASSES), transform=key.transAxes, va="top", fontsize=F_LAB, color=INK, linespacing=1.3)
    S.save(fig, out); plt.close(fig)


def tsne(out):
    t = pd.read_csv(M / "tsne_test_seed42.csv.gz")
    fig, axs = plt.subplots(3, 4, figsize=(S.DOUBLE_COL, 5.2),
                            gridspec_kw={"hspace": 0.2, "wspace": 0.06, "left": 0.01, "right": 0.99, "top": 0.95, "bottom": 0.015})
    for ax in axs.flat[len(ORDER):]:
        ax.axis("off")
    for ax, m in zip(axs.flat, ORDER):
        d = t[t.model == m]
        for c in CLASSES:
            e = d[d.label == c]
            ax.scatter(e.x, e.y, s=2.6, color=CLS_COL[c], lw=0, label=f"{'bean' if not c.startswith('Gourd') else 'gourd'} "
                       f"{SHORT[c].lower()}")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_color("#d0d0d0")
        ax.set_title(NAME[m].replace(" ViT-S/14", ""), fontsize=F_LAB, color=TCOL[m], pad=3, fontweight="bold")
    h, lb = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, ncol=2, frameon=False, fontsize=F_LAB, loc="center left", bbox_to_anchor=(0.5, 0.155), markerscale=4,
               handletextpad=0.2, columnspacing=1.0)
    S.save(fig, out); plt.close(fig)
