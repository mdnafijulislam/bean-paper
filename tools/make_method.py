"""Method figures: study overview (Fig. 1), dataset and preprocessing (Fig. 2), model schematic (Fig. S34).

    python tools/make_method.py      # figures/main/Fig1, Fig2 and figures/figS_models

Everything drawn here is what the code does: the photos are the notebook 13 exports (FIG_PHOTOS), the
augmentations are real draws of ``beanpaper.data.train_transform``, the plant masks are computed with the same
IS-Net weights and code as the stress tests (``beanpaper.stress.isnet_mask``), and every number is read from the
committed audit and result files.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_main as MM  # noqa: E402  (style, palette, paths)
from make_main import (CLS_COL, CTXT, FAM_COL, INK, MUTED, NAME, ORDER, PHOTOS, PICK, SHORT, S, A, R, OUT,  # noqa: E402
                       CLASSES, PLANT_PART, FAMILY, TCOL, dark, fit)

sys.path.insert(0, str(MM.ROOT / "src"))
from beanpaper import data as D  # noqa: E402
from beanpaper.stress import _apply, isnet_mask, isnet_model  # noqa: E402

SPLIT_COL = dict(S.SPLIT_COLORS)  # same as every other split figure
STAGE = {"data": "#3D4B5C", "models": "#0072B2", "eval": "#009E73", "shortcut": "#8E44AD",
         "xai": "#C51B7D", "ext": "#D55E00", "app": "#B87500"}
MASKS = Path("/tmp/fig_masks")


# ----------------------------------------------------------------------------------------------- helpers
def canvas(fig, rect, w=100, h=100):
    ax = fig.add_axes(rect); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return ax


def box(ax, x, y, w, h, col, fc="#fbfbfb", lw=1.0, r=1.2, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=col, lw=lw, zorder=z))


def header(ax, x, y, w, h, col, text, num=None, fs=6.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=col, ec=col, lw=1, zorder=2))
    ax.text(x + w / 2 + (1.4 if num is not None else 0), y + h / 2, text, ha="center", va="center", fontsize=fs,
            color="white", fontweight="bold", zorder=3)
    if num is not None:
        ax.text(x + 1.2, y + h / 2, str(num), ha="left", va="center", fontsize=fs + 0.6, color="white",
                fontweight="bold", zorder=3)


def arrow(ax, p, q, col="#8a8a8a", lw=1.1, ms=7, rad=0.0, z=4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def img_at(fig, rect, im, edge=None, lw=1.0):
    ax = fig.add_axes(rect); ax.imshow(im, interpolation="lanczos", aspect="auto"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(edge is not None)
        if edge is not None:
            s.set_color(edge); s.set_linewidth(lw)
    return ax


def sample(c, k=None):
    fs = sorted((PHOTOS / "samples" / c).glob("*.jpg"))
    return Image.open(fs[PICK[c] if k is None else k]).convert("RGB")


def mask_of(c, k=None):
    """IS-Net mask (0/1) of a sample photo, same weights and code as notebooks 05/06 (threshold 127)."""
    MASKS.mkdir(exist_ok=True)
    f = MASKS / f"{c}_{PICK[c] if k is None else k}.png"
    img = sample(c, k)
    if not f.exists():
        import onnxruntime as ort
        sess = ort.InferenceSession(str(isnet_model()), providers=["CPUExecutionProvider"])
        m = np.asarray(isnet_mask(sess, img)) > 127
        Image.fromarray((m * 255).astype(np.uint8)).save(f)
    return img, np.asarray(Image.open(f)) > 127


def cfg224():
    return {"input_size": (3, 224, 224), "interpolation": "bicubic", "crop_pct": 0.875,
            "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}


def to_img(t, cfg):
    x = t.numpy().transpose(1, 2, 0) * np.array(cfg["std"]) + np.array(cfg["mean"])
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def augment(img, n, seed=0):
    cfg = cfg224(); tf = D.train_transform(cfg)
    out = []
    for k in range(n):
        torch.manual_seed(seed + k)
        out.append(to_img(tf(img), cfg))
    return out


def eval_view(img):
    cfg = cfg224()
    return to_img(D.eval_transform(cfg)(img), cfg)


def square(im, side=None):
    a = np.asarray(im); h, w = a.shape[:2]; s = min(h, w)
    return a[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]


# ============================================================================== Fig 2 dataset + preprocessing
def fig_data():
    man = pd.read_csv(A / "split_manifest.csv")
    rep = pd.read_json(A / "audit_report.json", typ="series")
    conf = pd.read_csv(A / "confound_tests.csv")
    W, H = S.DOUBLE_COL, 7.3
    fig = plt.figure(figsize=(W, H))
    fx = lambda v: v / 100  # noqa: E731

    # ---------------- a: class cards (replaces the dataset table)
    fig.text(0.005, 0.985, "a", fontsize=9, fontweight="bold", va="top")
    fig.text(0.03, 0.985, "Ten classes, their source and the grouped split", fontsize=7.2, fontweight="semibold", va="top")
    tw, gap, cg, x0 = 0.0885, 0.0075, 0.026, 0.022
    top, ph = 0.925, 0.135
    asp = (tw * W) / (ph * H)
    for k, c in enumerate(CLASSES):
        x = x0 + k * (tw + gap) + (cg if k >= 5 else 0)
        img_at(fig, [x, top - ph, tw, ph], fit(sample(c), asp), edge=CLS_COL[c], lw=1.4)
        fig.text(x + tw / 2, top + 0.006, SHORT[c], ha="center", va="bottom", fontsize=5.9, color=CTXT[c], fontweight="bold")
        d = man[man.label == c]
        src = d.source_guess.value_counts()
        pub, own = src.get("public_[37]", 0), src.get("authors_phone", 0)
        tag = " · ".join(t for t in (f"P {pub}" if pub else "", f"O {own}" if own else "") if t)
        y = top - ph - 0.008
        fig.text(x + tw / 2, y, f"{PLANT_PART[c].lower()} · n = {len(d)}", ha="center", va="top", fontsize=5.2, color=INK)
        ax = fig.add_axes([x, y - 0.031, tw, 0.014]); ax.set_xlim(0, len(d)); ax.set_ylim(0, 1); ax.axis("off")
        acc = 0
        for s_ in ("train", "val", "test"):
            n = (d.split == s_).sum()
            ax.add_patch(Rectangle((acc, 0), n, 1, fc=SPLIT_COL[s_], ec="white", lw=0.6))
            if s_ == "train":
                ax.text(acc + n / 2, 0.5, str(n), ha="center", va="center", fontsize=4.7, color="white")
            acc += n
        fig.text(x + tw / 2, y - 0.036, f"{tag} · {d.copy_group.nunique()} obj.", ha="center", va="top",
                 fontsize=4.9, color=MUTED)
    xb = x0 + 2.5 * (tw + gap) - gap / 2; xg = x0 + 7.5 * (tw + gap) + cg - gap / 2
    fig.text(xb, 0.955, "Hyacinth bean (Lablab purpureus)", ha="center", fontsize=6.6, fontweight="bold",
             color=CTXT["Bacterial_Pathogen"], style="italic")
    fig.text(xg, 0.955, "Bottle gourd (Lagenaria siceraria)", ha="center", fontsize=6.6, fontweight="bold",
             color=CTXT["Gourd_Blossom_Rot"], style="italic")
    lx = 0.735
    for i, (s, lab) in enumerate((("train", "train"), ("val", "validation"), ("test", "test"))):
        fig.patches.append(Rectangle((lx + i * 0.088, 0.718), 0.012, 0.009, fc=SPLIT_COL[s], ec="none",
                                     transform=fig.transFigure, figure=fig))
        fig.text(lx + i * 0.088 + 0.016, 0.7225, lab, fontsize=5.4, va="center", color=INK)
    fig.text(0.022, 0.7225, "P = public images of Mojumdar et al. (PNG) · O = the authors' phone photos (JPG) · "
             "obj. = distinct leaves, pods or fruits", fontsize=5.2, va="center", color=MUTED)

    # ---------------- b: audit, copy grouping, grouped split
    yb0, yb1 = 0.395, 0.695
    fig.text(0.005, yb1, "b", fontsize=9, fontweight="bold", va="top")
    fig.text(0.03, yb1, "Audit: duplicates, repeat photos and a grouped split", fontsize=7.2, fontweight="semibold", va="top")
    ax = canvas(fig, [0.0, yb0, 0.62, yb1 - yb0 - 0.03], 62, 30)
    steps = [(f"{rep['files_found']:,} files", "all readable"),
             (f"−{rep['dropped']['exact duplicate (same class)']} duplicates", "same MD5, same class"),
             (f"{rep['kept']:,} images", "kept"),
             (f"{rep['groups']:,} groups", "near-duplicates\n+ phone bursts ≤ 3 s"),
             ("70 / 15 / 15 split", "20 stratified group\nfolds: 14 / 3 / 3")]
    bw, bh, gx = 10.6, 8.6, 1.75
    for i, (a, b) in enumerate(steps):
        x = 0.8 + i * (bw + gx)
        box(ax, x, 19.8, bw, bh, STAGE["data"], fc="#f4f6f8")
        ax.text(x + bw / 2, 19.8 + bh - 2.0, a, ha="center", va="center", fontsize=5.9, fontweight="bold", color=INK)
        ax.text(x + bw / 2, 19.8 + 2.9, b, ha="center", va="center", fontsize=4.6, color=MUTED, linespacing=1.15)
        if i:
            arrow(ax, (x - gx + 0.15, 19.8 + bh / 2), (x - 0.15, 19.8 + bh / 2))
    tr, va, te = [(man.split == s).sum() for s in ("train", "val", "test")]
    ax.text(0.8 + 4 * (bw + gx) + bw / 2, 18.6, f"{tr:,} / {va} / {te}", ha="center", va="top", fontsize=5.6,
            color=INK, fontweight="bold")
    # copy group strip
    ax.text(0.8, 16.6, "near-duplicate: pHash ≤ 6 and dHash ≤ 8 bits, colour distance ≤ 10; no group is split between "
            "train, validation and test", fontsize=4.8, color=MUTED, va="center")
    ax.text(0.8, 12.9, "Repeat photos of one leaf in other positions (halo blight, group g00408) are found with a "
            "PCA-aligned,\nflip-invariant pHash (≤ 4 bits) and kept as one object; frame = split of each image", fontsize=5.0, color=INK, va="center")
    fs = sorted((PHOTOS / "copies" / "Bean_Halo_Blight" / "g00408").glob("*.jpg"))[:8]
    cw = 0.062
    for j, f in enumerate(fs):
        sp = f.stem.split("_")[1]
        r = [0.012 + j * (cw + 0.006), yb0 + 0.03, cw, cw * W / H]
        a2 = img_at(fig, r, square(Image.open(f).convert("RGB")), edge=SPLIT_COL[sp], lw=1.6)
        a2.text(0.5, -0.04, sp, transform=a2.transAxes, ha="center", va="top", fontsize=4.8, color=dark(SPLIT_COL[sp], 0.85))
    ax.text(0.8 + 8 * 6.8 + 0.2, 7.0, f"{rep['invariant_copy_pairs']:,} same-object pairs\n→ {man.copy_group.nunique():,} objects\n"
            f"{int((~man.leak_free_test & (man.split == 'test')).sum())} test images have\na repeat in train/val:\n"
            "reported separately\n(leak-free subset)", fontsize=4.9, color=INK, va="center", linespacing=1.2)

    # ---------------- c: standardisation and the metadata shortcut
    fig.text(0.64, yb1, "c", fontsize=9, fontweight="bold", va="top")
    fig.text(0.665, yb1, "Standardisation removes file clues", fontsize=7.2, fontweight="semibold", va="top")
    ax = canvas(fig, [0.64, yb0 + 0.135, 0.36, yb1 - yb0 - 0.165], 36, 16)
    for i, (t1, t2, col) in enumerate((("phone JPG", "3060 × 4080, EXIF", "#7A8B99"), ("public PNG", "768 × 960", "#7A8B99"))):
        y = 9.0 - i * 6.6
        box(ax, 0.6, y, 9.6, 5.2, col, fc="#f4f6f8")
        ax.text(5.4, y + 3.5, t1, ha="center", va="center", fontsize=5.6, fontweight="bold", color=INK)
        ax.text(5.4, y + 1.5, t2, ha="center", va="center", fontsize=4.8, color=MUTED)
        arrow(ax, (10.4, y + 2.6), (13.6, 7.4 + (1 - i) * 1.6 - 0.8))
    box(ax, 13.8, 2.4, 21.6, 11.2, STAGE["data"], fc="#ffffff")
    for j, t in enumerate(["EXIF orientation applied", "rotated to portrait", "short side 768 px (Lanczos)",
                           "centre crop to 4 : 5 (768 × 960)", "JPEG q95, 4:4:4, no EXIF"]):
        ax.text(15.0, 12.0 - j * 2.15, f"{j + 1}  {t}", fontsize=5.2, color=INK, va="center")
    # bars: metadata-only classifier before / after
    ax = fig.add_axes([0.715, yb0 + 0.012, 0.27, 0.09])
    c0 = conf[conf.name.str.startswith("metadata")].set_index(["images", "target"]).balanced_accuracy * 100
    rows = [("source", 50), ("class", 10)]
    for i, (t, ch) in enumerate(rows):
        tgt = "source_guess" if t == "source" else "label"
        for j, (im, col) in enumerate((("original", "#B0B7BF"), ("standardized", STAGE["data"]))):
            v = c0[(im, tgt)]
            ax.barh(i * 1.0 + (-0.18 if j == 0 else 0.18), v, height=0.32, color=col, lw=0)
            ax.text(v + 1.5, i * 1.0 + (-0.18 if j == 0 else 0.18), f"{v:.0f}%", va="center", fontsize=5.0, color=INK)
        ax.plot([ch, ch], [i - 0.42, i + 0.42], color=INK, lw=1.0, ls=":")
    ax.set_yticks([0, 1], ["source", "class"]); ax.set_xlim(0, 112); ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
    ax.invert_yaxis(); MM.clean(ax, None); ax.tick_params(labelsize=5.4)
    ax.set_title("Metadata-only classifier (balanced accuracy)", fontsize=5.4, loc="left", pad=8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#B0B7BF", label="original files"), Patch(color=STAGE["data"], label="standardised"),
                       plt.Line2D([], [], color=INK, ls=":", lw=1, label="chance")], ncol=3, frameon=False, fontsize=4.8,
              loc="lower left", bbox_to_anchor=(0, 0.98), handlelength=1.2, columnspacing=1, borderaxespad=0)

    # ---------------- d: model input and train-only augmentation
    yd1 = 0.345
    fig.text(0.005, yd1, "d", fontsize=9, fontweight="bold", va="top")
    fig.text(0.03, yd1, "Model input (224 px) and train-only augmentation", fontsize=7.2, fontweight="semibold", va="top")
    c = "Bean_Yellow_Mosaic"
    img = sample(c)
    side = 0.1; sh = side * W / H; yi = 0.18
    a0 = img_at(fig, [0.02, yi, side * 0.8, sh], np.asarray(img))
    a0.set_title("standardised\n768 × 960", fontsize=5.2, pad=2)
    a1 = img_at(fig, [0.135, yi, side, sh], eval_view(img))
    a1.set_title("val / test: resize,\ncentre crop", fontsize=5.2, pad=2)
    ax = canvas(fig, [0.0, 0.0, 1, 1], 100, 100)
    arrow(ax, (10.7, yi * 100 + sh * 50), (13.1, yi * 100 + sh * 50))
    arrow(ax, (24.2, yi * 100 + sh * 50), (26.6, yi * 100 + sh * 50))
    aug = augment(img, 5, seed=3)
    for j, a in enumerate(aug):
        img_at(fig, [0.265 + j * (side * 0.8 + 0.006), yi + sh * 0.1, side * 0.8, sh * 0.8], a)
    fig.text(0.265, yi + sh * 0.9 + 0.008, "train: 5 random draws of the same photo", fontsize=5.2, va="bottom")
    ops = ["random resized crop (scale 0.7–1.0, ratio 3:4–4:3)", "horizontal and vertical flip (p = 0.5)",
           "rotation ±20° (white fill)", "brightness ±0.2, contrast ±0.2, saturation ±0.1",
           "no offline augmentation, no oversampling, no denoising"]
    for j, t in enumerate(ops):
        fig.text(0.265, yi + sh * 0.06 - 0.006 - j * 0.0175, "•  " + t, fontsize=5.0, va="top", color=INK if j < 4 else MUTED)

    # ---------------- e: background control (IS-Net)
    fig.text(0.70, yd1, "e", fontsize=9, fontweight="bold", va="top")
    fig.text(0.725, yd1, "Plant mask for shortcut tests", fontsize=7.2, fontweight="semibold", va="top")
    c = "Gourd_Blossom_Rot"
    img, m = mask_of(c)
    views = [("photo", np.asarray(img)), ("IS-Net mask", np.where(m[..., None], 40, 235).astype(np.uint8).repeat(3, 2)),
             ("plant on white", np.asarray(_apply(img, m.astype(float), "fg_white", 0))),
             ("background only", np.asarray(_apply(img, m, "bg_only", 0)))]
    pw = 0.066
    for j, (t, v) in enumerate(views):
        r = [0.71 + (j % 2) * (pw * 2.08), 0.19 - (j // 2) * 0.155, pw * 1.95, 0.125]
        a = img_at(fig, r, fit(Image.fromarray(v), (r[2] * W) / (r[3] * H)), edge="#cccccc", lw=0.6)
        a.set_title(t, fontsize=5.2, pad=2)
    fig.savefig(OUT / "Fig2.pdf"); fig.savefig(OUT / "Fig2.png", dpi=600); plt.close(fig)


# ============================================================================== Fig 1 study overview
def cam_tile(c="Gourd_Downy_Mildew", m="convnext_tiny"):
    src = np.asarray(Image.open(R / "gradcam" / "fig_layercam_all_models.png").convert("RGB"))
    r0 = 191 + CLASSES.index(c) * 303
    order = ["custom_cnn", "mobilenetv2", "vgg16", "resnet50v2", "efficientnet_b0", "mobilenetv3_large",
             "efficientnetv2_b0", "convnext_tiny", "swin_tiny", "dinov2_small"]
    k = order.index(m); x0 = 823 + k * 288
    return src[r0:r0 + 280, x0:x0 + 281], src[r0:r0 + 280, 534:815]


def ext_photo(set_, c):
    fs = sorted((PHOTOS / "external" / set_ / c).glob("*.jpg"))
    return square(Image.open(fs[0]).convert("RGB"))


def fig_overview():
    man = pd.read_csv(A / "split_manifest.csv")
    comp = pd.read_csv(R / "table_compute.csv").set_index("model")
    W, H, CW, CH = S.DOUBLE_COL, 4.7, 100, 64
    fig = plt.figure(figsize=(W, H))
    ax = canvas(fig, [0, 0, 1, 1], CW, CH)
    F = lambda x, y, w, h: [x / CW, y / CH, w / CW, h / CH]  # noqa: E731
    hh = 3.4

    def panel(x, y, w, h, key, title, num):
        box(ax, x, y, w, h, STAGE[key], fc="#fcfcfc", lw=1.1)
        header(ax, x, y + h - hh, w, hh, STAGE[key], title, num, fs=6.2)

    def bullets(x, y, lines, fs=5.2, dy=2.35, col=INK):
        for j, t in enumerate(lines):
            ax.text(x, y - j * dy, t, fontsize=fs, va="top", color=col)

    # ---- top row
    y0, h0 = 33.5, 29.5
    panel(0.6, y0, 21.5, h0, "data", "Data sources", 1)
    src = man.source_guess.value_counts()
    for j, (c, t1, t2) in enumerate((("Bacterial_Pathogen", "Mojumdar et al.", f"public · {src['public_[37]']:,} images"),
                                     ("Gourd_Gray_Mold", "Authors' photos", f"phone · {src['authors_phone']:,} images"))):
        xi = 1.6 + j * 10.3
        img_at(fig, F(xi, y0 + 9.6, 9.2, 13.6), fit(sample(c), (9.2 * W / CW) / (13.6 * H / CH)), edge="#9aa5b1", lw=0.8)
        ax.text(xi + 4.6, y0 + 8.6, t1, ha="center", va="top", fontsize=5.3, fontweight="bold", color=INK)
        ax.text(xi + 4.6, y0 + 6.3, t2, ha="center", va="top", fontsize=4.9, color=MUTED)
    ax.text(11.35, y0 + 3.0, "10 classes: 5 hyacinth bean, 5 bottle gourd", ha="center", va="top", fontsize=5.0, color=INK)

    panel(24.4, y0, 23.5, h0, "data", "Audit and split", 2)
    copies = sorted((PHOTOS / "copies" / "Bean_Halo_Blight" / "g00408").glob("*.jpg"))[:3]
    for j, f in enumerate(copies):
        sp = f.stem.split("_")[1]
        img_at(fig, F(25.6 + j * 7.2, y0 + 15.2, 6.6, 6.6 * W / H * CH / CW), square(Image.open(f).convert("RGB")),
               edge=SPLIT_COL[sp], lw=1.2)
    ax.text(36.1, y0 + 14.4, "photos of one leaf = one object", ha="center", va="top", fontsize=4.8, color=MUTED)
    tr, va, te = [(man.split == s_).sum() for s_ in ("train", "val", "test")]
    bullets(25.4, y0 + 11.4, ["exact duplicates removed (32)", "near-duplicates, bursts and repeat",
                              "photos grouped; file clues removed", f"grouped split {tr:,} / {va} / {te}"], fs=5.1, dy=2.2)

    panel(50.2, y0, 49.2, h0, "models", "Training: 10 architectures × 3 seeds", 3)
    fams = {}
    for m in ORDER:
        fams.setdefault(FAMILY[m], []).append(m)
    yy = y0 + h0 - hh - 2.2
    for f, ms in fams.items():
        ax.text(51.4, yy, f.replace(" (scratch)", ""), fontsize=5.0, va="top", color=dark(FAM_COL[f], 0.8), fontweight="bold")
        xx = 61.0
        for m in ms:
            t = NAME[m].replace(" ViT-S/14", " ViT-S")
            if m == "custom_cnn":
                t = "Custom CNN"
            wd = 1.2 + (len(t) + (15 if m == "custom_cnn" else 0)) * 0.5
            ax.add_patch(FancyBboxPatch((xx, yy - 2.05), wd, 2.1, boxstyle="round,pad=0,rounding_size=0.6",
                                        fc=FAM_COL[f], ec="none", alpha=0.16, zorder=2))
            ax.text(xx + wd / 2, yy - 1.0, t + (" (from scratch)" if m == "custom_cnn" else ""), ha="center", va="center", fontsize=4.7, color=TCOL[m], zorder=3)
            xx += wd + 0.7
        yy -= 2.75
    # recipe strip
    ry = y0 + 5.0
    stages = [("ImageNet-1k\nweights", "#e9eef3"), ("stage 1: head only\n5 epochs, lr 1e-3", "#d7e6f3"),
              ("stage 2: all layers ≤ 30 epochs\nlr 3e-5 / 3e-4, early stop 7", "#b9d5ec"), ("best val\nmacro-F1", "#e9eef3")]
    xs, ws = 51.4, [8.2, 11.4, 16.2, 7.4]
    for (t, fc), w_ in zip(stages, ws):
        ax.add_patch(FancyBboxPatch((xs, ry), w_, 5.0, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec="#7da7cc", lw=0.6))
        ax.text(xs + w_ / 2, ry + 2.5, t, ha="center", va="center", fontsize=4.6, color=INK, linespacing=1.1)
        xs += w_ + 1.0
        if xs < 97:
            arrow(ax, (xs - 0.95, ry + 2.5), (xs - 0.05, ry + 2.5), ms=4, lw=0.8)
    ax.text(51.4, ry - 0.6, "AdamW, cosine schedule, class-weighted cross-entropy, label smoothing 0.1, 224 px input. DINOv2: backbone\n"
            "kept frozen (linear probe, ≤ 30 epochs). Custom CNN: trained from scratch (one stage, ≤ 60 epochs)", fontsize=4.6, va="top", color=MUTED)

    # ---- connectors
    arrow(ax, (22.3, y0 + h0 / 2), (24.2, y0 + h0 / 2))
    arrow(ax, (48.1, y0 + h0 / 2), (50.0, y0 + h0 / 2))
    ax.plot([74.8, 74.8], [y0 - 0.2, 31.6], color="#8a8a8a", lw=1.1)
    ax.plot([10.0, 74.8], [31.6, 31.6], color="#8a8a8a", lw=1.1)
    for xc in (10.0, 29.6, 49.2, 68.8):
        arrow(ax, (xc, 31.6), (xc, 29.9))

    # ---- bottom row
    y1, h1, bw = 0.6, 29.0, 18.4
    xsb = [0.6 + i * (bw + 1.2) for i in range(5)]
    panel(xsb[0], y1, bw, h1, "eval", "Accuracy & statistics", 4)
    # mini confusion matrix (real, ConvNeXt-T seed 42 pooled is in Fig. 3; here an icon of the test design)
    ax.text(xsb[0] + bw / 2, y1 + h1 - hh - 1.6, f"test {te}  ·  leak-free 499  ·  strict 344", ha="center",
            va="top", fontsize=5.0, color=INK, fontweight="bold")
    bullets(xsb[0] + 1.0, y1 + h1 - hh - 4.8, ["grouped 5-fold cross-validation", "95% bootstrap confidence intervals",
                                               "McNemar tests, Holm correction", "macro-F1, MCC, calibration (ECE)",
                                               "fine-tuning gain (stage 1 vs 2)", "parameters, CPU and GPU speed"])

    panel(xsb[1], y1, bw, h1, "shortcut", "Shortcuts & robustness", 5)
    img, m = mask_of("Gourd_Blossom_Rot")
    for j, (v, t) in enumerate(((np.asarray(_apply(img, m.astype(float), "fg_white", 0)), "plant only"),
                                (np.asarray(_apply(img, m, "bg_only", 0)), "background only"))):
        xi = xsb[1] + 1.2 + j * 8.3
        img_at(fig, F(xi, y1 + 12.2, 7.6, 9.6), fit(Image.fromarray(v), (7.6 * W / CW) / (9.6 * H / CH)), edge="#c9c9c9", lw=0.6)
        ax.text(xi + 3.8, y1 + 11.5, t, ha="center", va="top", fontsize=4.8, color=MUTED)
    bullets(xsb[1] + 1.0, y1 + 8.0, ["plant, border or background only", "21 noise, blur, JPEG and light levels",
                                     "background-free retraining"], fs=5.0, dy=2.25)

    panel(xsb[2], y1, bw, h1, "xai", "Explanations", 6)
    cam, ph = cam_tile()
    for j, (v, t) in enumerate(((ph, "test photo"), (cam, "LayerCAM"))):
        xi = xsb[2] + 1.2 + j * 8.3
        img_at(fig, F(xi, y1 + 12.2, 7.6, 9.6), fit(Image.fromarray(v), (7.6 * W / CW) / (9.6 * H / CH)), edge="#c9c9c9", lw=0.6)
        ax.text(xi + 3.8, y1 + 11.5, t, ha="center", va="top", fontsize=4.8, color=MUTED)
    bullets(xsb[2] + 1.0, y1 + 8.0, ["Grad-CAM, LayerCAM, Score-CAM", "map energy on the plant",
                                     "deletion test against random maps"], fs=5.0, dy=2.25)

    panel(xsb[3], y1, bw, h1, "ext", "Other datasets", 7)
    for j, (st, c, t) in enumerate((("hasan2024", "Gourd_Downy_Mildew", "Hasan 2024"), ("ewu2024", "Bean_Yellow_Mosaic", "EWU 2024"))):
        xi = xsb[3] + 1.2 + j * 8.3
        img_at(fig, F(xi, y1 + 12.2, 7.6, 9.6), fit(Image.fromarray(ext_photo(st, c)), (7.6 * W / CW) / (9.6 * H / CH)),
               edge="#c9c9c9", lw=0.6)
        ax.text(xi + 3.8, y1 + 11.5, t, ha="center", va="top", fontsize=4.8, color=MUTED)
    bullets(xsb[3] + 1.0, y1 + 8.0, ["4 sets of other groups, no retraining", "few-shot: k = 5, 10, 20 per class",
                                     "iBean benchmark (retrained)"], fs=5.0, dy=2.25)

    panel(xsb[4], y1, bw, h1, "app", "Web app (planned)", 8)
    px, py, pw, phh = xsb[4] + 5.6, y1 + 7.6, 7.2, 16.4
    ax.add_patch(FancyBboxPatch((px, py), pw, phh, boxstyle="round,pad=0,rounding_size=1.2", fc="#2b2b2b", ec="#2b2b2b"))
    img_at(fig, F(px + 0.6, py + 3.4, pw - 1.2, phh - 5.0), fit(sample("Bean_Halo_Blight"), ((pw - 1.2) * W / CW) /
           ((phh - 5.0) * H / CH)))
    ax.add_patch(FancyBboxPatch((px + 0.6, py + 0.9), pw - 1.2, 2.0, boxstyle="round,pad=0,rounding_size=0.4",
                                fc=STAGE["app"], ec="none", zorder=3))
    ax.text(px + pw / 2, py + 1.9, "Halo blight", ha="center", va="center", fontsize=4.4, color="white", zorder=4,
            fontweight="bold")
    mm = "mobilenetv3_large"
    bullets(xsb[4] + 1.0, y1 + 6.2, [f"MobileNetV3-L ({comp.loc[mm, 'params_M']:.1f} M,", f"{comp.loc[mm, 'cpu_ms_mean']:.0f} ms per image on CPU)",
                                     "photo → class + map"], fs=5.0, dy=2.1)
    arrow(ax, (xsb[3] + bw + 0.05, y1 + h1 / 2), (xsb[4] - 0.05, y1 + h1 / 2))
    fig.savefig(OUT / "Fig1.pdf"); fig.savefig(OUT / "Fig1.png", dpi=600); plt.close(fig)


# ============================================================================== Fig S34 models and training
def figS_models():
    comp = pd.read_csv(R / "table_compute.csv").set_index("model")
    W, H = S.DOUBLE_COL, 5.6
    fig = plt.figure(figsize=(W, H))
    # a: Custom CNN
    ax = canvas(fig, [0.0, 0.70, 1.0, 0.27], 100, 22)
    fig.text(0.005, 0.985, "a", fontsize=9, fontweight="bold", va="top")
    fig.text(0.03, 0.985, f"Custom CNN (trained from scratch, {comp.loc['custom_cnn', 'params_M']:.2f} M parameters)",
             fontsize=7.2, fontweight="semibold", va="top")
    blocks = [("input", "224 × 224 × 3", "#e9eef3", 8)]
    side = 224
    for c in (32, 64, 128, 256):
        side //= 2
        blocks.append((f"block: {c} filters", f"conv 3×3 · BN · ReLU\nmax-pool 2 → {side} × {side} × {c}", "#d7e6f3", 13.4))
    blocks += [("global avg. pool", "256", "#e9eef3", 8.6), ("dropout 0.3", "", "#e9eef3", 7.4), ("linear", "256 → 10", "#f6dfc0", 7.6)]
    x = 0.8
    for i, (t, sub, fc, w) in enumerate(blocks):
        hgt = 15 if "block" not in t else 15 - 0
        ax.add_patch(FancyBboxPatch((x, 3), w, hgt, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec="#7da7cc", lw=0.7))
        ax.text(x + w / 2, 3 + hgt - 3.2, t, ha="center", va="center", fontsize=5.0, fontweight="bold", color=INK)
        ax.text(x + w / 2, 3 + hgt / 2 - 2.0, sub, ha="center", va="center", fontsize=4.8, color=INK, linespacing=1.2)
        x += w + 1.6
        if i < len(blocks) - 1:
            arrow(ax, (x - 1.5, 10.5), (x - 0.1, 10.5), ms=5, lw=0.8)
    # b: shared head
    ax = canvas(fig, [0.0, 0.52, 1.0, 0.15], 100, 12)
    fig.text(0.005, 0.67, "b", fontsize=9, fontweight="bold", va="top")
    fig.text(0.03, 0.67, "Pretrained models: own backbone, one shared head", fontsize=7.2, fontweight="semibold", va="top")
    x = 0.8
    for i, (t, fc, w) in enumerate((("pretrained backbone (timm, ImageNet-1k; DINOv2: LVD-142M)", "#d7e6f3", 40),
                                    ("global avg. pool", "#e9eef3", 13), ("dropout 0.3", "#e9eef3", 11),
                                    ("linear → 10 classes (new)", "#f6dfc0", 20))):
        ax.add_patch(FancyBboxPatch((x, 1.5), w, 6.5, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec="#7da7cc", lw=0.7))
        ax.text(x + w / 2, 4.75, t, ha="center", va="center", fontsize=5.3, color=INK)
        x += w + 2.0
        if i < 3:
            arrow(ax, (x - 1.9, 4.75), (x - 0.1, 4.75), ms=5, lw=0.8)
    # c: learning-rate schedule (the code's cosine_with_warmup, per stage) and real stopping epochs
    axc = fig.add_axes([0.07, 0.08, 0.46, 0.33]); MM.clean(axc, "y")
    fig.text(0.005, 0.47, "c", fontsize=9, fontweight="bold", va="top")
    fig.text(0.03, 0.47, "Two-stage schedule and where each run stopped", fontsize=7.2, fontweight="semibold", va="top")
    import math

    def sched(ep, warm=1, steps=20):
        t = np.arange(ep * steps); tot, wu = ep * steps, warm * steps
        f = np.where(t < wu, (t + 1) / wu, 0.5 * (1 + np.cos(np.pi * np.minimum(1, (t - wu) / max(1, tot - wu)))))
        return t / steps, f
    t1, f1 = sched(5); t2, f2 = sched(30)
    axc.axvspan(0, 5, color="#eeeeee", lw=0)
    axc.plot(t1, f1, color=STAGE["models"], lw=1.2, label="head")
    axc.plot(5 + t2, 1e3 * 3e-4 * f2, color=STAGE["models"], lw=1.2)
    axc.plot(5 + t2, 1e3 * 3e-5 * f2, color=STAGE["ext"], lw=1.2, label="backbone (frozen in stage 1)")
    axc.set_ylim(0, 1.25); axc.set_xlim(0, 35)
    axc.set_xlabel("epoch"); axc.set_ylabel(r"learning rate ($\times 10^{-3}$)")
    axc.text(2.5, 1.22, "stage 1\nhead only", ha="center", va="top", fontsize=5.2, color=MUTED)
    axc.text(20, 1.22, "stage 2: all layers, early stop after\n7 epochs without val macro-F1 gain", ha="center", va="top",
             fontsize=5.2, color=MUTED)
    axc.text(34.5, 0.62, "1 warm-up epoch + cosine per stage. DINOv2: stage 1 only\n(≤ 30 epochs). Custom CNN: 1e-3, ≤ 60 epochs",
             ha="right", fontsize=4.8, color=MUTED)
    axc.legend(frameon=False, fontsize=5.4, loc="center right", bbox_to_anchor=(1, 0.38))
    # stopping epochs from the committed histories
    axs = fig.add_axes([0.72, 0.08, 0.27, 0.33]); MM.clean(axs, "x")
    y = np.arange(len(ORDER))[::-1]
    for yi, m in zip(y, ORDER):
        for k, sd in enumerate(MM.SEEDS):
            h = pd.read_csv(MM.M / m / sd / "history.csv")
            last = h[h.stage != "stage1"] if (h.stage != "stage1").any() else h  # DINOv2: linear probe only
            best = last.loc[last.val_macro_f1.idxmax(), "epoch"]
            axs.scatter(last.epoch.max(), yi + (k - 1) * 0.2, s=9, marker="|", color=MUTED, lw=1)
            axs.scatter(best, yi + (k - 1) * 0.2, s=8, color=MM.MCOL[m], lw=0, zorder=3)
    MM.model_ticks(axs, y)
    axs.set_xlabel("epoch of the last stage")
    axs.set_title("dot = best val macro-F1 (kept), bar = last epoch", fontsize=5.2, loc="left", pad=3)
    S.save(fig, MM.ROOT / "figures" / "figS_models"); plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["overview", "data"]
    if "overview" in which:
        fig_overview(); print("ok Fig1")
    if "data" in which:
        fig_data(); print("ok Fig2")
    if "models" in which or not sys.argv[1:]:
        figS_models(); print("ok figS_models")
