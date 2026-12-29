"""Method figures as draw.io diagrams: workflow (Fig. 1), dataset and split (Fig. 2), preprocessing and augmentation
(Fig. 3), web app (Fig. 14) and model schematic (Supplementary Fig. S27).

    python tools/make_method.py [workflow data prep webapp models]     # .drawio, .pdf and .png; needs DRAWIO_WEBAPP (drawio.py)

This script writes the .drawio files, so running it again overwrites changes made by hand in draw.io. To export a file that
was changed by hand, use ``python tools/drawio.py FILE.drawio`` instead.

Everything drawn here is what the code does: the photos are the notebook 13 exports (FIG_PHOTOS), the augmentations are real
draws of ``beanpaper.data.train_transform``, the plant masks are computed with the same IS-Net weights and code as the stress
tests (``beanpaper.stress.isnet_mask``), and the numbers are read from the committed audit and result files.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_main as MM  # noqa: E402  (style, palette, paths)
from drawio import INK, MIN_FONT, MUTED, PX_PER_MM, Diagram, bullets, export, two  # noqa: E402
from make_main import CLASSES, CLS_COL, CTXT, FAM_COL, FAMILY, NAME, ORDER, OUT, PHOTOS, PICK, PLANT_PART, SHORT, A, R, S, dark, fit  # noqa: E402

sys.path.insert(0, str(MM.ROOT / "src"))
from beanpaper import data as D  # noqa: E402
from beanpaper.stress import _apply, isnet_mask, isnet_model  # noqa: E402
from beanpaper.train import DEFAULTS as TR  # noqa: E402

SPLIT_COL = dict(S.SPLIT_COLORS)  # same as every other split figure
STAGE = {"data": "#3D4B5C", "prep": "#00797F", "models": "#0072B2", "eval": "#009E73", "shortcut": "#8E44AD",
         "xai": "#C51B7D", "ext": "#D55E00", "app": "#B87500"}
MASKS = Path("/tmp/fig_masks")
SUPP_OUT = MM.ROOT / "figures"
AUG_SEED = 3  # a draw in which every step can be seen


def tint(c, f=0.12):
    """Pale version of a colour for fills."""
    r, g, b = plt.matplotlib.colors.to_rgb(c)
    return plt.matplotlib.colors.to_hex([1 - f * (1 - v) for v in (r, g, b)])


def hexd(c, f=0.75):
    return plt.matplotlib.colors.to_hex(dark(c, f))


def node(d, x, y, w, h, value, col, parent=None, f=0.12, **kw):
    return d.box(x, y, w, h, value, fill=tint(col, f), stroke=col, parent=parent, **kw)


def write(d, path):
    d.save(path); export(path); print("ok", path.name)


# ----------------------------------------------------------------------------------------------- photos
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


def augment_steps(img, seed):
    """The image after each random step of the training transform (one real draw, in the order of the code)."""
    cfg = cfg224(); torch.manual_seed(seed)
    x, out = img, []
    for t in D.train_transform(cfg).transforms:
        x = t(x)
        out.append((type(t).__name__, x))
    steps = {k: v for k, v in out if k not in ("ToDtype", "Normalize")}
    arr = lambda k: steps[k].permute(1, 2, 0).numpy()  # noqa: E731
    return [arr("RandomResizedCrop"), arr("RandomVerticalFlip"), arr("RandomRotation"), arr("ColorJitter")]


def copies(n):
    return [(f, f.stem.split("_")[1]) for f in sorted((PHOTOS / "copies" / "Bean_Halo_Blight" / "g00408").glob("*.jpg"))[:n]]


def stage2_lr():
    """Backbone learning rate of stage 2 per fine-tuned model, from the saved run configs; the head uses 10 times as much."""
    lr = {}
    for f in (R / "run_configs").glob("*.json"):
        c = json.loads(f.read_text())
        if c["mode"] == "finetune":
            assert abs(c["lr_head"] / c["lr_backbone"] - 10) < 1e-6 and lr.setdefault(c["model"], c["lr_backbone"]) == c["lr_backbone"], f
    swin = lr.pop("swin_tiny")
    assert len(lr) == 7 and len(set(lr.values())) == 1, lr
    return lr["vgg16"], swin


def sci(v):
    return f"{v:.0e}".replace("e-0", "e-")


def split_n(man):
    return [int((man.split == s).sum()) for s in ("train", "val", "test")]


# ============================================================================== Fig 1 workflow
def fig_overview():
    man = pd.read_csv(A / "split_manifest.csv")
    rep = json.loads((A / "audit_report.json").read_text())
    strict = len(json.loads((R / "leakfree" / "dino_strict_test_ids.json").read_text()))
    tr, va, te = split_n(man); lf = int(man.leak_free_test.sum())
    d = Diagram("Fig1_workflow", 1044, 1254)

    # ---- 1 sources
    h1 = 274
    p1 = d.panel(4, 4, 300, h1, "Data sources", STAGE["data"], 1)
    src = man.source_guess.value_counts()
    for x, w, c, t, s in ((2, 154, "Bacterial_Pathogen", "Mojumdar et al.", f"public, PNG<br>{src['public_[37]']:,} images"),
                          (156, 142, "Gourd_Gray_Mold", "Authors", f"phone, JPG<br>{src['authors_phone']:,} images")):
        d.image(x + w / 2 - 35, 45, 70, 87, fit(sample(c), 70 / 87), p1)
        d.text(x, 134, w, 74, two(t, s), p1, align="center")
    node(d, 12, 212, 276, 54, "5 hyacinth bean classes<br>5 bottle gourd classes", STAGE["data"], p1, f=0.08)

    # ---- 2 audit and split
    p2 = d.panel(332, 4, 708, h1, "Audit and grouped split", STAGE["data"], 2)
    files, imgs, groups, split = [node(d, x, y, w, 54, t, STAGE["data"], p2, f=f) for x, y, w, f, t in (
        (12, 46, 110, 0.10, f"<b>{rep['files_found']:,} files</b>"),
        (142, 46, 262, 0.10, two(f"{rep['kept']:,} images", f"{rep['dropped']['exact duplicate (same class)']} exact duplicates removed")),
        (424, 46, 274, 0.10, two(f"{rep['groups']:,} groups", "near-duplicates, phone bursts")),
        (448, 212, 248, 0.22, two("70 / 15 / 15 grouped split", f"{tr:,} / {va} / {te} images")))]
    d.edge(files, imgs, parent=p2); d.edge(imgs, groups, parent=p2); d.edge(groups, split, parent=p2, out=(0.55, 1), into=((424 + 0.55 * 274 - 448) / 248, 0))
    for j, (f, sp) in enumerate(copies(4)):
        d.image(12 + (j % 2) * 57, 120 + (j // 2) * 57, 52, 52, square(Image.open(f).convert("RGB")), p2, frame=SPLIT_COL[sp], lw=3)
    aud = node(d, 142, 118, 262, 78, two("Same-object audit", "repeat photos of one leaf<br>or pod = one object"), STAGE["eval"], p2)
    leak = node(d, 142, 212, 262, 54, two("Leak-free test subset", f"{lf} of {te} images"), STAGE["eval"], p2, f=0.25)
    d.edge(imgs, aud, parent=p2); d.edge(aud, leak, parent=p2); d.edge(split, leak, parent=p2)

    # ---- 3 preprocessing and augmentation
    y3, h3 = 4 + h1 + 24, 182
    p3 = d.panel(4, y3, 1036, h3, "Preprocessing and augmentation", STAGE["prep"], 3)
    img = sample("Bean_Yellow_Mosaic")
    d.text(10, 52, 170, 110, two("Standardised", "768 × 960 JPEG,<br>no EXIF, same for<br>both sources"), p3, align="right")
    a0 = d.image(192, 48, 98, 122, img, p3)
    ev = d.image(346, 46, 60, 60, eval_view(img), p3)
    d.text(560, 46, 470, 60, two("Validation, test", "resize and centre crop to 224 px, no augmentation"), p3)
    tiles = [d.image(346 + j * 67, 113, 62, 62, a, p3) for j, a in enumerate(augment(img, 3, seed=3))]
    d.text(560, 107, 470, 72, two("Training only: random draws", "crop, flips, rotation ±20°,<br>brightness, contrast, saturation"), p3)
    d.edge(a0, ev, parent=p3, out=(1, 0.3), into=(0, 0.5)); d.edge(a0, tiles[0], parent=p3, out=(1, 0.7), into=(0, 0.5))

    # ---- 4 training
    y4, h4 = y3 + h3 + 24, 334
    p4 = d.panel(4, y4, 1036, h4, f"Training: 10 architectures × {len(MM.SEEDS)} seeds, one recipe", STAGE["models"], 4)
    B = STAGE["models"]; lr_cnn, lr_swin = stage2_lr()
    y0, H4 = 46, 252
    lanes = [([m for m in ORDER if m not in ("dinov2_small", "custom_cnn")], y0, 128), (["dinov2_small"], y0 + 136, 54), (["custom_cnn"], y0 + 198, 54)]
    fin = node(d, 882, y0, 144, H4, "<b>Best epoch</b><br>by validation<br>macro-F1<br>is kept", B, p4, f=0.30)
    names = {"dinov2_small": "DINOv2 ViT-S/14", "custom_cnn": "Custom CNN"}
    for ms, y, h in lanes:
        lane = d.box(12, y, 366, h, "", fill="#F6F8FA", stroke="#D3DAE1", parent=p4, strokeWidth=1)
        one = len(ms) == 1
        for k, m in enumerate(ms):
            c = FAM_COL[FAMILY[m]]
            d.box(5 + (k % 2) * 180, (h - 32) / 2 if one else 4 + (k // 2) * 30.5, 176, 32 if one else 28.5, names[m] if one else NAME[m],
                  fill=tint(c, 0.18), stroke=c, parent=lane, fontColor=hexd(c, 0.6), strokeWidth=1, arc=5, spacing=0)
        if one:
            d.text(190, 0, 174, h, {"dinov2_small": "foundation model,<br>LVD-142M weights", "custom_cnn": "small baseline,<br>random weights"}[ms[0]], lane, color=MUTED)
        if not one:
            s1 = node(d, 402, y, 206, h, two("Stage 1: head only", f"ImageNet-1k weights,<br>{TR['stage1_epochs']} epochs, lr 1e-3"), B, p4)
            last = node(d, 632, y, 226, h, two("Stage 2: all layers", f"≤ {TR['stage2_epochs']} epochs, patience {TR['patience']},<br>lr {sci(lr_cnn)} (Swin-T {sci(lr_swin)}),<br>head 10 × higher"), B, p4, f=0.2)
            d.edge(lane, s1, parent=p4); d.edge(s1, last, parent=p4)
        else:
            t = (("Linear probe: head only</b>, backbone frozen<b>", f"≤ {TR['probe_epochs']} epochs, patience {TR['patience']}, lr 1e-3") if ms[0] == "dinov2_small" else
                 ("From scratch: all layers</b>, no pretraining<b>", f"≤ {TR['scratch_epochs']} epochs, patience {TR['scratch_patience']}, lr 1e-3"))
            last = node(d, 402, y, 456, h, two(*t), B, p4)
            d.edge(lane, last, parent=p4)
        d.edge(last, fin, parent=p4, out=(1, 0.5), into=(0, (y + h / 2 - y0) / H4))
    d.text(12, y0 + H4 + 3, 1012, 28, "224 px input · AdamW · cosine schedule, one warm-up epoch · class-weighted cross-entropy, label smoothing 0.1", p4, color=MUTED, align="center")

    # ---- 5-9 evaluation: three panels, then two; the arrows to the lower row run between the upper panels
    ya = y4 + h4 + 24; ha = 219; yb = ya + ha + 16; hb = 1250 - yb
    w = 332
    P = [d.panel(x, y, ww, h, t, STAGE[k], n) for n, (x, y, ww, h, t, k) in enumerate((
        (4, ya, w, ha, "Accuracy, statistics", "eval"), (356, ya, w, ha, "Shortcuts, robustness", "shortcut"), (708, ya, w, ha, "Explanations", "xai"),
        (4, yb, 612, hb, "Other datasets", "ext"), (636, yb, 404, hb, "Web app", "app")), 5)]
    for k, (n, t) in enumerate(((te, "test"), (lf, "leak-free"), (strict, "strict"))):
        node(d, 9 + k * 106, 42, 102, 48, two(str(n), t), STAGE["eval"], P[0], f=0.18, spacing=0)
    txt = lambda p, x, y, ww, L: d.text(x, y, ww, 24 * len(L), bullets(L), p, valign="top")  # noqa: E731
    txt(P[0], 9, 92, 322, ["grouped 5-fold cross-validation", "95% bootstrap intervals", "McNemar tests, Holm correction", "macro-F1, MCC, calibration", "size and speed"])
    im, m = mask_of("Gourd_Blossom_Rot")
    cam, ph = cam_tile()
    pairs = [(P[1], [(np.asarray(_apply(im, m.astype(float), "fg_white", 0)), "plant<br>only"), (np.asarray(_apply(im, m, "bg_only", 0)), "back-<br>ground")],
              ["plant, border or background only", "noise, blur, JPEG, light changes", "background-free retraining"]),
             (P[2], [(ph, "test<br>photo"), (cam, "Layer-<br>CAM")],
              ["Grad-, Layer- and Score-CAM", "map energy on the plant", "deletion test vs. random maps"])]
    for p, ims, L in pairs:
        for j, (v, t) in enumerate(ims):
            d.image(12 + j * 160, 47, 70, 84, fit(Image.fromarray(np.asarray(v)), 70 / 84), p)
            d.text(87 + j * 160, 47, 76, 84, t, p, color=MUTED)
        txt(p, 9, 138, 322, L)
    for j, (s, c, t) in enumerate((("hasan2024", "Gourd_Downy_Mildew", "Hasan 2024"), ("ewu2024", "Bean_Yellow_Mosaic", "EWU 2024"))):
        d.image(24 + j * 112, 43, 82, hb - 71, fit(Image.fromarray(ext_photo(s, c)), 82 / (hb - 71)), P[3])
        d.text(10 + j * 112, hb - 27, 110, 24, t, P[3], align="center", color=MUTED)
    txt(P[3], 244, 54, 362, ["four sets of other groups, no retraining", "few-shot: 5, 10, 20 photos per class", "iBean benchmark"])
    hp = hb - 48
    phone = d.box(10, 45, 60, hp, "", fill="#2B2F36", stroke="#2B2F36", parent=P[4], arc=8)
    d.image(4, 8, 52, hp - 22, fit(sample("Bean_Halo_Blight"), 52 / (hp - 22)), phone, frame="none")
    txt(P[4], 78, 43, 324, ["ConvNeXt-T, trained again<br>with photos of other groups", "runs in the phone browser, also<br>without internet"])

    # ---- links between the panels
    d.edge(p1, p2, out=(1, 0.5), into=(0, 0.5), lw=3)
    d.edge(p2, p3, out=(0.5, 1), into=((332 + 354 - 4) / 1036, 0), lw=3); d.edge(p3, p4, out=(0.5, 1), into=(0.5, 0), lw=3)
    for p, x, x0, ww in ((P[0], 170, 4, w), (P[1], 522, 356, w), (P[2], 874, 708, w), (P[3], 346, 4, 612), (P[4], 698, 636, 404)):
        d.edge(p4, p, out=((x - 4) / 1036, 1), into=((x - x0) / ww, 0), lw=3)
    write(d, OUT / "Fig1.drawio")


# ============================================================================== Fig 2 dataset, audit, split
def fig_data():
    man = pd.read_csv(A / "split_manifest.csv")
    rep = json.loads((A / "audit_report.json").read_text())
    strict = len(json.loads((R / "leakfree" / "dino_strict_test_ids.json").read_text()))
    tr, va, te = split_n(man); lf = int(man.leak_free_test.sum())
    d = Diagram("Fig2_dataset", 1044, 1162)
    D_, G = STAGE["data"], STAGE["eval"]

    # ---- a: class cards
    d.label("a", "Ten classes, their source and their split", 2)
    for x, s, t in ((700, "train", "training"), (816, "val", "validation"), (948, "test", "test")):
        d.box(x, 10, 16, 16, "", fill=SPLIT_COL[s], stroke="none", arc=2)
        d.text(x + 21, 5, 92, 26, t)
    cw, ch, gap = 200, 220, 9
    for r, (crop, latin) in enumerate((("Hyacinth bean", "Lablab purpureus"), ("Bottle gourd", "Lagenaria siceraria"))):
        y = 36 + r * (ch + 38)
        d.text(4, y, 600, 28, f"<b>{crop}</b> (<i>{latin}</i>)", size=21, color=hexd(CLS_COL[CLASSES[5 * r]], 0.8))
        for k, c in enumerate(CLASSES[5 * r:5 * r + 5]):
            m = man[man.label == c]; n = len(m); col = CLS_COL[c]; src = m.source_guess.value_counts()
            card = d.box(4 + k * (cw + gap), y + 30, cw, ch, "", fill="#FFFFFF", stroke=col, container=1, collapsible=0)
            d.text(7, 5, cw - 10, 26, SHORT[c], card, color=hexd(col, 0.72), bold=True)
            d.image(6, 40, 76, 98, fit(sample(c), 76 / 98), card, frame="none")
            so = [f"{t} {src[s]}" for s, t in (("public_[37]", "public"), ("authors_phone", "own")) if s in src]
            d.text(86, 32, cw - 88, 122, f'{PLANT_PART[c].lower()}<br><b>{n} images</b><br>'
                   f'<font color="{MUTED}">{"<br>".join(so)}<br>{m.copy_group.nunique()} objects</font>', card)
            x, W = 8, cw - 16
            for j, s in enumerate(("train", "val", "test")):              # bar to scale; the counts stand below it
                q = int((m.split == s).sum())
                d.box(x, 162, W * q / n, 16, "", fill=SPLIT_COL[s], stroke="#FFFFFF", parent=card, rounded=0, strokeWidth=1)
                d.text(8 + (0, 78, 131)[j], 182, (70, 50, W - 131)[j], 26, str(q), card, color=hexd(SPLIT_COL[s], 0.72), bold=True, align=("left", "center", "right")[j])
                x += W * q / n
    y = 36 + 2 * (ch + 38)
    d.text(4, y, 1036, 50, "public = Mojumdar et al. (PNG) · own = the authors' phone photos (JPG)<br>objects = distinct leaves, pods or fruits (lower bound)", color=MUTED)

    # ---- b: audit and split
    y = 618
    d.label("b", "Audit and grouped 70 / 15 / 15 split", y)
    ys, hs = y + 38, 106
    spec = [(4, 108, f"<b>{rep['files_found']:,} files</b>"),
            (138, 190, two(f"{rep['kept']:,} images", f"{rep['dropped']['exact duplicate (same class)']} exact duplicates<br>removed<br>(same MD5)")),
            (354, 262, two(f"{rep['groups']:,} groups", "near-duplicates (pHash ≤ 6,<br>dHash ≤ 8, colour ≤ 10) and<br>phone bursts ≤ 3 s")),
            (642, 204, two("Split by group", "20 stratified folds:<br>14 / 3 / 3; no group is<br>in two splits"))]
    ids = [node(d, x, ys, w, hs, t, D_, f=0.08 + 0.05 * k) for k, (x, w, t) in enumerate(spec)]
    for a, b in zip(ids, ids[1:]):
        d.edge(a, b)
    for k, (s, n, t) in enumerate((("train", tr, "training"), ("val", va, "validation"), ("test", te, "test"))):
        q = d.box(886, ys + k * 37, 154, 32, f"<b>{n:,}</b> {t}", fill=SPLIT_COL[s], stroke="none", arc=6, fontColor="#FFFFFF" if s != "val" else INK)
        d.edge(ids[-1], q, out=(1, 0.5), into=(0, 0.5))

    # ---- c: same-object audit
    y = 784
    d.label("c", "Same-object audit after the split, for a leak-free test subset", y)
    for j, (f, sp) in enumerate(copies(8)):
        d.image(6 + j * 95, y + 40, 86, 86, square(Image.open(f).convert("RGB")), frame=SPLIT_COL[sp], lw=3.5)
        d.text(j * 95, y + 129, 98, 24, {"train": "training", "val": "validation"}.get(sp, sp), align="center", color=hexd(SPLIT_COL[sp], 0.72))
    d.text(776, y + 36, 266, 122, "Eight photos of <b>one halo blight leaf</b>, taken in slightly different positions. Frame colour = split.")
    d.text(4, y + 160, 1036, 28, "The near-duplicate rule in b does not always join such repeat photos, so one leaf can be in two splits.")
    ys, hs = y + 200, 106
    pairs = rep["invariant_copy_pairs"]
    spec = [(4, 128, two(f"{rep['kept']:,}<br>images", "all three<br>splits")),
            (156, 222, two("Same-object search", f"plant turned to its<br>main axis, flip-invariant<br>pHash ≤ {rep['invariant_max_d']} bits")),
            (402, 176, two(f"{man.copy_group.nunique():,} objects", f"{pairs:,} image pairs")),
            (602, 206, two(f"− {te - lf} test images", "with a repeat photo in<br>training or validation"))]
    ids = [node(d, x, ys, w, hs, t, G, f=0.08 + 0.05 * k) for k, (x, w, t) in enumerate(spec)]
    for a, b in zip(ids, ids[1:]):
        d.edge(a, b)
    out = d.box(832, ys, 208, hs, two(f"Leak-free test: {lf}", f"DINOv2-strict: {strict}", color="#FFFFFF"), fill=G, stroke="none", fontColor="#FFFFFF")
    d.edge(ids[-1], out)
    d.text(4, ys + hs + 8, 1036, 52, f"Both test sets are reported: all {te} images and the leak-free subset. Look-alike pods can be joined, so the "
           f"number of objects is a minimum and {te - lf} is a maximum.", color=MUTED, valign="top")
    write(d, OUT / "Fig2.drawio")


# ============================================================================== Fig 3 preprocessing, augmentation
def fig_prep():
    conf = pd.read_csv(A / "confound_tests.csv")
    d = Diagram("Fig3_preprocessing_augmentation", 1044, 1190)
    T = STAGE["prep"]

    # ---- a: standardisation
    d.label("a", "Standardisation: one size, one shape and one file format for both sources", 2)
    src = []
    for k, (c, s, t, u) in enumerate((("Bean_Yellow_Mosaic", "authors_phone", "Phone JPG (own)", "3060 × 4080, EXIF"), ("Bean_Halo_Blight", "public_[37]", "Public PNG", "768 × 960"))):
        col = S.SOURCE_COLORS[s]
        src.append(node(d, 4, 40 + k * 80, 244, 72, "", col, f=0.16, container=1, collapsible=0))
        d.image(5, 4, 51, 64, sample(c), src[-1], frame=col, lw=1.5)
        d.text(62, 0, 180, 72, two(t, u), src[-1], align="center")
    steps = [("1  Orientation", "apply the<br>EXIF rotation<br>tag"), ("2  Portrait", "turn landscape<br>photos upright"), ("3  Resize", "short side<br>768 px<br>(Lanczos)"),
             ("4  Crop", "centre, 4 : 5<br>768 × 960 px"), ("5  Save", "JPEG, quality<br>95, 4:4:4,<br>no EXIF")]
    ids = [node(d, 278 + k * 154.5, 62, 144, 108, two(a, b), T, f=0.08 + 0.05 * k, spacing=0) for k, (a, b) in enumerate(steps)]
    d.edge(src[0], ids[0], out=(1, 0.5), into=(0, 14 / 108)); d.edge(src[1], ids[0], out=(1, 0.5), into=(0, 94 / 108))
    for a, b in zip(ids, ids[1:]):
        d.edge(a, b, endSize=3)

    # ---- b: augmentation
    y = 212
    d.label("b", "Augmentation: random, made during training, only for training images", y)
    g = SPLIT_COL["train"]
    p = d.panel(4, y + 36, 1036, 432, "Training images: a new random version in every epoch", g)
    img = sample("Bean_Yellow_Mosaic")
    prev = d.image(35, 48, 106, 132, img, p)
    d.text(4, 184, 168, 52, two("Standardised", "768 × 960 px"), p, align="center", valign="top")
    names = [("Random crop", "70–100% of area,<br>ratio 3:4 to 4:3,<br>to 224 × 224 px"), ("Random flips", "horizontal and<br>vertical, each<br>with p = 0.5"),
             ("Random rotation", "up to ±20°,<br>corners filled<br>white"), ("Colour jitter", "brightness ±20%,<br>contrast ±20%,<br>saturation ±10%")]
    for k, (a, (t, s)) in enumerate(zip(augment_steps(img, AUG_SEED), names)):
        q = d.image(194 + k * 171, 48, 132, 132, a, p)
        d.text(175 + k * 171, 184, 170, 100, two(t, s), p, align="center", valign="top")
        d.edge(prev, q, parent=p); prev = q
    n = node(d, 872, 62, 154, 104, two("Normalise", "mean and SD of<br>each pretrained<br>model"), g, p)
    d.edge(prev, n, parent=p)
    d.text(14, 286, 1010, 26, "<b>Eight random versions of the same photo</b> (real output of the training code)", p)
    for j, a in enumerate(augment(img, 8, seed=3)):
        d.image(17 + j * 127.6, 314, 111, 111, a, p)
    g = STAGE["data"]
    y2 = y + 36 + 432 + 12
    p = d.panel(4, y2, 560, 196, "Validation and test: no augmentation", g)
    a0 = d.image(14, 46, 75, 94, img, p)
    a1 = d.image(136, 46, 94, 94, eval_view(img), p)
    n = node(d, 290, 53, 252, 80, two("Normalise", "mean and SD of each<br>pretrained model"), g, p)
    d.edge(a0, a1, parent=p); d.edge(a1, n, parent=p)
    d.text(14, 143, 540, 50, "<b>Resize and centre crop</b> to 224 × 224 px,<br>always the same for a photo", p)
    q = d.panel(576, y2, 464, 196, "Not used", "#8A95A1")
    d.text(10, 42, 450, 150, bullets(["no offline copies: no augmented image is saved, so none can reach validation or test",
                                      "no oversampling or synthetic images: class sizes are balanced by weights in the training loss",
                                      "no denoising or sharpening"]), q)

    # ---- c: metadata clue before / after
    y = y2 + 196 + 14
    d.label("c", "File clues before and after", y)
    c0 = conf[conf.name.str.startswith("metadata")].set_index(["images", "target"]).balanced_accuracy * 100
    x0, W, yb = 76, 320, y + 66
    for x, w, c, t in ((4, 110, "#B4BCC5", "original files"), (154, 120, T, "standardised")):
        d.box(x, y + 40, 16, 16, "", fill=c, stroke="none", arc=2); d.text(x + 21, y + 35, w, 26, t)
    d.cell(312, y + 38, 2, 20, "", base="line;direction=north;", strokeColor=INK, strokeWidth=2, dashed=1)
    d.text(322, y + 35, 70, 26, "chance")
    for v in (0, 50, 100):
        d.cell(x0 + W * v / 100 - 1, yb, 2, 114, "", base="line;direction=north;", strokeColor="#AEB6BF" if v == 0 else "#E1E5E9", strokeWidth=1)
        d.text(x0 + W * v / 100 - 30, yb + 115, 60, 24, f"{v}%", align="center", color=MUTED)
    for i, (t, tgt, ch) in enumerate((("Source", "source_guess", 50), ("Class", "label", 10))):
        yy = yb + 4 + i * 56
        d.text(0, yy, 68, 50, t, align="right")
        for j, (im, c) in enumerate((("original", "#B4BCC5"), ("standardized", T))):
            v = c0[(im, tgt)]
            d.box(x0, yy + j * 25, W * v / 100, 23, "", fill=c, stroke="none", rounded=0)
            d.text(x0 + W * v / 100 + 6, yy + j * 25, 56, 23, f"{v:.0f}%", bold=True)
        d.cell(x0 + W * ch / 100 - 1, yy - 3, 2, 54, "", base="line;direction=north;", strokeColor=INK, strokeWidth=2, dashed=1)
    d.text(4, yb + 140, 470, 50, "Balanced accuracy of a classifier that sees<br>only size, format and EXIF", color=MUTED, valign="top")

    # ---- d: plant masks
    x = 490
    d.label("d", "Plant masks for the shortcut tests", y, x=x)
    im, m = mask_of("Gourd_Blossom_Rot")
    views = [(np.asarray(im), "Photo"), (np.where(m[..., None], 40, 235).astype(np.uint8).repeat(3, 2), "IS-Net<br>mask"),
             (np.asarray(_apply(im, m.astype(float), "fg_white", 0)), "Plant on<br>white"), (np.asarray(_apply(im, m, "bg_only", 0)), "Background<br>only")]
    ids = []
    for j, (v, t) in enumerate(views):
        xx = (494, 638, 782, 918)[j]
        ids.append(d.image(xx, y + 40, 120, 150, fit(Image.fromarray(v), 120 / 150)))
        d.text(xx - 6, y + 194, 132, 50, t, align="center", valign="top")
    d.edge(ids[0], ids[1]); d.edge(ids[1], ids[2])
    write(d, OUT / "Fig3.drawio")


# ============================================================================== Fig 14 web app
def fig_webapp():
    """Screens of the finished app, saved in FIG_PHOTOS/webapp by "webapp_tools/check_app.py screens" of the app repository.

    To exchange a screen, replace the PNG and run this function again, or use Edit Image in draw.io; the phones take the
    height of the screenshots."""
    C = STAGE["app"]
    screens = [("a", "Add a photo", "upload", "Take a photo or choose one."),
               ("b", "Result", "result", "One class, how sure the app is, and a map of where the model looked."),
               ("c", "Advice", "advice", "Symptoms, what to do now, and prevention; also as a PDF report with preview."),
               ("d", "Not recognised", "unknown", "No disease and no remedy; the app asks for the plant.")]
    shots = [Image.open(PHOTOS / "webapp" / f"{f}.png") for _, _, f, _ in screens]
    pw, sw = 251, 237
    sh = round(sw * max(im.height / im.width for im in shots))
    y = 36 + sh + 34 + 86
    d = Diagram("Fig14_webapp", 1044, y + 362)
    for k, ((l, t, _, s), im) in enumerate(zip(screens, shots)):
        x = 4 + k * 261.6
        d.label(l, t, 2, x=x)
        ph = d.box(x, 36, pw, sh + 34, "", fill="#2B2F36", stroke="#2B2F36", arc=16, container=1, collapsible=0)
        d.image(7, 20, sw, sw * im.height / im.width, im, ph, frame="none", px=4.5, quality=93)
        d.box(pw / 2 - 22, 8, 44, 5, "", fill="#5B6673", stroke="none", parent=ph, arc=2)
        d.text(x + 2, 36 + sh + 38, pw - 2, 76, s, valign="top")

    # ---- e: flow
    d.label("e", "How the app works", y)
    g = d.box(4, y + 36, 1036, 322, "", fill="#FBF8F2", stroke=C, dashed=1, container=1, collapsible=0)
    d.text(10, 6, 1016, 28, "Every step runs on the phone, in the web browser. The photo is never uploaded.", g, color=MUTED, align="center")
    y, h, dh = 54, 134, 150
    a = node(d, 8, y, 98, h, two("Photo", "camera<br>or gallery"), C, g)
    b = node(d, 130, y, 150, h, two("Preparation", "close-up of a<br>small plant,<br>centre crop<br>to 224 px"), C, g)
    c = node(d, 304, y, 176, h, two("ConvNeXt-T", "plant score,<br>10 class proba-<br>bilities, map"), C, g, f=0.25)
    ask = lambda x, w, t: d.cell(x, y + h / 2 - dh / 2, w, dh, t, g, base="rhombus;", whiteSpace="wrap", fillColor="#FFF6E0", strokeColor=C, strokeWidth=1.5)  # noqa: E731
    q1, q2 = ask(504, 156, "Bean or<br>gourd?"), ask(700, 156, "One class<br>at least<br>81%?")
    ok = node(d, 896, y, 132, h, two("Result", "class, map,<br>advice, PDF"), STAGE["eval"], g, f=0.18)
    no1 = node(d, 452, 230, 250, 82, two("No bean or gourd found", "asks for another photo"), "#C0392B", g, f=0.12)
    no2 = node(d, 718, 230, 310, 82, two("Not recognised", "asks for the plant or a new photo"), "#C0392B", g, f=0.12)
    for u, v in ((a, b), (b, c), (c, q1), (q1, q2), (q2, ok)):
        d.edge(u, v, parent=g)
    d.edge(q1, no1, "", parent=g, out=(0.5, 1), into=((504 + 78 - 452) / 250, 0)); d.edge(q2, no2, "", parent=g, out=(0.5, 1), into=((700 + 78 - 718) / 310, 0))
    d.text(660, 90, 38, 24, "yes", g, color=MUTED, align="center"); d.text(856, 90, 38, 24, "yes", g, color=MUTED, align="center")
    d.text(590, 200, 34, 24, "no", g, color=MUTED); d.text(786, 200, 34, 24, "no", g, color=MUTED)
    write(d, OUT / "Fig14.drawio")


# ============================================================================== Fig S27 models and training
def schedule_plot(height: int) -> bytes:
    """Learning-rate schedule (the code's cosine_with_warmup, per stage) and stopping epochs from the committed histories.

    ``height`` in diagram units; every label has the font size of the diagram."""
    fs = MIN_FONT / PX_PER_MM / 25.4 * 72
    fig = plt.figure(figsize=(1036 / PX_PER_MM / 25.4, height / PX_PER_MM / 25.4))
    axc = fig.add_axes([0.095, 0.16, 0.40, 0.80]); MM.clean(axc, "y")

    def sched(ep, warm=1, steps=20):
        t = np.arange(ep * steps); tot, wu = ep * steps, warm * steps
        f = np.where(t < wu, (t + 1) / wu, 0.5 * (1 + np.cos(np.pi * np.minimum(1, (t - wu) / max(1, tot - wu)))))
        return t / steps, f
    e1, e2 = TR["stage1_epochs"], TR["stage2_epochs"]
    t1, f1 = sched(e1); t2, f2 = sched(e2)
    axc.axvspan(0, e1, color="#eeeeee", lw=0)
    axc.plot(t1, 1e3 * TR["stage1_lr"] * f1, color=STAGE["models"], lw=1.4, label="head")
    for lr, ls in zip(stage2_lr(), ("-", "--")):
        axc.plot(e1 + t2, 1e4 * lr * f2, color=STAGE["models"], lw=1.4, ls=ls)
        axc.plot(e1 + t2, 1e3 * lr * f2, color=STAGE["ext"], lw=1.4, ls=ls, label="backbone" if ls == "-" else None)
    axc.plot([], [], color=MUTED, lw=1.4, ls="--", label="Swin-T")
    axc.set_ylim(0, 1.7); axc.set_yticks([0, 0.25, 0.5, 0.75, 1]); axc.set_xlim(0, e1 + e2)
    axc.set_xlabel("epoch"); axc.set_ylabel(r"learning rate ($\times 10^{-3}$)")
    axc.text(e1 / 2, 1.68, "stage\n1", ha="center", va="top", fontsize=fs, color=MUTED)
    axc.text(e1 + e2 / 2, 1.68, f"stage 2 (stops after\n{TR['patience']} epochs without gain)", ha="center", va="top", fontsize=fs, linespacing=1.15, color=MUTED)
    axc.legend(frameon=False, fontsize=fs, loc="upper right", bbox_to_anchor=(1.02, 0.87), handlelength=1.4, labelspacing=0.25)
    axs = fig.add_axes([0.71, 0.16, 0.28, 0.70]); MM.clean(axs, "x")
    y = np.arange(len(ORDER))[::-1]
    for yi, m in zip(y, ORDER):
        for k, sd in enumerate(MM.SEEDS):
            h = pd.read_csv(MM.M / m / sd / "history.csv")
            last = h[h.stage != "stage1"] if (h.stage != "stage1").any() else h  # DINOv2: linear probe only
            best = last.loc[last.val_macro_f1.idxmax(), "epoch"]
            axs.scatter(last.epoch.max(), yi + (k - 1) * 0.22, s=26, marker="|", color=MUTED, lw=1.4)
            axs.scatter(best, yi + (k - 1) * 0.22, s=17, color=MM.MCOL[m], lw=0, zorder=3)
    MM.model_ticks(axs, y); axs.set_xlim(0, 62)
    axs.set_xlabel("epoch of the last stage")
    axs.set_title("dot: best validation\nmacro-F1 (kept); bar: last epoch", fontsize=fs, loc="right", pad=5, linespacing=1.15)
    for ax in (axc, axs):
        ax.tick_params(labelsize=fs); ax.xaxis.label.set_size(fs); ax.yaxis.label.set_size(fs)
        for tick in ax.get_yticklabels():
            tick.set_fontsize(fs)
    buf = io.BytesIO()
    with plt.rc_context({"svg.fonttype": "path", "savefig.bbox": None}):
        fig.savefig(buf, format="svg")
    plt.close(fig)
    return buf.getvalue()


def figS_models():
    comp = pd.read_csv(R / "table_compute.csv").set_index("model")
    d = Diagram("FigS27_models", 1044, 1190)
    B, H = STAGE["models"], STAGE["ext"]
    d.label("a", f"Custom CNN: trained from scratch, {comp.loc['custom_cnn', 'params_M']:.2f} M parameters", 2)
    yc = 134
    prev = node(d, 4, yc - 48, 100, 96, two("Input", "224 × 224<br>× 3"), "#7C8A99", spacing=0)
    x, side = 122, 224
    for k, c in enumerate((32, 64, 128, 256)):
        side //= 2
        w, h, dep = 122 + 5 * k, 180 - 12 * k, 14 + 4 * k   # smaller maps, more channels
        q = d.cell(x, yc - h / 2, w, h, two(f"Block {k + 1}", f"{c} filters<br>{side} × {side}<br>× {c}"), base="shape=cube;", size=dep, whiteSpace="wrap", darkOpacity=0.06,
                   darkOpacity2=0.12, fillColor=tint(B, 0.14 + 0.08 * k), strokeColor=B, strokeWidth=1.5, spacing=0, spacingLeft=dep, spacingTop=dep)
        d.edge(prev, q, straight=True, out=None if k == 0 else (1, 0.5), into=(0, 0.5), endSize=3); prev = q; x += w + 18
    for w, t, c in ((84, "Global<br>average<br>pooling", "#7C8A99"), (84, "Dropout<br>0.3", "#7C8A99"), (96, two("Linear", "256 → 10<br>classes"), H)):
        q = node(d, x, yc - 48, w, 96, t, c, f=0.18, spacing=0); d.edge(prev, q, straight=True, out=(1, 0.5), into=(0, 0.5), endSize=3); prev = q; x += w + 18
    d.text(4, 230, 1036, 28, "Each block: 3 × 3 convolution, batch normalisation, ReLU and 2 × 2 max-pooling, which halves the image size.", color=MUTED)

    y = 276
    d.label("b", "Pretrained models: own backbone, one shared head", y)
    N = [NAME[m] for m in ORDER if m not in ("dinov2_small", "custom_cnn")]
    p = node(d, 4, y + 38, 474, 156, two("Backbone with ImageNet-1k weights", ",<br>".join(", ".join(N[i:i + 3]) for i in (0, 3, 6))) + "<br><b>or DINOv2 ViT-S/14</b><br>"
             f'<font color="{MUTED}">(LVD-142M weights, always frozen)</font>', B, f=0.14)
    x, prev = 512, p
    for w, t, c in ((156, "Global average<br>pooling", "#7C8A99"), (92, "Dropout<br>0.3", "#7C8A99"), (212, two("New linear layer", "features → 10 classes"), H)):
        q = node(d, x, y + 72, w, 88, t, c, f=0.18, spacing=0); d.edge(prev, q); prev = q; x += w + 34

    y = 490
    d.label("c", "How each model is trained", y)
    lr_cnn, lr_swin = stage2_lr()
    rows = [("Seven CNNs<br>and Swin-T", 80, [("Stage 1: head only", f"{TR['stage1_epochs']} epochs, lr 1e-3,<br>backbone frozen"),
                                     ("Stage 2: all layers", f"≤ {TR['stage2_epochs']} epochs, patience {TR['patience']}, lr {sci(lr_cnn)} (Swin-T {sci(lr_swin)}),<br>head 10 × higher")]),
            ("DINOv2<br>ViT-S/14", 56, [("Linear probe: head only", f"≤ {TR['probe_epochs']} epochs, patience {TR['patience']}, lr 1e-3")]),
            ("Custom CNN", 56, [("From scratch: all layers", f"≤ {TR['scratch_epochs']} epochs, patience {TR['scratch_patience']}, lr 1e-3")])]
    yy = y + 38
    for t, h, st in rows:
        prev = d.text(4, yy, 140, h, t, bold=True)
        for k, (a, b) in enumerate(st):
            q = node(d, 172 + k * 304, yy, (270, 564)[k] if len(st) == 2 else 868, h, two(a, b), B, f=0.12 + 0.1 * k)
            d.edge(prev, q); prev = q
        yy += h + 10
    y = 754
    d.label("d", "Learning-rate schedule and the epoch where each run stopped (three seeds)", y)
    d.svg(4, y + 34, 1036, 400, schedule_plot(400))
    write(d, SUPP_OUT / "figS_models.drawio")


FIGS = {"workflow": fig_overview, "data": fig_data, "prep": fig_prep, "webapp": fig_webapp, "models": figS_models}

if __name__ == "__main__":
    for k in sys.argv[1:] or FIGS:
        FIGS[k]()
