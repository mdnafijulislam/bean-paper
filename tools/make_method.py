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
from drawio import INK, MUTED, Diagram, bullets, export, two  # noqa: E402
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
    comp = pd.read_csv(R / "table_compute.csv").set_index("model")
    strict = len(json.loads((R / "leakfree" / "dino_strict_test_ids.json").read_text()))
    tr, va, te = split_n(man); lf = int(man.leak_free_test.sum())
    d = Diagram("Fig1_workflow", 1044, 872)

    # ---- 1 sources
    p1 = d.panel(4, 4, 236, 290, "Data sources", STAGE["data"], 1)
    src = man.source_guess.value_counts()
    for j, (c, t, s) in enumerate((("Bacterial_Pathogen", "Mojumdar et al.", f"public, PNG<br>{src['public_[37]']:,} images"),
                                   ("Gourd_Gray_Mold", "Authors", f"phone, JPG<br>{src['authors_phone']:,} images"))):
        x = 12 + j * 110
        d.image(x, 46, 102, 132, fit(sample(c), 102 / 132), p1)
        d.text(x - 4, 182, 110, 52, two(t, s), p1, align="center", valign="top")
    node(d, 12, 240, 212, 40, "5 hyacinth bean classes<br>5 bottle gourd classes", STAGE["data"], p1, f=0.08)

    # ---- 2 audit and split
    p2 = d.panel(260, 4, 400, 290, "Audit and grouped split", STAGE["data"], 2)
    steps = [f"<b>{rep['files_found']:,} files</b>",
             two(f"{rep['kept']:,} images", f"{rep['dropped']['exact duplicate (same class)']} exact duplicates removed"),
             two(f"{rep['groups']:,} groups", "near-duplicates, phone bursts"),
             two("70 / 15 / 15 grouped split", f"{tr:,} / {va} / {te} images")]
    ids = [node(d, 12, 46 + k * 60, 186, 42, t, STAGE["data"], p2, f=0.10 if k < 3 else 0.22) for k, t in enumerate(steps)]
    for a, b in zip(ids, ids[1:]):
        d.edge(a, b, parent=p2)
    for j, (f, sp) in enumerate(copies(3)):
        d.image(222 + j * 57, 46, 52, 52, square(Image.open(f).convert("RGB")), p2, frame=SPLIT_COL[sp], lw=2.5)
    aud = node(d, 222, 106, 166, 60, two("Same-object audit", "repeat photos of one leaf<br>or pod = one object"), STAGE["eval"], p2)
    leak = node(d, 222, 226, 166, 42, two("Leak-free test subset", f"{lf} of {te} images"), STAGE["eval"], p2, f=0.25)
    d.edge(ids[1], aud, parent=p2, out=(1, 0.5), into=(0, 21 / 60)); d.edge(aud, leak, parent=p2); d.edge(ids[3], leak, parent=p2)

    # ---- 3 preprocessing and augmentation
    p3 = d.panel(680, 4, 360, 290, "Preprocessing and augmentation", STAGE["prep"], 3)
    img = sample("Bean_Yellow_Mosaic")
    a0 = d.image(12, 82, 92, 115, img, p3)
    d.text(6, 200, 104, 68, two("Standardised", "768 × 960 JPEG,<br>no EXIF, same for<br>both sources"), p3, align="center", valign="top")
    ev = d.image(142, 46, 72, 72, eval_view(img), p3)
    d.text(222, 46, 130, 72, two("Validation, test", "resize and centre<br>crop to 224 px,<br>no augmentation"), p3)
    aug = augment(img, 3, seed=3)
    tiles = [d.image(142 + j * 71, 150, 66, 66, a, p3) for j, a in enumerate(aug)]
    d.text(142, 221, 210, 54, two("Training only: random draws", "crop, flips, rotation ±20°,<br>brightness, contrast, saturation"), p3, valign="top")
    d.edge(a0, ev, parent=p3, out=(1, 0.3), into=(0, 0.5)); d.edge(a0, tiles[0], parent=p3, out=(1, 0.7), into=(0, 0.5))

    # ---- 4 training
    p4 = d.panel(4, 328, 1036, 236, f"Training: 10 architectures × {len(MM.SEEDS)} seeds, one recipe", STAGE["models"], 4)
    B = STAGE["models"]; lr_cnn, lr_swin = stage2_lr()
    lanes = [([m for m in ORDER if m not in ("dinov2_small", "custom_cnn")], 44, 66), (["dinov2_small"], 120, 38), (["custom_cnn"], 168, 38)]
    fin = node(d, 924, 44, 100, 162, "<b>Best epoch</b><br>by validation<br>macro-F1<br>is kept", B, p4, f=0.30)
    names = {"dinov2_small": "DINOv2 ViT-S/14", "custom_cnn": "Custom CNN"}
    for ms, y, h in lanes:
        lane = d.box(12, y, 468, h, "", fill="#F6F8FA", stroke="#D3DAE1", parent=p4, strokeWidth=1)
        cw = 110
        for k, m in enumerate(ms):
            c = FAM_COL[FAMILY[m]]
            d.box(8 + (k % 4) * (cw + 4), 6 + (k // 4) * 28, cw if len(ms) > 1 else 130, 26, NAME[m] if len(ms) > 1 else names[m],
                  fill=tint(c, 0.18), stroke=c, parent=lane, fontColor=hexd(c, 0.6), fontSize=12, strokeWidth=1, arc=5, spacing=0)
        if len(ms) == 1:
            d.text(148, 0, 316, h, {"dinov2_small": "foundation model, backbone stays frozen",
                                    "custom_cnn": "small baseline, no pretraining"}[ms[0]], lane, color=MUTED, size=12)
        w0 = node(d, 502, y, 112, h, {8: "ImageNet-1k<br>weights"}.get(len(ms), "LVD-142M weights" if ms[0] == "dinov2_small" else "random weights"),
                  "#7C8A99", p4, fontSize=12)
        d.edge(lane, w0, parent=p4)
        if len(ms) > 1:
            s1 = node(d, 636, y, 112, h, two("Stage 1: head", f"{TR['stage1_epochs']} epochs<br>lr 1e-3"), B, p4)
            s2 = node(d, 770, y, 132, h, two("Stage 2: all layers", f"≤ {TR['stage2_epochs']} epochs, patience {TR['patience']}<br>lr {sci(lr_cnn)} (Swin-T {sci(lr_swin)}),<br>head 10 × higher", 11), B, p4, f=0.2)
            d.edge(w0, s1, parent=p4); d.edge(s1, s2, parent=p4); last = s2
        elif ms[0] == "dinov2_small":
            last = node(d, 636, y, 266, h, two("Linear probe: head only", f"≤ {TR['probe_epochs']} epochs, patience {TR['patience']}, lr 1e-3"), B, p4)
            d.edge(w0, last, parent=p4)
        else:
            last = node(d, 636, y, 266, h, two("From scratch: all layers", f"≤ {TR['scratch_epochs']} epochs, patience {TR['scratch_patience']}, lr 1e-3"), B, p4)
            d.edge(w0, last, parent=p4)
        d.edge(last, fin, parent=p4, out=(1, 0.5), into=(0, (y + h / 2 - 44) / 162))
    d.text(12, 209, 1012, 22, "224 px input · AdamW · cosine schedule with one warm-up epoch · training loss: class-weighted "
           "cross-entropy with label smoothing 0.1", p4, color=MUTED, size=12.5, align="center")

    # ---- 5-9 evaluation
    y, w, h = 600, 196, 268
    X = [4 + k * 210 for k in range(5)]
    heads = [("Accuracy, statistics", "eval"), ("Shortcuts, robustness", "shortcut"), ("Explanations", "xai"),
             ("Other datasets", "ext"), ("Web app", "app")]
    P = [d.panel(x, y, w, h, t, STAGE[k], n, size=14) for x, (t, k), n in zip(X, heads, range(5, 10))]
    for k, (n, t) in enumerate(((te, "test"), (lf, "leak-free"), (strict, "strict"))):
        node(d, 10 + k * 60, 44, 56, 44, two(str(n), t), STAGE["eval"], P[0], f=0.18, spacing=0)
    txt = lambda p, y0, L: d.text(10, y0, w - 16, h - y0 - 6, bullets(L), p, valign="top")  # noqa: E731
    txt(P[0], 98, ["grouped 5-fold cross-validation", "95% bootstrap confidence intervals", "McNemar tests with Holm correction",
                   "macro-F1, MCC, calibration", "size and speed"])
    im, m = mask_of("Gourd_Blossom_Rot")
    cam, ph = cam_tile()
    pairs = [(P[1], [(np.asarray(_apply(im, m.astype(float), "fg_white", 0)), "plant only"), (np.asarray(_apply(im, m, "bg_only", 0)), "background only")],
              ["plant, border or background only", "noise, blur, JPEG and light changes", "background-free retraining"]),
             (P[2], [(ph, "test photo"), (cam, "LayerCAM")],
              ["Grad-CAM, LayerCAM and Score-CAM", "map energy on the plant", "deletion test against random maps"]),
             (P[3], [(ext_photo("hasan2024", "Gourd_Downy_Mildew"), "Hasan 2024"), (ext_photo("ewu2024", "Bean_Yellow_Mosaic"), "EWU 2024")],
              ["four sets of other groups, no retraining", "few-shot: 5, 10, 20 photos per class", "iBean benchmark"])]
    for p, ims, L in pairs:
        for j, (v, t) in enumerate(ims):
            d.image(10 + j * 90, 44, 86, 96, fit(Image.fromarray(np.asarray(v)), 86 / 96), p)
            d.text(6 + j * 90, 142, 94, 18, t, p, align="center", color=MUTED, size=12)
        txt(p, 164, L)
    phone = d.box(62, 44, 72, 116, "", fill="#2B2F36", stroke="#2B2F36", parent=P[4], arc=8)
    d.image(6, 10, 60, 72, fit(sample("Bean_Halo_Blight"), 60 / 72), phone, frame="none")
    d.box(6, 87, 60, 20, "class + map", fill=STAGE["app"], stroke="none", parent=phone, arc=4, fontColor="#FFFFFF", fontSize=10.5, spacing=0)
    mm = comp.loc["mobilenetv3_large"]
    txt(P[4], 164, [f"MobileNetV3-L: {mm.params_M:.1f} M parameters, {mm.cpu_ms_mean:.0f} ms per photo on CPU", "runs in the phone browser, also without internet"])

    # ---- links between the panels
    d.edge(p1, p2, out=(1, 0.5), into=(0, 0.5), lw=3); d.edge(p2, p3, out=(1, 0.5), into=(0, 0.5), lw=3)
    d.edge(p3, p4, out=(0.5, 1), into=((860 - 4) / 1036, 0), lw=3)
    for k, p in enumerate(P):
        d.edge(p4, p, out=((X[k] + w / 2 - 4) / 1036, 1), into=(0.5, 0), lw=3)
    write(d, OUT / "Fig1.drawio")


# ============================================================================== Fig 2 dataset, audit, split
def fig_data():
    man = pd.read_csv(A / "split_manifest.csv")
    rep = json.loads((A / "audit_report.json").read_text())
    strict = len(json.loads((R / "leakfree" / "dino_strict_test_ids.json").read_text()))
    tr, va, te = split_n(man); lf = int(man.leak_free_test.sum())
    d = Diagram("Fig2_dataset", 1044, 836)
    D_, G = STAGE["data"], STAGE["eval"]

    # ---- a: class cards
    d.label("a", "Ten classes, their source and their split", 2)
    for i, (s, t) in enumerate((("train", "training"), ("val", "validation"), ("test", "test"))):
        d.box(770 + i * 94, 8, 14, 14, "", fill=SPLIT_COL[s], stroke="none", arc=2)
        d.text(789 + i * 94, 5, 72, 20, t)
    cw, ch, gap = 199.2, 164, 10
    for r, (crop, latin) in enumerate((("Hyacinth bean", "Lablab purpureus"), ("Bottle gourd", "Lagenaria siceraria"))):
        y = 30 + r * (ch + 30)
        d.text(4, y, 500, 22, f"<b>{crop}</b> (<i>{latin}</i>)", size=14, color=hexd(CLS_COL[CLASSES[5 * r]], 0.8))
        for k, c in enumerate(CLASSES[5 * r:5 * r + 5]):
            m = man[man.label == c]; n = len(m); col = CLS_COL[c]; src = m.source_guess.value_counts()
            card = d.box(4 + k * (cw + gap), y + 24, cw, ch, "", fill="#FFFFFF", stroke=col, container=1, collapsible=0)
            d.image(8, 8, 92, 116, fit(sample(c), 92 / 116), card, frame="none")
            so = [f"{t} {src[s]}" for s, t in (("public_[37]", "public"), ("authors_phone", "own")) if s in src]
            d.text(107, 8, 90, 116, f'<font color="{hexd(col, 0.72)}" style="font-size:14px"><b>{SHORT[c]}</b></font><br>{PLANT_PART[c].lower()}<br>'
                   f'<b>{n} images</b><br><font color="{MUTED}" style="font-size:12px">{"<br>".join(so)}<br>{m.copy_group.nunique()} objects</font>', card, valign="top")
            x, W = 8, cw - 16
            for s in ("train", "val", "test"):
                q = int((m.split == s).sum())
                d.box(x, 134, W * q / n, 21, str(q), fill=SPLIT_COL[s], stroke="#FFFFFF", parent=card, rounded=0, strokeWidth=1, spacing=0,
                      fontColor="#FFFFFF" if s != "val" else INK, fontSize=11.5)
                x += W * q / n
    y = 30 + 2 * (ch + 30) + 2
    d.text(4, y, 1036, 18, "public = Mojumdar et al. (PNG) · own = the authors' phone photos (JPG) · objects = distinct leaves, pods or fruits (lower bound)", color=MUTED, size=12)

    # ---- b: audit and split
    y = 450
    d.label("b", "Audit and grouped 70 / 15 / 15 split", y)
    ys, hs = y + 42, 60
    spec = [(4, 116, f"<b>{rep['files_found']:,} files</b>"),
            (158, 190, two(f"{rep['kept']:,} images", f"{rep['dropped']['exact duplicate (same class)']} exact duplicates removed<br>(same MD5)")),
            (386, 226, two(f"{rep['groups']:,} groups", "near-duplicates (pHash ≤ 6, dHash ≤ 8,<br>colour ≤ 10) and phone bursts ≤ 3 s", 11.5)),
            (650, 206, two("Split by group", "20 stratified folds: 14 / 3 / 3;<br>no group is in two splits"))]
    ids = [node(d, x, ys, w, hs, t, D_, f=0.08 + 0.05 * k) for k, (x, w, t) in enumerate(spec)]
    for a, b in zip(ids, ids[1:]):
        d.edge(a, b)
    for k, (s, n, t) in enumerate((("train", tr, "training"), ("val", va, "validation"), ("test", te, "test"))):
        q = d.box(900, y + 24 + k * 34, 140, 28, f"<b>{n:,}</b> {t}", fill=SPLIT_COL[s], stroke="none", arc=6, fontColor="#FFFFFF" if s != "val" else INK)
        d.edge(ids[-1], q, out=(1, 0.5), into=(0, 0.5))
        test = q

    # ---- c: same-object audit
    y = 588
    d.label("c", "Same-object audit after the split, for a leak-free test subset", y)
    n8 = copies(8)
    for j, (f, sp) in enumerate(n8):
        d.image(6 + j * 87, y + 32, 78, 78, square(Image.open(f).convert("RGB")), frame=SPLIT_COL[sp], lw=3)
        d.text(6 + j * 87, y + 113, 78, 16, {"train": "training", "val": "validation"}.get(sp, sp), align="center", size=12, color=hexd(SPLIT_COL[sp], 0.72))
    d.text(712, y + 30, 328, 100, "Eight photos of <b>one halo blight leaf</b>, taken in slightly different positions. The near-duplicate rule in b does not "
           "always join such repeat photos, so one leaf can be in two splits. Frame colour = split.")
    ys = y + 150
    pairs = rep["invariant_copy_pairs"]
    spec = [(4, 180, two(f"{rep['kept']:,} images", "all three splits")),
            (222, 226, two("Same-object search", f"plant turned to its main axis,<br>flip-invariant pHash ≤ {rep['invariant_max_d']} bits")),
            (486, 158, two(f"{man.copy_group.nunique():,} objects", f"{pairs:,} image pairs")),
            (682, 168, two(f"− {te - lf} test images", "with a repeat photo in<br>training or validation"))]
    ids = [node(d, x, ys, w, 66, t, G, f=0.08 + 0.05 * k) for k, (x, w, t) in enumerate(spec)]
    for a, b in zip(ids, ids[1:]):
        d.edge(a, b)
    out = d.box(888, ys - 4, 152, 74, two(f"Leak-free test: {lf}", f"DINOv2-strict: {strict}", 13, "#FFFFFF"), fill=G, stroke="none", fontColor="#FFFFFF")
    d.edge(ids[-1], out)
    d.text(4, ys + 76, 1036, 34, "Both test sets are reported: all 590 images and the leak-free subset. Look-alike pods can be joined, so the number of objects is a "
           "minimum and 91 is a maximum.".replace("590", str(te)).replace("91", str(te - lf)), color=MUTED, size=12, valign="top")
    write(d, OUT / "Fig2.drawio")


# ============================================================================== Fig 3 preprocessing, augmentation
def fig_prep():
    conf = pd.read_csv(A / "confound_tests.csv")
    d = Diagram("Fig3_preprocessing_augmentation", 1044, 1024)
    T = STAGE["prep"]

    # ---- a: standardisation
    d.label("a", "Standardisation: one size, one shape and one file format for both sources", 2)
    s1 = node(d, 4, 38, 138, 52, two("Phone JPG (own)", "3060 × 4080, EXIF"), S.SOURCE_COLORS["authors_phone"], f=0.18)
    s2 = node(d, 4, 106, 138, 52, two("Public PNG", "768 × 960"), S.SOURCE_COLORS["public_[37]"], f=0.14)
    steps = [("1  Orientation", "apply the EXIF<br>rotation tag"), ("2  Portrait", "turn landscape<br>photos upright"), ("3  Resize", "short side 768 px<br>(Lanczos)"),
             ("4  Crop", "centre, 4 : 5<br>768 × 960 px"), ("5  Save", "JPEG quality 95,<br>4:4:4, no EXIF")]
    ids = [node(d, 176 + k * 134, 62, 114, 72, two(a, b), T, f=0.08 + 0.05 * k) for k, (a, b) in enumerate(steps)]
    d.edge(s1, ids[0], out=(1, 0.5), into=(0, 0.35)); d.edge(s2, ids[0], out=(1, 0.5), into=(0, 0.65))
    for a, b in zip(ids, ids[1:]):
        d.edge(a, b)
    o1 = d.image(858, 38, 88, 110, sample("Bean_Yellow_Mosaic"), frame=S.SOURCE_COLORS["authors_phone"], lw=2)
    d.image(952, 38, 88, 110, sample("Bean_Halo_Blight"), frame=S.SOURCE_COLORS["public_[37]"], lw=2)
    d.text(858, 150, 88, 18, "own", align="center", size=12, color=MUTED); d.text(952, 150, 88, 18, "public", align="center", size=12, color=MUTED)
    d.edge(ids[-1], o1, into=(0, 60 / 110))

    # ---- b: augmentation
    y = 178
    d.label("b", "Augmentation: random, made during training, and only for the training images", y)
    g = SPLIT_COL["train"]
    p = d.panel(4, y + 30, 1036, 408, "Training images: a new random version in every epoch", g)
    img = sample("Bean_Yellow_Mosaic")
    prev = d.image(14, 50, 104, 130, img, p)
    d.text(6, 184, 120, 40, two("Standardised", "768 × 960 px"), p, align="center", valign="top")
    names = [("Random resized crop", "70–100% of the area,<br>ratio 3:4 to 4:3, 224 × 224"), ("Random flips", "horizontal and vertical,<br>each with p = 0.5"),
             ("Random rotation", "up to ±20°,<br>corners filled white"), ("Colour jitter", "brightness ±20%, contrast<br>±20%, saturation ±10%")]
    for k, (a, (t, s)) in enumerate(zip(augment_steps(img, AUG_SEED), names)):
        q = d.image(164 + k * 180, 50, 130, 130, a, p)
        d.text(142 + k * 180, 184, 174, 54, two(t, s), p, align="center", valign="top")
        d.edge(prev, q, parent=p); prev = q
    n = node(d, 876, 82, 148, 66, two("Normalise", "mean and SD of each<br>pretrained model"), g, p)
    d.edge(prev, n, parent=p)
    d.text(14, 246, 1000, 20, "<b>Eight random versions of the same photo</b> (real output of the training code)", p)
    for j, a in enumerate(augment(img, 8, seed=3)):
        d.image(14 + j * 127, 270, 119, 119, a, p)
    g = STAGE["data"]
    p = d.panel(4, y + 452, 640, 172, "Validation and test images: no augmentation", g)
    a0 = d.image(14, 46, 92, 115, img, p)
    a1 = d.image(154, 46, 115, 115, eval_view(img), p)
    t = d.text(284, 60, 158, 86, two("Resize and centre crop", "to 224 × 224 px, always<br>the same for a photo"), p)
    n = node(d, 480, 70, 146, 66, two("Normalise", "mean and SD of each<br>pretrained model"), g, p)
    d.edge(a0, a1, parent=p); d.edge(t, n, parent=p)
    q = d.panel(664, y + 452, 376, 172, "Not used", "#8A95A1")
    d.text(14, 44, 350, 120, bullets(["no offline copies: no augmented image is saved, so none can reach validation or test",
                                      "no oversampling or synthetic images: unequal class sizes are handled by class weights in the training loss",
                                      "no denoising or sharpening"], 5), q)

    # ---- c: metadata clue before / after
    y = 818
    d.label("c", "File clues before and after standardisation", y)
    c0 = conf[conf.name.str.startswith("metadata")].set_index(["images", "target"]).balanced_accuracy * 100
    x0, W, yb = 78, 330, y + 54
    for i, (c, t) in enumerate((("#B4BCC5", "original files"), (T, "standardised"))):
        d.box(x0 + i * 118, y + 32, 13, 13, "", fill=c, stroke="none", arc=2); d.text(x0 + 18 + i * 118, y + 29, 98, 19, t, size=12)
    d.cell(x0 + 236, y + 31, 2, 15, "", base="line;direction=north;", strokeColor=INK, strokeWidth=1.5, dashed=1)
    d.text(x0 + 245, y + 29, 60, 19, "chance", size=12)
    for v in (0, 50, 100):
        d.cell(x0 + W * v / 100 - 1, yb, 2, 106, "", base="line;direction=north;", strokeColor="#AEB6BF" if v == 0 else "#E1E5E9", strokeWidth=1)
        d.text(x0 + W * v / 100 - 25, yb + 107, 50, 16, f"{v}%", align="center", size=12, color=MUTED)
    for i, (t, tgt, ch) in enumerate((("Source", "source_guess", 50), ("Class", "label", 10))):
        yy = yb + 5 + i * 52
        d.text(4, yy, 68, 44, t, align="right")
        for j, (im, c) in enumerate((("original", "#B4BCC5"), ("standardized", T))):
            v = c0[(im, tgt)]
            d.box(x0, yy + j * 22, W * v / 100, 20, "", fill=c, stroke="none", rounded=0)
            d.text(x0 + W * v / 100 + 6, yy + j * 22, 44, 20, f"{v:.0f}%", size=12.5, bold=True)
        d.cell(x0 + W * ch / 100 - 1, yy - 3, 2, 48, "", base="line;direction=north;", strokeColor=INK, strokeWidth=1.5, dashed=1)
    d.text(4, yb + 126, 460, 18, "Balanced accuracy of a classifier that sees only size, format and EXIF", size=12, color=MUTED)

    # ---- d: plant masks
    x = 486
    d.label("d", "Plant masks for the shortcut tests", y, x=x)
    im, m = mask_of("Gourd_Blossom_Rot")
    views = [(np.asarray(im), "Photo"), (np.where(m[..., None], 40, 235).astype(np.uint8).repeat(3, 2), "IS-Net mask"),
             (np.asarray(_apply(im, m.astype(float), "fg_white", 0)), "Plant on white"), (np.asarray(_apply(im, m, "bg_only", 0)), "Background only")]
    ids = []
    for j, (v, t) in enumerate(views):
        xx = (490, 640, 790, 928)[j]
        ids.append(d.image(xx, y + 34, 112, 140, fit(Image.fromarray(v), 112 / 140)))
        d.text(xx - 8, y + 177, 128, 18, t, align="center")
    d.edge(ids[0], ids[1]); d.edge(ids[1], ids[2])
    write(d, OUT / "Fig3.drawio")


# ============================================================================== Fig 14 web app
def fig_webapp():
    """Screens of the finished app, saved in FIG_PHOTOS/webapp by "webapp_tools/check_app.py screens" of the app repository."""
    d = Diagram("Fig14_webapp", 1044, 622)
    C = STAGE["app"]
    app = json.loads((R / "webapp" / "accuracy.json").read_text())
    screens = [("a", "Take or choose a photo", "upload"), ("b", "Result", "result"), ("c", "Explanation", "map"), ("d", "Warning", "warning")]
    pw, sw, sh = 214, 194, 373                                   # phone; screen in the ratio 390:750 of the screenshots
    for k, (l, t, f) in enumerate(screens):
        x = 4 + k * 274
        d.label(l, t, 2, x=x)
        ph = d.box(x, 34, pw, sh + 42, "", fill="#2B2F36", stroke="#2B2F36", arc=16, container=1, collapsible=0)
        d.image(10, 24, sw, sh, Image.open(PHOTOS / "webapp" / f"{f}.png"), ph, frame="none", px=4, quality=93)
        d.box(pw / 2 - 20, 10, 40, 5, "", fill="#5B6673", stroke="none", parent=ph, arc=2)

    # ---- e: flow
    d.label("e", "How the app works", 462)
    g = d.box(4, 492, 1036, 126, "", fill="#FBF8F2", stroke=C, dashed=1, container=1, collapsible=0)
    d.text(10, 4, 1016, 20, "Every step runs on the phone, in the web browser. The photo is never uploaded.", g, color=MUTED, size=12.5, align="center")
    y, h = 46, 56
    a = node(d, 10, y, 116, h, two("Photo", "camera or gallery"), C, g)
    b = node(d, 152, y, 176, h, two("Preprocessing", "upright, resize,<br>centre crop to 224 px"), C, g)
    c = node(d, 354, y, 176, h, two("MobileNetV3-L", "10 class probabilities<br>and LayerCAM map"), C, g, f=0.25)
    q = d.cell(556, y - 14, 180, h + 28, f"Highest probability<br>below {app['threshold']:.2f}?", g, base="rhombus;", whiteSpace="wrap", fillColor="#FFF6E0",
               strokeColor=C, strokeWidth=1.5, fontSize=12.5)
    no = node(d, 806, 28, 220, 42, two("Result", "three classes and map"), STAGE["eval"], g, f=0.18)
    yes = node(d, 806, 78, 220, 42, two("Warning", "\u201cNot sure\u201d and what to do"), "#C0392B", g, f=0.12)
    d.edge(a, b, parent=g); d.edge(b, c, parent=g); d.edge(c, q, parent=g)
    for n, t in ((no, "no"), (yes, "yes")):
        d.edge(q, n, t, parent=g, out=(1, 0.5), into=(0, 0.5), pos=0.35, labelBackgroundColor="#FBF8F2")
    write(d, OUT / "Fig14.drawio")


# ============================================================================== Fig S27 models and training
def schedule_plot() -> bytes:
    """Learning-rate schedule (the code's cosine_with_warmup, per stage) and stopping epochs from the committed histories."""
    fig = plt.figure(figsize=(1036 / 6 / 25.4, 40 / 25.4))
    axc = fig.add_axes([0.065, 0.21, 0.42, 0.69]); MM.clean(axc, "y")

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
    axc.set_ylim(0, 1.5); axc.set_yticks([0, 0.25, 0.5, 0.75, 1]); axc.set_xlim(0, e1 + e2)
    axc.set_xlabel("epoch"); axc.set_ylabel(r"learning rate ($\times 10^{-3}$)")
    axc.text(e1 / 2, 1.48, "stage 1", ha="center", va="top", fontsize=6.2, color=MUTED)
    axc.text(e1 + e2 / 2, 1.48, f"stage 2 (stops after {TR['patience']} epochs without gain)", ha="center", va="top", fontsize=6.2, color=MUTED)
    axc.legend(frameon=False, fontsize=6.5, loc="upper right", bbox_to_anchor=(1, 0.93), ncol=3, columnspacing=1.5)
    axs = fig.add_axes([0.655, 0.21, 0.335, 0.69]); MM.clean(axs, "x")
    y = np.arange(len(ORDER))[::-1]
    for yi, m in zip(y, ORDER):
        for k, sd in enumerate(MM.SEEDS):
            h = pd.read_csv(MM.M / m / sd / "history.csv")
            last = h[h.stage != "stage1"] if (h.stage != "stage1").any() else h  # DINOv2: linear probe only
            best = last.loc[last.val_macro_f1.idxmax(), "epoch"]
            axs.scatter(last.epoch.max(), yi + (k - 1) * 0.22, s=12, marker="|", color=MUTED, lw=1)
            axs.scatter(best, yi + (k - 1) * 0.22, s=9, color=MM.MCOL[m], lw=0, zorder=3)
    MM.model_ticks(axs, y); axs.set_xlim(0, 62)
    axs.set_xlabel("epoch of the last stage")
    axs.set_title("dot: best validation macro-F1 (kept); bar: last epoch", fontsize=6.2, loc="left", pad=3)
    buf = io.BytesIO()
    with plt.rc_context({"svg.fonttype": "path", "savefig.bbox": None}):
        fig.savefig(buf, format="svg")
    plt.close(fig)
    return buf.getvalue()


def figS_models():
    comp = pd.read_csv(R / "table_compute.csv").set_index("model")
    d = Diagram("FigS27_models", 1044, 836)
    B, H = STAGE["models"], STAGE["ext"]
    d.label("a", f"Custom CNN: trained from scratch, {comp.loc['custom_cnn', 'params_M']:.2f} M parameters", 2)
    prev = node(d, 4, 92, 84, 84, two("Input", "224 × 224<br>× 3"), "#7C8A99")
    x, side = 112, 224
    for k, c in enumerate((32, 64, 128, 256)):
        side //= 2
        w, h, dep = 126 + 6 * k, 170 - 26 * k, 14 + 5 * k   # smaller maps, more channels
        q = d.cell(x, 134 - h / 2, w, h, two(f"Block {k + 1}", f"{c} filters<br>{side} × {side} × {c}"), base="shape=cube;", size=dep, whiteSpace="wrap", darkOpacity=0.06,
                   darkOpacity2=0.12, fillColor=tint(B, 0.14 + 0.08 * k), strokeColor=B, strokeWidth=1.5, spacing=2, spacingLeft=dep, spacingTop=dep)
        d.edge(prev, q, straight=True, out=None if k == 0 else (1, 0.5), into=(0, 0.5)); prev = q; x += w + 22
    for w, t, c in ((84, "Global<br>average<br>pooling", "#7C8A99"), (76, "Dropout<br>0.3", "#7C8A99"), (88, two("Linear", "256 → 10<br>classes"), H)):
        q = node(d, x, 92, w, 84, t, c, f=0.18); d.edge(prev, q, straight=True, out=(1, 0.5), into=(0, 0.5)); prev = q; x += w + 22
    d.text(4, 226, 1036, 20, "Each block: 3 × 3 convolution, batch normalisation, ReLU and 2 × 2 max-pooling, which halves the image size.", color=MUTED)

    y = 262
    d.label("b", "Pretrained models: own backbone, one shared head", y)
    names = [NAME[m] for m in ORDER if m not in ("dinov2_small", "custom_cnn")]
    p = node(d, 4, y + 34, 500, 78, two("Backbone with ImageNet-1k weights", ", ".join(names)) + "<br><b>or DINOv2 ViT-S/14</b> "
             f'<font style="font-size:12px" color="{MUTED}">(LVD-142M weights, always frozen)</font>', B, f=0.14)
    x, prev = 542, p
    for w, t, c in ((130, "Global average<br>pooling", "#7C8A99"), (110, "Dropout 0.3", "#7C8A99"), (182, two("New linear layer", "features → 10 classes"), H)):
        q = node(d, x, y + 34, w, 78, t, c, f=0.18); d.edge(prev, q); prev = q; x += w + 38

    y = 392
    d.label("c", "How each model is trained", y)
    lr_cnn, lr_swin = stage2_lr()
    rows = [("Seven CNNs and Swin-T", [("Stage 1: head only", f"{TR['stage1_epochs']} epochs, lr 1e-3, backbone frozen"),
                                                 ("Stage 2: all layers", f"≤ {TR['stage2_epochs']} epochs, patience {TR['patience']}, lr {sci(lr_cnn)} (Swin-T {sci(lr_swin)}), head 10 × higher")]),
            ("DINOv2 ViT-S/14", [("Linear probe: head only", f"≤ {TR['probe_epochs']} epochs, patience {TR['patience']}, lr 1e-3")]),
            ("Custom CNN", [("From scratch: all layers", f"≤ {TR['scratch_epochs']} epochs, patience {TR['scratch_patience']}, lr 1e-3")])]
    for r, (t, st) in enumerate(rows):
        prev = d.text(4, y + 32 + r * 44, 190, 36, t, bold=True)
        for k, (a, b) in enumerate(st):
            w = (326, 474)[k] if len(st) == 2 else 822
            q = node(d, 218 + k * 348, y + 32 + r * 44, w, 36, f'<b>{a}</b>&nbsp; <font style="font-size:12px" color="{MUTED}">{b}</font>', B, f=0.12 + 0.1 * k)
            d.edge(prev, q); prev = q
    y = 566
    d.label("d", "Learning-rate schedule and the epoch where each run stopped (three seeds)", y)
    d.svg(4, y + 28, 1036, 240, schedule_plot())
    write(d, SUPP_OUT / "figS_models.drawio")


FIGS = {"workflow": fig_overview, "data": fig_data, "prep": fig_prep, "webapp": fig_webapp, "models": figS_models}

if __name__ == "__main__":
    for k in sys.argv[1:] or FIGS:
        FIGS[k]()
