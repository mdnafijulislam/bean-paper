"""Grad-CAM for the CNNs, original vs background-free training.

Grad-CAM (Selvaraju et al., ICCV 2017) on the last convolution whose output is
still a spatial map (>= 7x7), found automatically, so the same code serves
timm models and the Custom CNN. The map is for the predicted class.

Quantitative check: the share of positive CAM energy that falls on the plant
(IS-Net mask), i.e. the energy-based pointing game of Score-CAM (Wang et al.,
CVPR-W 2020). 1.0 = all attention on the plant; the plant's own area fraction
is what a map that ignores the image would give.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from .config import CLASSES
from .data import eval_transform
from .models import ZOO
from .stress import load_run

MODELS = ["vgg16", "mobilenetv3_large", "custom_cnn"]


def find_runs(base="/kaggle/input", seed: int = 42, models=MODELS) -> dict:
    """{(model, 'original'|'background-free'): best.pt}. Runs under a ``nobg`` folder are background-free."""
    out = {}
    for p in sorted(glob.glob(f"{base}/**/runs/*/seed{seed}/best.pt", recursive=True)):
        f = Path(p)
        m = f.parent.parent.name
        if m not in models:
            continue
        kind = "background-free" if "nobg" in f.parts else "original"
        out.setdefault((m, kind), f)
    return out


def target_layer(model: torch.nn.Module, img_size: int, device) -> torch.nn.Module:
    """Last Conv2d whose output is at least 7x7."""
    shapes, hooks = {}, []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Conv2d):
            hooks.append(mod.register_forward_hook(
                lambda m, i, o, n=name: shapes.__setitem__(n, tuple(o.shape[-2:]))))
    with torch.no_grad():
        model(torch.zeros(1, 3, img_size, img_size, device=device))
    for h in hooks:
        h.remove()
    names = [n for n, s in shapes.items() if min(s) >= 7]
    return dict(model.named_modules())[names[-1]], names[-1]


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.act, self.grad = model, None, None
        for m in model.modules():            # in-place ops break backward hooks
            if hasattr(m, "inplace"):
                m.inplace = False
        layer.register_forward_hook(lambda m, i, o: setattr(self, "act", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grad", go[0]))

    def __call__(self, x: torch.Tensor):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        pred = logits.argmax(1)
        logits.gather(1, pred[:, None]).sum().backward()
        w = self.grad.mean((2, 3), keepdim=True)
        cam = F.relu((w * self.act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / cam.flatten(1).max(1).values.clamp_min(1e-8)[:, None, None]
        return cam.detach().cpu().numpy(), pred.cpu().numpy(), logits.softmax(1).max(1).values.detach().cpu().numpy()


def _geometry(img: Image.Image, tf, nearest: bool = False) -> Image.Image:
    """Apply only the Resize and CenterCrop steps of the eval transform (PIL in, PIL out)."""
    for t in getattr(tf, "transforms", []):
        name = type(t).__name__
        if name == "Resize":
            s = t.size[0] if isinstance(t.size, (list, tuple)) else t.size
            w, h = img.size
            r = s / min(w, h)
            img = img.resize((round(w * r), round(h * r)), Image.NEAREST if nearest else Image.BICUBIC)
        elif name == "CenterCrop":
            c = t.size[0] if isinstance(t.size, (list, tuple)) else t.size
            w, h = img.size
            l, tp = int(round((w - c) / 2.0)), int(round((h - c) / 2.0))
            img = img.crop((l, tp, l + c, tp + c))
    return img


def _square_mask(mask: np.ndarray, tf, size: int) -> np.ndarray:
    """Send the mask through the same resize/crop geometry as the image."""
    m = _geometry(Image.fromarray(mask.astype(np.uint8) * 255), tf, nearest=True)
    m = m.resize((size, size), Image.NEAREST) if m.size != (size, size) else m
    return np.asarray(m) > 127


def run(ckpt: Path, test: pd.DataFrame, image_root, mask_dir, device, batch: int = 16):
    """CAMs for every test image; returns (per-image table, {image_id: cam}) ."""
    model, dcfg = load_run(ckpt, device)
    size = dcfg["input_size"][-1]
    layer, lname = target_layer(model, size, device)
    cam = GradCAM(model, layer)
    tf = eval_transform(dcfg)
    rows, maps = [], {}
    for s in range(0, len(test), batch):
        g = test.iloc[s:s + batch]
        imgs = [Image.open(Path(image_root) / p).convert("RGB") for p in g.clean_path]
        x = torch.stack([tf(i) for i in imgs]).to(device)
        cams, pred, conf = cam(x)
        for k, r in enumerate(g.itertuples()):
            mf = Path(mask_dir) / f"{r.image_id}.png"
            row = {"image_id": r.image_id, "label": r.label, "pred": CLASSES[pred[k]], "conf": float(conf[k])}
            if mf.exists():
                m = _square_mask(np.asarray(Image.open(mf)) > 127, tf, size)
                row["plant_frac"] = float(m.mean())
                row["energy_on_plant"] = float(cams[k][m].sum() / max(cams[k].sum(), 1e-8)) if m.any() else np.nan
            rows.append(row)
            maps[r.image_id] = cams[k].astype(np.float16)
    key = ckpt.parent.parent.name
    del model
    return pd.DataFrame(rows).assign(model=key, layer=lname), maps


def overlay(img: Image.Image, cam: np.ndarray, tf, size: int, alpha: float = 0.45) -> Image.Image:
    """Heatmap (inferno: perceptually uniform, colourblind-safe) over the network's view of the image."""
    import matplotlib

    v = _geometry(img, tf)
    v = np.asarray(v.resize((size, size)).convert("RGB")).astype(np.float32)
    h = matplotlib.colormaps["inferno"](cam.astype(np.float32))[..., :3] * 255
    return Image.fromarray(np.clip((1 - alpha) * v + alpha * h, 0, 255).astype(np.uint8))


def figure(test, image_root, maps: dict, tfs: dict, sizes: dict, columns: list, out_stem, per_class: int = 1,
           pick: pd.DataFrame | None = None):
    """Rows = one test image per class, columns = image + each (model, training) CAM."""
    import matplotlib.pyplot as plt

    from . import plot_style as ps
    from .models import ZOO

    ps.apply()
    rows = pick if pick is not None else test.groupby("label").head(per_class)
    n, c = len(rows), len(columns) + 1
    fig, axes = plt.subplots(n, c, figsize=(ps.DOUBLE_COL, ps.DOUBLE_COL / c * n * 1.05))
    for i, r in enumerate(rows.itertuples()):
        img = Image.open(Path(image_root) / r.clean_path).convert("RGB")
        k0 = columns[0]
        axes[i, 0].imshow(overlay(img, np.zeros((sizes[k0], sizes[k0])), tfs[k0], sizes[k0], alpha=0))
        axes[i, 0].set_ylabel(r.label.replace("_", " "), fontsize=5, rotation=0, ha="right", va="center")
        for j, k in enumerate(columns, 1):
            axes[i, j].imshow(overlay(img, maps[k][r.image_id], tfs[k], sizes[k]))
    for j, k in enumerate(["Image"] + [f"{ZOO[m][1]}\n{t}" for m, t in columns]):
        axes[0, j].set_title(k, fontsize=5.5)
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    fig.subplots_adjust(wspace=0.03, hspace=0.03, left=0.13)
    ps.save(fig, out_stem)
    plt.close(fig)
