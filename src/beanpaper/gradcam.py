"""Grad-CAM for all 10 models (original training) and for the 3 background-free models.

Grad-CAM (Selvaraju et al., ICCV 2017) for the predicted class, on the last
spatial feature map of each network (see TARGETS). For the transformers the
same method is applied to the token map: Swin-T's final (7x7) stage and
DINOv2's last block input (norm1; the final patch tokens do not reach the class-token head) with the class token removed and the 16x16 patch tokens
reshaped to a grid, as is standard for ViT Grad-CAM (Chefer et al., CVPR 2021
discuss alternatives). One method for every model keeps the maps comparable.

LayerCAM (Jiang et al., IEEE TIP 2021) is computed from the same forward and
backward pass: each spatial position is weighted by its own positive gradient
instead of the channel-mean gradient, and, as in the LayerCAM paper, the
last-layer map is fused with one from a stage earlier (twice the resolution; see
LAYERCAM_EXTRA), which gives sharper, better-localised maps on architectures where Grad-CAM is diffuse (VGG, EfficientNet, MobileNetV3).

Score-CAM (Wang et al., CVPR-W 2020) needs no gradient: each channel of the same
last-layer map, up-sampled and min-max normalised, masks the input, and the
predicted-class probability of that masked input is the channel's weight. A
gradient map can be diffuse or show a fixed border pattern when the gradient
reaching the layer is saturated or dominated by the position weights of the
layers after it (VGG16's 7x7 fc6 convolution); Score-CAM measures what the
model's output actually responds to, so it is the reference map where the
gradient methods disagree. Run for every model, on the same images.

Faithfulness: the deletion metric (Petsiuk et al., BMVC 2018, RISE). The most
salient pixels are removed (set to the normalised mean, i.e. 0) in 10% steps
and the probability of the predicted class is tracked; the area under that
curve is lower when the map points at what the model really uses. A smooth random
map (7x7 noise up-sampled) is the reference, so both remove contiguous regions.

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

MODELS = list(ZOO)                                         # all 10 (original training)
NOBG_MODELS = ["vgg16", "mobilenetv3_large", "custom_cnn"]  # also trained background-free (notebook 06)

# Last spatial feature map per model, taken AFTER its activation (Grad-CAM needs the
# non-negative feature maps; a pre-activation conv output is dominated by negative
# values and gives near-empty maps). None = last Conv2d with output >= 7x7.
TARGETS = {"custom_cnn": "features.14",        # ReLU after the last conv (28x28)
           "vgg16": "features.29",             # ReLU after conv5_3 (14x14)
           "mobilenetv2": "bn2", "efficientnet_b0": "bn2", "efficientnetv2_b0": "bn2",  # BN+act after conv_head
           "mobilenetv3_large": "blocks.6",    # last block output (BN+act), before global pooling
           "resnet50v2": "norm",               # final BN+ReLU (pre-activation ResNet)
           "convnext_tiny": "stages.3", "swin_tiny": "norm", "dinov2_small": "blocks.11.norm1"}


# One stage earlier (2x the resolution) for LayerCAM. As in the LayerCAM paper, maps
# from a shallower layer and the last layer are fused (mean of the normalised maps),
# which sharpens them; Grad-CAM stays on the last layer only.
LAYERCAM_EXTRA = {"custom_cnn": "features.10", "vgg16": "features.22", "mobilenetv2": "blocks.4",
                  "efficientnet_b0": "blocks.4", "efficientnetv2_b0": "blocks.4", "mobilenetv3_large": "blocks.4",
                  "resnet50v2": "stages.2", "convnext_tiny": "stages.2", "swin_tiny": "layers.2"}


def to_nchw(t: torch.Tensor, key: str, model) -> torch.Tensor:
    """Feature map as (B, C, H, W): Swin is NHWC, ViT is (B, tokens, C)."""
    if t.dim() == 3:
        t = t[:, getattr(model, "num_prefix_tokens", 1):]
        n = int(round(t.shape[1] ** 0.5))
        return t.reshape(t.shape[0], n, n, t.shape[2]).permute(0, 3, 1, 2)
    if key == "swin_tiny":
        return t.permute(0, 3, 1, 2)
    return t


def find_runs(base="/kaggle/input", seed: int = 42, models=MODELS) -> dict:
    """{(model, 'original'|'background-free'): best.pt}. Runs under a ``nobg`` folder are background-free."""
    out = {}
    for p in sorted(glob.glob(f"{base}/**/runs/*/seed{seed}/best.pt", recursive=True)):
        f = Path(p)
        m = f.parent.parent.name
        kind = "background-free" if "nobg" in f.parts else "original"
        if m not in models or (kind == "background-free" and m not in NOBG_MODELS):
            continue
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
    def __init__(self, model, layer, key: str, extra=None):
        self.model, self.key = model, key
        self.act, self.grad = {}, {}
        for m in model.modules():            # in-place ops break gradient hooks
            if hasattr(m, "inplace"):
                m.inplace = False
        layer.register_forward_hook(self._hook("last"))
        self.has_extra = extra is not None
        if extra is not None:
            extra.register_forward_hook(self._hook("extra"))

    def _hook(self, name):
        def f(m, i, o):
            self.act[name] = o
            if o.requires_grad:              # not under no_grad (e.g. deletion metric)
                o.register_hook(lambda g: self.grad.__setitem__(name, g))
        return f

    @staticmethod
    def _norm(cam, size):
        cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)[:, 0]
        return cam / cam.flatten(1).max(1).values.clamp_min(1e-8)[:, None, None]

    def both(self, x: torch.Tensor):
        """(Grad-CAM, LayerCAM, predicted class, confidence) from one forward/backward pass."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        pred = logits.argmax(1)
        logits.gather(1, pred[:, None]).sum().backward()
        sz = x.shape[-2:]
        a, g = to_nchw(self.act["last"], self.key, self.model), to_nchw(self.grad["last"], self.key, self.model)
        grad_cam = self._norm(F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True)), sz)
        layer_cam = self._norm(F.relu((F.relu(g) * a).sum(1, keepdim=True)), sz)
        if self.has_extra:
            a2, g2 = (to_nchw(self.act["extra"], self.key, self.model),
                      to_nchw(self.grad["extra"], self.key, self.model))
            layer_cam = (layer_cam + self._norm(F.relu((F.relu(g2) * a2).sum(1, keepdim=True)), sz)) / 2
            layer_cam = layer_cam / layer_cam.flatten(1).max(1).values.clamp_min(1e-8)[:, None, None]
        return (grad_cam.detach().cpu().numpy(), layer_cam.detach().cpu().numpy(), pred.cpu().numpy(),
                logits.softmax(1).max(1).values.detach().cpu().numpy())

    def __call__(self, x: torch.Tensor):
        gc, _, pred, conf = self.both(x)
        return gc, pred, conf


@torch.no_grad()
def score_cam(model, x: torch.Tensor, act: torch.Tensor, pred: np.ndarray, chunk: int = 64) -> np.ndarray:
    """Score-CAM maps (B, H, W) in [0, 1], following the authors' reference code.

    ``act`` is the (B, C, h, w) target-layer map from the normal forward pass. Each channel is up-sampled to the
    input size, min-max normalised to [0, 1] and multiplied with the (normalised) input; the softmax probability
    of the predicted class for that masked input is the channel's weight. Map = ReLU(sum_k weight_k * mask_k).
    """
    size = x.shape[-2:]
    amp = x.device.type == "cuda"
    out = []
    for i in range(x.shape[0]):
        up = F.interpolate(act[i:i + 1].float(), size=size, mode="bilinear", align_corners=False)[0]  # (C, H, W)
        mn = up.flatten(1).min(1).values[:, None, None]
        mx = up.flatten(1).max(1).values[:, None, None]
        up = (up - mn) / (mx - mn).clamp_min(1e-8)          # constant channels -> 0 (no weight)
        w = torch.empty(up.shape[0], device=x.device)
        for s in range(0, up.shape[0], chunk):
            m = up[s:s + chunk, None]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(x[i:i + 1] * m)
            w[s:s + len(m)] = logits.float().softmax(1)[:, int(pred[i])]
        cam = F.relu((w[:, None, None] * up).sum(0))
        out.append((cam / cam.max().clamp_min(1e-8)).cpu().numpy())
    return np.stack(out)


@torch.no_grad()
def deletion_auc(model, x: torch.Tensor, pred: np.ndarray, sal: np.ndarray, steps: int = 10) -> np.ndarray:
    """Area under the predicted-class probability curve as the top-salient pixels are removed."""
    b, _, h, w = x.shape
    order = torch.from_numpy(np.ascontiguousarray(sal.reshape(b, -1))).float().to(x.device)
    rank = order.argsort(1, descending=True).argsort(1)          # 0 = most salient
    p = torch.as_tensor(pred, device=x.device)[:, None]
    probs = []
    for k in range(steps + 1):
        keep = (rank >= round(k / steps * h * w)).float().view(b, 1, h, w)
        probs.append(model(x * keep).softmax(1).gather(1, p)[:, 0])
    pr = torch.stack(probs, 1).cpu().numpy()
    return np.trapezoid(pr, dx=1 / steps, axis=1) if hasattr(np, "trapezoid") else np.trapz(pr, dx=1 / steps, axis=1)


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


def run(ckpt: Path, test: pd.DataFrame, image_root, mask_dir, device, batch: int = 16, faithfulness: bool = True,
        scorecam: bool = True):
    """Grad-CAM, LayerCAM and Score-CAM for every test image.

    Returns (per-image table, {image_id: Grad-CAM}, {image_id: LayerCAM}, {image_id: Score-CAM}).
    """
    model, dcfg = load_run(ckpt, device)
    size = dcfg["input_size"][-1]
    key = ckpt.parent.parent.name
    if TARGETS.get(key):
        lname = TARGETS[key]
        layer = dict(model.named_modules())[lname]
    else:
        layer, lname = target_layer(model, size, device)
    named = dict(model.named_modules())
    cam = GradCAM(model, layer, key, named.get(LAYERCAM_EXTRA.get(key, ""), None) if key in LAYERCAM_EXTRA else None)
    tf = eval_transform(dcfg)
    rng = np.random.default_rng(0)
    rows, maps_g, maps_l, maps_s = [], {}, {}, {}
    for s in range(0, len(test), batch):
        g = test.iloc[s:s + batch]
        imgs = [Image.open(Path(image_root) / p).convert("RGB") for p in g.clean_path]
        x = torch.stack([tf(i) for i in imgs]).to(device)
        gcam, lcam, pred, conf = cam.both(x)
        maps = {"gradcam": gcam, "layercam": lcam}
        if scorecam:
            act = to_nchw(cam.act["last"], key, model).detach()
            maps["scorecam"] = score_cam(model, x, act, pred)
        if faithfulness:
            # Smooth random map (7x7 noise, bilinear up-sampled): removes contiguous blobs like a real
            # saliency map does. A per-pixel random map would scatter removed pixels over the whole
            # image, which destroys it far faster than any blob removal and is not a fair reference.
            r7 = torch.from_numpy(rng.random((len(g), 1, 7, 7)).astype(np.float32))
            rand = F.interpolate(r7, size=gcam.shape[-2:], mode="bilinear", align_corners=False)[:, 0].numpy()
            dels = {n: deletion_auc(model, x, pred, m) for n, m in {**maps, "random": rand}.items()}
        for k, r in enumerate(g.itertuples()):
            mf = Path(mask_dir) / f"{r.image_id}.png"
            row = {"image_id": r.image_id, "label": r.label, "pred": CLASSES[pred[k]], "conf": float(conf[k])}
            if mf.exists():
                m = _square_mask(np.asarray(Image.open(mf)) > 127, tf, size)
                row["plant_frac"] = float(m.mean())
                for n, c in maps.items():
                    c = c[k]
                    col = "energy_on_plant" if n == "gradcam" else f"energy_on_plant_{n}"
                    row[col] = float(c[m].sum() / max(c.sum(), 1e-8)) if m.any() else np.nan
            if faithfulness:
                for n, v in dels.items():
                    row[f"deletion_auc_{n}"] = float(v[k])
            rows.append(row)
            maps_g[r.image_id] = gcam[k].astype(np.float16)
            maps_l[r.image_id] = lcam[k].astype(np.float16)
            if scorecam:
                maps_s[r.image_id] = maps["scorecam"][k].astype(np.float16)
    del model
    return (pd.DataFrame(rows).assign(model=key, layer=lname, layercam_extra=LAYERCAM_EXTRA.get(key, "")),
            maps_g, maps_l, maps_s)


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
    one_kind = len({t for _, t in columns}) == 1

    short = {"custom_cnn": "Custom\nCNN", "mobilenetv2": "MobileNet\nV2", "mobilenetv3_large": "MobileNet\nV3-L",
             "efficientnet_b0": "EfficientNet\nB0", "efficientnetv2_b0": "EfficientNet\nV2-B0",
             "resnet50v2": "ResNet\n50V2", "dinov2_small": "DINOv2\nViT-S/14"}

    def title(m, t):
        name = short.get(m, ZOO[m][1]) if one_kind else ZOO[m][1]
        return name if one_kind else f"{name}\n{t}"
    for j, k in enumerate(["Image"] + [title(m, t) for m, t in columns]):
        axes[0, j].set_title(k, fontsize=5 if one_kind else 5.5)
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    fig.subplots_adjust(wspace=0.03, hspace=0.03, left=0.13)
    ps.save(fig, out_stem)
    plt.close(fig)
