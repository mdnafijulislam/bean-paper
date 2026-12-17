"""Model zoo for the rerun. One recipe for every backbone.

All pretrained backbones use ImageNet-1k weights (DINOv2 excepted, which is the
self-supervised foundation-model comparison), so no model gets an advantage
from a larger pretraining set. Each backbone keeps its own pretrained layers;
only the final classification layer is replaced by a new
``Dropout(0.3) -> Linear(n_features, 10)`` after global average pooling.
"""

from __future__ import annotations

import torch
import torch.nn as nn

# key -> (timm name, short label for tables/figures, group)
ZOO = {
    "custom_cnn": (None, "Custom CNN", "baseline"),
    "mobilenetv2": ("mobilenetv2_100.ra_in1k", "MobileNetV2", "cnn"),
    "vgg16": ("vgg16.tv_in1k", "VGG16", "cnn"),
    "resnet50v2": ("resnetv2_50.a1h_in1k", "ResNet50V2", "cnn"),
    "efficientnet_b0": ("efficientnet_b0.ra_in1k", "EfficientNet-B0", "cnn"),
    "mobilenetv3_large": ("mobilenetv3_large_100.ra_in1k", "MobileNetV3-L", "cnn"),
    "efficientnetv2_b0": ("tf_efficientnetv2_b0.in1k", "EfficientNetV2-B0", "cnn"),
    "convnext_tiny": ("convnext_tiny.fb_in1k", "ConvNeXt-T", "modern"),
    "swin_tiny": ("swin_tiny_patch4_window7_224.ms_in1k", "Swin-T", "transformer"),
    "dinov2_small": ("vit_small_patch14_dinov2.lvd142m", "DINOv2 ViT-S/14", "foundation"),
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class CustomCNN(nn.Module):
    """The paper's baseline: four conv blocks (32-64-128-256), trained from scratch.

    The old Flatten -> Dense(256) head is replaced by the shared GAP -> Dropout ->
    Linear head so the baseline differs from the others only in its backbone.
    """

    def __init__(self, num_classes: int = 10, drop_rate: float = 0.3):
        super().__init__()
        layers, c_in = [], 3
        for i, c in enumerate((32, 64, 128, 256)):
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(drop_rate)
        self.fc = nn.Linear(256, num_classes)
        self.num_features = 256
        self.pretrained_cfg = {"mean": IMAGENET_MEAN, "std": IMAGENET_STD,
                               "input_size": (3, 224, 224), "interpolation": "bilinear",
                               "crop_pct": 0.875}

    def forward_features(self, x):
        return self.features(x)

    def forward_head(self, x, pre_logits: bool = False):
        x = self.pool(x).flatten(1)
        return x if pre_logits else self.fc(self.drop(x))

    def forward(self, x):
        return self.forward_head(self.forward_features(x))

    def get_classifier(self):
        return self.fc


def build_model(key: str, num_classes: int = 10, pretrained: bool = True,
                drop_rate: float = 0.3, img_size: int = 224) -> nn.Module:
    if key == "custom_cnn":
        return CustomCNN(num_classes, drop_rate)
    import timm

    name = ZOO[key][0]
    kw = {"img_size": img_size} if ("dinov2" in name or "vit_" in name) else {}
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes,
                             drop_rate=drop_rate, **kw)


def data_config(model: nn.Module, img_size: int = 224) -> dict:
    """Mean, std, interpolation and crop_pct read from the model itself (automatic)."""
    if isinstance(model, CustomCNN):
        cfg = dict(model.pretrained_cfg)
    else:
        import timm

        cfg = timm.data.resolve_data_config({}, model=model)
    cfg["input_size"] = (3, img_size, img_size)
    return {"mean": tuple(float(v) for v in cfg["mean"]),
            "std": tuple(float(v) for v in cfg["std"]),
            "interpolation": cfg.get("interpolation", "bicubic"),
            "crop_pct": float(cfg.get("crop_pct", 0.875)),
            "input_size": cfg["input_size"]}


def head_params(model: nn.Module):
    return list(model.get_classifier().parameters())


def set_backbone_trainable(model: nn.Module, trainable: bool):
    head = {id(p) for p in head_params(model)}
    for p in model.parameters():
        p.requires_grad = trainable or id(p) in head


def count_params(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


@torch.no_grad()
def count_flops(model: nn.Module, img_size: int = 224) -> float:
    """GMACs for one image (FLOPs / 2), counted with torch's own FlopCounterMode."""
    from torch.utils.flop_counter import FlopCounterMode

    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    x = torch.zeros(1, 3, img_size, img_size, device=dev)
    fc = FlopCounterMode(display=False)
    with fc:
        model(x)
    model.train(was_training)
    return fc.get_total_flops() / 2 / 1e9


@torch.no_grad()
def embed(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(pre-logit features, logits) from one forward pass."""
    f = model.forward_features(x)
    pre = model.forward_head(f, pre_logits=True)
    logits = model.forward_head(f)
    return pre.flatten(1), logits
