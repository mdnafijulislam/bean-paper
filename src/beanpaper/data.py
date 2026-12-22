"""Dataset and transforms. Images come from the audit's standardized ``clean/`` folder."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import v2 as T

from .config import CLASSES

INTERP = {"bicubic": InterpolationMode.BICUBIC, "bilinear": InterpolationMode.BILINEAR,
          "nearest": InterpolationMode.NEAREST}


def train_transform(cfg: dict, aug: bool = True):
    if not aug:
        return eval_transform(cfg)
    size = cfg["input_size"][-1]
    interp = INTERP.get(cfg["interpolation"], InterpolationMode.BICUBIC)
    ops = [T.ToImage()]
    ops += [
            T.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(3 / 4, 4 / 3),
                                interpolation=interp, antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(20, interpolation=InterpolationMode.BILINEAR, fill=255),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        ]
    ops += [T.ToDtype(torch.float32, scale=True), T.Normalize(cfg["mean"], cfg["std"])]
    return T.Compose(ops)


def eval_ops(cfg: dict):
    size = cfg["input_size"][-1]
    interp = INTERP.get(cfg["interpolation"], InterpolationMode.BICUBIC)
    scale = int(math.floor(size / cfg["crop_pct"]))
    return [T.ToImage(), T.Resize(scale, interpolation=interp, antialias=True),
            T.CenterCrop(size), T.ToDtype(torch.float32, scale=True),
            T.Normalize(cfg["mean"], cfg["std"])]


def eval_transform(cfg: dict):
    return T.Compose(eval_ops(cfg))


class ImageTable(Dataset):
    """Rows of a manifest; ``path_col`` is relative to ``root``."""

    def __init__(self, df: pd.DataFrame, root: str | Path, transform,
                 path_col: str = "clean_path", classes: list[str] | None = None):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.tf = transform
        self.paths = [str(self.root / p) for p in self.df[path_col]]
        self.y = self.df["label"].map({c: i for i, c in enumerate(classes or CLASSES)}).to_numpy()
        if np.isnan(self.y.astype(float)).any():
            raise ValueError("label not in the class list")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.tf(im.convert("RGB"))
        return x, int(self.y[i]), i


def load_manifest(path: str | Path) -> pd.DataFrame:
    m = pd.read_csv(path)
    need = {"image_id", "label", "split", "clean_path"}
    missing = need - set(m.columns)
    if missing:
        raise ValueError(f"manifest missing columns {missing}")
    return m


def class_weights(labels: np.ndarray, n: int = len(CLASSES)) -> torch.Tensor:
    """Balanced weights N / (K * n_i), computed from the training split only."""
    counts = np.bincount(labels, minlength=n).astype(float)
    return torch.tensor(len(labels) / (n * np.maximum(counts, 1)), dtype=torch.float32)


def make_loader(ds, batch_size, shuffle, workers, seed, drop_last=False):
    g = torch.Generator()
    g.manual_seed(seed)

    def _init(wid):
        s = (seed + wid) % 2**32
        np.random.seed(s)
        import random
        random.seed(s)

    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), drop_last=drop_last,
                      worker_init_fn=_init, generator=g, persistent_workers=workers > 0)
