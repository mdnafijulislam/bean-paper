"""Second training of the web app's model, aimed at photos of other teams (notebook 15).

Why. On the 3,432 outside photos of our ten classes the present model (notebook 14, ConvNeXt-T) names 52% rightly, 6%
wrongly and gives no name for 42%. In 906 of the 1,450 photos without a name its first guess was right. The largest part of
the doubt is bean against gourd: with the crop named by the user 75% are named rightly. (Counts of photos, seed 42. As the
mean over the three training sources and two seeds, which is what the choice below uses, the present model names 47%.)

What changes ("new" recipe). The present recipe exchanges the background of our photos only, so the outside photos keep
their dark cloth, black or paper background and the background still tells the crop. Here
  * the plant is cut out in the outside photos too (``find_plant``, the leaf finder of the app), and every photo with a
    mask gets another background with probability 0.5;
  * the app's close-up step is part of the training: small plants are seen from close by, at a random size;
  * light, colour cast, shadow, sharpness and JPEG quality change more;
  * a second loss asks for the right crop (bean or gourd);
  * the weights are averaged over the training (EMA) and the last epoch is used. No epoch is picked on validation photos:
    they come from the training sources and are nearly all right from the first epochs on.
"new_22k" is the same with a ConvNeXt-T pretrained on ImageNet-22k. The network, its size and its speed stay the same.

Choice, fixed before the run
  1. Leave one outside set out (3 sets x 2 seeds), for "present", "new" and "new_22k". All are scored on the pictures that
     the app would show to the model, close-up step included.
  2. "present" is used with the app's limit 0.70. A new model gets the lowest limit at which its share of wrong names is not
     above that of "present"; both shares are means over the three sets, so each set counts once.
  3. A new model replaces the present one only if it names at least 3 points more photos rightly, and at most 1 point fewer
     of our own validation photos. The better of the two is taken. Otherwise the app keeps its model.
  4. Only then: final training (seeds 42, 123, 2025) and one look at the locked set, for the report and not for the choice.
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from scipy import ndimage as nd
from torchvision.transforms import v2 as T

from . import appmodel as A
from .config import CLASSES
from .models import data_config, set_backbone_trainable
from .train import cosine_with_warmup, freeze_bn, param_groups, seed_all

NAMES = {"present": "convnext_tiny.fb_in1k", "new": "convnext_tiny.fb_in1k", "new_22k": "convnext_tiny.fb_in22k_ft_in1k"}
RECIPE = {**A.RECIPE, "swap": 0.5, "close": 0.7, "zoom": 0.5, "crop_loss": 0.5, "ema": 0.998}
LIMIT, CROP_SHARE = 0.70, 0.30          # the app's rule (docs/js/decide.js)
GAIN, OWN_LOSS = 0.03, 0.01
BEAN = np.array([not c.startswith("Gourd") for c in CLASSES])


# --------------------------------------------------------------------------- #
# the leaf finder and the close-up step of the app (docs/js/leaf.js)
# --------------------------------------------------------------------------- #
FIND, SMALL_PLANT, FILL = 192, 0.6, 0.92


def _lab(a: np.ndarray) -> np.ndarray:
    a = a / 255.0
    a = np.where(a > 0.04045, ((a + 0.055) / 1.055) ** 2.4, a / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    x = a @ m.T / np.array([0.9505, 1, 1.089])
    f = np.where(x > 0.008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _otsu(v: np.ndarray) -> tuple[float, float]:
    h, e = np.histogram(v, 64)
    mid, w = (e[1:] + e[:-1]) / 2, np.cumsum(h)
    m, n, b, k = np.cumsum(h * mid), w[-1], np.zeros(64), (w > 0) & (w < w[-1])
    b[k] = (m[-1] * w[k] / n - m[k]) ** 2 / (w[k] * (n - w[k]))
    return float(e[b.argmax() + 1]), float(b.max() / max(v.var(), 1e-9))


def find_plant(im: Image.Image) -> np.ndarray | None:
    """Mask (short side 192) of the one plant on a plain surface, or None when that is doubtful."""
    k = FIND / min(im.size)
    x = _lab(np.asarray(im.resize((round(im.width * k), round(im.height * k)), Image.Resampling.BOX), float))
    h, w = x.shape[:2]
    rim = np.concatenate([x[:8].reshape(-1, 3), x[-8:].reshape(-1, 3), x[:, :8].reshape(-1, 3), x[:, -8:].reshape(-1, 3)])
    mid = np.median(rim, 0)
    spread = np.median(np.abs(rim - mid), 0) * 1.5 + np.array([6, 2.5, 2.5])
    d = np.sqrt((((x - mid) / spread) ** 2 * np.array([0.5, 1, 1])).sum(-1))
    d = np.minimum(nd.gaussian_filter(d, 1, truncate=3, mode="nearest"), 12)
    limit, quality = _otsu(d.ravel())
    m = nd.binary_opening(d > limit, iterations=2)
    m = nd.binary_closing(np.pad(m, 6), iterations=4)[6:-6, 6:-6]
    lab, n = nd.label(m)
    if not n or quality < 0.6:
        return None
    y, xx = np.mgrid[:h, :w]
    near = np.exp(-4 * (((y + 0.5 - h / 2) / h) ** 2 + ((xx + 0.5 - w / 2) / w) ** 2))
    i = int(np.argmax(nd.sum(near, lab, range(1, n + 1))))
    size = nd.sum(m, lab, range(1, n + 1))
    o = lab == i + 1
    edge = np.concatenate([o[0], o[-1], o[:, 0], o[:, -1]]).mean()
    other = np.delete(size, i).max() if n > 1 else 0
    if not 0.005 * h * w <= size[i] <= 0.85 * h * w or edge > 0.35 or other > 0.5 * size[i]:
        return None
    return o


def _box(mask: np.ndarray, k: float) -> tuple[float, float, float, float]:
    ys, xs = np.where(mask)
    return xs.min() * k, ys.min() * k, (xs.max() + 1) * k, (ys.max() + 1) * k


def close_up(im: Image.Image, mask: np.ndarray | None) -> tuple[int, int, int, int] | None:
    """Square of the photo that the app uses when the plant is small, or None: the whole photo is used."""
    if mask is None:
        return None
    x0, y0, x1, y1 = _box(mask, min(im.size) / FIND)
    size = max(x1 - x0, y1 - y0)
    if size >= SMALL_PLANT * min(im.size) * 0.875:
        return None
    side = round(size / FILL * 8 / 7)
    x = int(min(max(0, (x0 + x1) / 2 - side / 2), im.width - side))
    y = int(min(max(0, (y0 + y1) / 2 - side / 2), im.height - side))
    return x, y, x + side, y + side


def _plant_job(job):
    """App view of one photo; for training photos also the plant mask, and a close copy of small plants."""
    file, small, stem, ours, training = job
    with Image.open(file) as im:
        im = im.convert("RGB")
    mask = find_plant(im)
    box = close_up(im, mask)
    near = im.crop(box) if box else im
    view = A._crop_tf()(near).numpy()
    out = {"is_small": box is not None, "mask2": "", "near": "", "near_mask": ""}
    if training and mask is not None:
        soft = Image.fromarray((nd.binary_fill_holes(mask) * 255).astype(np.uint8))
        full = soft.resize(im.size, Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(2)).point(lambda v: 255 if v > 140 else 0)
        if not ours:                                            # ours have the better masks of notebook 06
            full.resize(Image.open(small).size, Image.Resampling.BILINEAR).save(f"{stem}_m.png")
            out["mask2"] = f"{stem}_m.png"
        if box:
            size = (A.SHORT, A.SHORT)
            near.resize(size, Image.Resampling.LANCZOS).save(f"{stem}_n.jpg", "JPEG", quality=95, subsampling=0)
            full.crop(box).resize(size, Image.Resampling.BILINEAR).save(f"{stem}_nm.png")
            out.update(near=f"{stem}_n.jpg", near_mask=f"{stem}_nm.png")
    return view, out


def prepare(table: pd.DataFrame, work, procs: int | None = None) -> pd.DataFrame:
    """``appmodel.prepare`` plus: ``close.npy`` (row i = photo i as the app shows it to the model), masks of the outside
    training photos, and close copies of small plants."""
    work = Path(work)
    t = A.prepare(table, work, procs=procs)
    (work / "plant").mkdir(exist_ok=True)
    jobs = [(f, s, str(work / "plant" / i), o == "ours", p == "train")
            for f, s, i, o, p in zip(t["file"], t["small"], t["image_id"], t["set"], t["split"])]
    with ProcessPoolExecutor(procs) as ex:
        got = list(ex.map(_plant_job, jobs, chunksize=16))
    np.save(work / "close.npy", np.stack([g[0] for g in got]))
    t = pd.concat([t, pd.DataFrame([g[1] for g in got])], axis=1)
    t["mask2"] = np.where(t["set"] == "ours", t["small_mask"], t["mask2"])
    t.to_csv(work / "table2.csv", index=False)
    return t


# --------------------------------------------------------------------------- #
# training pictures of the new recipe
# --------------------------------------------------------------------------- #
def _zoom(rng, img: Image.Image, mask: Image.Image | None, p: float) -> tuple[float, float, float, float]:
    """Part of the photo to use: around the plant at a random size, or a random part of 50 to 100% of the area."""
    w, h = img.size
    if mask is not None and rng.random() < p:
        b = mask.getbbox()
        if b:
            side = max(b[2] - b[0], b[3] - b[1]) / rng.uniform(0.6, 1.15)
            side = min(side, w, h)
            cx, cy = (b[0] + b[2]) / 2 + rng.uniform(-0.1, 0.1) * side, (b[1] + b[3]) / 2 + rng.uniform(-0.1, 0.1) * side
            x, y = min(max(0, cx - side / 2), w - side), min(max(0, cy - side / 2), h - side)
            return x, y, x + side, y + side
    for _ in range(10):
        area, ratio = rng.uniform(0.5, 1.0) * w * h, np.exp(rng.uniform(np.log(3 / 4), np.log(4 / 3)))
        cw, ch = (area * ratio) ** 0.5, (area / ratio) ** 0.5
        if cw <= w and ch <= h:
            x, y = rng.uniform(0, w - cw), rng.uniform(0, h - ch)
            return x, y, x + cw, y + ch
    s = min(w, h)
    return (w - s) / 2, (h - s) / 2, (w + s) / 2, (h + s) / 2


def _light(rng, a: np.ndarray) -> np.ndarray:
    """Other light and another camera. ``a`` = float RGB 0 to 255. The hue moves only a little: colour is a symptom."""
    a = a / 255.0
    if rng.random() < 0.3:
        a = a ** np.exp(rng.uniform(np.log(0.65), np.log(1.55)))
    if rng.random() < 0.5:
        a = a * rng.uniform(0.88, 1.12, 3)
    if rng.random() < 0.3:                                       # soft shadow
        s = Image.fromarray(rng.uniform(0.55, 1.15, (3, 3)).astype(np.float32)).resize(a.shape[1::-1], Image.Resampling.BICUBIC)
        a = a * np.asarray(s)[..., None]
    a = a * rng.uniform(0.6, 1.3)                                # brightness, contrast, saturation
    a = a.mean() + (a - a.mean()) * rng.uniform(0.6, 1.4)
    grey = (a @ np.array([0.299, 0.587, 0.114]))[..., None]
    a = grey + (a - grey) * rng.uniform(0.7, 1.3)
    return np.clip(a * 255, 0, 255).astype(np.uint8)


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, backgrounds: list[str], r: dict):
        self.d = df[["small", "mask2", "near", "near_mask"]].fillna("").to_numpy()
        self.y = df["label"].map(A.IDX).to_numpy()
        self.files, self.bg, self.r = backgrounds, None, r
        self.end = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(A.EVAL_CFG["mean"], A.EVAL_CFG["std"])])

    def __len__(self):
        return len(self.y)

    def picture(self, i: int) -> Image.Image:
        rng = np.random.default_rng(int(torch.randint(0, 2**62, (1,))))      # follows the seeded torch generator
        small, mask, near, near_mask = self.d[i]
        if near and rng.random() < self.r["close"]:
            small, mask = near, near_mask
        img, m = Image.open(small).convert("RGB"), Image.open(mask).convert("L") if mask else None
        if m is not None and rng.random() < self.r["swap"]:
            if self.bg is None:
                self.bg = [np.load(f, mmap_mode="r") for f in self.files]
            if self.bg and rng.random() < 0.6:
                pool = self.bg[rng.integers(len(self.bg))]
                bg = np.asarray(pool[rng.integers(len(pool))])[::rng.choice([-1, 1]), ::rng.choice([-1, 1])].copy()
            else:
                bg = A.plain_background(rng, img.height, img.width)
            img = A.paste(img, m, bg)
        img = img.resize((224, 224), Image.Resampling.BICUBIC, box=_zoom(rng, img, m, self.r["zoom"]))
        img = img.transpose([Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270][k]) if (k := rng.integers(4)) < 3 else img
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if rng.random() < 0.5 else img
        a = np.asarray(img)
        rim = np.median(np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]), 0)
        img = img.rotate(rng.uniform(-20, 20), Image.Resampling.BILINEAR, fillcolor=tuple(int(v) for v in rim))
        img = Image.fromarray(_light(rng, np.asarray(img, np.float32)))
        if rng.random() < 0.2:
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.5)))
        if rng.random() < 0.3:
            f = io.BytesIO()
            img.save(f, "JPEG", quality=int(rng.integers(40, 91)))
            img = Image.open(f).convert("RGB")
        return img

    def __getitem__(self, i):
        return self.end(self.picture(i)), int(self.y[i])


def crop_loss(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Bean or gourd: the summed probability of the classes of each crop."""
    bean = torch.as_tensor(BEAN, device=z.device)
    s = torch.logsumexp(z[:, bean], 1) - torch.logsumexp(z[:, ~bean], 1)
    return torch.nn.functional.binary_cross_entropy_with_logits(s, bean[y].float())


# --------------------------------------------------------------------------- #
# runs
# --------------------------------------------------------------------------- #
def _views(net, work: Path, held_out: str, final: bool, dev, d: Path) -> pd.DataFrame:
    """Probabilities for the held-out set and our val (or test) photos, as the app shows them (close) and whole (raw)."""
    t = pd.read_csv(work / "table2.csv", keep_default_na=False)
    parts = [("held_out", t["set"] == held_out), ("ours", (t["set"] == "ours") & (t["split"] == ("test" if final else "val")))]
    out = []
    for view, f in (("close", "close.npy"), ("raw", "eval.npy")):
        arr = np.load(work / f, mmap_mode="r")
        for part, on in parts:
            i = np.flatnonzero(on)
            out.append(A._rows(t.iloc[i], A.predict(net, arr[i], dev), part).assign(view=view, is_small=t["is_small"].to_numpy()[i]))
    v = pd.concat(out, ignore_index=True)
    v.to_csv(d / "views.csv.gz", index=False)
    return v


@torch.no_grad()
def features(net, arr: np.ndarray, dev, batch: int = 128) -> np.ndarray:
    """The 768 values before the last layer; the app's bean-or-gourd check is fitted on them."""
    net.eval()
    mean, std = (torch.tensor(A.EVAL_CFG[k], device=dev).view(1, 3, 1, 1) for k in ("mean", "std"))
    out = []
    for i in range(0, len(arr), batch):
        x = (torch.from_numpy(np.array(arr[i:i + batch])).to(dev).float() / 255 - mean) / std
        out.append(net.forward_head(net.forward_features(x), pre_logits=True).float().cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def run(work, out, variant: str, seed: int, held_out: str, final: bool = False, device: str = "cpu", **recipe) -> None:
    """One training run of one recipe. The locked set is scored by final runs only."""
    work, dev = Path(work), torch.device(device)
    out = Path(out) / variant
    if variant == "present":                                     # exactly notebook 14, plus the app's view of the photos
        A.run(work, out, "convnext_tiny", seed, held_out, final=final, device=device,
              after=lambda net, d: _views(net, work, held_out, final, dev, d), **recipe)
        return
    import timm
    r = {**RECIPE, **recipe}
    name = f"{'final' if final else 'loso'}__{held_out}__seed{seed}"
    d = out / name
    if (d / "DONE").exists():
        print("skip", variant, name, "(DONE)", flush=True)
        return
    assert final == (held_out == A.LOCKED), "the locked set is scored by final runs only"
    d.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    t0 = time.time()
    t = pd.read_csv(work / "table2.csv", keep_default_na=False)
    sets = [s for s in A.TRAIN_SETS if s != held_out]
    train = t[t["set"].isin(["ours"] + sets) & (t["split"] == "train")].reset_index(drop=True)
    assert held_out not in set(train["set"])
    net = timm.create_model(NAMES[variant], pretrained=r["pretrained"], num_classes=len(CLASSES), drop_rate=0.3).to(dev)
    cfg = data_config(net)
    assert all(np.allclose(cfg[k], A.EVAL_CFG[k]) for k in ("mean", "std", "crop_pct")) and cfg["interpolation"] == "bicubic", cfg
    gen = torch.Generator().manual_seed(seed)
    sampler = torch.utils.data.WeightedRandomSampler(torch.from_numpy(A.draw_weights(train)), r["draws_per_epoch"], True, gen)
    dl = torch.utils.data.DataLoader(TrainSet(train, [str(work / "bg" / f"{s}.npy") for s in sets], r), r["batch"], sampler=sampler,
                                     num_workers=r["workers"], drop_last=True, pin_memory=dev.type == "cuda", generator=gen,
                                     persistent_workers=r["workers"] > 0)
    crit = torch.nn.CrossEntropyLoss(label_smoothing=r["label_smoothing"])
    hist, ema, step = [], None, 0
    for stage, epochs in (("head", r["head_epochs"]), ("all", r["epochs"])):
        set_backbone_trainable(net, stage == "all")
        opt = torch.optim.AdamW(param_groups(net, 1e-4, r["head_lr"], r["weight_decay"]), lr=1e-4)
        sched = cosine_with_warmup(opt, epochs * len(dl), len(dl))
        scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
        if stage == "all":
            ema = copy.deepcopy(net).requires_grad_(False)
        for ep in range(1, epochs + 1):
            t1, losses = time.time(), []
            net.train()
            if stage == "head":
                freeze_bn(net)
            for x, y in dl:
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    z = net(x)
                loss = crit(z.float(), y) + r["crop_loss"] * crop_loss(z.float(), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 5.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                losses.append(loss.item())
                if ema is not None:
                    step += 1
                    k = min(r["ema"], (1 + step) / (10 + step))
                    with torch.no_grad():
                        for a, b in zip(ema.state_dict().values(), net.state_dict().values()):
                            a.copy_(a * k + b * (1 - k) if a.is_floating_point() else b)
            assert np.isfinite(losses).all(), "the loss is not a number"
            hist.append({"stage": stage, "epoch": ep, "train_loss": float(np.mean(losses)), "seconds": time.time() - t1})
            print(f"  [{variant} {name}] {stage} {ep:02d} loss {hist[-1]['train_loss']:.3f} ({hist[-1]['seconds']:.0f}s)", flush=True)
    pd.DataFrame(hist).to_csv(d / "history.csv", index=False)
    v = _views(ema, work, held_out, final, dev, d)
    if final:
        torch.save({"model": "convnext_tiny", "timm_name": NAMES[variant], "variant": variant, "classes": CLASSES, "data_config": cfg,
                    "state_dict": {k: x.cpu() for k, x in ema.state_dict().items()}}, d / "best.pt")
        if seed == A.FINAL_SEEDS[0]:
            np.save(d / "features.npy", features(ema, np.load(work / "close.npy", mmap_mode="r"), dev))
    ok = (v["pred"] == v["label"])[(v["view"] == "close") & (v["part"] == "held_out")].mean()
    (d / "config.json").write_text(json.dumps({**r, "variant": variant, "seed": seed, "held_out": held_out, "final": final,
                                               "minutes": (time.time() - t0) / 60, "train_photos": train["set"].value_counts().to_dict()}, indent=1))
    (d / "DONE").touch()
    print(f"done {variant} {name}: first guess right on the held-out photos {ok:.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)


def jobs(variants: list[str], final: bool = False) -> list[dict]:
    if final:
        return [dict(variant=v, seed=s, held_out=A.LOCKED, final=True) for s in A.FINAL_SEEDS for v in variants]
    return [dict(variant=v, seed=s, held_out=h) for s in A.LOSO_SEEDS for h in A.TRAIN_SETS for v in variants]


# --------------------------------------------------------------------------- #
# scoring with the app's rule, and the choice
# --------------------------------------------------------------------------- #
def load_views(out, final: bool = False) -> pd.DataFrame:
    """All saved answers of the leave-one-out runs or of the final runs."""
    rows = []
    for f in sorted(Path(out).glob(f"*/{'final' if final else 'loso'}__*/views.csv.gz")):
        rows.append(pd.read_csv(f).assign(variant=f.parts[-3], seed=int(f.parts[-2].split("seed")[-1]), run_set=
                                          next(s for s in A.TRAIN_SETS + [A.LOCKED] if s in f.parts[-2])))
    return pd.concat(rows, ignore_index=True)


def answers(v: pd.DataFrame, limit: float, named: bool = False) -> pd.DataFrame:
    """right / wrong / no name for every row, by the app's rule (without its check for bean or gourd at all)."""
    p, y = v[[f"p_{c}" for c in CLASSES]].to_numpy(), v["label"].map(A.IDX).to_numpy()
    share = np.ones(len(p))
    if named:                                                    # the user says which crop it is
        p = np.where(np.where(BEAN[y][:, None], BEAN, ~BEAN), p, 0)
        share = p.sum(1)
        p = p / np.maximum(share, 1e-9)[:, None]
    shown = (p.max(1) >= limit) & (share >= CROP_SHARE)
    ok = p.argmax(1) == y
    return v[["variant", "seed", "run_set", "part", "view"]].assign(right=shown & ok, wrong=shown & ~ok, no_name=~shown)


def shares(v: pd.DataFrame, limit: float, named: bool = False) -> pd.Series:
    """Shares over the photos of a set, then the mean over sets and seeds: every set counts once."""
    a = answers(v, limit, named)
    return a.groupby(["seed", "run_set"])[["right", "wrong", "no_name"]].mean().mean()


def choose(v: pd.DataFrame) -> dict:
    """The rule of the module docstring. ``v`` = answers of the leave-one-out runs."""
    v = v[v["view"] == "close"]
    want = {(x, s, h) for x in NAMES for s in A.LOSO_SEEDS for h in A.TRAIN_SETS}
    missing = want - set(zip(v["variant"], v["seed"], v["run_set"]))
    assert not missing, f"runs missing, choose nothing yet: {sorted(missing)}"
    part = {(x, p): g for (x, p), g in v.groupby(["variant", "part"])}
    base, own = shares(part["present", "held_out"], LIMIT), shares(part["present", "ours"], LIMIT)
    res = {"present": {"limit": LIMIT, **base.round(4), "ours_right": round(own["right"], 4)}}
    best = None
    for x in ("new", "new_22k"):
        grid = [round(k / 100, 2) for k in range(40, 100)]
        limit = next((k for k in grid if shares(part[x, "held_out"], k)["wrong"] <= base["wrong"] + 1e-9), None)
        if limit is None:
            res[x] = {"limit": None, "passes": False}
            continue
        s, o = shares(part[x, "held_out"], limit), shares(part[x, "ours"], limit)
        gain = s["right"] - base["right"]
        passes = bool(gain >= GAIN and own["right"] - o["right"] <= OWN_LOSS)
        res[x] = {"limit": limit, **s.round(4), "ours_right": round(o["right"], 4), "gain": round(gain, 4), "passes": passes}
        if passes and (best is None or gain > res[best]["gain"]):
            best = x
    tried = [x for x in ("new", "new_22k") if res[x]["limit"] is not None]
    return {"rule": {"gain": GAIN, "own_loss": OWN_LOSS}, "scores": {k: {a: float(b) if isinstance(b, np.floating) else b for a, b in x.items()}
                                                                   for k, x in res.items()},
            "app_model": best or "present", "best_new": max(tried, key=lambda x: res[x]["gain"]) if tried else None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for a in ("--jobs", "--work", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    failed = 0
    for job in json.loads(Path(a.jobs).read_text()):
        try:
            run(a.work, a.out, device=a.device, **job)
        except Exception:                                        # keep the queue going; the notebook stops afterwards
            import traceback
            failed += 1
            print(f"FAILED {job}\n{traceback.format_exc()}", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
