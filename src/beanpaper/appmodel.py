"""Model for the web app, trained on our photos plus photos of other teams (notebook 14).

The ten models of the paper and their external results stay as they are. This module trains a *separate* model for the
app, because the paper shows that models trained on our photos alone transfer poorly to photos of other teams.

Data
  ours           the frozen split (train / val / test) of the paper
  outside        hasan2024, bg8 (bottle gourd leaves), ewu2024 (hyacinth bean leaves): used for training
  sirajganj2025  hyacinth bean leaves, locked: never used for training, validation or any choice; scored once at the end

The outside sets hold only 4 of our 10 classes, and many of their photos show a dark cloth. A model could learn "dark
cloth = one of these 4 classes". Two measures against that:
  * balanced sampling: every class is drawn equally often; within a class, half of the draws are ours and half are shared
    equally by the outside sets; within an outside set every capture group (burst) counts once;
  * background swap: 40% of our training photos get another background (patches from the outside training photos, or a
    plain surface), so all ten classes appear on such backgrounds. The plant is cut out with the masks of notebook 06.

Because the sampling is balanced, the loss needs no class weights. In the paper's recipe the weights together with label
smoothing keep the probability of common classes low (healthy bean leaves: median 0.78).

Choice of the model, fixed before the run
  1. Leave one source out: train on ours + two outside sets, score on all photos of the third. 3 sets x 2 seeds.
     Score = group-weighted accuracy over all 10 classes, averaged over the three sets (each set counts once).
  2. The small model with the higher score is a finalist. ConvNeXt-T needs about 13 to 16 times the
     computing time of the small models on one CPU thread (and about 7 times the download), so it is a finalist only if its
     score is at least 5 points higher.
  3. Finalists are trained on ours + the three outside sets (seeds 42, 123, 2025). The app uses seed 42.
  4. Only then: our test split, the locked set, and our test plants on the backgrounds of the locked set.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torchvision.transforms import v2 as T

from .config import CLASSES, CROP
from .data import INTERP, eval_ops
from .metrics import summary as metric_summary
from .models import ZOO, build_model, data_config, set_backbone_trainable
from .train import cosine_with_warmup, freeze_bn, param_groups, seed_all

SMALL = ["mobilenetv3_large", "mobilenetv2"]
BIG = "convnext_tiny"
BIG_MARGIN = 0.05
TRAIN_SETS = ["hasan2024", "bg8", "ewu2024"]
LOCKED = "sirajganj2025"
LOSO_SEEDS = [42, 123]
FINAL_SEEDS = [42, 123, 2025]
SHORT = 320                       # short side of the cached training copies
IDX = {c: i for i, c in enumerate(CLASSES)}
# pre-processing shared by the three candidates (checked in ``run``)
EVAL_CFG = {"input_size": (3, 224, 224), "interpolation": "bicubic", "crop_pct": 0.875,
            "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
RECIPE = dict(draws_per_epoch=3000, batch=32, head_epochs=3, epochs=15, patience=5, head_lr=1e-3, label_smoothing=0.1,
              weight_decay=0.05, swap=0.4, workers=2, pretrained=True)


# --------------------------------------------------------------------------- #
# table, copies for training, arrays for scoring
# --------------------------------------------------------------------------- #
def make_table(ours: pd.DataFrame, our_root, ext: pd.DataFrame, ext_root, mask_dir, val_share: float = 0.15,
               seed: int = 42) -> pd.DataFrame:
    """One row per photo. Outside training sets are split by capture group into train and val, per class."""
    a = ours.assign(set="ours", file=[str(Path(our_root) / p) for p in ours["clean_path"]],
                    mask=[str(Path(mask_dir) / f"{i}.png") for i in ours["image_id"]])
    b = ext.assign(file=[str(Path(ext_root) / p) for p in ext["clean_path"]], mask="", split="train", leak_free_test=False)
    b.loc[b["set"] == LOCKED, "split"] = "locked"
    rng = np.random.default_rng(seed)
    for (s, _), g in b[b["set"] != LOCKED].groupby(["set", "label"]):
        groups = np.array(sorted(g["group"].unique()))
        val = rng.choice(groups, max(1, round(val_share * len(groups))), replace=False)
        b.loc[(b["set"] == s) & b["group"].isin(val), "split"] = "val"      # the whole group, also if it spans both classes
    cols = ["image_id", "set", "label", "split", "group", "leak_free_test", "file", "mask"]
    return pd.concat([a[cols], b[cols]], ignore_index=True)


def _copy(job):
    src, dst, mask, mask_dst = job
    with Image.open(src) as im:
        im = im.convert("RGB")
        s = SHORT / min(im.size)
        size = (round(im.width * s), round(im.height * s))
        im.resize(size, Image.Resampling.LANCZOS).save(dst, "JPEG", quality=95, subsampling=0)
    if not mask or not Path(mask).exists():
        return ""
    m = Image.open(mask).convert("L").resize(size, Image.Resampling.BILINEAR)
    m = m.filter(ImageFilter.MinFilter(3))                      # one pixel in, so no rim of the old background is left
    if not 0.02 <= (np.asarray(m) > 127).mean() <= 0.98:       # segmentation failed (same lower limit as notebook 06)
        return ""
    m.save(mask_dst)
    return mask_dst


def _patch(path) -> np.ndarray:
    """Plainest corner (30% of each side) of a photo, enlarged to a full background."""
    a = Image.open(path).convert("RGB")
    w, h = a.size
    cw, ch = round(0.3 * w), round(0.3 * h)
    corners = [a.crop((x, y, x + cw, y + ch)) for x in (0, w - cw) for y in (0, h - ch)]
    best = min(corners, key=lambda c: float(np.asarray(c, np.float32).std((0, 1)).sum()))
    return np.asarray(best.resize((SHORT, SHORT * 5 // 4), Image.Resampling.BICUBIC))


def paste(img: Image.Image, mask: Image.Image, bg: np.ndarray) -> Image.Image:
    b = Image.fromarray(bg)
    if b.size != img.size:
        b = b.resize(img.size, Image.Resampling.BILINEAR)
    return Image.composite(img, b, mask.filter(ImageFilter.GaussianBlur(1)))


def _crop_tf():
    return T.Compose(eval_ops(EVAL_CFG)[:3])                    # to image, resize, centre crop; still uint8


def _eval_one(path) -> np.ndarray:
    with Image.open(path) as im:
        return _crop_tf()(im.convert("RGB")).numpy()


def _swap_one(job) -> np.ndarray:
    img, mask, bg_file, k = job
    bg = np.load(bg_file, mmap_mode="r")
    out = paste(Image.open(img).convert("RGB"), Image.open(mask), np.asarray(bg[k % len(bg)]))
    return _crop_tf()(out).numpy()


def prepare(table: pd.DataFrame, work, n_backgrounds: int = 120, procs: int | None = None) -> pd.DataFrame:
    """Small copies and masks, background patches per outside set, and the 224 px arrays used for scoring.

    ``eval.npy`` row i = photo i of the table, cropped exactly like the paper's evaluation. ``swap_<split>_<set>.npy``
    = our val/test plants on backgrounds of one outside set.
    """
    work = Path(work)
    for d in ("img", "mask", "bg"):
        (work / d).mkdir(parents=True, exist_ok=True)
    t = table.reset_index(drop=True).copy()
    t["small"] = [str(work / "img" / f"{i}.jpg") for i in t["image_id"]]
    dst = [str(work / "mask" / f"{i}.png") for i in t["image_id"]]
    with ProcessPoolExecutor(procs) as ex:
        t["small_mask"] = list(ex.map(_copy, zip(t["file"], t["small"], t["mask"], dst), chunksize=16))
        np.save(work / "eval.npy", np.stack(list(ex.map(_eval_one, t["file"], chunksize=16))))
        rng = np.random.default_rng(0)
        for s in TRAIN_SETS + [LOCKED]:
            g = t[(t["set"] == s) & (t["split"] != "val")].drop_duplicates("group")   # one photo per capture group
            pick = g["small"].to_numpy()[rng.permutation(len(g))[:n_backgrounds]]
            np.save(work / "bg" / f"{s}.npy", np.stack(list(ex.map(_patch, pick))))
        for split, sets in (("val", TRAIN_SETS), ("test", [LOCKED])):
            g = t[(t["set"] == "ours") & (t["split"] == split) & (t["small_mask"] != "")]
            for s in sets:
                jobs = [(a, m, str(work / "bg" / f"{s}.npy"), k) for k, (a, m) in enumerate(zip(g["small"], g["small_mask"]))]
                np.save(work / f"swap_{split}_{s}.npy", np.stack(list(ex.map(_swap_one, jobs, chunksize=16))))
            g[["image_id", "label"]].to_csv(work / f"swap_{split}.csv", index=False)
    t.to_csv(work / "table.csv", index=False)
    return t


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def draw_weights(train: pd.DataFrame) -> np.ndarray:
    """Probability of each training photo: classes equal; ours and outside half each; outside sets equal; groups equal."""
    w = np.zeros(len(train))
    lab, st, grp = (train[c].to_numpy() for c in ("label", "set", "group"))
    for c in np.unique(lab):
        outside = [s for s in np.unique(st[lab == c]) if s != "ours"]
        for s in ["ours"] + outside:
            i = np.flatnonzero((lab == c) & (st == s))
            share = 1.0 if not outside else 0.5 if s == "ours" else 0.5 / len(outside)
            if s == "ours":
                w[i] = share / len(i)
            else:
                size = pd.Series(grp[i]).map(pd.Series(grp[i]).value_counts()).to_numpy()
                w[i] = share / len(np.unique(grp[i])) / size
    return w / w.sum()


def app_transform():
    """Stronger changes of light, colour, scale and sharpness than in the paper's recipe: phones and light differ."""
    c = EVAL_CFG
    return T.Compose([
        T.ToImage(),
        T.RandomResizedCrop(224, scale=(0.5, 1.0), ratio=(3 / 4, 4 / 3), interpolation=INTERP["bicubic"], antialias=True),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomRotation(20, interpolation=INTERP["bilinear"], fill=255),
        T.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.02),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
        T.ToDtype(torch.float32, scale=True), T.Normalize(c["mean"], c["std"])])


def plain_background(rng, h: int, w: int) -> np.ndarray:
    """A plain surface: one colour (grey, brownish or greenish, any brightness) with a soft change of light."""
    base = rng.uniform(5, 250) * np.array([1.0, 1.0, 1.0]) + rng.uniform(-18, 18, 3)
    light = Image.fromarray(rng.uniform(-22, 22, (4, 3)).astype(np.float32)).resize((w, h), Image.Resampling.BICUBIC)
    a = base + np.asarray(light)[..., None] + rng.normal(0, rng.uniform(0, 6), (h, w, 1))
    return np.clip(a, 0, 255).astype(np.uint8)


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, backgrounds: list[str], swap: float):
        self.img = df["small"].tolist()
        self.mask = df["small_mask"].fillna("").tolist()
        self.y = df["label"].map(IDX).to_numpy()
        self.bg_files, self.bg, self.swap, self.tf = backgrounds, None, swap, app_transform()

    def __len__(self):
        return len(self.img)

    def __getitem__(self, i):
        img = Image.open(self.img[i]).convert("RGB")
        rng = np.random.default_rng(int(torch.randint(0, 2**62, (1,))))      # follows the seeded torch generator
        if self.mask[i] and rng.random() < self.swap:
            if self.bg is None:
                self.bg = [np.load(f, mmap_mode="r") for f in self.bg_files]
            if self.bg and rng.random() < 0.6:
                pool = self.bg[rng.integers(len(self.bg))]
                bg = np.asarray(pool[rng.integers(len(pool))])
                bg = bg[::rng.choice([-1, 1]), ::rng.choice([-1, 1])].copy()
            else:
                bg = plain_background(rng, img.height, img.width)
            img = paste(img, Image.open(self.mask[i]), bg)
        return self.tf(img), int(self.y[i])


@torch.no_grad()
def predict(model, arr: np.ndarray, device, batch: int = 128) -> np.ndarray:
    model.eval()
    mean, std = (torch.tensor(EVAL_CFG[k], device=device).view(1, 3, 1, 1) for k in ("mean", "std"))
    out = []
    for i in range(0, len(arr), batch):
        x = torch.from_numpy(np.array(arr[i:i + batch])).to(device).float() / 255
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            z = model((x - mean) / std)
        out.append(torch.softmax(z.float(), 1).cpu().numpy())
    return np.concatenate(out)


def group_accuracy(df: pd.DataFrame, probs: np.ndarray) -> float:
    """Every capture group counts once."""
    ok = probs.argmax(1) == df["label"].map(IDX).to_numpy()
    return float(pd.Series(ok).groupby(df["group"].to_numpy()).mean().mean())


def val_score(val: pd.DataFrame, probs: np.ndarray) -> tuple[float, float, float, float]:
    """(score, macro-F1 on our val, mean group accuracy on the outside val sets, log loss with every set counted once).
    Score = mean of the F1 and the outside accuracy. It reaches 1.0 early, so ties are decided by the log loss."""
    y, st = val["label"].map(IDX).to_numpy(), val["set"].to_numpy()
    f1 = metric_summary(probs[st == "ours"], y[st == "ours"], len(CLASSES))["macro_f1"]
    out = [group_accuracy(val[st == s], probs[st == s]) for s in np.unique(st) if s != "ours"]
    nll = -np.log(np.clip(probs[np.arange(len(y)), y], 1e-7, 1))
    return (f1 + float(np.mean(out))) / 2, f1, float(np.mean(out)), float(np.mean([nll[st == s].mean() for s in np.unique(st)]))


def _rows(df: pd.DataFrame, probs: np.ndarray, part: str) -> pd.DataFrame:
    keep = [c for c in ("image_id", "set", "label", "group", "leak_free_test") if c in df]
    d = df[keep].reset_index(drop=True).assign(part=part, pred=[CLASSES[i] for i in probs.argmax(1)], conf=probs.max(1))
    return pd.concat([d, pd.DataFrame(probs, columns=[f"p_{c}" for c in CLASSES]).round(6)], axis=1)


def run(work, out, model: str, seed: int, held_out: str, swap: float | None = None, final: bool = False,
        lr_backbone: float = 1e-4, device: str = "cpu", after=None, **recipe) -> dict:
    """One training run. ``held_out`` is the outside set that is not trained on (the locked set for final runs).
    ``after(net, folder)`` is called with the trained model before the run is marked as done (used by notebook 15)."""
    r = {**RECIPE, **recipe}
    r["swap"] = r["swap"] if swap is None else swap
    work, dev = Path(work), torch.device(device)
    name = f"{'final' if final else 'loso'}__{model}__{held_out}__swap{r['swap']}__seed{seed}"
    d = Path(out) / name
    if (d / "DONE").exists():
        print("skip", name, "(DONE)", flush=True)
        return json.loads((d / "metrics.json").read_text())
    assert final == (held_out == LOCKED), "the locked set is scored by final runs only"
    d.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    t0 = time.time()

    t = pd.read_csv(work / "table.csv", keep_default_na=False)
    arr = np.load(work / "eval.npy", mmap_mode="r")
    use = t["set"].isin(["ours"] + [s for s in TRAIN_SETS if s != held_out])
    train = t[use & (t["split"] == "train")].reset_index(drop=True)
    val_i = np.flatnonzero(use & (t["split"] == "val"))
    val, val_x = t.iloc[val_i], np.asarray(arr[val_i])
    assert not (set(train["group"]) & set(val["group"])) and held_out not in set(train["set"]) | set(val["set"])

    net = build_model(model, len(CLASSES), r["pretrained"], 0.3).to(dev)
    cfg = data_config(net)
    assert all(np.allclose(cfg[k], EVAL_CFG[k]) for k in ("mean", "std", "crop_pct")) and cfg["interpolation"] == "bicubic", cfg
    pools = [str(work / "bg" / f"{s}.npy") for s in TRAIN_SETS if s != held_out]
    gen = torch.Generator().manual_seed(seed)
    sampler = torch.utils.data.WeightedRandomSampler(torch.from_numpy(draw_weights(train)), r["draws_per_epoch"], True, gen)
    dl = torch.utils.data.DataLoader(TrainSet(train, pools, r["swap"]), r["batch"], sampler=sampler, num_workers=r["workers"],
                                     drop_last=True, pin_memory=dev.type == "cuda", generator=gen,
                                     persistent_workers=r["workers"] > 0)
    crit = torch.nn.CrossEntropyLoss(label_smoothing=r["label_smoothing"])
    (d / "config.json").write_text(json.dumps({**r, "model": model, "seed": seed, "held_out": held_out, "final": final,
                                               "lr_backbone": lr_backbone, "train_photos": train["set"].value_counts().to_dict(),
                                               "val_photos": val["set"].value_counts().to_dict()}, indent=1))
    hist, best, bad = [], {"score": -1.0, "loss": math.inf}, 0
    for stage, epochs in (("head", r["head_epochs"]), ("all", r["epochs"])):
        set_backbone_trainable(net, stage == "all")
        opt = torch.optim.AdamW(param_groups(net, lr_backbone, r["head_lr"], r["weight_decay"]), lr=lr_backbone)
        sched = cosine_with_warmup(opt, epochs * len(dl), len(dl))
        scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
        for ep in range(1, epochs + 1):
            t1, loss_sum = time.time(), 0.0
            net.train()
            if stage == "head":
                freeze_bn(net)
            for x, y in dl:
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    z = net(x)
                loss = crit(z.float(), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 5.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                loss_sum += loss.item()
            score, f1, outside, vloss = val_score(val, predict(net, val_x, dev))
            hist.append({"stage": stage, "epoch": ep, "train_loss": loss_sum / len(dl), "val_score": score,
                         "val_ours_macro_f1": f1, "val_outside_accuracy": outside, "val_loss": vloss, "seconds": time.time() - t1})
            print(f"  [{name}] {stage} {ep:02d} loss {hist[-1]['train_loss']:.3f} ours {f1:.3f} outside {outside:.3f} val loss {vloss:.3f} "
                  f"({hist[-1]['seconds']:.0f}s)", flush=True)
            if stage == "head":
                continue
            if score > best["score"] + 1e-6 or (abs(score - best["score"]) <= 1e-6 and vloss < best["loss"]):
                best = {"score": score, "loss": vloss, "epoch": ep, "state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}}
                bad = 0
            else:
                bad += 1
                if bad >= r["patience"]:
                    break
    net.load_state_dict(best["state"])
    pd.DataFrame(hist).to_csv(d / "history.csv", index=False)

    parts = [_rows(val, predict(net, val_x, dev), "val")]
    i = np.flatnonzero(t["set"] == held_out)
    parts.append(_rows(t.iloc[i], predict(net, arr[i], dev), "held_out"))
    split = "test" if final else "val"
    sw = pd.read_csv(work / f"swap_{split}.csv")
    parts.append(_rows(sw.assign(set="ours", group=sw["image_id"]),
                       predict(net, np.load(work / f"swap_{split}_{held_out}.npy", mmap_mode="r"), dev), "swapped"))
    if final:
        i = np.flatnonzero((t["set"] == "ours") & (t["split"] == "test"))
        parts.append(_rows(t.iloc[i], predict(net, arr[i], dev), "test"))
        torch.save({"model": model, "timm_name": ZOO[model][0], "classes": CLASSES, "data_config": cfg,
                    "state_dict": {k: v.cpu() for k, v in net.state_dict().items()}}, d / "best.pt")
    pred = pd.concat(parts, ignore_index=True)
    pred.to_csv(d / "predictions.csv.gz", index=False)
    ok = pred["pred"] == pred["label"]
    m = {"run": name, "model": model, "seed": seed, "held_out": held_out, "final": final, "swap": r["swap"],
         "best_epoch": best["epoch"], "val_score": best["score"], "minutes": (time.time() - t0) / 60}
    for part, g in pred.groupby("part"):
        g_ok = ok[g.index]
        m[f"{part}_accuracy"] = float(g_ok.mean())
        if part == "held_out":
            m["held_out_accuracy_groups"] = float(g_ok.groupby(g["group"]).mean().mean())
            m.update({f"held_out_recall_{c}": float(g_ok[g["label"] == c].mean()) for c in sorted(g["label"].unique())})
    (d / "metrics.json").write_text(json.dumps(m, indent=1))
    if after is not None:
        after(net, d)
    (d / "DONE").touch()
    print(f"done {name}: held-out {m['held_out_accuracy_groups']:.3f} ({m['minutes']:.1f} min)", flush=True)
    return m


# --------------------------------------------------------------------------- #
# plan, choice, summary
# --------------------------------------------------------------------------- #
def loso_jobs() -> list[dict]:
    """All candidates with the full recipe, plus MobileNetV3-L without the background swap (what does it add?)."""
    jobs = [dict(model=m, seed=s, held_out=h) for m in SMALL + [BIG] for h in TRAIN_SETS for s in LOSO_SEEDS]
    return jobs + [dict(model=SMALL[0], seed=s, held_out=h, swap=0.0) for h in TRAIN_SETS for s in LOSO_SEEDS]


def final_jobs(models: list[str]) -> list[dict]:
    return [dict(model=m, seed=s, held_out=LOCKED, final=True) for m in models for s in FINAL_SEEDS]


def results(out) -> pd.DataFrame:
    return pd.DataFrame([json.loads(p.read_text()) for p in sorted(Path(out).glob("*/metrics.json"))])


def paper_models(repo_results, table: pd.DataFrame) -> pd.DataFrame:
    """The paper's models (trained on our photos only) on the same outside photos, from the saved predictions."""
    r = Path(repo_results)
    a = pd.read_csv(r / "external" / "external_predictions.csv.gz")
    b = pd.read_csv(r / "external_bean" / "external_predictions.csv.gz")
    p = pd.concat([a, b[b["condition"] == "raw"]])
    p = p[(p["training"] == "original") & p["model"].isin(SMALL + [BIG]) & p["seed"].isin(FINAL_SEEDS)]
    p = p.merge(table.loc[table["set"] != "ours", ["image_id", "set", "label", "group"]], on="image_id")
    p["ok"] = p["pred"] == p["label"]
    g = p.groupby(["model", "seed", "set", "group"])["ok"].mean().groupby(["model", "seed", "set"]).mean()
    return g.rename("accuracy_groups").reset_index()


def choose(res: pd.DataFrame) -> dict:
    """The rule of the module docstring, applied to the leave-one-source-out runs."""
    d = res[~res["final"] & (res["swap"] == RECIPE["swap"])]
    want = {(m, s, h) for m in SMALL + [BIG] for s in LOSO_SEEDS for h in TRAIN_SETS}
    missing = want - set(zip(d["model"], d["seed"], d["held_out"]))
    assert not missing, f"runs missing, choose nothing yet: {sorted(missing)}"
    score = d.groupby(["model", "held_out"])["held_out_accuracy_groups"].mean().groupby("model").mean()
    small = max(SMALL, key=lambda m: score[m])
    big_wins = bool(score[BIG] - score[small] >= BIG_MARGIN)
    return {"scores": score.round(4).to_dict(), "small": small, "big_margin": BIG_MARGIN, "big_wins": big_wins,
            "finalists": [small] + ([BIG] if big_wins else []), "app_model": BIG if big_wins else small}


def group_ci(pred: pd.DataFrame, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Group-weighted accuracy with a 95% bootstrap interval over groups."""
    a = (pred["pred"] == pred["label"]).groupby(pred["group"]).mean().to_numpy()
    b = a[np.random.default_rng(seed).integers(0, len(a), (n, len(a)))].mean(1)
    return float(a.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def limits(pred: pd.DataFrame, q: float = 5) -> dict:
    """Warning limit per class: 5th percentile of the top probability of the validation photos predicted as that class."""
    v = pred[pred["part"] == "val"]
    return {c: math.floor(np.percentile(v.loc[v["pred"] == c, "conf"], q) * 1000) / 1000 if (v["pred"] == c).any() else None
            for c in CLASSES}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, help="JSON list of keyword arguments for run()")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    failed = 0
    for job in json.loads(Path(a.jobs).read_text()):
        try:
            run(a.work, a.out, device=a.device, **job)
        except Exception:                                       # keep the queue going; the notebook stops afterwards
            import traceback
            failed += 1
            print(f"FAILED {job}\n{traceback.format_exc()}", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
