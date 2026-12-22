"""One training run = one model x one seed, with everything the paper needs logged.

Modes
-----
finetune      Stage 1: backbone frozen, head only. Snapshot "stage1" is evaluated
              (this is "before fine-tuning"). Stage 2: whole network, smaller LR
              for the backbone. Final model = best stage-2 epoch on val macro-F1.
linear_probe  Stage 1 only, longer (frozen foundation models such as DINOv2).
scratch       One stage, all weights random (Custom CNN baseline).

Run folder ``<out>/<model>/seed<k>/``:
  config.json env.json params.json timing.json history.csv
  predictions_<split>.csv metrics_<split>.json per_class_<split>.csv confusion_<split>.csv
  (split = val, test, ext_<name>; plus *_stage1_test for the before-fine-tuning snapshot)
  embeddings_test.npy best.pt summary.json DONE

CLI (Kaggle notebook launches one per GPU):
  python -m beanpaper.train --models efficientnet_b0,mobilenetv2 --seeds 42,123,2025 \
      --manifest .../split_manifest.csv --image-root .../clean --out runs --device cuda:0
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import metrics as MT
from .config import CLASSES
from .data import (ImageTable, class_weights, eval_transform, load_manifest, make_loader,
                   train_transform)
from .models import (ZOO, build_model, count_flops, count_params, data_config, embed,
                     set_backbone_trainable)

DEFAULTS = dict(
    model="efficientnet_b0", seed=42, mode=None,        # mode None -> from model key
    img_size=224, batch_size=32, eval_batch_size=64, workers=4, amp=True, pretrained=True,
    drop_rate=0.3, label_smoothing=0.1, class_weighting=True, augment=True,
    weight_decay=0.05, warmup_epochs=1,
    stage1_epochs=5, stage1_lr=1e-3,                    # head only
    stage2_epochs=30, lr_backbone=3e-5, lr_head=3e-4, patience=7,
    probe_epochs=30, probe_lr=1e-3,                     # linear_probe
    scratch_epochs=60, scratch_lr=1e-3, scratch_patience=12,
    max_train_batches=None, max_eval_batches=None,      # smoke tests only
    cpu_latency_iters=100, gpu_throughput=True,
    save_checkpoint=True, save_embeddings=True,
    manifest=None, image_root=None, external=None,      # external: list of {name, manifest, root}
    out="runs", device=None,
    classes=None,                                       # None -> config.CLASSES (public benchmarks pass their own)
)


def default_mode(key: str) -> str:
    if key == "custom_cnn":
        return "scratch"
    if ZOO[key][2] == "foundation":
        return "linear_probe"
    return "finetune"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(seed)


def env_info(cfg) -> dict:
    import timm
    import torchvision

    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "torch": torch.__version__, "torchvision": torchvision.__version__,
            "timm": timm.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cpu_threads": torch.get_num_threads(),
            "kaggle_kernel_run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE")}
    try:
        here = Path(__file__).resolve().parents[2]
        info["git_commit"] = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"],
                                            capture_output=True, text=True).stdout.strip()
    except Exception:
        info["git_commit"] = None
    info["manifest_md5"] = hashlib.md5(Path(cfg["manifest"]).read_bytes()).hexdigest()
    return info


def freeze_bn(model: nn.Module):
    """Keep BatchNorm statistics of a frozen backbone fixed (head dropout stays on)."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def cosine_with_warmup(opt, total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def param_groups(model, lr_backbone, lr_head, wd):
    head = {id(p) for p in model.get_classifier().parameters()}
    groups = {"bb_decay": [], "bb_no": [], "hd_decay": [], "hd_no": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = id(p) in head
        no_decay = p.ndim <= 1 or n.endswith(".bias")
        groups[("hd" if is_head else "bb") + ("_no" if no_decay else "_decay")].append(p)
    out = []
    for k, ps in groups.items():
        if ps:
            out.append({"params": ps, "lr": lr_head if k.startswith("hd") else lr_backbone,
                        "weight_decay": 0.0 if k.endswith("_no") else wd})
    return out


@torch.no_grad()
def predict(model, loader, device, amp, want_emb=False, max_batches=None):
    model.eval()
    P, L, E, Y, IDX = [], [], [], [], []
    for b, (x, y, idx) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            if want_emb:
                e, logits = embed(model, x)
                E.append(e.float().cpu())
            else:
                logits = model(x)
        logits = logits.float()
        L.append(logits.cpu())
        P.append(F.softmax(logits, 1).cpu())
        Y.append(y)
        IDX.append(idx)
    out = {"probs": torch.cat(P).numpy(), "logits": torch.cat(L).numpy(),
           "y": torch.cat(Y).numpy(), "idx": torch.cat(IDX).numpy()}
    if want_emb:
        out["emb"] = torch.cat(E).numpy()
    return out


def write_eval(run_dir: Path, tag: str, res: dict, table: pd.DataFrame, classes=CLASSES):
    probs, y = res["probs"], res["y"]
    rows = table.iloc[res["idx"]].reset_index(drop=True)
    keep = [c for c in ("image_id", "label", "source_guess", "plant_part", "group",
                        "clean_path") if c in rows.columns]
    df = rows[keep].copy()
    df["y"] = y
    df["pred"] = probs.argmax(1)
    df["pred_label"] = [classes[i] for i in df["pred"]]
    df["correct"] = df["pred"] == df["y"]
    df["confidence"] = probs.max(1)
    for i, c in enumerate(classes):
        df[f"p_{c}"] = probs[:, i]
    for i, c in enumerate(classes):
        df[f"logit_{c}"] = res["logits"][:, i]
    df.to_csv(run_dir / f"predictions_{tag}.csv", index=False)
    m = MT.summary(probs, y, len(classes))
    (run_dir / f"metrics_{tag}.json").write_text(json.dumps(m, indent=2))
    MT.per_class(probs, y, classes).to_csv(run_dir / f"per_class_{tag}.csv", index=False)
    MT.confusion(probs, y, classes).to_csv(run_dir / f"confusion_{tag}.csv")
    return m


@torch.no_grad()
def gpu_throughput(model, device, img_size, batch=64, warmup=10, iters=30):
    if device.type != "cuda":
        return None
    model.eval()
    x = torch.randn(batch, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        model(x)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        model(x)
    torch.cuda.synchronize()
    return batch * iters / (time.perf_counter() - t)


@torch.no_grad()
def cpu_latency(model, img_size, iters=100, warmup=20):
    if not iters:
        return None
    m = copy.deepcopy(model).cpu().eval().float()
    x = torch.randn(1, 3, img_size, img_size)
    for _ in range(warmup):
        m(x)
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        m(x)
        ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)
    return {"mean_ms": float(ts.mean()), "sd_ms": float(ts.std(ddof=1)),
            "median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)),
            "n": int(iters), "threads": torch.get_num_threads(), "fp32": True}


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def run_stage(name, model, opt, epochs, patience, train_dl, val_dl, val_table, crit, device,
              cfg, history, frozen_backbone, run_dir):
    steps_per_epoch = len(train_dl) if not cfg["max_train_batches"] else \
        min(len(train_dl), cfg["max_train_batches"])
    sched = cosine_with_warmup(opt, epochs * steps_per_epoch,
                               int(cfg["warmup_epochs"] * steps_per_epoch))
    scaler = torch.amp.GradScaler(enabled=cfg["amp"] and device.type == "cuda")
    best = {"f1": -1, "loss": float("inf"), "epoch": 0, "state": None}
    bad = 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        if frozen_backbone:
            freeze_bn(model)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        tl, tc, tn = 0.0, 0, 0
        for b, (x, y, _) in enumerate(train_dl):
            if cfg["max_train_batches"] and b >= cfg["max_train_batches"]:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16,
                                enabled=cfg["amp"] and device.type == "cuda"):
                out = model(x)
                loss = crit(out.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item() * len(y)
            tc += (out.argmax(1) == y).sum().item()
            tn += len(y)
        res = predict(model, val_dl, device, cfg["amp"], max_batches=cfg["max_eval_batches"])
        vm = MT.summary(res["probs"], res["y"], len(cfg["classes"]))
        vloss = F.cross_entropy(torch.from_numpy(res["logits"]), torch.from_numpy(res["y"])).item()
        row = {"stage": name, "epoch": ep, "lr_backbone": opt.param_groups[0]["lr"],
               "lr_head": opt.param_groups[-1]["lr"], "train_loss": tl / max(tn, 1),
               "train_acc": tc / max(tn, 1), "val_loss": vloss, "val_acc": vm["accuracy"],
               "val_macro_f1": vm["macro_f1"], "val_balanced_acc": vm["balanced_accuracy"],
               "epoch_time_s": time.time() - t0,
               "gpu_peak_mem_mb": torch.cuda.max_memory_allocated(device) / 2**20
               if device.type == "cuda" else None}
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"  [{name}] ep {ep:02d} train {row['train_loss']:.3f}/{row['train_acc']:.3f} "
              f"val {vloss:.3f}/{vm['accuracy']:.3f} f1 {vm['macro_f1']:.3f} "
              f"({row['epoch_time_s']:.0f}s)", flush=True)
        better = vm["macro_f1"] > best["f1"] + 1e-6 or (
            abs(vm["macro_f1"] - best["f1"]) <= 1e-6 and vloss < best["loss"])
        if better:
            best = {"f1": vm["macro_f1"], "loss": vloss, "epoch": ep,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if patience and bad >= patience:
                print(f"  [{name}] early stop at epoch {ep}", flush=True)
                break
    model.load_state_dict(best["state"])
    return best


def run_experiment(**overrides) -> dict:
    cfg = {**DEFAULTS, **{k: v for k, v in overrides.items() if v is not None}}
    cfg["mode"] = cfg["mode"] or default_mode(cfg["model"])
    cfg["classes"] = list(cfg["classes"] or CLASSES)
    classes = cfg["classes"]
    run_dir = Path(cfg["out"]) / cfg["model"] / f"seed{cfg['seed']}"
    if (run_dir / "DONE").exists():
        print(f"skip {run_dir} (DONE)")
        return json.loads((run_dir / "summary.json").read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg["device"] or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    seed_all(cfg["seed"])
    t_start = time.time()

    man = load_manifest(cfg["manifest"])
    tables = {s: man[man["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    model = build_model(cfg["model"], len(classes), cfg["pretrained"] and cfg["mode"] != "scratch",
                        cfg["drop_rate"], cfg["img_size"]).to(device)
    dcfg = data_config(model, cfg["img_size"])
    cfg["data_config"] = dcfg
    cfg["timm_name"] = ZOO[cfg["model"]][0]
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    (run_dir / "env.json").write_text(json.dumps(env_info(cfg), indent=2))

    ds = {s: ImageTable(t, cfg["image_root"],
                        train_transform(dcfg, cfg["augment"]) if s == "train" else eval_transform(dcfg),
                        classes=classes)
          for s, t in tables.items()}
    train_dl = make_loader(ds["train"], cfg["batch_size"], True, cfg["workers"], cfg["seed"],
                           drop_last=len(ds["train"]) > cfg["batch_size"])
    eval_dl = {s: make_loader(ds[s], cfg["eval_batch_size"], False, cfg["workers"], cfg["seed"])
               for s in ("val", "test")}
    w = class_weights(ds["train"].y, len(classes)).to(device) if cfg["class_weighting"] else None
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=cfg["label_smoothing"])

    params = {"gmacs": count_flops(model, cfg["img_size"]),
              "total": count_params(model)["total"],
              "size_mb_fp32": sum(p.numel() for p in model.parameters()) * 4 / 2**20}
    history, stages = [], {}
    ev = cfg["max_eval_batches"]

    if cfg["mode"] in ("finetune", "linear_probe"):
        set_backbone_trainable(model, False)
        params["trainable_stage1"] = count_params(model)["trainable"]
        opt = torch.optim.AdamW(param_groups(model, 0.0,
                                             cfg["stage1_lr"] if cfg["mode"] == "finetune" else cfg["probe_lr"],
                                             cfg["weight_decay"]), lr=cfg["stage1_lr"])
        epochs = cfg["stage1_epochs"] if cfg["mode"] == "finetune" else cfg["probe_epochs"]
        pat = 0 if cfg["mode"] == "finetune" else cfg["patience"]
        b1 = run_stage("stage1", model, opt, epochs, pat, train_dl, eval_dl["val"],
                       tables["val"], crit, device, cfg, history, True, run_dir)
        stages["stage1_best_epoch"] = b1["epoch"]
        r = predict(model, eval_dl["test"], device, cfg["amp"], max_batches=ev)
        stages["stage1_test"] = write_eval(run_dir, "stage1_test", r, tables["test"], classes)
        stages["stage1_val_macro_f1"] = b1["f1"]

    if cfg["mode"] == "finetune":
        set_backbone_trainable(model, True)
        params["trainable_stage2"] = count_params(model)["trainable"]
        opt = torch.optim.AdamW(param_groups(model, cfg["lr_backbone"], cfg["lr_head"],
                                             cfg["weight_decay"]), lr=cfg["lr_backbone"])
        b2 = run_stage("stage2", model, opt, cfg["stage2_epochs"], cfg["patience"], train_dl,
                       eval_dl["val"], tables["val"], crit, device, cfg, history, False, run_dir)
        stages["final_best_epoch"] = b2["epoch"]
    elif cfg["mode"] == "scratch":
        set_backbone_trainable(model, True)
        params["trainable_stage2"] = count_params(model)["trainable"]
        opt = torch.optim.AdamW(param_groups(model, cfg["scratch_lr"], cfg["scratch_lr"],
                                             cfg["weight_decay"]), lr=cfg["scratch_lr"])
        b2 = run_stage("scratch", model, opt, cfg["scratch_epochs"], cfg["scratch_patience"],
                       train_dl, eval_dl["val"], tables["val"], crit, device, cfg, history,
                       False, run_dir)
        stages["final_best_epoch"] = b2["epoch"]
    else:
        stages["final_best_epoch"] = stages["stage1_best_epoch"]
    t_train = time.time() - t_start

    finals = {}
    for s in ("val", "test"):
        r = predict(model, eval_dl[s], device, cfg["amp"],
                    want_emb=(s == "test" and cfg["save_embeddings"]), max_batches=ev)
        finals[s] = write_eval(run_dir, s, r, tables[s], classes)
        if "emb" in r:
            np.save(run_dir / "embeddings_test.npy", r["emb"])
            np.save(run_dir / "embeddings_test_idx.npy", r["idx"])
    for ext in cfg["external"] or []:
        et = load_manifest(ext["manifest"])
        edl = make_loader(ImageTable(et, ext["root"], eval_transform(dcfg), classes=classes),
                          cfg["eval_batch_size"], False, cfg["workers"], cfg["seed"])
        r = predict(model, edl, device, cfg["amp"], max_batches=ev)
        finals[f"ext_{ext['name']}"] = write_eval(run_dir, f"ext_{ext['name']}", r, et, classes)

    timing = {"train_wall_s": t_train,
              "mean_epoch_s": float(np.mean([h["epoch_time_s"] for h in history])),
              "epochs_run": len(history),
              "gpu_throughput_img_s": gpu_throughput(model, device, cfg["img_size"])
              if cfg["gpu_throughput"] else None,
              "cpu_latency": cpu_latency(model, cfg["img_size"], cfg["cpu_latency_iters"])}
    (run_dir / "params.json").write_text(json.dumps(params, indent=2))
    (run_dir / "timing.json").write_text(json.dumps(timing, indent=2))
    if cfg["save_checkpoint"]:
        torch.save({"model": cfg["model"], "timm_name": cfg["timm_name"],
                    "state_dict": model.state_dict(), "data_config": dcfg, "classes": classes},
                   run_dir / "best.pt")

    summary = {"model": cfg["model"], "label": ZOO[cfg["model"]][1], "group": ZOO[cfg["model"]][2],
               "seed": cfg["seed"], "mode": cfg["mode"], **stages,
               **{f"{s}_{k}": v for s, m in finals.items() for k, v in m.items()},
               **{f"stage1_test_{k}": v for k, v in stages.get("stage1_test", {}).items()},
               "params_total": params["total"], "gmacs": params["gmacs"],
               "train_wall_s": t_train, "epoch1_val_acc": history[0]["val_acc"],
               "cpu_ms": (timing["cpu_latency"] or {}).get("mean_ms"),
               "gpu_img_s": timing["gpu_throughput_img_s"]}
    summary.pop("stage1_test", None)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (run_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"done {cfg['model']} seed {cfg['seed']}: test acc {finals['test']['accuracy']:.4f} "
          f"macro-F1 {finals['test']['macro_f1']:.4f} ({t_train / 60:.1f} min)", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def lr_search(model: str, lrs=(1e-5, 3e-5, 1e-4), seed=42, out="runs_lr", **kw) -> float:
    """Pick the backbone LR on the validation set only (test is never looked at)."""
    scores = {}
    for lr in lrs:
        args = {**kw, "model": model, "seed": seed, "lr_backbone": lr, "lr_head": 10 * lr,
                "out": f"{out}/lr{lr:g}", "save_checkpoint": False, "save_embeddings": False,
                "cpu_latency_iters": 0, "gpu_throughput": False}
        s = run_experiment(**args)
        scores[lr] = s["val_macro_f1"]
    best = max(scores, key=scores.get)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f"{model}.json").write_text(json.dumps({"scores": scores, "best": best}, indent=2))
    print(f"{model}: val macro-F1 by LR {scores} -> {best:g}")
    return best


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--seeds", default="42,123,2025")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--device", default=None)
    ap.add_argument("--lr-search", action="store_true", help="pick LR on val (seed 42) first")
    ap.add_argument("--set", nargs="*", default=[], help="overrides key=value (JSON values)")
    a = ap.parse_args(argv)
    extra = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            extra[k] = json.loads(v)
        except json.JSONDecodeError:
            extra[k] = v
    common = dict(manifest=a.manifest, image_root=a.image_root, device=a.device, **extra)
    for m in a.models.split(","):
        lr = {}
        if a.lr_search and default_mode(m) == "finetune":
            b = lr_search(m, out=str(Path(a.out).parent / "runs_lr"), **common)
            lr = {"lr_backbone": b, "lr_head": 10 * b}
        for s in a.seeds.split(","):
            try:
                run_experiment(model=m, seed=int(s), out=a.out, **lr, **common)
            except Exception as e:  # keep the queue going; the failure is logged
                import traceback
                print(f"FAILED {m} seed {s}: {e}", flush=True)
                d = Path(a.out) / m / f"seed{s}"
                d.mkdir(parents=True, exist_ok=True)
                (d / "ERROR.txt").write_text(traceback.format_exc())


if __name__ == "__main__":
    main()
