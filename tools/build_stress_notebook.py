"""Builds notebooks/05_stress_tests.ipynb (GPU; uses the trained checkpoints, no retraining)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 05 · Stress tests: background shortcut and robustness (Kaggle GPU)

No training: every trained checkpoint (10 models × 3 seeds) is tested on changed copies of the **same 590 test images**.

**Setup on Kaggle**
1. Settings: **Accelerator → GPU T4 x2**, **Internet → On** (installs `onnxruntime` without touching numpy/scipy, and downloads the IS-Net segmentation model).
2. **Add Input → Your Work → Notebooks**: the **data audit** notebook and the **model training** notebook (its latest version).
3. **Save Version → Save & Run All**. About 2-3 hours. Output: `stress_outputs.zip`.

**Which models are tested.** Every checkpoint found in the inputs (all seeds). Kaggle attaches only the latest
version of a notebook as input, so older training versions must come in as datasets (their downloaded output).
Any architecture with **no** reachable checkpoint is **retrained here (seed 42) with exactly the settings of the
original run** (committed in `data/results/run_configs/`: same code, split, seed, learning rate,
epochs). Its clean test accuracy is compared with the original run in `retrained_vs_original.csv`.

**What is tested**
* **Background** (masks from IS-Net general-use, a general segmenter never trained on this data): plant on white, plant on grey, **background only** (plant and a 2% margin filled with the background colour) and **border only** (outer 12% frame, centre grey: no plant shape left). If the last two stay far above chance (10%), models use the background.
* Check `mask_check.png`: on close-ups that fill the frame (e.g. some Gray Mold leaves) the segmenter may pick only the lesion; the per-class table shows where this matters.
* **Robustness**: Gaussian noise σ 5-40, blur radius 1-8 px, brightness ×0.4-1.6, contrast ×0.4-0.8, JPEG quality 50-10.
* **Sanity**: the unchanged variant must reproduce the training-time test accuracy."""),
code("""import os, sys, subprocess, glob, time
from pathlib import Path
REPO = "https://github.com/mdnafijulislam/bean-paper.git"
if not os.path.exists("bean-paper"):
    subprocess.run(["git", "clone", "--depth", "1", REPO], check=True)
sys.path.insert(0, "bean-paper/src")
from beanpaper import pipsafe
pipsafe.install("onnxruntime")   # pins every installed package: numpy/scipy/sklearn stay as Kaggle ships them
import torch, pandas as pd, numpy as np
from beanpaper import stress
from beanpaper.data import load_manifest
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE)"""),
code("""man = sorted(glob.glob("/kaggle/input/**/audit/split_manifest.csv", recursive=True))
assert man, "Add the data audit notebook output as an input"
MANIFEST = man[0]
IMAGE_ROOT = Path(MANIFEST).parents[1] / "clean"
test = load_manifest(MANIFEST).query("split == 'test'").reset_index(drop=True)
SEED = 42
FOUND = stress.find_checkpoints("/kaggle/input")          # every seed that is reachable
CONFIG_DIR = "bean-paper/data/results/run_configs"   # settings of the original training runs
PLAN = stress.retrain_plan(FOUND, CONFIG_DIR, seed=SEED)
print(f"test images: {len(test)} | checkpoints found: {len(FOUND)} | models to retrain (seed {SEED}): {len(PLAN)}")
for c in FOUND: print("   found  ", c.parent.parent.name, c.parent.name)
for p in PLAN: print("   retrain", p["model"], p["overrides"]["lr_backbone"])
OUT = Path("/kaggle/working/stress"); OUT.mkdir(parents=True, exist_ok=True)
WORK = Path("/kaggle/working/tmp_stress")"""),
md("## 1 · Retrain missing seed-42 models (runs in the background on both GPUs)"),
code("""import json
RETRAIN = Path("/kaggle/working/retrain/runs")
N_GPU = max(1, torch.cuda.device_count())
def launch(items, gpu):
    log = open(f"/kaggle/working/retrain_gpu{gpu}.log", "w")
    dev = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
    script = ";".join(
        f"from beanpaper.train import run_experiment as r; r(model={p['model']!r}, seed={SEED}, "
        f"manifest={MANIFEST!r}, image_root={str(IMAGE_ROOT)!r}, out={str(RETRAIN)!r}, device={dev!r}, "
        f"workers=2, save_embeddings=False, **{p['overrides']!r})" for p in items) or "pass"
    env = {**os.environ, "PYTHONPATH": "bean-paper/src"}
    return subprocess.Popen([sys.executable, "-u", "-c", script], stdout=log, stderr=subprocess.STDOUT, env=env)
groups = [PLAN[i::N_GPU] for i in range(N_GPU)]
procs = [launch(g, i) for i, g in enumerate(groups) if g]
print("retraining:", [[p["model"] for p in g] for g in groups])"""),
md("## 2 · Masks and test variants (made once, shared by all models; runs while the GPUs train)"),
code("""t0 = time.time()
fg = stress.make_masks(test, IMAGE_ROOT, WORK / "masks")
print(f"masks: {len(fg)} in {time.time()-t0:.0f}s")
display(fg.groupby("label")["fg_frac"].describe().round(3))
print("masks under 2% of the frame (left out of background variants):", int((fg.fg_frac < 0.02).sum()))
fg.to_csv(OUT / "mask_area.csv", index=False)
t0 = time.time()
cache = stress.build_cache(test, IMAGE_ROOT, WORK / "masks", WORK / "cache")
print(f"variants cached: {cache.variant.nunique()} × ~{len(test)} images in {time.time()-t0:.0f}s")
stress.mask_sheet(test, cache, OUT / "mask_check.png")
from IPython.display import Image as IPImage
display(IPImage(str(OUT / "mask_check.png")))"""),
md("## 3 · Wait for retraining, then evaluate every checkpoint on every variant"),
code("""while any(p.poll() is None for p in procs):
    time.sleep(120)
    for g in range(len(procs)):
        lines = open(f"/kaggle/working/retrain_gpu{g}.log").read().splitlines()
        print(f"gpu{g}:", *[l for l in lines if l.startswith(("done", "  ["))][-1:])
print("retrain exit codes:", [p.returncode for p in procs])
CKPTS = stress.find_checkpoints(["/kaggle/input", "/kaggle/working/retrain"])
print("checkpoints to test:", len(CKPTS))
# Retrained vs original clean test accuracy (the original numbers are in the repo)
orig = pd.read_csv("bean-paper/data/results/all_runs.csv").query("seed == @SEED").set_index("model")
cmp = []
for p in PLAN:
    sj = RETRAIN / p["model"] / f"seed{SEED}" / "summary.json"
    new = json.loads(sj.read_text())["test_accuracy"] if sj.exists() else np.nan
    cmp.append({"model": p["model"], "original_test_acc": orig.loc[p["model"], "test_accuracy"],
                "retrained_test_acc": new})
cmp = pd.DataFrame(cmp, columns=["model", "original_test_acc", "retrained_test_acc"]); cmp["diff_pp"] = 100 * (cmp.retrained_test_acc - cmp.original_test_acc)
cmp.to_csv(OUT / "retrained_vs_original.csv", index=False); display(cmp)
n_models = len({c.parent.parent.name for c in CKPTS})
assert n_models == 10, f"expected all 10 models, got {n_models}" """),
code("""rows = []
for k, ck in enumerate(CKPTS):
    t0 = time.time()
    rows.append(stress.evaluate_run(ck, cache, DEVICE, OUT / "predictions"))
    r = rows[-1].set_index("variant")["accuracy"]
    print(f"[{k+1}/{len(CKPTS)}] {ck.parent.parent.name} {ck.parent.name}: original {r['original']:.4f} "
          f"| fg_white {r.get('fg_white', np.nan):.4f} | bg_only {r.get('bg_only', np.nan):.4f} "
          f"| border_only {r.get('border_only', np.nan):.4f} ({time.time()-t0:.0f}s)")
metrics = pd.concat(rows, ignore_index=True)"""),
code("""# Sanity: the unchanged variant vs the accuracy recorded at training time
import json
chk = []
for ck in CKPTS:
    s = json.loads((ck.parent / "summary.json").read_text())
    o = metrics[(metrics.model == ck.parent.parent.name) & (metrics.seed == ck.parent.name)
                & (metrics.variant == "original")]["accuracy"].iloc[0]
    chk.append({"run": f"{ck.parent.parent.name}/{ck.parent.name}", "train_time_test_acc": s["test_accuracy"],
                "stress_original_acc": o, "diff_pp": 100 * (o - s["test_accuracy"])})
chk = pd.DataFrame(chk); chk.to_csv(OUT / "sanity_original_vs_training.csv", index=False)
print("max |diff| (percentage points):", round(chk.diff_pp.abs().max(), 2), "(small differences come from the 320-px cache)")"""),
md("## 4 · Tables and figure"),
code("""agg = stress.tables(metrics, OUT)
pd.set_option("display.width", 250)
display(pd.read_csv(OUT / "stress_accuracy_wide.csv", index_col=0)[["original", "fg_white", "fg_grey", "bg_only", "border_only",
        "noise_20", "blur_4", "bright_down_0.6", "contrast_0.6", "jpeg_20"]])
pc = stress.per_class(OUT / "predictions")
pc.to_csv(OUT / "stress_background_per_class.csv")
display(pc)
stress.plot(agg, OUT / "fig_stress")
display(IPImage(str(OUT / "fig_stress.png"), width=1000))"""),
md("""**Reading it**
* *Plant on white/grey* close to *original* → the model looks at the plant.
* *Background only* / *border only* near 10% → no background shortcut. Clearly above 10% → the background carries class information; report it, per class, and show Grad-CAM.
* Robustness curves: a slow fall is normal; a model that collapses at mild noise or blur is fragile."""),
code("""import shutil
stress.save_json({"checkpoints": len(CKPTS), "seed": SEED, "retrained": [p["model"] for p in PLAN], "test_images": len(test), "variants": stress.variant_names(),
                  "masks_under_2pct": int((fg.fg_frac < 0.02).sum()), "segmenter": "isnet-general-use (onnxruntime)"},
                 OUT / "stress_report.json")
shutil.make_archive("/kaggle/working/stress_outputs", "zip", OUT)
shutil.rmtree(WORK, ignore_errors=True)   # keep the output small
print("done")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "05_stress_tests.ipynb"
nbf.write(nb, out)
print("wrote", out)
