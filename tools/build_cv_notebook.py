"""Builds notebooks/08a_cross_validation.ipynb and 08b_... (grouped 5-fold CV, all 10 models in two parts)."""
import nbformat as nbf
import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beanpaper import cv  # noqa: E402

minutes = pd.read_csv(ROOT / "data/results/table_compute.csv").set_index("model")["train_min_mean"].to_dict()
PARTS = cv.parts(list(minutes), minutes, 2)
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def build(tag, models):
    hours = sum(minutes[m] for m in models) * cv.K / 60
    cells = [
md(f"""# 08{tag} · Grouped 5-fold cross-validation, part {tag.upper()} of 2 (Kaggle GPU)

Models in this part: **{", ".join(models)}** (the other part, 08{"b" if tag == "a" else "a"}, has the rest; together all 10 models).

* All 4,122 cleaned images, the same 20 stratified **group** folds as the main split (seed 42): in CV fold *k*
  20% is test, 15% validation (early stopping / model selection only), 65% training. Every image is tested exactly
  once; near-duplicate groups never cross parts.
* Each model is trained with **its original settings** (`data/results/run_configs/<model>_seed42.json`: same learning
  rate, epochs, augmentation, class weighting), seed 42. 5 folds × {len(models)} models = {5 * len(models)} runs on both GPUs.

**Setup on Kaggle**
1. Settings: **Accelerator → GPU T4 x2**, **Internet → On**.
2. **Add Input → Your Work → Notebooks**: the **data audit** notebook (only this input).
3. **Save Version → Save & Run All**. About {hours / 2:.0f}-{hours / 2 + 1:.0f} hours. Output: `cv_{tag}_outputs.zip`.
4. Run 08a and 08b (one after the other or at the same time if your GPU quota allows)."""),
code(f"""import os, sys, subprocess, glob, time, json, shutil
from pathlib import Path
REPO = "https://github.com/mdnafijulislam/bean-paper.git"
if not os.path.exists("bean-paper"):
    subprocess.run(["git", "clone", "--depth", "1", REPO], check=True)
sys.path.insert(0, "bean-paper/src")
import torch, pandas as pd, numpy as np
from beanpaper import cv, nobg
from beanpaper.data import load_manifest
MODELS = {models!r}
SMOKE = bool(os.environ.get("BEAN_SMOKE"))   # local test only
print("GPUs:", torch.cuda.device_count(), "| models:", MODELS, "| smoke:", SMOKE)"""),
code("""man = sorted(glob.glob("/kaggle/input/**/audit/split_manifest.csv", recursive=True))
assert man, "Add the data audit notebook output as an input"
IMAGE_ROOT = Path(man[0]).parents[1] / "clean"
manifest = load_manifest(man[0])
W = Path("/kaggle/working"); OUT = W / f"cv_out"; RUNS = W / "cv_runs"; OUT.mkdir(parents=True, exist_ok=True)
paths = cv.cv_manifests(manifest, OUT / "manifests")
for p in paths:
    d = pd.read_csv(p); print(p.name, d.split.value_counts().to_dict())"""),
md("## 1 · Train every model on every fold (both GPUs)"),
code("""PLAN = cv.plan(MODELS, "bean-paper/data/results/run_configs")
minutes = pd.read_csv("bean-paper/data/results/table_compute.csv").set_index("model")["train_min_mean"].to_dict()
N_GPU = max(1, torch.cuda.device_count())
groups = nobg.split_gpus(PLAN, N_GPU, minutes)
extra = dict(max_train_batches=2, max_eval_batches=2, stage1_epochs=1, stage2_epochs=1, scratch_epochs=1,
             probe_epochs=1, pretrained=False) if SMOKE else {}
fixed = dict(workers=2, save_checkpoint=False, save_embeddings=False, cpu_latency_iters=0, gpu_throughput=False)
def launch(items, gpu):
    log = open(W / f"cv_gpu{gpu}.log", "w")
    dev = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
    script = ";".join(
        f"from beanpaper.train import run_experiment as r; r(model={p['model']!r}, seed=42, "
        f"manifest={str(paths[p['fold']])!r}, image_root={str(IMAGE_ROOT)!r}, out={str(RUNS / ('fold%d' % p['fold']))!r}, "
        f"device={dev!r}, **{ {**p['overrides'], **fixed, **extra}!r})" for p in items)
    env = {**os.environ, "PYTHONPATH": "bean-paper/src"}
    return subprocess.Popen([sys.executable, "-u", "-c", script], stdout=log, stderr=subprocess.STDOUT, env=env)
procs = [launch(g, i) for i, g in enumerate(groups)]
for i, g in enumerate(groups):
    print(f"gpu{i}: {len(g)} runs, ~{sum(minutes[p['model']] for p in g):.0f} min")"""),
code("""while any(p.poll() is None for p in procs):
    time.sleep(300)
    for g in range(len(procs)):
        lines = open(W / f"cv_gpu{g}.log").read().splitlines()
        print(time.strftime("%H:%M"), f"gpu{g}:", *[l for l in lines if l.startswith("done")][-1:])
codes = [p.returncode for p in procs]
print("exit codes:", codes)
if any(codes):
    for g in range(len(procs)): print(f"--- gpu{g} log tail ---\\n" + "\\n".join(open(W / f"cv_gpu{g}.log").read().splitlines()[-40:]))"""),
md("## 2 · Results"),
code("""runs = cv.collect(RUNS); runs.to_csv(OUT / "cv_runs.csv", index=False)
assert len(runs) == len(PLAN), f"expected {len(PLAN)} runs, got {len(runs)}"
pd.set_option("display.width", 200)
display(cv.summarise(runs))
display(runs.pivot(index="label", columns="fold", values="test_accuracy").mul(100).round(2))
for g in range(len(procs)): shutil.copy(W / f"cv_gpu{g}.log", OUT)
for f in glob.glob(str(RUNS / "fold*/*/seed42/*.csv")):       # per-fold predictions and confusion matrices
    p = Path(f); dst = OUT / "per_run" / p.parts[-4] / p.parts[-3]; dst.mkdir(parents=True, exist_ok=True); shutil.copy(p, dst)
shutil.make_archive(str(W / f"cv_""" + tag + """_outputs"), "zip", OUT)
print("done")"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    out = ROOT / "notebooks" / f"08{tag}_cross_validation.ipynb"
    nbf.write(nb, out)
    print("wrote", out, models, f"~{hours:.1f} GPU-h")


for tag, models in zip("ab", PARTS):
    build(tag, models)
