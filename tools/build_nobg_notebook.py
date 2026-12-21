"""Builds notebooks/06_background_free.ipynb (GPU; retrains 3 models on plant-on-white images)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 06 · Background-free control: retrain on plant-on-white images (Kaggle GPU)

The stress test (notebook 05) showed that models mostly use the plant, but that the background alone still gives
29-41% accuracy (chance 10%). This notebook removes that cue from training itself.

1. **Masks** for every image (train, val, test) with IS-Net general-use, the same segmenter as notebook 05.
2. **Plant-on-white dataset**: everything outside the mask is painted white. Images whose mask covers < 2% of the
   frame (segmentation failed) are left out of every split and listed in `dropped_images.csv`.
3. **Retrain** VGG16 (best test accuracy), MobileNetV3-L (web-app model) and the Custom CNN (from-scratch baseline),
   seeds 42, 123 and 2025, with **exactly the settings of the original runs** (`data/results/run_configs/`): same split,
   learning rate, epochs, augmentation and class weighting. Both GPUs train in parallel.
4. **Stress-test** the 9 new checkpoints on the same 590 test images and variants as notebook 05, and compare
   with the original models.

**Setup on Kaggle**
1. Settings: **Accelerator → GPU T4 x2**, **Internet → On**.
2. **Add Input → Your Work → Notebooks**: the **data audit** notebook (only this input is needed).
3. **Save Version → Save & Run All**. About 4-5 hours. Output: `nobg_outputs.zip` (checkpoints stay in `nobg/runs/`)."""),
code("""import os, sys, subprocess, glob, time, json, shutil
from pathlib import Path
REPO = "https://github.com/mdnafijulislam/bean-paper.git"
if not os.path.exists("bean-paper"):
    subprocess.run(["git", "clone", "--depth", "1", REPO], check=True)
sys.path.insert(0, "bean-paper/src")
from beanpaper import pipsafe
pipsafe.install("onnxruntime")   # --no-deps install; numpy/scipy/pandas/sklearn/torch are never touched
import torch, pandas as pd, numpy as np
from beanpaper import stress, nobg
from beanpaper.data import load_manifest
from IPython.display import Image as IPImage
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
SMOKE = bool(os.environ.get("BEAN_SMOKE"))   # local test only: tiny runs, no pretrained download
print("device:", DEVICE, "| GPUs:", torch.cuda.device_count(), "| smoke:", SMOKE)"""),
code("""man = sorted(glob.glob("/kaggle/input/**/audit/split_manifest.csv", recursive=True))
assert man, "Add the data audit notebook output as an input"
MANIFEST = man[0]
IMAGE_ROOT = Path(MANIFEST).parents[1] / "clean"
manifest = load_manifest(MANIFEST)
test = manifest.query("split == 'test'").reset_index(drop=True)
W = Path("/kaggle/working")
OUT = W / "nobg_out"; OUT.mkdir(parents=True, exist_ok=True)
MASKS = W / "nobg" / "masks"; DATA = W / "tmp_nobg" / "clean"; RUNS = W / "nobg" / "runs"
print("images:", len(manifest), manifest.split.value_counts().to_dict())"""),
md("## 1 · Masks for all images (CPU, about 1 hour)"),
code("""t0 = time.time()
fg = stress.make_masks(manifest, IMAGE_ROOT, MASKS, progress_every=500)
print(f"masks: {len(fg)} in {(time.time()-t0)/60:.1f} min")
fg.to_csv(OUT / "mask_area_all.csv", index=False)
display(fg.groupby("label")["fg_frac"].describe().round(3))"""),
md("## 2 · Plant-on-white dataset"),
code("""t0 = time.time()
kept, dropped = nobg.build_dataset(manifest, IMAGE_ROOT, MASKS, DATA)
NOBG_MANIFEST = OUT / "split_manifest_nobg.csv"
kept.to_csv(NOBG_MANIFEST, index=False); dropped.to_csv(OUT / "dropped_images.csv", index=False)
print(f"written in {(time.time()-t0)/60:.1f} min | kept {len(kept)} | dropped (mask < 2%) {len(dropped)}")
display(pd.crosstab(dropped.label, dropped.split) if len(dropped) else "none dropped")
display(kept.groupby(["label", "split"]).size().unstack())
# a few examples
from PIL import Image
ex = kept.query("split == 'train'").groupby("label").head(1)
tiles = [Image.open(DATA / p).convert("RGB").resize((160, 200)) for p in ex.clean_path]
sheet = Image.new("RGB", (160 * len(tiles), 200), "white")
for i, t in enumerate(tiles): sheet.paste(t, (160 * i, 0))
sheet.save(OUT / "nobg_examples.png"); display(sheet)"""),
md("## 3 · Retrain 3 models × 3 seeds with the original settings (both GPUs)"),
code("""PLAN = nobg.run_plan("bean-paper/data/results/run_configs")
minutes = pd.read_csv("bean-paper/data/results/table_compute.csv").set_index("model")["train_min_mean"].to_dict()
N_GPU = max(1, torch.cuda.device_count())
groups = nobg.split_gpus(PLAN, N_GPU, minutes)
extra = dict(max_train_batches=2, max_eval_batches=2, stage1_epochs=1, stage2_epochs=1, scratch_epochs=1,
             pretrained=False, cpu_latency_iters=2, gpu_throughput=False) if SMOKE else {}
def launch(items, gpu):
    log = open(W / f"nobg_gpu{gpu}.log", "w")
    dev = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
    script = ";".join(
        f"from beanpaper.train import run_experiment as r; r(model={p['model']!r}, seed={p['seed']}, "
        f"manifest={str(NOBG_MANIFEST)!r}, image_root={str(DATA)!r}, out={str(RUNS)!r}, device={dev!r}, "
        f"workers=2, save_embeddings=False, **{ {**p['overrides'], **extra}!r})" for p in items)
    env = {**os.environ, "PYTHONPATH": "bean-paper/src"}
    return subprocess.Popen([sys.executable, "-u", "-c", script], stdout=log, stderr=subprocess.STDOUT, env=env)
procs = [launch(g, i) for i, g in enumerate(groups)]
for i, g in enumerate(groups):
    print(f"gpu{i}:", [f"{p['model']}/{p['seed']}" for p in g], f"~{sum(minutes[p['model']] for p in g):.0f} min")"""),
md("## 4 · Test variants (made while the GPUs train)"),
code("""WORK = W / "tmp_stress"
cache = stress.build_cache(test, IMAGE_ROOT, MASKS, WORK / "cache")
print("variants:", cache.variant.nunique(), "| test images:", len(test))"""),
code("""while any(p.poll() is None for p in procs):
    time.sleep(300)
    for g in range(len(procs)):
        lines = open(W / f"nobg_gpu{g}.log").read().splitlines()
        print(time.strftime("%H:%M"), f"gpu{g}:", *[l for l in lines if l.startswith(("done", "  ["))][-1:])
codes = [p.returncode for p in procs]
print("exit codes:", codes)
if any(codes):
    for g in range(len(procs)): print(f"--- gpu{g} log tail ---\\n" + "\\n".join(open(W / f"nobg_gpu{g}.log").read().splitlines()[-40:]))
CKPTS = stress.find_checkpoints(str(RUNS.parent))   # finds nobg/runs/<model>/seed*/best.pt
print("checkpoints:", len(CKPTS))
assert len(CKPTS) == len(PLAN), f"expected {len(PLAN)} checkpoints, got {len(CKPTS)}" """),
md("## 5 · Results"),
code("""runs = []
for ck in CKPTS:
    s = json.loads((ck.parent / "summary.json").read_text())
    runs.append({k: s[k] for k in ("model", "label", "seed", "test_n", "test_accuracy", "test_macro_f1",
                                   "test_balanced_accuracy", "val_macro_f1") if k in s})
runs = pd.DataFrame(runs).sort_values(["model", "seed"]); runs.to_csv(OUT / "nobg_runs.csv", index=False)
print("Clean test accuracy on plant-on-white test images (the models' own test set):")
display(runs.groupby("label")[["test_accuracy", "test_macro_f1"]].agg(["mean", "std"]).mul(100).round(2))
rows = []
for k, ck in enumerate(CKPTS):
    rows.append(stress.evaluate_run(ck, cache, DEVICE, OUT / "predictions"))
    r = rows[-1].set_index("variant")["accuracy"]
    print(f"[{k+1}/{len(CKPTS)}] {ck.parent.parent.name} {ck.parent.name}: original {r['original']:.4f} | fg_white {r['fg_white']:.4f} "
          f"| bg_only {r['bg_only']:.4f} | border_only {r['border_only']:.4f}")
metrics = pd.concat(rows, ignore_index=True)
agg = stress.tables(metrics, OUT)            # stress_summary.csv etc. for the background-free models
orig = pd.read_csv("bean-paper/data/results/stress/stress_summary.csv")
cmp = nobg.compare(agg, orig); cmp.to_csv(OUT / "original_vs_nobg.csv")
pd.set_option("display.width", 250); display(cmp)
pc = stress.per_class(OUT / "predictions"); pc.to_csv(OUT / "nobg_background_per_class.csv"); display(pc)
stress.plot(agg, OUT / "fig_stress_nobg"); display(IPImage(str(OUT / "fig_stress_nobg.png"), width=1000))"""),
md("""**Reading it**
* *Background-free* models still near 99% on plant-on-white test images → the disease signal is in the plant.
* Their *background only* / *border only* accuracy should fall towards 10% (chance): the background cue is gone.
* *Original* (with background) accuracy of the background-free models shows whether they still work on raw field photos."""),
code("""stress.save_json({"runs": len(CKPTS), "models": nobg.MODELS, "seeds": nobg.SEEDS, "kept_images": len(kept),
                  "dropped_images": len(dropped), "min_fg": 0.02, "segmenter": "isnet-general-use (onnxruntime)",
                  "smoke": SMOKE}, OUT / "nobg_report.json")
for g in range(len(procs)): shutil.copy(W / f"nobg_gpu{g}.log", OUT)
shutil.make_archive(str(W / "nobg_outputs"), "zip", OUT)
shutil.rmtree(W / "tmp_nobg", ignore_errors=True); shutil.rmtree(WORK, ignore_errors=True)
print("done")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "06_background_free.ipynb"
nbf.write(nb, out)
print("wrote", out)
