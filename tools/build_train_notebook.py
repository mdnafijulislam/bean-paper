"""Builds notebooks/02_train_models.ipynb (GPU)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 02 · Train and evaluate all models (Kaggle GPU)

**Before you run (once per notebook):**
1. Right panel → **Session options** → **Accelerator: GPU T4 x2**. (Phone-verified Kaggle account needed for GPU.)
2. **Internet: On** (downloads the code and the pretrained ImageNet weights).
3. **Add Input** → *Your Work* → the **01 data audit** notebook's output (it holds `audit/split_manifest.csv` and `clean/`).
4. Optional: to continue after an earlier training session, also add *that* notebook's output; finished runs are copied and skipped.
5. Set `MODELS` below, then **Save Version → Save & Run All (Commit)**. It runs in the background (max 12 h); you can close the browser.

Both GPUs are used: the model list is split in two and each half runs on its own GPU.

**What comes out** (Output tab → `results.zip`):
* `runs/<model>/seed<k>/`: config, environment, training history per epoch, predictions with all class probabilities for val/test (and the head-only "before fine-tuning" test snapshot), metrics, per-class scores, confusion matrix, embeddings, parameters, GMACs, GPU throughput, CPU latency.
* `results/`: seed mean ± SD table, bootstrap 95% CIs, McNemar tests with Holm correction, before/after fine-tuning table, compute table."""),
code("""import os, sys, subprocess, glob, shutil, time
from pathlib import Path
REPO = "https://github.com/mdnafijulislam/bean-paper.git"
if not os.path.exists("bean-paper"):
    subprocess.run(["git", "clone", "--depth", "1", REPO], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm>=1.0"], check=True)
sys.path.insert(0, "bean-paper/src")
import torch, timm
print("torch", torch.__version__, "| timm", timm.__version__)
N_GPU = torch.cuda.device_count()
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(N_GPU)])
assert N_GPU > 0, "No GPU: set Accelerator to GPU T4 x2 in Session options"
!nvidia-smi --query-gpu=name,memory.total --format=csv"""),
code("""# Find the audit outputs among the inputs
man = sorted(glob.glob("/kaggle/input/**/audit/split_manifest.csv", recursive=True))
assert man, "Add the 01 data audit notebook output as an input"
MANIFEST = man[0]
IMAGE_ROOT = str(Path(MANIFEST).parents[1] / "clean")
assert os.path.isdir(IMAGE_ROOT), IMAGE_ROOT
RUNS, RES = Path("/kaggle/working/runs"), Path("/kaggle/working/results")
RUNS.mkdir(parents=True, exist_ok=True)
print(MANIFEST, IMAGE_ROOT)

# Bring in finished runs from an earlier session (if its output was added as input)
for done in glob.glob("/kaggle/input/**/runs/*/seed*/DONE", recursive=True):
    src = Path(done).parent
    dst = RUNS / src.parent.name / src.name
    if not dst.exists():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.pt"))
        print("reused", dst)"""),
md("""## Settings
Recommended split over two sessions (about 6-8 GPU hours each):
* Session 1: `efficientnet_b0, mobilenetv2, mobilenetv3_large, efficientnetv2_b0, resnet50v2`
* Session 2: `convnext_tiny, swin_tiny, vgg16, custom_cnn, dinov2_small` (+ add session 1's output as input)

`SMOKE = True` first time only: 1 model, 1 seed, a few batches, about 5 minutes, to check everything works."""),
code("""SMOKE = False
MODELS = ["efficientnet_b0", "mobilenetv2", "mobilenetv3_large", "efficientnetv2_b0", "resnet50v2"]
SEEDS = [42, 123, 2025]
LR_SEARCH = True          # pick backbone LR from {1e-5, 3e-5, 1e-4} on the validation set (seed 42)
EXTRA = {}                # e.g. {"stage2_epochs": 30}

if SMOKE:
    MODELS, SEEDS, LR_SEARCH = ["efficientnet_b0"], [42], False
    EXTRA = {"stage1_epochs": 1, "stage2_epochs": 1, "max_train_batches": 5,
             "max_eval_batches": 2, "cpu_latency_iters": 5}
    RUNS = Path("/kaggle/working/runs_smoke")"""),
code("""import json
def launch(models, gpu):
    sets = [f"{k}={json.dumps(v)}" for k, v in {"workers": 2 if N_GPU > 1 else 4, **EXTRA}.items()]
    cmd = [sys.executable, "-u", "-m", "beanpaper.train", "--models", ",".join(models),
           "--seeds", ",".join(map(str, SEEDS)), "--manifest", MANIFEST, "--image-root", IMAGE_ROOT,
           "--out", str(RUNS), "--device", f"cuda:{gpu}", "--set", *sets]
    if LR_SEARCH:
        cmd.insert(cmd.index("--set"), "--lr-search")
    log = open(f"/kaggle/working/train_gpu{gpu}.log", "w")
    env = {**os.environ, "PYTHONPATH": "bean-paper/src"}
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)

halves = [MODELS[i::max(1, N_GPU)] for i in range(max(1, N_GPU))]
procs = [launch(h, g) for g, h in enumerate(halves) if h]
print("running:", halves)
t0 = time.time()
while any(p.poll() is None for p in procs):
    time.sleep(300)
    print(f"--- {(time.time() - t0) / 60:.0f} min")
    for g in range(len(procs)):
        lines = open(f"/kaggle/working/train_gpu{g}.log").read().splitlines()
        print(f"gpu{g}:", *[l for l in lines if l.startswith(("done", "FAILED", "  ["))][-2:], sep="\\n  ")
print("exit codes:", [p.returncode for p in procs])
for f in glob.glob(str(RUNS / "*/seed*/ERROR.txt")):
    print("ERROR in", f, open(f).read()[-1500:])"""),
md("## Tables"),
code("""from beanpaper import aggregate as A
import pandas as pd
pd.set_option("display.width", 200)
df, t = A.write_all(RUNS, RES)
display(pd.read_csv(RES / "table_main_formatted.csv"))
display(pd.read_csv(RES / "table_before_after_finetune.csv"))
display(pd.read_csv(RES / "table_compute.csv"))
display(pd.read_csv(RES / "bootstrap_ci_test.csv"))
if (RES / "mcnemar_majority_holm.csv").exists():
    display(pd.read_csv(RES / "mcnemar_majority_holm.csv"))"""),
code("""# Package everything except checkpoints (those stay in the output folder)
import zipfile
with zipfile.ZipFile("/kaggle/working/results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for base in (RUNS, RES):
        for f in base.rglob("*"):
            if f.is_file() and f.suffix != ".pt":
                z.write(f, f.relative_to(base.parent))
    for f in glob.glob("/kaggle/working/train_gpu*.log"):
        z.write(f, Path(f).name)
print("results.zip", round(os.path.getsize("/kaggle/working/results.zip") / 2**20, 1), "MB")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "02_train_models.ipynb"
nbf.write(nb, out)
print("wrote", out)
