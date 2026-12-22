"""Builds notebooks/04_public_benchmark.ipynb (iBean, all 10 models, official vs grouped split)."""
import sys
from pathlib import Path

import nbformat as nbf
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beanpaper import benchmark as B  # noqa: E402

minutes = pd.read_csv(ROOT / "data/results/table_compute.csv").set_index("model")["train_min_mean"]
SCALE = 1034 / 2885        # iBean training images / our training images
hours = minutes.sum() * SCALE * len(B.SEEDS) * 2 / 60 / 2   # 2 split schemes, 2 GPUs
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md(f"""# 04 · Public benchmark: iBean (Kaggle GPU)

**iBean** (Makerere AI Lab, Uganda): 1,295 field photos of bean leaves, 3 classes (angular leaf spot, bean rust,
healthy), MIT licence, official split train 1,034 / validation 133 / test 128. Downloaded from Hugging Face
(`{B.HF_REPO}`); the SHA-256 of each file is saved.

1. **Same recipe, independent data.** All 10 models, the settings of the main experiments (no tuning on iBean),
   seeds {", ".join(map(str, B.SEEDS))}, on the **official split** (comparable with published iBean results).
2. **Leakage check.** Our duplicate audit (exact + pHash/dHash/colour near duplicates) on all of iBean: how many
   official test images have a near duplicate in the training split. The same models are also trained on our
   **grouped 70/15/15 split** of iBean, and accuracy on leaked vs clean official test images is reported.

**Setup on Kaggle**
1. **File → Import Notebook → GitHub**: `mdnafijulislam/bean-paper`, file `notebooks/04_public_benchmark.ipynb`.
2. Settings: **Accelerator → GPU T4 x2**, **Internet → On**. No inputs needed.
3. **Save Version → Save & Run All**. About {hours:.0f}-{hours + 1:.0f} hours. Output: `benchmark_outputs.zip`."""),
code("""import os, sys, subprocess, glob, time, json, shutil
from pathlib import Path
REPO = "https://github.com/mdnafijulislam/bean-paper.git"
if not os.path.exists("bean-paper"):
    subprocess.run(["git", "clone", "--depth", "1", REPO], check=True)
sys.path.insert(0, "bean-paper/src")
import torch, pandas as pd, numpy as np
from beanpaper import benchmark as B, nobg
from beanpaper.models import ZOO
SMOKE = bool(os.environ.get("BEAN_SMOKE"))   # local test only
W = Path("/kaggle/working"); OUT = W / "benchmark"; DATA = W / "ibean"; RUNS = W / "bench_runs"
OUT.mkdir(parents=True, exist_ok=True)
print("GPUs:", torch.cuda.device_count(), "| smoke:", SMOKE)"""),
md("## 1 · Download iBean and run the duplicate audit"),
code("""files = B.download(DATA / "parquet")
json.dump(files, open(OUT / "ibean_files.json", "w"), indent=2)
for k, v in files.items(): print(k, v["sha256"])
official = B.extract(files, DATA / "clean")
official, pairs, exact = B.near_duplicates(official, DATA / "clean")
grouped = B.grouped_manifest(official)
official.to_csv(OUT / "manifest_official.csv", index=False); grouped.to_csv(OUT / "manifest_grouped.csv", index=False)
pairs.to_csv(OUT / "near_duplicate_pairs.csv", index=False); exact.to_csv(OUT / "exact_duplicates.csv", index=False)
print("images:", len(official), "| groups:", official.group.nunique(), "| exact-duplicate files:", len(exact))
print("near-duplicate pairs:", len(pairs), "| across official splits:", int(pairs.cross_split.sum()),
      "| across classes:", int(pairs.cross_class.sum()))
leak = official[official.split != "train"].groupby("split").dup_in_train.agg(["sum", "size"])
leak["pct"] = (100 * leak["sum"] / leak["size"]).round(1); display(leak)
leak.to_csv(OUT / "official_split_leakage.csv")
display(pd.crosstab(grouped.label, grouped.split))
B.figure_pairs(pairs, official, DATA / "clean", OUT / "fig_ibean_cross_split_duplicates")"""),
md("## 2 · Train all 10 models × 3 seeds on both splits (both GPUs)"),
code("""manifests = {"official": OUT / "manifest_official.csv", "grouped": OUT / "manifest_grouped.csv"}
PLAN = B.plan(list(ZOO), "bean-paper/data/results/run_configs", manifests)
minutes = pd.read_csv("bean-paper/data/results/table_compute.csv").set_index("model")["train_min_mean"].to_dict()
N_GPU = max(1, torch.cuda.device_count())
groups = nobg.split_gpus(PLAN, N_GPU, minutes)
extra = dict(max_train_batches=2, max_eval_batches=2, stage1_epochs=1, stage2_epochs=1, scratch_epochs=1,
             probe_epochs=1, pretrained=False) if SMOKE else {}
fixed = dict(workers=2, save_checkpoint=False, save_embeddings=False, cpu_latency_iters=0, gpu_throughput=False)
def launch(items, gpu):
    log = open(W / f"bench_gpu{gpu}.log", "w")
    dev = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
    script = ";".join(
        f"from beanpaper.train import run_experiment as r; r(model={p['model']!r}, seed={p['seed']}, "
        f"manifest={p['manifest']!r}, image_root={str(DATA / 'clean')!r}, out={str(RUNS / p['scheme'])!r}, "
        f"classes={B.CLASSES!r}, device={dev!r}, **{ {**p['overrides'], **fixed, **extra}!r})" for p in items)
    env = {**os.environ, "PYTHONPATH": "bean-paper/src"}
    return subprocess.Popen([sys.executable, "-u", "-c", script], stdout=log, stderr=subprocess.STDOUT, env=env)
procs = [launch(g, i) for i, g in enumerate(groups)]
for i, g in enumerate(groups):
    print(f"gpu{i}: {len(g)} runs")"""),
code("""while any(p.poll() is None for p in procs):
    time.sleep(60 if SMOKE else 300)
    for g in range(len(procs)):
        lines = open(W / f"bench_gpu{g}.log").read().splitlines()
        print(time.strftime("%H:%M"), f"gpu{g}:", sum(l.startswith("done") for l in lines), "done |", *[l for l in lines if l.startswith("done")][-1:])
codes = [p.returncode for p in procs]
print("exit codes:", codes)
if any(codes):
    for g in range(len(procs)): print(f"--- gpu{g} log tail ---\\n" + "\\n".join(open(W / f"bench_gpu{g}.log").read().splitlines()[-40:]))"""),
md("## 3 · Results"),
code("""runs = B.collect(RUNS); runs.to_csv(OUT / "benchmark_runs.csv", index=False)
assert len(runs) == len(PLAN), f"expected {len(PLAN)} runs, got {len(runs)}"
pd.set_option("display.width", 200)
summ = B.summarise(runs); summ.to_csv(OUT / "benchmark_summary.csv"); display(summ)
la = B.leak_accuracy(RUNS, official); la.to_csv(OUT / "official_leaked_vs_clean.csv", index=False)
if la.leaked.any():
    display(la.groupby(["model", "leaked"]).apply(lambda g: pd.Series({"n": g.n.iloc[0], "acc_mean": 100 * g.accuracy.mean()}),
                                                  include_groups=False).round(2))
for g in range(len(procs)): shutil.copy(W / f"bench_gpu{g}.log", OUT)
for f in glob.glob(str(RUNS / "*/*/seed*/*.csv")) + glob.glob(str(RUNS / "*/*/seed*/*.json")):
    p = Path(f); dst = OUT / "per_run" / p.parts[-4] / p.parts[-3] / p.parts[-2]; dst.mkdir(parents=True, exist_ok=True); shutil.copy(p, dst)
shutil.make_archive(str(W / "benchmark_outputs"), "zip", OUT)
print("done")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = ROOT / "notebooks" / "04_public_benchmark.ipynb"
nbf.write(nb, out)
print("wrote", out, f"~{hours:.1f} h on 2 GPUs")
