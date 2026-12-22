"""Builds notebooks/11_fewshot_adapt.ipynb (few-shot adaptation to outside bottle gourd photos)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 11 · Few-shot adaptation to other groups' bottle gourd photos (Kaggle)

Notebook 09 showed that our gourd-leaf models do not transfer to Hasan et al. 2024 or BG-8 without retraining.
Here: how many labelled outside photos close the gap, and does adapting on one outside source help the other?

* Models: ConvNeXt-T, Swin-T, MobileNetV3-L (our seed-42 checkpoints).
* For each outside source and class: k = 5, 10, 20 support images, each from a **different burst/near-duplicate
  group**; query = all images of the other groups (no burst of a support image is ever scored). 3 random draws.
* Fine-tune 200 steps, all layers, each batch half our training images and half support images.
* Controls: k = 0 (checkpoint as is, same query sets) and the same fine-tuning with our images only.
* Scored: same-source query, the other source (cross-source), and our own test split (no forgetting?).

**Setup on Kaggle**
1. **File → Import Notebook → GitHub**: `mdnafijulislam/bean-paper`, `notebooks/11_fewshot_adapt.ipynb`.
2. Settings: **GPU T4 x2**, **Internet → On**.
3. **Add Input**: Your Work → Notebooks: **data audit**, **model training**; Your Work → Datasets: **bean-ckpt-v2**,
   **bean-ckpt-v3**, **plant-leaf-freshness-bd**, **bg8-bottle-gourd** (the same inputs as notebook 09).
4. **Save Version → Save & Run All**. About 1.5 hours. Output: `adapt_outputs.zip`. If the run stops, run it again:
   finished jobs are kept in `adapt_runs.csv` and skipped."""),
code("""import os, sys, subprocess, glob, time, json, shutil
from pathlib import Path
REPO = "https://github.com/mdnafijulislam/bean-paper.git"
if not os.path.exists("bean-paper"):
    subprocess.run(["git", "clone", "--depth", "1", REPO], check=True)
sys.path.insert(0, "bean-paper/src")
import torch, pandas as pd, numpy as np
from beanpaper import external as X, adapt as A
from beanpaper.gradcam import find_runs
from beanpaper.data import load_manifest
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
W = Path("/kaggle/working"); OUT = W / "adapt"; STD = W / "ext_std"; OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200)"""),
md("## 1 · Outside images, standardised and grouped exactly as in notebook 09"),
code("""files = X.find_images("/kaggle/input")
files = files[files.set.isin(A.SOURCES)].reset_index(drop=True)
cnt = X.check_counts(files); display(cnt)
assert set(A.SOURCES) <= set(files.set), "add plant-leaf-freshness-bd and bg8-bottle-gourd as inputs"
ext = X.standardize(X.unique(files), STD)
man = sorted(glob.glob("/kaggle/input/**/audit/split_manifest.csv", recursive=True))
assert man, "Add the data audit notebook output as an input"
ours = load_manifest(man[0]); OUR_ROOT = Path(man[0]).parents[1] / "clean"
across, ext = X.overlap(ext, STD, ours, OUR_ROOT)
ext = ext[~ext.image_id.isin(set(across.a) | set(across.b))].reset_index(drop=True)
display(ext.groupby(["set", "label"]).agg(images=("image_id", "size"), groups=("group", "nunique")))
ext.drop(columns=["path"]).to_csv(OUT / "external_images.csv", index=False)
TRAIN = ours[ours.split == "train"].reset_index(drop=True); TEST = ours[ours.split == "test"].reset_index(drop=True)
print("our train / test:", len(TRAIN), len(TEST))"""),
md("## 2 · Checkpoints and their training settings"),
code("""runs = find_runs("/kaggle/input", seed=42)
CKPT = {m: runs[(m, "original")] for m in A.MODELS}
CFG = {m: json.load(open(f"bean-paper/data/results/run_configs/{m}_seed42.json")) for m in A.MODELS}
for m in A.MODELS: print(m, CKPT[m], "lr", CFG[m]["lr_backbone"])
jobs = A.plan(ext)
print(len(jobs), "jobs,", sum(j["k"] > 0 or j["source"] == "ours-only" for j in jobs), "with fine-tuning")"""),
md("## 3 · Run (resumable)"),
code("""RES = OUT / "adapt_runs.csv"
done = pd.read_csv(RES) if RES.exists() else pd.DataFrame()
key = lambda j: f"{j['model']}|{j['source']}|{j['k']}|{j['draw']}"
done_keys = set(done["job"]) if len(done) else set()
t_all = time.time()
for n, j in enumerate(jobs):
    if key(j) in done_keys:
        continue
    rows = A.run_job(j, ext, CKPT, CFG, TRAIN, OUR_ROOT, TEST, STD, DEVICE)
    for r in rows: r["job"] = key(j)
    done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); done.to_csv(RES, index=False)
    r = rows[0]
    print(f"[{n+1}/{len(jobs)}] {key(j):40s} query {100*r['query_accuracy_group_weighted']:5.1f}%  "
          f"other {100*r['other_source_accuracy']:5.1f}%  ours {100*r['ours_test_accuracy']:5.1f}%  "
          f"({r['seconds']:.0f}s, total {(time.time()-t_all)/60:.0f} min)", flush=True)"""),
md("## 4 · Summary"),
code("""res = pd.read_csv(RES)
summ = A.summarise(res); summ.to_csv(OUT / "adapt_summary.csv"); display(summ)
shutil.copy(RES, OUT / "adapt_runs.csv") if RES != OUT / "adapt_runs.csv" else None
shutil.make_archive(str(W / "adapt_outputs"), "zip", OUT)
print("done")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "11_fewshot_adapt.ipynb"
nbf.write(nb, out)
print("wrote", out)
