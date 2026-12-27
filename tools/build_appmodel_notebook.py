"""Builds notebooks/14_app_model.ipynb (GPU; trains the web app's own model on our photos plus other teams' photos)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 14 · A better model for the web app (Kaggle GPU)

The paper's models learned from our photos only and are often wrong on photos of other teams. This notebook trains a
**separate model for the app** on our photos plus three outside sets. The ten models and the external results of the
paper do not change.

* **Training:** our training split + Hasan 2024 + BG-8 (bottle gourd leaves) + EWU 2024 (hyacinth bean leaves).
* **Locked:** Sirajganj 2025 (hyacinth bean leaves) is never trained on and never used for a choice. It is scored once, at the end.
* **Candidates:** MobileNetV3-L, MobileNetV2 (small) and ConvNeXt-T (13 to 16 times the computing time on a phone).
* **Choice, fixed in advance:** leave one outside set out, train on the rest, score on it (3 sets × 2 seeds). The better
  small model wins, unless ConvNeXt-T is at least 5 points higher.
* **Against shortcuts:** the outside sets hold only 4 of our 10 classes, so 40% of our training photos get another
  background, and the draws are balanced over classes, sets and capture groups. MobileNetV3-L is also trained without the
  background swap, to show what it adds.

**Setup on Kaggle**
1. **File → Import Notebook → GitHub**: `mdnafijulislam/bean-paper`, `notebooks/14_app_model.ipynb`.
2. Settings: **GPU T4 x2**, **Internet → On**.
3. **Add Input**: Your Work → Notebooks: **data audit**, **background-free (06)** (its masks are reused); Your Work →
   Datasets: **plant-leaf-freshness-bd**, **bg8-bottle-gourd**, **ewu-bean-leaf**, **sirajganj-bean-leaf**.
4. **Save Version → Save & Run All**. About 2 hours (estimate). Output: `app_model_outputs.zip` (and `app_model_big.zip` if ConvNeXt-T wins).

If a run stops half-way, add its output as an input and run again: finished trainings are taken over."""),
code("""import os, sys, subprocess, glob, time, json, shutil
from pathlib import Path
REPO = "https://github.com/mdnafijulislam/bean-paper.git"
if not os.path.exists("bean-paper"):
    subprocess.run(["git", "clone", "--depth", "1", REPO], check=True)
sys.path.insert(0, "bean-paper/src")
import torch, pandas as pd, numpy as np
from PIL import Image
from beanpaper import external as X, appmodel as A
from beanpaper.data import load_manifest
SMOKE = bool(os.environ.get("BEAN_SMOKE"))   # local test only: tiny runs without pretrained weights
W = Path("/kaggle/working"); OUT = W / "app_model"; RUNS = OUT / "runs"; WORK = W / "tmp_app"; STD = WORK / "ext_std"
RUNS.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)
N_GPU = torch.cuda.device_count()
assert N_GPU or SMOKE, "switch on GPU T4 x2"
pd.set_option("display.width", 200)
print("GPUs:", N_GPU, "| smoke:", SMOKE)"""),
md("## 1 · Photos: ours and the four outside sets, standardised and grouped as in notebooks 09 and 10"),
code("""files = X.find_images("/kaggle/input")
files = files[files.set.isin(A.TRAIN_SETS + [A.LOCKED])].reset_index(drop=True)
cnt = X.check_counts(files); display(cnt); cnt.to_csv(OUT / "outside_counts.csv", index=False)
missing = set(A.TRAIN_SETS + [A.LOCKED]) - set(files.set)
assert not missing, f"input missing for {missing}: add plant-leaf-freshness-bd, bg8-bottle-gourd, ewu-bean-leaf, sirajganj-bean-leaf"
ext = X.standardize(X.unique(files), STD)
man = sorted(glob.glob("/kaggle/input/**/audit/split_manifest.csv", recursive=True))
assert man, "Add the data audit notebook output as an input"
ours = load_manifest(man[0]); OUR_ROOT = Path(man[0]).parents[1] / "clean"
if not SMOKE:
    assert ours.split.value_counts().to_dict() == {"train": 2916, "val": 616, "test": 590}, "not the frozen split of the paper"
across, ext = X.overlap(ext, STD, ours, OUR_ROOT)
across.to_csv(OUT / "near_duplicates_across_datasets.csv", index=False)
ext = ext[~ext.image_id.isin(set(across.a) | set(across.b))].reset_index(drop=True)
display(ext.groupby(["set", "label"]).agg(images=("image_id", "size"), groups=("group", "nunique")))"""),
code("""# masks of our photos: from notebook 06; missing ones are made here (about 1 second each)
MASKS = WORK / "masks_in"; MASKS.mkdir(exist_ok=True)
have = {Path(p).stem: p for p in glob.glob("/kaggle/input/**/nobg/masks/*.png", recursive=True)}
for i in ours.image_id:
    if i in have and not (MASKS / f"{i}.png").exists(): os.symlink(have[i], MASKS / f"{i}.png")
todo = ours[~ours.image_id.isin(have)]
print("masks found:", len(ours) - len(todo), "| to make:", len(todo))
if len(todo):
    from beanpaper import pipsafe, stress
    pipsafe.install("onnxruntime")
    stress.make_masks(todo, OUR_ROOT, MASKS, progress_every=200)
t0 = time.time()
table = A.prepare(A.make_table(ours, OUR_ROOT, ext, STD, MASKS), WORK)
print(f"prepared in {(time.time()-t0)/60:.1f} min | our photos with a usable mask: {(table.small_mask != '').sum()} of {len(ours)}")
split = pd.crosstab([table.set, table.label], table.split); split.to_csv(OUT / "split_counts.csv"); display(split)
table.drop(columns=["file", "mask", "small", "small_mask"]).to_csv(OUT / "photos.csv.gz", index=False)"""),
md("Sixteen training photos per row as the model sees them. Row 1: with the background swap for every photo; row 2: the real recipe."),
code("""torch.manual_seed(0)
tr = table[(table.split == "train")].reset_index(drop=True)
pools = [str(WORK / "bg" / f"{s}.npy") for s in A.TRAIN_SETS]
rows = []
for share, only_ours in ((1.0, True), (A.RECIPE["swap"], False)):
    d = tr[(tr.set == "ours") & (tr.small_mask != "")].reset_index(drop=True) if only_ours else tr
    pick = torch.multinomial(torch.from_numpy(A.draw_weights(d)), 16, replacement=True).tolist()
    ds = A.TrainSet(d, pools, share)
    m, s = (torch.tensor(A.EVAL_CFG[k]).view(3, 1, 1) for k in ("mean", "std"))
    rows.append(np.concatenate([((ds[i][0] * s + m).clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy() for i in pick], 1))
sheet = Image.fromarray(np.concatenate(rows)); sheet.save(OUT / "training_examples.jpg", quality=90); display(sheet.resize((1792, 224)))"""),
md("## 2 · Leave one outside set out"),
code("""for p in glob.glob("/kaggle/input/**/app_model/runs/*/DONE", recursive=True):     # finished runs of an earlier try
    if not (RUNS / Path(p).parent.name).exists(): shutil.copytree(Path(p).parent, RUNS / Path(p).parent.name)
print("runs taken over:", len(list(RUNS.glob("*/DONE"))))
small = dict(pretrained=False, draws_per_epoch=64, head_epochs=1, epochs=1) if SMOKE else {}
COST = {"convnext_tiny": 2.5}

def train_all(jobs, name):
    '''Runs the jobs on all GPUs at the same time, one queue per GPU.'''
    n = max(1, N_GPU); queues, load = [[] for _ in range(n)], [0.0] * n
    for j in sorted(jobs, key=lambda j: -COST.get(j["model"], 1)):
        k = int(np.argmin(load)); queues[k].append({**j, **small}); load[k] += COST.get(j["model"], 1)
    procs, logs, t0 = [], [], time.time()
    for k, q in enumerate(queues):
        if not q: continue
        f = OUT / f"{name}_queue{k}.json"; f.write_text(json.dumps(q)); logs.append(OUT / f"{name}_gpu{k}.log")
        procs.append(subprocess.Popen([sys.executable, "-u", "-m", "beanpaper.appmodel", "--jobs", str(f), "--work", str(WORK),
                                       "--out", str(RUNS), "--device", f"cuda:{k}" if N_GPU else "cpu"],
                                      stdout=open(logs[-1], "w"), stderr=subprocess.STDOUT,
                                      env={**os.environ, "PYTHONPATH": "bean-paper/src"}))
    shown = 0
    while any(p.poll() is None for p in procs):
        time.sleep(5)
        done = sum((RUNS / p.name / "DONE").exists() for p in RUNS.iterdir())
        if done != shown: shown = done; print(f"{(time.time()-t0)/60:5.0f} min | finished runs: {done}", flush=True)
    if any(p.returncode for p in procs):
        for l in logs: print(f"--- {l.name} ---\\n" + "\\n".join(l.read_text().splitlines()[-60:]))
        raise RuntimeError("a training run failed; see the log above")

train_all(A.loso_jobs(), "loso")
res = A.results(RUNS); res.to_csv(OUT / "runs.csv", index=False)
old = A.paper_models("bean-paper/data/results", table); old.to_csv(OUT / "paper_models_same_photos.csv", index=False)
loso = res[~res.final]
new = loso.groupby(["model", "swap", "held_out"])["held_out_accuracy_groups"].mean().unstack()
new["mean"] = new.mean(axis=1)
base = old[old.set.isin(A.TRAIN_SETS) & old.seed.isin(A.LOSO_SEEDS)].groupby(["model", "set"])["accuracy_groups"].mean().unstack()
base["mean"] = base.mean(axis=1)
print("Accuracy on the outside set that was left out (%), every capture group counts once")
print("The paper's models, our photos only:"); display((100 * base).round(1))
print("New recipe:"); display((100 * new).round(1))
print("Our validation plants on backgrounds of the left-out set (%):")
display((100 * loso.groupby(["model", "swap"])["swapped_accuracy"].mean()).round(1).to_frame())"""),
md("## 3 · Choice by the fixed rule, then the final training"),
code("""choice = A.choose(res)
(OUT / "choice.json").write_text(json.dumps(choice, indent=1)); print(json.dumps(choice, indent=1))
train_all(A.final_jobs(choice["finalists"]), "final")"""),
md("## 4 · Final scores: our test split, the locked set, our test plants on its backgrounds"),
code("""res = A.results(RUNS); res.to_csv(OUT / "runs.csv", index=False)
old_locked = old[old.set == A.LOCKED].groupby("model")["accuracy_groups"].mean()
rows = []
for m in choice["finalists"]:
    for s in A.FINAL_SEEDS:
        p = pd.read_csv(next(RUNS.glob(f"final__{m}__*seed{s}")) / "predictions.csv.gz")
        ok = p.pred == p.label; part = {k: ok[p.part == k] for k in ("test", "held_out", "swapped")}
        clean = (p.part == "test") & (p.leak_free_test.astype(str) == "True")
        acc, lo, hi = A.group_ci(p[p.part == "held_out"])
        rows.append({"model": m, "seed": s, "our_test": part["test"].mean(), "our_test_leak_free": ok[clean].mean(),
                     "locked_groups": acc, "locked_ci_low": lo, "locked_ci_high": hi, "locked_photos": part["held_out"].mean(),
                     "test_on_locked_backgrounds": part["swapped"].mean(), "paper_model_locked": old_locked.get(m)})
final = pd.DataFrame(rows); final.to_csv(OUT / "final_scores.csv", index=False)
display(final.set_index(["model", "seed"]).mul(100).round(1))
lim = {m: A.limits(pd.read_csv(next(RUNS.glob(f"final__{m}__*seed42")) / "predictions.csv.gz")) for m in choice["finalists"]}
(OUT / "limits.json").write_text(json.dumps(lim, indent=1)); display(pd.DataFrame(lim))"""),
code("""def pack(name, weights):
    d = W / f"zip_{name}"; shutil.rmtree(d, ignore_errors=True); d.mkdir()
    for m in weights: shutil.copy(next(RUNS.glob(f"final__{m}__*seed42")) / "best.pt", d / f"{m}_seed42.pt")
    return d
small_zip = pack("app_model_outputs", [choice["small"]])
shutil.copytree(OUT, small_zip / "app_model", ignore=shutil.ignore_patterns("*.pt"))
shutil.make_archive(str(W / "app_model_outputs"), "zip", small_zip)
if choice["big_wins"]: shutil.make_archive(str(W / "app_model_big"), "zip", pack("app_model_big", [A.BIG]))
for d in W.glob("zip_*"): shutil.rmtree(d)
shutil.rmtree(WORK, ignore_errors=True)
print("App model:", choice["app_model"], "| download:", *[f"{p.name} ({p.stat().st_size/1e6:.0f} MB)" for p in W.glob("app_model_*.zip")])"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
for i, c in enumerate(nb.cells):
    c["id"] = f"c{i:02d}"          # stable ids: rebuilding without a change gives the same file
out = Path(__file__).resolve().parents[1] / "notebooks" / "14_app_model.ipynb"
nbf.write(nb, out)
print("wrote", out)
