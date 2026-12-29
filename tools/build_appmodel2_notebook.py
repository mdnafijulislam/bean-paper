"""Builds notebooks/15_app_model_v2.ipynb (GPU; trains the web app's model again, aimed at photos of other teams)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 15 · The web app's model again, for photos of other teams (Kaggle GPU)

The app names 52% of the outside photos of our ten classes rightly, 6% wrongly, and gives no name for 42%. This notebook
trains the **app's model only** in a new way and compares it with the present one on the same photos. The ten models and
the external results of the paper do not change, and the app keeps its ten classes.

* **New in the training:** plants of all sets on other backgrounds, the app's close-up step, more kinds of light and
  camera, a second loss for bean or gourd, and averaged weights. `new_22k` starts from ImageNet-22k weights.
* **Same photos as notebook 14:** our training split + Hasan 2024 + BG-8 + EWU 2024. **Sirajganj 2025 stays locked:** it is
  never trained on and never used for a choice; it is scored once, at the end.
* **Choice, fixed in advance:** leave one outside set out, train on the rest, score on it (3 sets × 2 seeds). A new model
  must name at least 3 points more photos rightly with no more wrong names than the present one, and lose at most 1 point
  on our own validation photos. **Otherwise the app keeps its present model.**

**Setup on Kaggle**
1. **File → Import Notebook → GitHub**: `mdnafijulislam/bean-paper`, `notebooks/15_app_model_v2.ipynb`.
2. Settings: **GPU T4 x2**, **Internet → On**.
3. **Add Input** (the same six as for notebook 14): Your Work → Notebooks: **data audit**, **background-free (06)**; Your
   Work → Datasets: **plant-leaf-freshness-bd**, **bg8-bottle-gourd**, **ewu-bean-leaf**, **sirajganj-bean-leaf**.
4. **Save Version → Save & Run All**. About 2.5 hours (estimate from notebook 14). Output: `app_model_v2.zip`.

If a run stops half-way, add its output as an input and run again: finished trainings are taken over."""),
code('''import os, sys, subprocess, glob, time, json, shutil
from pathlib import Path
REPO = "https://github.com/mdnafijulislam/bean-paper.git"
if not os.path.exists("bean-paper"):
    subprocess.run(["git", "clone", "--depth", "1", REPO], check=True)
sys.path.insert(0, "bean-paper/src")
import torch, pandas as pd, numpy as np
from PIL import Image
from beanpaper import external as X, appmodel as A, appmodel2 as B
from beanpaper.data import load_manifest
SMOKE = bool(os.environ.get("BEAN_SMOKE"))   # local test only: tiny runs without pretrained weights
W = Path("/kaggle/working"); OUT = W / "app_model_v2"; RUNS = OUT / "runs"; WORK = W / "tmp_app"; STD = WORK / "ext_std"
RUNS.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)
N_GPU = torch.cuda.device_count()
assert N_GPU or SMOKE, "switch on GPU T4 x2"
pd.set_option("display.width", 200)
print("GPUs:", N_GPU, "| smoke:", SMOKE)'''),
md("## 1 · Photos: ours and the four outside sets, prepared as in notebook 14"),
code('''files = X.find_images("/kaggle/input")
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
display(ext.groupby(["set", "label"]).agg(images=("image_id", "size"), groups=("group", "nunique")))'''),
code(r"""# masks of our photos: from notebook 06; missing ones are made here (about 1 second each)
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
table = B.prepare(A.make_table(ours, OUR_ROOT, ext, STD, MASKS), WORK)
print(f"prepared in {(time.time()-t0)/60:.1f} min | our photos with a usable mask: {(table.small_mask != '').sum()} of {len(ours)}")
split = pd.crosstab([table.set, table.label], table.split); split.to_csv(OUT / "split_counts.csv"); display(split)
table.drop(columns=["file", "mask", "small", "small_mask", "mask2", "near", "near_mask"]).to_csv(OUT / "photos.csv.gz", index=False)
print("The app's leaf finder on the outside photos:")
found = table[table.set != "ours"].groupby("set").agg(photos=("image_id", "size"), small_plant=("is_small", "sum")); display(found)
found.to_csv(OUT / "small_plants.csv")"""),
md("Training pictures as the new recipe makes them: ours, Hasan, BG-8 and EWU, 12 photos per row."),
code("""torch.manual_seed(0)
tr = table[table.split == "train"].reset_index(drop=True)
ds = B.TrainSet(tr, [str(WORK / "bg" / f"{s}.npy") for s in A.TRAIN_SETS], B.RECIPE)
rows = []
for s in ["ours"] + A.TRAIN_SETS:
    pick = np.resize(np.random.default_rng(0).permutation(np.flatnonzero(tr.set == s)), 12)
    rows.append(np.concatenate([np.asarray(ds.picture(int(i))) for i in pick], 1))
sheet = Image.fromarray(np.concatenate(rows)); sheet.save(OUT / "training_examples.jpg", quality=90); display(sheet.resize((1500, 500)))"""),
md("## 2 · Leave one outside set out: the present recipe against the two new ones"),
code("""for p in glob.glob("/kaggle/input/**/app_model_v2/runs/*/*/DONE", recursive=True):     # finished runs of an earlier try
    d = RUNS / Path(p).parts[-3] / Path(p).parts[-2]
    if not d.exists(): shutil.copytree(Path(p).parent, d)
print("runs taken over:", len(list(RUNS.glob("*/*/DONE"))))
small = dict(pretrained=False, draws_per_epoch=64, head_epochs=1, epochs=1) if SMOKE else {}

def train_all(jobs, name):
    \"\"\"Runs the jobs on all GPUs at the same time, one queue per GPU.\"\"\"
    n = max(1, N_GPU); procs, logs, t0 = [], [], time.time()
    for k in range(n):
        q = [{**j, **small} for j in jobs[k::n]]
        if not q: continue
        f = OUT / f"{name}_queue{k}.json"; f.write_text(json.dumps(q)); logs.append(OUT / f"{name}_gpu{k}.log")
        procs.append(subprocess.Popen([sys.executable, "-u", "-m", "beanpaper.appmodel2", "--jobs", str(f), "--work", str(WORK),
                                       "--out", str(RUNS), "--device", f"cuda:{k}" if N_GPU else "cpu"],
                                      stdout=open(logs[-1], "w"), stderr=subprocess.STDOUT,
                                      env={**os.environ, "PYTHONPATH": "bean-paper/src"}))
    shown = -1
    while any(p.poll() is None for p in procs):
        time.sleep(5)
        done = len(list(RUNS.glob("*/*/DONE")))
        if done != shown: shown = done; print(f"{(time.time()-t0)/60:5.0f} min | finished runs: {done} of 24", flush=True)
    if any(p.returncode for p in procs):
        for l in logs: print(f"--- {l.name} ---\\n" + "\\n".join(l.read_text().splitlines()[-60:]))
        raise RuntimeError("a training run failed; see the log above")

train_all(B.jobs(list(B.NAMES)), "loso")
loso = B.load_views(RUNS); held = loso[loso.part == "held_out"]
choice = B.choose(loso); (OUT / "choice.json").write_text(json.dumps(choice, indent=1))
print("Outside photos of the set that was left out, as the app sees them (%). Every set counts once.")
display(pd.DataFrame(choice["scores"]).T)
print("Model for the app:", choice["app_model"])"""),
md("The same per outside set, without the close-up step (`raw`), and with the crop named by the user."),
code("""rows = []
for x, s in choice["scores"].items():
    if not s.get("limit"): continue
    for (view, h), g in held[held.variant == x].groupby(["view", "run_set"]):
        for named in (False, True):
            a = B.answers(g, s["limit"], named)
            rows.append({"variant": x, "limit": s["limit"], "view": view, "set": h, "crop_named": named, **a[["right", "wrong", "no_name"]].mean()})
per_set = pd.DataFrame(rows); per_set.to_csv(OUT / "outside_answers.csv", index=False)
display(per_set.pivot_table(index=["variant", "view", "crop_named"], columns="set", values=["right", "wrong"]).mul(100).round(1))"""),
md("## 3 · Final training on all three outside sets, then the locked set\n\nThe locked set is for the report. It does not change the choice above."),
code("""finalists = ["present"] + ([choice["best_new"]] if choice["best_new"] else [])
train_all(B.jobs(finalists, final=True), "final")
fin = B.load_views(RUNS, final=True); rows = []
for (x, seed, view, part), g in fin.groupby(["variant", "seed", "view", "part"]):
    for named in (False, True):
        a = B.answers(g, choice["scores"][x]["limit"], named)
        rows.append({"variant": x, "seed": seed, "view": view, "photos": "Sirajganj (locked)" if part == "held_out" else "our test split",
                     "crop_named": named, "first_guess_right": (g.pred == g.label).mean(), **a[["right", "wrong", "no_name"]].mean()})
final = pd.DataFrame(rows); final.to_csv(OUT / "final_scores.csv", index=False)
display(final[final.view == "close"].groupby(["photos", "variant", "crop_named"])[["first_guess_right", "right", "wrong", "no_name"]].mean().mul(100).round(1))"""),
code("""PACK = W / "zip_v2"; shutil.rmtree(PACK, ignore_errors=True)
shutil.copytree(OUT, PACK / "app_model_v2", ignore=shutil.ignore_patterns("*.pt", "features.npy"))
if choice["app_model"] != "present":                             # the app needs one checkpoint, seed 42
    d = next((RUNS / choice["app_model"]).glob("final__*seed42"))
    shutil.copy(d / "best.pt", PACK / "app_model_v2" / "best.pt"); shutil.copy(d / "features.npy", PACK / "app_model_v2" / "features.npy")
shutil.make_archive(str(W / "app_model_v2"), "zip", PACK); shutil.rmtree(PACK)
if not SMOKE: shutil.rmtree(WORK, ignore_errors=True)
print("App model:", choice["app_model"], "| download: app_model_v2.zip", f"({(W / 'app_model_v2.zip').stat().st_size/1e6:.0f} MB)")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                                "language_info": {"name": "python"}})
for i, c in enumerate(nb.cells):
    c["id"] = f"cell-{i:02d}"
out = Path(__file__).resolve().parents[1] / "notebooks" / "15_app_model_v2.ipynb"
nbf.write(nb, out)
print("wrote", out)
