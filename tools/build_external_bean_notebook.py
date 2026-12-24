"""Builds notebooks/10_external_bean.ipynb (our checkpoints, no retraining, on public hyacinth bean leaf photos)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 10 · External test, hyacinth bean leaves: our models on other groups' public photos (Kaggle)

**No retraining.** Every trained checkpoint (10 models × 3 seeds, plus VGG16, MobileNetV3-L and the Custom CNN trained
background-free × 3 seeds) predicts on independently collected public bean leaf images of the classes that match ours:

| Our class | EWU (Rashid et al. 2024, Mendeley ykvcrjffzd, CC BY 4.0) | Sirajganj (Islam et al. 2025, Mendeley 6m8ms6ptd4, CC BY 4.0), optional |
|---|---|---|
| Bean_Healthy | Bean / Fresh Leaf (554) | Healthy Leaf (300) |
| Bean_Yellow_Mosaic | Bean / Mosaic Virus (562) | Yellow Mosaic Disease (300) |

Not used (no matching class): EWU Blight, Rust and the whole Cowpea folder; Sirajganj Leaf Spot and Pest Damage.

Two conditions: **raw** (as photographed; EWU leaves lie on black cloth) and **plant on white** (IS-Net mask,
background painted white, exactly as for the background-free models in notebook 06).

Before scoring: exact and near-duplicate check against our 4,122 images and between the two sets. Burst shots are
grouped by capture time: EWU names every file by capture time to the millisecond (bursts of about ten frames,
0.01-0.2 s apart, often zoomed or rotated); Sirajganj files ("Healthy (1).jpg") keep it in EXIF (1 s). Frames < 2 s
apart form one group, joined with the hash groups; the group-weighted accuracy (each group once) with a 95%
bootstrap CI is the main number. A leaf turned and shot again a few seconds later is not caught at 2 s, so the
same accuracy is also given with 5, 10, 20 and 60 s windows (`gap_sensitivity.csv`), next to the gap distribution
(`time_gaps.csv`).

**Setup on Kaggle**
1. Kaggle → **Datasets → New Dataset**: upload the zipped **Bean** folder of the EWU download as `ewu-bean-leaf`
   (the name must contain **ewu**). Optional: the Sirajganj zip as `sirajganj-bean-leaf` (name must contain **sirajganj**).
2. **File → Import Notebook → GitHub**: `mdnafijulislam/bean-paper`, `notebooks/10_external_bean.ipynb`.
3. Settings: **GPU T4 x2**, **Internet → On** (installs onnxruntime, downloads the IS-Net mask model).
4. **Add Input**: Your Work → Notebooks: **data audit**, **model training**, **background-free (06)**;
   Your Work → Datasets: **bean-ckpt-v2**, **bean-ckpt-v3**, **ewu-bean-leaf** (and **sirajganj-bean-leaf** if uploaded).
5. **Save Version → Save & Run All**. About 45-60 minutes. Output: `external_bean_outputs.zip`."""),
code("""import os, sys, subprocess, glob, time, json, shutil
from pathlib import Path
REPO = "https://github.com/mdnafijulislam/bean-paper.git"
if not os.path.exists("bean-paper"):
    subprocess.run(["git", "clone", "--depth", "1", REPO], check=True)
sys.path.insert(0, "bean-paper/src")
from beanpaper import pipsafe
pipsafe.install("onnxruntime")   # --no-deps install; numpy/scipy/pandas/sklearn/torch are never touched
import torch, pandas as pd, numpy as np
from IPython.display import Image as IPImage
from beanpaper import external as X
from beanpaper.config import CLASSES
from beanpaper.data import load_manifest
BEAN_SETS = ["ewu2024", "sirajganj2025"]
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
W = Path("/kaggle/working"); OUT = W / "external_bean"; STD = W / "bean_std"; WHITE = W / "bean_white"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200)"""),
md("## 1 · Find the label-matched images and check the counts"),
code("""files = X.find_images("/kaggle/input")
files = files[files.set.isin(BEAN_SETS)].reset_index(drop=True)
folders = pd.Series(sorted({str(Path(p).parent) for p in glob.glob("/kaggle/input/*/**/*.*", recursive=True)
                            if Path(p).suffix.lower() in {".jpg", ".jpeg", ".png"}}))
folders.to_csv(OUT / "input_folders.csv", index=False)   # lets the folder layout be checked afterwards
assert len(files), "no EWU/Sirajganj images found: add ewu-bean-leaf (and sirajganj-bean-leaf) as inputs"
cnt = X.check_counts(files); display(cnt); cnt.to_csv(OUT / "external_counts.csv", index=False)
if not cnt.ok.all():
    print("WARNING: counts differ from the dataset descriptions; results are still produced. Folders (first 60):")
    for d in folders[~folders.str.contains("/clean/|nobg|runs", regex=True)][:60]: print(" ", d)
print("sets found:", sorted(files.set.unique()))
ext = X.unique(files)"""),
md("## 2 · Same standardisation as our images; duplicate check; bursts"),
code("""ext = X.standardize(ext, STD)
man = sorted(glob.glob("/kaggle/input/**/audit/split_manifest.csv", recursive=True))
assert man, "Add the data audit notebook output as an input"
ours = load_manifest(man[0]); OUR_ROOT = Path(man[0]).parents[1] / "clean"
across, ext = X.overlap(ext, STD, ours, OUR_ROOT)
across.to_csv(OUT / "near_duplicates_across_datasets.csv", index=False)
display(across.groupby(["src_a", "src_b"]).size().rename("pairs").to_frame() if len(across) else "no near duplicates across datasets")
groups = ext.groupby(["set", "label"]).agg(images=("image_id", "size"), bursts=("burst", "nunique"), groups=("group", "nunique"))
groups.to_csv(OUT / "groups.csv"); display(groups)
gaps = X.time_gaps(ext); gaps.to_csv(OUT / "time_gaps.csv", index=False); display(gaps)
ext.drop(columns=["path"]).to_csv(OUT / "external_images.csv", index=False)
leak = set(across.a) | set(across.b)
ext = ext[~ext.image_id.isin(leak)].reset_index(drop=True)   # anything that matches another dataset is not external
print("images scored:", len(ext))"""),
md("## 3 · Plant-on-white copies (IS-Net mask, as in notebook 06)"),
code("""t0 = time.time()
white, dropped = X.plant_on_white(ext, STD, WHITE, W / "bean_masks")
print(f"masks in {(time.time()-t0)/60:.1f} min | kept {len(white)} | mask < 2% of the frame: {len(dropped)}")
dropped.drop(columns=["path"]).to_csv(OUT / "mask_dropped.csv", index=False)
white[["image_id", "set", "label", "fg_frac"]].to_csv(OUT / "mask_area.csv", index=False)
X.group_sheet(ext, STD, WHITE, OUT / "group_sheet.png")
display(IPImage(str(OUT / "group_sheet.png")))"""),
md("## 4 · Predict with every checkpoint, both conditions"),
code("""RUNS = X.runs("/kaggle/input")
need = [(m, t, s) for s in X.SEEDS for m, t in
        [(m, "original") for m in X.ZOO] + [(m, "background-free") for m in ["vgg16", "mobilenetv3_large", "custom_cnn"]]]
missing = [k for k in need if k not in RUNS]
print(len(RUNS), "checkpoints; missing:", missing)
assert not missing, "add model training, background-free (06), bean-ckpt-v2 and bean-ckpt-v3 as inputs"
CONDS = {"raw": (ext, STD), "plant_on_white": (white, WHITE)}
res, preds = [], []
for key in need:
    t0 = time.time()
    for cond, (df, root) in CONDS.items():
        probs = X.predict(RUNS[key], df, root, DEVICE)
        for r in X.score(df, probs):
            res.append({"condition": cond, "model": key[0], "training": key[1], "seed": key[2], **r})
        preds.append(pd.DataFrame({"condition": cond, "image_id": df.image_id, "model": key[0], "training": key[1],
                                   "seed": key[2], "pred": [CLASSES[i] for i in probs.argmax(1)], "conf": probs.max(1)}))
    last = res[-2 * df.set.nunique():]
    print(f"{key[0]:18s} {key[1]:16s} seed {key[2]:4d}",
          *[f"{r['condition']}/{r['set']}: {100*r['accuracy_group_weighted']:.1f}%" for r in last], f"({time.time()-t0:.0f}s)")
res = pd.DataFrame(res); preds = pd.concat(preds, ignore_index=True)
res.to_csv(OUT / "external_runs.csv", index=False); preds.to_csv(OUT / "external_predictions.csv", index=False)
sens = X.gap_sensitivity(ext, preds); sens.to_csv(OUT / "gap_sensitivity.csv", index=False)
display(sens.groupby(["condition", "set", "training", "gap_s"])[["groups", "accuracy_group_weighted"]].mean().round(3))"""),
md("## 5 · Results"),
code("""summ = X.summarise(res); summ.to_csv(OUT / "external_summary.csv"); display(summ)
for cond in CONDS:
    p = preds[preds.condition == cond]
    conf = X.confusion(ext, p); conf.to_csv(OUT / f"external_where_predictions_go_{cond}.csv")
    print(cond); display(conf)
shutil.make_archive(str(W / "external_bean_outputs"), "zip", OUT)
print("done")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "10_external_bean.ipynb"
nbf.write(nb, out)
print("wrote", out)
