"""Builds notebooks/09_external_test.ipynb (our checkpoints, no retraining, on public bottle gourd photos)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 09 · External test: our models on other groups' public photos (Kaggle)

**No retraining.** Every trained checkpoint (10 models × 3 seeds, plus VGG16, MobileNetV3-L and the Custom CNN trained
background-free × 3 seeds) predicts on independently collected public images of the classes that match ours:

| Our class | Hasan et al. 2024 (Mendeley n67gctmjyj, CC BY 4.0) | BG-8 (Mendeley hvz9xh7c9t, CC BY 4.0) |
|---|---|---|
| Gourd_Downy_Mildew | Bottle gourd / Downey mildew (684) | Downy Mildew (286) |
| Gourd_Healthy_Leaf | Bottle gourd / Fresh leaf (518) | Healthy (260) |

Optional: iBean healthy leaves → Bean_Healthy (only reported if our beans are the same species).

Before scoring: exact and near-duplicate check against our 4,122 images and between the external sets; burst shots
inside a set are grouped (group-weighted accuracy with 95% bootstrap CI).

**Setup on Kaggle**
1. Download from Mendeley in your browser (**Download All**):
   * https://data.mendeley.com/datasets/n67gctmjyj/3 (Plant Leaf Freshness and Disease Detection Dataset From Bangladesh)
   * https://data.mendeley.com/datasets/hvz9xh7c9t/3 (BG-8 bottle gourd leaf dataset)
2. Kaggle → **Datasets → New Dataset**: upload each zip as it is (Kaggle unzips). Names: `plant-leaf-freshness-bd` and
   `bg8-bottle-gourd` (the BG-8 name must contain the word **gourd**).
3. **File → Import Notebook → GitHub**: `mdnafijulislam/bean-paper`, `notebooks/09_external_test.ipynb`.
4. Settings: **GPU T4 x2**, **Internet → On**.
5. **Add Input**: Your Work → Notebooks: **data audit**, **model training**, **background-free (06)**;
   Your Work → Datasets: **bean-ckpt-v2**, **bean-ckpt-v3**, **plant-leaf-freshness-bd**, **bg8-bottle-gourd**.
6. **Save Version → Save & Run All**. About 30-45 minutes. Output: `external_outputs.zip`."""),
code("""import os, sys, subprocess, glob, time, json, shutil
from pathlib import Path
REPO = "https://github.com/mdnafijulislam/bean-paper.git"
if not os.path.exists("bean-paper"):
    subprocess.run(["git", "clone", "--depth", "1", REPO], check=True)
sys.path.insert(0, "bean-paper/src")
import torch, pandas as pd, numpy as np
from beanpaper import external as X
from beanpaper.config import CLASSES
from beanpaper.data import load_manifest
INCLUDE_IBEAN = True          # bean healthy leaves from iBean (reported only if the species matches)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
W = Path("/kaggle/working"); OUT = W / "external"; STD = W / "ext_std"; OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200)"""),
md("## 1 · Find the label-matched images and check the counts"),
code("""files = X.find_images("/kaggle/input")
if INCLUDE_IBEAN:
    files = pd.concat([files, X.ibean_healthy(W / "ibean")], ignore_index=True)
cnt = X.check_counts(files); display(cnt); cnt.to_csv(OUT / "external_counts.csv", index=False)
folders = pd.Series(sorted({str(Path(p).parent) for p in glob.glob("/kaggle/input/*/**/*.*", recursive=True)
                            if Path(p).suffix.lower() in {".jpg", ".jpeg", ".png"}}))
folders.to_csv(OUT / "input_folders.csv", index=False)   # lets the folder layout be checked afterwards
assert len(files), "no external images found: add both uploaded datasets as inputs"
if not cnt.ok.all():
    print("WARNING: counts differ from the dataset descriptions; results are still produced. Folders (first 60):")
    for d in folders[~folders.str.contains("/clean/|nobg|runs", regex=True)][:60]: print(" ", d)
ext = X.unique(files)"""),
md("## 2 · Same standardisation as our images; duplicate check against our data and between sets"),
code("""ext = X.standardize(ext, STD)
man = sorted(glob.glob("/kaggle/input/**/audit/split_manifest.csv", recursive=True))
assert man, "Add the data audit notebook output as an input"
ours = load_manifest(man[0]); OUR_ROOT = Path(man[0]).parents[1] / "clean"
across, ext = X.overlap(ext, STD, ours, OUR_ROOT)
across.to_csv(OUT / "near_duplicates_across_datasets.csv", index=False)
display(across.groupby(["src_a", "src_b"]).size().rename("pairs").to_frame() if len(across) else "no near duplicates across datasets")
ext.drop(columns=["path"]).to_csv(OUT / "external_images.csv", index=False)
display(ext.groupby(["set", "label"]).agg(images=("image_id", "size"), groups=("group", "nunique")))
leak = set(across.a) | set(across.b)
ext = ext[~ext.image_id.isin(leak)].reset_index(drop=True)   # anything that matches another dataset is not external
print("images scored:", len(ext))"""),
md("## 3 · Predict with every checkpoint"),
code("""RUNS = X.runs("/kaggle/input")
need = [(m, t, s) for s in X.SEEDS for m, t in
        [(m, "original") for m in X.ZOO] + [(m, "background-free") for m in ["vgg16", "mobilenetv3_large", "custom_cnn"]]]
missing = [k for k in need if k not in RUNS]
print(len(RUNS), "checkpoints; missing:", missing)
assert not missing, "add model training, background-free (06), bean-ckpt-v2 and bean-ckpt-v3 as inputs"
res, preds = [], []
for key in need:
    t0 = time.time()
    probs = X.predict(RUNS[key], ext, STD, DEVICE)
    for r in X.score(ext, probs):
        res.append({"model": key[0], "training": key[1], "seed": key[2], **r})
    preds.append(pd.DataFrame({"image_id": ext.image_id, "model": key[0], "training": key[1], "seed": key[2],
                               "pred": [CLASSES[i] for i in probs.argmax(1)], "conf": probs.max(1)}))
    print(f"{key[0]:18s} {key[1]:16s} seed {key[2]:4d}", *[f"{r['set']}: {100*r['accuracy']:.1f}%" for r in res[-ext.set.nunique():]], f"({time.time()-t0:.0f}s)")
res = pd.DataFrame(res); preds = pd.concat(preds, ignore_index=True)
res.to_csv(OUT / "external_runs.csv", index=False); preds.to_csv(OUT / "external_predictions.csv", index=False)"""),
md("## 4 · Results"),
code("""summ = X.summarise(res); summ.to_csv(OUT / "external_summary.csv"); display(summ)
conf = X.confusion(ext, preds); conf.to_csv(OUT / "external_where_predictions_go.csv"); display(conf)
shutil.make_archive(str(W / "external_outputs"), "zip", OUT)
print("done")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "09_external_test.ipynb"
nbf.write(nb, out)
print("wrote", out)
