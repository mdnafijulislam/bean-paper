"""Builds notebooks/12_rotation_duplicates.ipynb (rotation/flip/scale-invariant duplicate audit, CPU only)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 12 · Rotation-, flip- and scale-invariant duplicate audit (Kaggle, CPU is enough)

The main audit compares whole frames, so a copy of the same pod or leaf that was **rotated, flipped or rescaled**
(offline augmentation) is not caught. Bacterial_Pathogen files 1-30 are about five pods repeated at many angles,
yet the audit put all 414 images in separate groups. This notebook aligns every object (IS-Net mask, PCA major
axis vertical, cropped), hashes it in 4 flips, and lists within-class pairs that are the same object.

No GPU and no retraining: the output is used offline with the saved test predictions to report a leak-free test
accuracy.

**Setup on Kaggle**
1. **File → Import Notebook → GitHub**: `mdnafijulislam/bean-paper`, `notebooks/12_rotation_duplicates.ipynb`.
2. Settings: Accelerator **None** (CPU), **Internet → On**.
3. **Add Input**: Your Work → Notebooks: **data audit**, **background-free (06)** (for its plant masks).
4. **Save Version → Save & Run All**. About 10-15 minutes. Output: `rotdup_outputs.zip`."""),
code("""import os, sys, subprocess, glob, shutil, time
from pathlib import Path
REPO = "https://github.com/mdnafijulislam/bean-paper.git"
if not os.path.exists("bean-paper"):
    subprocess.run(["git", "clone", "--depth", "1", REPO], check=True)
sys.path.insert(0, "bean-paper/src")
import pandas as pd
from IPython.display import Image as IPImage
from beanpaper import rotdup as R
from beanpaper.data import load_manifest
W = Path("/kaggle/working"); OUT = W / "rotdup"; OUT.mkdir(parents=True, exist_ok=True)
man = sorted(glob.glob("/kaggle/input/**/audit/split_manifest.csv", recursive=True))
assert man, "Add the data audit notebook output as an input"
manifest = load_manifest(man[0]); ROOT = Path(man[0]).parents[1] / "clean"
masks = sorted(glob.glob("/kaggle/input/**/nobg/masks", recursive=True))
MASKS = Path(masks[0]) if masks else None
print(len(manifest), "images; masks:", MASKS)"""),
code("""t0 = time.time()
h = R.hashes(manifest, ROOT, MASKS)
h.to_csv(OUT / "invariant_hashes.csv", index=False)
p = R.pairs(h); p.to_csv(OUT / "invariant_pairs.csv", index=False)
print(f"{len(p)} pairs in {(time.time()-t0)/60:.1f} min"); display(p["dist"].value_counts().sort_index())
lt = R.leak_table(h, p); lt.to_csv(OUT / "leak_table.csv", index=False)
display(lt.pivot(index="label", columns="threshold", values=["invariant_groups", "test_with_twin_in_train_or_val"]))
for t in R.THRESHOLDS:
    R.groups(h, p, t).rename("group").to_csv(OUT / f"invariant_groups_d{t}.csv", index_label="image_id")
R.pair_sheet(p, manifest, ROOT, OUT / "pair_sheet.png")
display(IPImage(str(OUT / "pair_sheet.png")))
shutil.make_archive(str(W / "rotdup_outputs"), "zip", OUT)
print("done")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "12_rotation_duplicates.ipynb"
nbf.write(nb, out)
print("wrote", out)
