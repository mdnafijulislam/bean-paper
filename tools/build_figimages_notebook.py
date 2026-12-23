"""Builds notebooks/13_figure_images.ipynb: photo panels for the paper (Kaggle, CPU, ~5 min)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 13 · Photo panels for the paper (Kaggle, CPU only)

Makes the figures that need the full-resolution photos (they are not in the repository):
* `fig_dataset_examples`: 3 photos per class (from different copy groups), with crop, plant part and source.
* `fig_copy_examples`: the 3 largest copy groups of Halo_Blight, Healthy (PNG) and No_Disease, 6 members each.

**Setup:** File → Import Notebook → GitHub `mdnafijulislam/bean-paper`, `notebooks/13_figure_images.ipynb`.
Accelerator **None**, Internet **On**. Add Input: the **dataset** (10 class folders) and **data audit** (latest run).
Save & Run All. Output: `figure_images.zip`."""),
code("""import os, sys, subprocess, glob, shutil
from pathlib import Path
if not os.path.exists("bean-paper"):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/mdnafijulislam/bean-paper.git"], check=True)
sys.path.insert(0, "bean-paper/src")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from PIL import Image, ImageOps
from beanpaper import plot_style as S
from beanpaper.config import CLASSES, PLANT_PART, CROP
try:
    from beanpaper.config import DISPLAY_NAMES
except ImportError:
    DISPLAY_NAMES = {}
S.apply()
man = sorted(glob.glob("/kaggle/input/**/audit/split_manifest.csv", recursive=True))
assert man, "add the data audit output"
M = pd.read_csv(man[0])
assert "copy_group" in M.columns, "use the audit run with copy groups (PR 37)"
def find_root(base="/kaggle/input"):
    for d in sorted(glob.glob(f"{base}/**/", recursive=True)):
        if len({Path(p).name for p in glob.glob(f"{d}*/")} & set(CLASSES)) >= 8:
            return Path(d)
ROOT = find_root(); print("data:", ROOT)
OUT = Path("/kaggle/working/figure_images"); OUT.mkdir(parents=True, exist_ok=True)
SRC = {"public_[37]": "Public (PNG)", "authors_phone": "Authors (phone)"}
def load(p, side=700):
    im = ImageOps.exif_transpose(Image.open(ROOT / p)).convert("RGB")
    im.thumbnail((side, side), Image.Resampling.LANCZOS)
    return im
def name(c):
    return DISPLAY_NAMES.get(c, c).replace("_", " ")"""),
code("""# Fig. dataset examples: 10 classes x 3 photos, each from a different copy group
rng = np.random.default_rng(7)
fig, axes = plt.subplots(3, 10, figsize=(S.DOUBLE_COL, 2.9))
for j, c in enumerate(CLASSES):
    g = M[M.label == c]
    one = g.groupby("copy_group").head(1)
    picks = one.sample(min(3, len(one)), random_state=7)
    for i in range(3):
        axes[i, j].axis("off")
    for i, r in enumerate(picks.itertuples()):
        ax = axes[i, j]; ax.axis("on")
        ax.imshow(load(r.path)); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.text(0.03, 0.03, SRC.get(r.source_guess, r.source_guess).split(" ")[0], transform=ax.transAxes,
                fontsize=4.5, color="white", bbox=dict(fc="black", alpha=0.45, lw=0, pad=1))
    n_img, n_obj = len(g), g.copy_group.nunique()
    axes[0, j].set_title(name(c).replace(" ", "\\n", 1) + f"\\n{PLANT_PART.get(c, '')}, n = {n_img}", fontsize=5)
fig.subplots_adjust(wspace=0.04, hspace=0.04, left=0.01, right=0.99, top=0.82, bottom=0.01)
S.save(fig, OUT / "fig_dataset_examples"); plt.show()"""),
code("""# Fig. copy examples: largest copy groups of the three classes with most copies
rows = [c for c in ["Bean_Halo_Blight", "Bean_Healthy", "Bean_No_Disease"] if c in set(M.label)]
fig, axes = plt.subplots(len(rows), 7, figsize=(S.DOUBLE_COL, 0.95 * len(rows) * 2.2 / 2))
for i, c in enumerate(rows):
    g = M[(M.label == c) & (M.source_guess == "public_[37]")]
    sizes = g.groupby("copy_group").size().sort_values(ascending=False)
    # a mid-sized group is more typical than the largest (which can chain look-alikes)
    gid = sizes[(sizes >= 6) & (sizes <= 15)].index[0] if ((sizes >= 6) & (sizes <= 15)).any() else sizes.index[0]
    mem = g[g.copy_group == gid].sample(min(6, sizes[gid]), random_state=1)
    axes[i, 0].text(0.5, 0.5, f"{name(c)}\\ncopy group of {sizes[gid]}\\n(split: " +
                    "/".join(sorted(mem.split.unique())) + ")", ha="center", va="center", fontsize=6)
    axes[i, 0].axis("off")
    for k, r in enumerate(mem.itertuples(), start=1):
        ax = axes[i, k]; ax.imshow(load(r.path)); ax.axis("off")
        ax.set_title(r.split, fontsize=5)
    for k in range(len(mem) + 1, 7):
        axes[i, k].axis("off")
fig.subplots_adjust(wspace=0.04, hspace=0.25, left=0.01, right=0.99, top=0.92, bottom=0.02)
S.save(fig, OUT / "fig_copy_examples"); plt.show()
shutil.make_archive("/kaggle/working/figure_images", "zip", OUT)
print("done")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "13_figure_images.ipynb"
nbf.write(nb, out)
print("wrote", out)
