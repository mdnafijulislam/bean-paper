"""Builds notebooks/13_figure_images.ipynb: exports the photos the paper figures need (Kaggle, CPU, ~5 min).

The figures themselves are composed offline by tools/make_figures.py, so this runs once.
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 13 · Export photos for the paper figures (Kaggle, CPU only)

The full-resolution photos are not in the repository. This notebook copies a small, fixed sample of them,
resized to 900 px, into `figure_photos.zip`. All figures are then drawn offline.

* `samples/<class>/`: 6 photos per class, each from a different copy group.
* `copies/<class>/<group>/`: members of 2 copy groups (rotated/flipped/rescaled copies) for the 3 classes that have most.
* `external/<set>/<class>/`: 6 photos per class of each external set that is attached (optional).

**Setup:** File → Import Notebook → GitHub `mdnafijulislam/bean-paper`, `notebooks/13_figure_images.ipynb`.
Accelerator **None**, Internet **On**. Add Input: the **dataset** (10 class folders) and **data audit** (latest run).
Optional: the four external sets used in notebooks 09 and 10 (Hasan, BG-8, EWU, Sirajganj).
Save & Run All. Output: `figure_photos.zip`."""),
code("""import os, sys, subprocess, glob, shutil
from pathlib import Path
if not os.path.exists("bean-paper"):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/mdnafijulislam/bean-paper.git"], check=True)
sys.path.insert(0, "bean-paper/src")
import pandas as pd
from PIL import Image, ImageOps
from beanpaper.config import CLASSES
man = sorted(glob.glob("/kaggle/input/**/audit/split_manifest.csv", recursive=True))
assert man, "add the data audit output"
M = pd.read_csv(man[0])
assert "copy_group" in M.columns, "use the audit run with copy groups (PR 37)"
def find_root(base="/kaggle/input"):
    for d in sorted(glob.glob(f"{base}/**/", recursive=True)):
        if len({Path(p).name for p in glob.glob(f"{d}*/")} & set(CLASSES)) >= 8:
            return Path(d)
ROOT = find_root(); print("data:", ROOT)
WORK = Path("/kaggle/working")
OUT = WORK / "figure_photos"
shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir(parents=True)
def save(src, dst, side=900):
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    im.thumbnail((side, side), Image.Resampling.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, "JPEG", quality=92)
rows = []"""),
code("""# 6 photos per class, each from a different copy group (fixed seed)
for c in CLASSES:
    one = M[M.label == c].groupby("copy_group").head(1)
    for k, r in enumerate(one.sample(min(6, len(one)), random_state=7).itertuples()):
        dst = OUT / "samples" / c / f"{k}_{r.split}_{r.source_guess}.jpg"
        save(ROOT / r.path, dst); rows.append({"kind": "sample", "label": c, "file": str(dst.relative_to(OUT)), "image_id": r.image_id})
# copy groups: 2 mid-sized groups per class, up to 8 members each
for c in ["Bean_Halo_Blight", "Bean_Healthy", "Bean_No_Disease"]:
    g = M[(M.label == c) & (M.source_guess == "public_[37]")]
    sizes = g.groupby("copy_group").size()
    mid = sizes[(sizes >= 6) & (sizes <= 15)].sort_values(ascending=False)
    for gid in (mid.index[:2] if len(mid) else sizes.sort_values(ascending=False).index[:2]):
        for k, r in enumerate(g[g.copy_group == gid].sample(min(8, sizes[gid]), random_state=1).itertuples()):
            dst = OUT / "copies" / c / str(gid) / f"{k}_{r.split}.jpg"
            save(ROOT / r.path, dst); rows.append({"kind": "copy", "label": c, "file": str(dst.relative_to(OUT)),
                                                   "image_id": r.image_id, "group": gid, "group_size": int(sizes[gid])})
print(len(rows), "photos")"""),
code("""# external sets (only those attached)
try:
    from beanpaper import external as X
    ext = X.find_images()
    for (s, c), g in ext.groupby(["set", "label"]):
        for k, r in enumerate(g.sample(min(6, len(g)), random_state=3).itertuples()):
            dst = OUT / "external" / s / c / f"{k}.jpg"
            save(r.path, dst); rows.append({"kind": "external", "set": s, "label": c, "file": str(dst.relative_to(OUT))})
    print(ext.groupby(["set", "label"]).size())
except Exception as e:
    print("external sets skipped:", type(e).__name__, e)
pd.DataFrame(rows).to_csv(OUT / "photos.csv", index=False)
shutil.make_archive(str(WORK / "figure_photos"), "zip", OUT)
print("done:", len(rows), "photos")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "13_figure_images.ipynb"
nbf.write(nb, out)
print("wrote", out)
