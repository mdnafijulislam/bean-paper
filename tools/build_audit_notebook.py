"""Builds notebooks/01_data_audit.ipynb from the cells below (keeps the notebook diff-able)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 01 · Data audit (bean and gourd dataset)

Runs on Kaggle (CPU is enough, **Internet on**). Input: the dataset added as a Kaggle Dataset with the 10 class folders.

What it does, in order:
1. Scan every file: integrity, size, format, EXIF, MD5, perceptual hashes.
2. Exact and near duplicates, burst shots → **groups** that never cross train/val/test.
3. **Confound test**: can the class be guessed from file metadata or background alone?
4. **Standardize** every image (same format, size, aspect, JPEG quality, no EXIF) and repeat the confound test.
5. Grouped stratified **70/15/15 split** → `split_manifest.csv` (frozen; every training run reads it).

All outputs go to `/kaggle/working/audit/`. Download that folder and commit `split_manifest.csv` + `audit_report.json` to the repo."""),
code("""# Setup: get the project code
import os, sys, subprocess
REPO = "https://github.com/mdnafijulislam/bean-paper.git"
BRANCH = None     # None = repository default branch
if not os.path.exists("bean-paper"):
    subprocess.run(["git", "clone", "--depth", "1"] + (["-b", BRANCH] if BRANCH else []) + [REPO], check=True)
sys.path.insert(0, "bean-paper/src")
from beanpaper import audit, audit_plots
from beanpaper.config import CLASSES"""),
code("""# Paths and settings
from pathlib import Path
import glob

def find_data_root(base="/kaggle/input"):
    \"\"\"First folder that directly contains at least 8 of the 10 class folders.\"\"\"
    for d in sorted(glob.glob(f"{base}/**/", recursive=True)):
        subs = {Path(p).name for p in glob.glob(f"{d}*/")}
        if len(subs & set(CLASSES)) >= 8:
            return Path(d)
    raise FileNotFoundError("class folders not found under " + base)

DATA_ROOT = find_data_root() if os.path.exists("/kaggle/input") else Path("data/raw")
OUT = Path("/kaggle/working/audit") if os.path.exists("/kaggle/working") else Path("outputs/audit")
CLEAN = OUT.parent / "clean"          # standardized images
OUT.mkdir(parents=True, exist_ok=True)

MAX_PHASH, MAX_DHASH = 8, 10          # near-duplicate thresholds (check the pair sheet!)
BURST_SECONDS = 10                    # phone shots this close in time = one group
SEED = 42
print("data:", DATA_ROOT, "| out:", OUT)"""),
md("## 1 · Scan"),
code("""import pandas as pd
inv, arrays = audit.scan(DATA_ROOT)
bad = inv[~inv["ok"]]
print(f"files: {len(inv)} | readable images: {inv['ok'].sum()} | problems: {len(bad)}")
display(bad[["label", "filename", "error"]])
summary = (inv[inv.ok].groupby(["label", "source_guess", "ext"])
           .agg(n=("path", "size"), width=("width_raw", "median"), height=("height_raw", "median"),
                MB=("bytes", lambda s: round(s.median() / 1e6, 2)),
                first_date=("name_date", "min"), last_date=("name_date", "max"))
           .reset_index())
display(summary)"""),
code("""# Which classes mix sources? (paper Table 3 says each class has one source)
mix = inv[inv.ok].groupby("label")["source_guess"].value_counts().unstack(fill_value=0)
display(mix)
audit_plots.class_source_bar(inv[inv.ok], OUT / "fig_class_by_source")
audit_plots.size_scatter(inv, OUT / "fig_size_by_source")"""),
code("""# Phone photo dates per class (used later for a date-held-out test)
dates = inv.dropna(subset=["name_date"]).groupby(["label", "name_date"]).size().unstack(fill_value=0)
display(dates)
dates.to_csv(OUT / "phone_dates_per_class.csv")"""),
md("## 2 · Duplicates and groups"),
code("""exact = audit.exact_duplicates(inv[inv.ok])
print(f"exact duplicate sets: {len(exact)} | cross-class sets: {int(exact['cross_class'].sum()) if len(exact) else 0}")
display(exact.head(20))

pairs = audit.near_duplicate_pairs(inv, MAX_PHASH, MAX_DHASH)
nd = pairs[pairs.is_near_dup]
print(f"near-duplicate pairs: {len(nd)} | of which cross-class: {int(nd.cross_class.sum())}")
display(nd[nd.cross_class].head(20))
audit_plots.hamming_hist(pairs, MAX_PHASH, OUT / "fig_phash_distance")
audit_plots.pair_sheet(nd, inv, arrays["thumb"], OUT / "near_duplicate_pairs.png", n=60)
# Borderline pairs just above the threshold: check whether the threshold is too strict
border = pairs[(pairs.phash_d > MAX_PHASH) & (pairs.phash_d <= MAX_PHASH + 3)]
audit_plots.pair_sheet(border, inv, arrays["thumb"], OUT / "borderline_pairs.png", n=40)"""),
code("""from IPython.display import Image as IPImage
display(IPImage(str(OUT / "near_duplicate_pairs.png")))"""),
code("""inv["group"] = audit.build_groups(inv, pairs, BURST_SECONDS)
gs = inv[inv.ok].groupby("group").size()
print(f"images: {inv.ok.sum()} | groups: {len(gs)} | images in groups of 2+: {int(gs[gs > 1].sum())} "
      f"| largest group: {gs.max()}")
display(inv[inv.ok].groupby("label").agg(images=("path", "size"), groups=("group", "nunique")))"""),
md("""### Cleaning decisions
* Exact duplicates in the **same** class: keep one copy.
* Any duplicate or near duplicate **across** classes: removed from both classes and listed for a manual label check.
* Near duplicates and bursts in the same class: kept, but grouped (never split)."""),
code("""cross_ids = set()
if len(exact):
    for paths in exact.loc[exact.cross_class, "paths"]:
        cross_ids |= set(inv.loc[inv.path.isin(paths), "image_id"])
cross_ids |= set(nd.loc[nd.cross_class, "a"]) | set(nd.loc[nd.cross_class, "b"])
inv["drop_reason"] = None
inv.loc[~inv.ok, "drop_reason"] = "unreadable"
inv.loc[inv.image_id.isin(cross_ids), "drop_reason"] = "cross-class duplicate"
dup_same = inv.ok & inv.drop_reason.isna() & inv.duplicated(["label", "md5"], keep="first")
inv.loc[dup_same, "drop_reason"] = "exact duplicate (same class)"
print(inv["drop_reason"].value_counts(dropna=False))
inv.drop(columns=["phash", "dhash"]).to_csv(OUT / "inventory.csv", index=False)
pairs.to_csv(OUT / "similar_pairs.csv", index=False)"""),
md("## 3 · Confound test on the original files"),
code("""keep = inv.drop_reason.isna()
conf_orig = audit.confound_tests(inv[keep].reset_index(drop=True), arrays,
                                 inv.loc[keep, "group"].reset_index(drop=True), tag="original")
display(conf_orig)"""),
md("""Reading this table: balanced accuracy near **chance** (0.10 for 10 classes) means no shortcut.
A high value for **metadata_only** means file size/format alone identifies the class: a CNN can learn that instead of the disease."""),
md("## 4 · Standardize and test again"),
code("""kept = inv[keep].copy()
kept["clean_path"] = audit.standardize(kept, CLEAN, short_side=768, aspect=1.25, quality=95)
inv_std, arrays_std = audit.scan(CLEAN)
inv_std["image_id"] = inv_std["path"].map(lambda p: Path(p).stem)
inv_std = inv_std.drop(columns=["source_guess"]).merge(
    kept[["image_id", "source_guess", "group"]], on="image_id", how="left")
print(inv_std.groupby("source_guess")[["width_raw", "height_raw", "bytes"]].median())
conf_std = audit.confound_tests(inv_std, arrays_std, inv_std["group"], tag="standardized")
conf = pd.concat([conf_orig, conf_std], ignore_index=True)
conf.to_csv(OUT / "confound_tests.csv", index=False)
display(conf)"""),
md("""If **border_only** stays high after standardizing, the backgrounds themselves differ by class (paper, lighting, cut-out). That cannot be fixed by file processing; it becomes a reported finding and is tested later with background removal."""),
md("## 5 · Grouped split (70/15/15) → frozen manifest"),
code("""kept["split"] = audit.grouped_split(kept, seed=SEED)
manifest = kept[["image_id", "label", "crop", "condition", "plant_part", "source_guess",
                 "group", "split", "path", "clean_path", "md5", "name_date"]].copy()
manifest["path"] = manifest["path"].map(lambda p: str(Path(p).relative_to(DATA_ROOT)))
manifest["clean_path"] = manifest["clean_path"].map(lambda p: str(Path(p).relative_to(CLEAN)))
manifest.to_csv(OUT / "split_manifest.csv", index=False)
tab = audit_plots.split_bar(manifest, OUT / "fig_split")
tab["total"] = tab.sum(axis=1)
display(tab)
print((tab[["train", "val", "test"]].sum() / tab["total"].sum()).round(3))"""),
md("## 6 · Contact sheets (check labels and plant part by eye) and report"),
code("""audit_plots.class_sheets(inv[keep], arrays["thumb"], OUT / "class_sheets")
import hashlib, json
report = {
    "files_found": int(len(inv)),
    "readable": int(inv.ok.sum()),
    "dropped": inv.drop_reason.value_counts().to_dict(),
    "kept": int(keep.sum()),
    "classes_with_mixed_sources": mix[(mix > 0).sum(axis=1) > 1].index.tolist(),
    "near_duplicate_pairs": int(len(nd)),
    "groups": int(kept.group.nunique()),
    "thresholds": {"phash": MAX_PHASH, "dhash": MAX_DHASH, "burst_seconds": BURST_SECONDS},
    "split_counts": manifest.groupby(["label", "split"]).size().unstack(fill_value=0).to_dict("index"),
    "confound_tests": conf.to_dict("records"),
    "standardize": {"short_side": 768, "aspect": 1.25, "format": "JPEG q95, 4:4:4, no EXIF"},
    "manifest_md5": hashlib.md5((OUT / "split_manifest.csv").read_bytes()).hexdigest(),
}
audit.save_json(report, OUT / "audit_report.json")
print(json.dumps({k: v for k, v in report.items() if k not in ("split_counts", "confound_tests")}, indent=2, default=str))"""),
code("""# Package outputs for download (images in clean/ can be added as a new Kaggle Dataset)
import shutil
shutil.make_archive("/kaggle/working/audit_outputs" if os.path.exists("/kaggle/working") else "outputs/audit_outputs", "zip", OUT)
print("done")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "01_data_audit.ipynb"
nbf.write(nb, out)
print("wrote", out)
