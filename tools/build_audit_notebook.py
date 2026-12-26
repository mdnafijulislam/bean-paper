"""Builds notebooks/01_data_audit.ipynb from the cells below (keeps the notebook diff-able)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 01 · Data audit (bean and gourd dataset)

Runs on Kaggle (CPU is enough, **Internet on**). Input: the dataset added as a Kaggle Dataset with the 10 class folders.

What it does, in order:
1. Scan every file: integrity, size, format, EXIF, MD5, perceptual hashes.
2. Exact and near duplicates, **repeat photos of the same leaf or pod in other positions** (rotated, flipped or rescaled), burst shots → **groups** that never cross train/val/test.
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
from beanpaper import audit, audit_plots, rotdup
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

MAX_PHASH, MAX_DHASH = 6, 8           # shape thresholds (grayscale hashes)
MAX_COLOUR = 10                       # colour distance (0-255); stops green vs brown pods matching
BURST_SECONDS = 3                     # phone shots this close in time (and alike) = one group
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

pairs = audit.near_duplicate_pairs(inv, arrays["thumb"], MAX_PHASH, MAX_DHASH, MAX_COLOUR)
nd = pairs[pairs.is_near_dup]
print(f"near-duplicate pairs: {len(nd)} | of which cross-class: {int(nd.cross_class.sum())}")
shape_only = pairs[(pairs.phash_d <= MAX_PHASH) & (pairs.dhash_d <= MAX_DHASH) & ~pairs.is_near_dup]
print(f"shape-alike but different colour (not duplicates): {len(shape_only)}, "
      f"cross-class: {int(shape_only.cross_class.sum())}")
display(nd[nd.cross_class].head(20))
audit_plots.hamming_hist(pairs, MAX_PHASH, OUT / "fig_phash_distance")
audit_plots.colour_hist(pairs, MAX_PHASH, MAX_COLOUR, OUT / "fig_colour_distance")
# Sheets to check by eye (p = pHash distance, c = colour distance, X = different classes)
audit_plots.pair_sheet(nd.sort_values("colour_d", ascending=False), inv, arrays["thumb"],
                       OUT / "near_duplicate_pairs.png", n=60)       # hardest accepted pairs first
audit_plots.pair_sheet(shape_only.sort_values("colour_d"), inv, arrays["thumb"],
                       OUT / "rejected_by_colour.png", n=60)         # closest rejected pairs
audit_plots.pair_sheet(nd[nd.cross_class], inv, arrays["thumb"], OUT / "cross_class_pairs.png", n=60)"""),
code("""from IPython.display import Image as IPImage
display(IPImage(str(OUT / "near_duplicate_pairs.png")))"""),
md("""### Rotated, flipped and rescaled copies
Frame hashes miss a copy of the same leaf or pod that was rotated by any angle, flipped or rescaled. Each object is cut out (border-colour mask), turned so its long axis is vertical, cropped, and hashed in 4 flips; two images of one class within `rotdup.MAX_D` bits (and similar object colour) are the same object. The sensitivity table shows groups and old-split leakage at 4/6/8/10 bits."""),
code("""ih = rotdup.hashes(inv[inv.ok], None, None, path_col="path")
ipairs = rotdup.pairs(ih, max_d=max(rotdup.THRESHOLDS))
ipairs.to_csv(OUT / "invariant_pairs.csv", index=False)
print("invariant pairs by distance:", ipairs["dist"].value_counts().sort_index().to_dict())
rotdup.pair_sheet(ipairs, inv[inv.ok], None, OUT / "invariant_pairs.png", path_col="path")
display(IPImage(str(OUT / "invariant_pairs.png")))
# Leakage in the previous split (the one all earlier models were trained on), from the repo copy
OLD = Path("bean-paper/data/audit/split_manifest.csv")
if OLD.exists():
    old = pd.read_csv(OLD)[["image_id", "split"]]
    ih_old = ih.drop(columns="split").drop_duplicates("image_id").merge(old, on="image_id", how="inner")  # byte-identical files share an id
    p_old = ipairs.drop(columns=["split_a", "split_b"]).merge(old.rename(columns={"image_id": "a", "split": "split_a"}), on="a") \
                  .merge(old.rename(columns={"image_id": "b", "split": "split_b"}), on="b")
    leak_old = rotdup.leak_table(ih_old, p_old)
    leak_old.to_csv(OUT / "old_split_invariant_leak.csv", index=False)
    display(leak_old.pivot(index="label", columns="threshold",
                           values=["invariant_groups", "test_with_twin_in_train_or_val"]))
    for t in rotdup.THRESHOLDS:
        rotdup.groups(ih_old, p_old, t).rename("group").to_csv(OUT / f"old_split_invariant_groups_d{t}.csv", index_label="image_id")"""),
code("""inv["group"] = audit.build_groups(inv, pairs, BURST_SECONDS)       # frame-level groups (as all trained models used)
inv["copy_group"] = audit.build_groups(inv, pairs, BURST_SECONDS,   # + rotated/flipped/rescaled copies
                                       extra_pairs=ipairs[ipairs["dist"] <= rotdup.MAX_D])
gs = inv[inv.ok].groupby("group").size()
print(f"images: {inv.ok.sum()} | groups: {len(gs)} | images in groups of 2+: {int(gs[gs > 1].sum())} "
      f"| largest group: {gs.max()}")
print("largest groups:", gs.sort_values().tail(5).to_dict())
if gs.max() > 0.02 * inv.ok.sum():
    print("WARNING: a group holds >2% of all images; check near_duplicate_pairs.png and the thresholds")
display(inv[inv.ok].groupby("label").agg(images=("path", "size"), groups=("group", "nunique")))"""),
md("""### Cleaning decisions
* Exact duplicates (identical bytes) in the **same** class: keep one copy.
* Exact duplicates **across** classes (same file, two labels): removed from both; listed for a label check.
* Near duplicates (shape **and** colour alike), within or across classes, and bursts: kept, but grouped, so they never sit in two splits. Cross-class ones are listed in `cross_class_pairs.png` for a label check."""),
code("""cross_ids = set()
if len(exact):
    for paths in exact.loc[exact.cross_class, "paths"]:
        cross_ids |= set(inv.loc[inv.path.isin(paths), "image_id"])
nd[nd.cross_class].to_csv(OUT / "cross_class_near_duplicates_to_check.csv", index=False)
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
code("""# RESPLIT = False keeps the frozen split that every trained model used (repo copy) and flags test images
# that have a rotated/flipped copy in train or val; True makes a new split by copy groups (needs a full retrain).
RESPLIT = False
OLD = Path("bean-paper/data/audit/split_manifest.csv")
if RESPLIT or not OLD.exists():
    kept["split"] = audit.grouped_split(kept, group_col="copy_group", seed=SEED)
else:
    old_split = pd.read_csv(OLD).set_index("image_id")["split"]
    missing = set(kept.image_id) - set(old_split.index)
    assert not missing, f"{len(missing)} images not in the frozen split"
    kept["split"] = kept["image_id"].map(old_split)
seen = set(kept.loc[kept.split != "test", "copy_group"])
kept["leak_free_test"] = (kept.split == "test") & ~kept.copy_group.isin(seen)
print("test images:", int((kept.split == "test").sum()), "| leak-free:", int(kept.leak_free_test.sum()))
display(kept[kept.split == "test"].groupby("label")["leak_free_test"].agg(["size", "sum"]))
manifest = kept[["image_id", "label", "crop", "condition", "plant_part", "source_guess",
                 "group", "copy_group", "split", "leak_free_test", "path", "clean_path", "md5", "name_date"]].copy()
manifest["path"] = manifest["path"].map(lambda p: str(Path(p).relative_to(DATA_ROOT)))
manifest["clean_path"] = manifest["clean_path"].map(lambda p: str(Path(p).relative_to(CLEAN)))
manifest.to_csv(OUT / "split_manifest.csv", index=False)
tab = audit_plots.split_bar(manifest, OUT / "fig_split")
tab["total"] = tab.sum(axis=1)
display(tab)
print((tab[["train", "val", "test"]].sum() / tab["total"].sum()).round(3))"""),
md("""### Three checks before any GPU run
1. **Distinct objects per class**: groups per class (each group = one leaf, pod or fruit, or one burst).
2. **Groups by eye**: the largest groups of every class (`group_sheets/`); each block must show one object.
3. **No copy across splits, by a second method**: DINOv2 embeddings of the aligned object (4 flips averaged), nearest train image for every val and leak-free test image; the closest pairs are shown side by side (`nearest_across_splits.png`). The hash-based groups guarantee no hash copy crosses splits; this checks what hashes could miss."""),
code("""objs = manifest.groupby("label").agg(images=("image_id", "size"), objects=("copy_group", "nunique"))
objs = objs.join(manifest.groupby(["label", "split"])["copy_group"].nunique().unstack().add_prefix("objects_"))
objs.to_csv(OUT / "groups_per_class.csv"); display(objs)
ok_inv = inv[keep].copy()
rotdup.group_sheets(ok_inv, ok_inv.set_index("image_id")["copy_group"], OUT / "group_sheets")
for f in sorted((OUT / "group_sheets").glob("*.png")):
    display(IPImage(str(f)))
# independent cross-split check
cross = ipairs[ipairs["dist"] <= rotdup.MAX_D].merge(manifest[["image_id", "split"]].rename(columns={"image_id": "a", "split": "sa"}), on="a") \
                                             .merge(manifest[["image_id", "split"]].rename(columns={"image_id": "b", "split": "sb"}), on="b")
lf = set(manifest.loc[manifest.leak_free_test, "image_id"])
bad = cross[((cross.a.isin(lf)) & (cross.sb != "test")) | ((cross.b.isin(lf)) & (cross.sa != "test"))]
assert bad.empty, "a leak-free test image has a copy in train/val"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=False)
mm = manifest.assign(path=manifest["path"].map(lambda p: str(DATA_ROOT / p)))
emb = rotdup.embed(mm)
# compare leak-free test images (and val) with train; leaked test images are left out on purpose
use = (mm.split != "test") | mm.leak_free_test
nn = rotdup.nearest_across_splits(mm[use.values], emb[use.values])
nn.to_csv(OUT / "nearest_across_splits.csv", index=False)
print(nn.groupby("label")["cosine"].describe()[["50%", "max"]])
rotdup.nearest_sheet(nn, mm, OUT / "nearest_across_splits.png", n=40)
display(IPImage(str(OUT / "nearest_across_splits.png")))"""),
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
    "invariant_copy_pairs": int((ipairs["dist"] <= rotdup.MAX_D).sum()), "invariant_max_d": rotdup.MAX_D,
    "groups": int(kept.group.nunique()),
    "cross_class_near_duplicate_pairs": int(nd.cross_class.sum()),
    "thresholds": {"phash": MAX_PHASH, "dhash": MAX_DHASH, "colour": MAX_COLOUR,
                   "burst_seconds": BURST_SECONDS},
    "largest_group": int(kept.groupby("group").size().max()),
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
