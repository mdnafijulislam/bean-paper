"""Builds notebooks/03_image_quality.ipynb (keeps the notebook diff-able)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 03 · Image quality (noise, blur, exposure)

Runs on Kaggle, **CPU**, **Internet on**, about 5-10 minutes. Input: the same bean-gourd dataset as notebook 01.
Independent of the audit: nothing here changes the split or the clean images.

Why: the paper says no denoising/deblurring was applied. This notebook measures every image so that statement
is backed by numbers (per class and per source), and lists the worst images to check by eye.

Metrics (all on luminance, shorter side resized to 768 px, the same scale the clean images use):
* **Noise σ**: Immerkær (1996) fast estimator, 10th percentile over 16×16 blocks of unclipped pixels (texture and edges excluded).
* **Blur**: variance of the Laplacian over the leaf/pod (Pech-Pacheco et al. 2000). Low = blurry.
* **Exposure**: foreground brightness, contrast, % of leaf/pod pixels clipped to black or white.

Outputs: `/kaggle/working/quality/` → `quality_per_image.csv`, `quality_by_class_source.csv`,
`fig_image_quality.pdf/png`, `worst_*.png`, `quality_report.json`, zipped as `quality_outputs.zip`."""),
code("""import os, sys, subprocess
REPO = "https://github.com/mdnafijulislam/bean-paper.git"
if not os.path.exists("bean-paper"):
    subprocess.run(["git", "clone", "--depth", "1", REPO], check=True)
sys.path.insert(0, "bean-paper/src")
from beanpaper import audit, quality
from beanpaper.config import CLASSES"""),
code("""from pathlib import Path
import glob, json
import pandas as pd

def find_data_root(base="/kaggle/input"):
    for d in sorted(glob.glob(f"{base}/**/", recursive=True)):
        subs = {Path(p).name for p in glob.glob(f"{d}*/")}
        if len(subs & set(CLASSES)) >= 8:
            return Path(d)
    raise FileNotFoundError("class folders not found under " + base)

DATA_ROOT = find_data_root() if os.path.exists("/kaggle/input") else Path("data/raw")
OUT = Path("/kaggle/working/quality") if os.path.exists("/kaggle/working") else Path("outputs/quality")
OUT.mkdir(parents=True, exist_ok=True)
NOISE_MAX, BLUR_MIN, CLIP_MAX = 5.0, 100.0, 0.05   # absolute flags (0-255 scale; fractions)
print("data:", DATA_ROOT)"""),
md("## 1 · Measure every image"),
code("""files = audit.list_files(DATA_ROOT)
files = files[files["path"].str.lower().str.endswith(tuple(audit.IMAGE_EXTS))]
files["source_guess"] = files["filename"].map(
    lambda n: "authors_phone" if audit.parse_filename(n)["name_pattern"] == "IMG_date_time" else "public_[37]")
q = quality.measure_all(files["path"].tolist())
q = files.merge(q, on="path", how="left")
print(f"images: {len(q)} | measured: {int(q.ok.sum())} | failed: {int((~q.ok).sum())}")
q = quality.flag(q[q.ok], NOISE_MAX, BLUR_MIN, CLIP_MAX)
q.drop(columns=["path"]).to_csv(OUT / "quality_per_image.csv", index=False)"""),
md("## 2 · Summary per class and source (median [IQR])"),
code("""by_cs = quality.summarize(q, ["label", "source_guess"])
by_s = quality.summarize(q, ["source_guess"])
by_cs.to_csv(OUT / "quality_by_class_source.csv", index=False)
by_s.to_csv(OUT / "quality_by_source.csv", index=False)
display(by_s); display(by_cs)
flags = q.groupby("label")[["flag_noisy", "flag_blurry", "flag_exposure", "flag_outlier"]].sum().astype(int)
flags["n"] = q.groupby("label").size()
display(flags)"""),
md("## 3 · Figure and worst images (check by eye)"),
code("""quality.plot_metrics(q, OUT / "fig_image_quality", NOISE_MAX, BLUR_MIN)
quality.worst_sheet(q, "noise_sigma", OUT / "worst_noise.png")
quality.worst_sheet(q, "blur_lapvar", OUT / "worst_blur.png", ascending=True)
q2 = q.assign(clip_any=q.clip_low + q.clip_high)
quality.worst_sheet(q2, "clip_any", OUT / "worst_exposure.png")
from IPython.display import Image as IPImage
display(IPImage(str(OUT / "fig_image_quality.png"), width=900))"""),
md("""**Reading it.** σ below ~2-3 (0-255) is visually clean; σ > 5 is visible grain. A Laplacian variance below ~100
usually means motion or focus blur. If almost no image is flagged and the worst sheets look fine, the paper can say:
*"Noise (median σ = …), sharpness (median Laplacian variance = …) and exposure were measured for every image
(Supplementary Table S…); no image needed denoising, deblurring or exposure correction, so none was applied.
Robustness to added noise and blur is tested separately (Section …)."*
If a source or class is clearly noisier or blurrier than the rest, that is itself a shortcut a model can learn, and is reported."""),
code("""import numpy as np, shutil
rep = {
    "images": int(len(q)),
    "thresholds": {"noise_sigma_max": NOISE_MAX, "blur_lapvar_min": BLUR_MIN, "clip_max": CLIP_MAX},
    "median_by_source": q.groupby("source_guess")[quality.METRICS].median().round(3).to_dict("index"),
    "flagged": {k: int(q[k].sum()) for k in ["flag_noisy", "flag_blurry", "flag_exposure", "flag_outlier"]},
    "flagged_by_class": flags.to_dict("index"),
}
(OUT / "quality_report.json").write_text(json.dumps(rep, indent=2, default=str))
print(json.dumps({k: rep[k] for k in ["images", "median_by_source", "flagged"]}, indent=2))
shutil.make_archive(str(OUT.parent / "quality_outputs"), "zip", OUT)
print("done")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "03_image_quality.ipynb"
nbf.write(nb, out)
print("wrote", out)
