"""Builds notebooks/07_gradcam.ipynb (GPU or CPU; no training)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 07 · Grad-CAM: where do the models look? (Kaggle)

Grad-CAM maps (predicted class, seed 42) on all 590 test photos, with their real background, for
* **all 10 models as originally trained**, and
* **VGG16, MobileNetV3-L and the Custom CNN trained background-free** (notebook 06).

CNNs: last spatial feature map. Swin-T: final 7×7 stage. DINOv2: input of the last block, class token removed,
16×16 patch tokens as a grid (standard ViT Grad-CAM). One method for all models keeps the maps comparable.

**LayerCAM** (Jiang et al., IEEE TIP 2021) from the same pass: every position weighted by its own positive gradient,
which gives sharp maps where Grad-CAM is diffuse (VGG16, EfficientNets, MobileNetV3-L).

**Score-CAM** (Wang et al., CVPR-W 2020), gradient-free: each channel of the same last-layer map masks the input and
the predicted-class probability of the masked image is that channel's weight. It shows what the output really responds
to, so it settles cases where the gradient maps are diffuse (VGG16). Run for every model.

**Faithfulness (deletion metric, Petsiuk et al., BMVC 2018):** remove the most salient 10%, 20%, … of pixels and
track the predicted-class probability; lower area = the map points at what the model really uses. The reference is
a smooth random map (7×7 noise up-sampled), which removes contiguous regions like a real map does.

*Energy on plant* = share of the positive Grad-CAM energy that lies inside the plant mask (energy-based
pointing game). Compare it with *plant area*: a map that ignored the image would score the plant's area fraction.

**Setup on Kaggle**
1. Settings: **Accelerator → GPU T4 x2** (CPU also works, slower), **Internet → On**.
2. **Add Input**:
   * **Your Work → Notebooks**: the **data audit** notebook, the **model training** notebook and the
     **background-free** notebook (06).
   * **Your Work → Datasets**: **bean-ckpt-v2** and **bean-ckpt-v3** (older training checkpoints), exactly as for notebook 05.
3. **Save Version → Save & Run All**. About 2.5-3 hours (Score-CAM needs one forward pass per channel). Output: `gradcam_outputs.zip`."""),
code("""import os, sys, subprocess, glob, time, shutil
from pathlib import Path
REPO = "https://github.com/mdnafijulislam/bean-paper.git"
if not os.path.exists("bean-paper"):
    subprocess.run(["git", "clone", "--depth", "1", REPO], check=True)
sys.path.insert(0, "bean-paper/src")
import torch, pandas as pd, numpy as np
from beanpaper import gradcam
from beanpaper.data import load_manifest, eval_transform
from beanpaper.stress import load_run
from IPython.display import Image as IPImage
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE)"""),
code("""man = sorted(glob.glob("/kaggle/input/**/audit/split_manifest.csv", recursive=True))
assert man, "Add the data audit notebook output as an input"
MANIFEST = man[0]
IMAGE_ROOT = Path(MANIFEST).parents[1] / "clean"
test = load_manifest(MANIFEST).query("split == 'test'").reset_index(drop=True)
RUNS = gradcam.find_runs("/kaggle/input", seed=42)
for k, v in sorted(RUNS.items()): print(f"{k[0]:18s} {k[1]:16s} {v}")
need = [(m, "original") for m in gradcam.MODELS] + [(m, "background-free") for m in gradcam.NOBG_MODELS]
missing = [k for k in need if k not in RUNS]
assert not missing, f"missing checkpoints {missing}: add model training, background-free (06), bean-ckpt-v2 and bean-ckpt-v3 as inputs"
md_ = sorted(glob.glob("/kaggle/input/**/nobg/masks", recursive=True))
if md_:
    MASKS = Path(md_[0])
else:                                   # fallback: make the test masks here (same segmenter as notebooks 05/06)
    from beanpaper import pipsafe, stress
    pipsafe.install("onnxruntime")
    MASKS = Path("/kaggle/working/tmp_masks"); stress.make_masks(test, IMAGE_ROOT, MASKS)
print("test images:", len(test), "| masks:", MASKS)
OUT = Path("/kaggle/working/gradcam"); OUT.mkdir(parents=True, exist_ok=True)"""),
md("## 1 · Grad-CAM, LayerCAM and Score-CAM for every test image"),
code("""tables, maps, lmaps, smaps, tfs, sizes = [], {}, {}, {}, {}, {}
for key in need:
    t0 = time.time()
    tab, mp, lmp, smp = gradcam.run(RUNS[key], test, IMAGE_ROOT, MASKS, DEVICE)
    tables.append(tab.assign(training=key[1])); maps[key] = mp; lmaps[key] = lmp; smaps[key] = smp
    _, dcfg = load_run(RUNS[key], "cpu"); tfs[key] = eval_transform(dcfg); sizes[key] = dcfg["input_size"][-1]
    print(f"{key[0]:18s} {key[1]:16s} layer {tab.layer.iloc[0]:18s} acc {(tab.pred == tab.label).mean():.4f} "
          f"| on plant: G {tab.energy_on_plant.mean():.3f}, L {tab.energy_on_plant_layercam.mean():.3f}, "
          f"S {tab.energy_on_plant_scorecam.mean():.3f} (area {tab.plant_frac.mean():.3f}) | deletion AUC "
          f"G {tab.deletion_auc_gradcam.mean():.3f} L {tab.deletion_auc_layercam.mean():.3f} "
          f"S {tab.deletion_auc_scorecam.mean():.3f} rand {tab.deletion_auc_random.mean():.3f} | {time.time()-t0:.0f}s", flush=True)
per_image = pd.concat(tables, ignore_index=True); per_image.to_csv(OUT / "gradcam_per_image.csv", index=False)"""),
md("## 2 · Summary"),
code("""from beanpaper.models import ZOO
per_image["Model"] = per_image.model.map(lambda m: ZOO[m][1])
cols = ["plant_frac", "energy_on_plant", "energy_on_plant_layercam", "energy_on_plant_scorecam",
        "deletion_auc_gradcam", "deletion_auc_layercam", "deletion_auc_scorecam", "deletion_auc_random"]
summ = per_image.groupby(["Model", "training"])[cols].agg(["mean", "std"]).round(3)
summ.to_csv(OUT / "gradcam_summary.csv"); display(summ)
cls = per_image.pivot_table(index="label", columns=["Model", "training"], values="energy_on_plant").round(2)
cls.insert(0, "plant_area", per_image.groupby("label").plant_frac.mean().round(2))
cls.to_csv(OUT / "gradcam_energy_per_class.csv"); display(cls)
lcls = per_image.pivot_table(index="label", columns=["Model", "training"], values="energy_on_plant_layercam").round(2)
lcls.insert(0, "plant_area", per_image.groupby("label").plant_frac.mean().round(2))
lcls.to_csv(OUT / "layercam_energy_per_class.csv"); display(lcls)
scls = per_image.pivot_table(index="label", columns=["Model", "training"], values="energy_on_plant_scorecam").round(2)
scls.insert(0, "plant_area", per_image.groupby("label").plant_frac.mean().round(2))
scls.to_csv(OUT / "scorecam_energy_per_class.csv"); display(scls)
ratio = []
for (mdl, tr), g in per_image.groupby(["Model", "training"]):
    ratio.append({"Model": mdl, "training": tr, "plant_area": g.plant_frac.mean(),
                  **{f"{n}_ratio_median": (g[c] / g.plant_frac).median() for n, c in
                     (("gradcam", "energy_on_plant"), ("layercam", "energy_on_plant_layercam"), ("scorecam", "energy_on_plant_scorecam"))},
                  **{f"{n}_pct_above_area": 100 * (g[c] > g.plant_frac).mean() for n, c in
                     (("gradcam", "energy_on_plant"), ("layercam", "energy_on_plant_layercam"), ("scorecam", "energy_on_plant_scorecam"))}})
ratio = pd.DataFrame(ratio).round(3); ratio.to_csv(OUT / "energy_ratio.csv", index=False); display(ratio)
from scipy.stats import wilcoxon
fa = []
for (mdl, tr), g in per_image.groupby(["Model", "training"]):
    fa.append({"Model": mdl, "training": tr, **{f"deletion_{m}": g[f"deletion_auc_{m}"].mean() for m in ("gradcam", "layercam", "scorecam", "random")},
               **{f"p_{m}_vs_random": wilcoxon(g[f"deletion_auc_{m}"], g.deletion_auc_random).pvalue for m in ("gradcam", "layercam", "scorecam")}})
fa = pd.DataFrame(fa).round(4); fa.to_csv(OUT / "faithfulness_deletion.csv", index=False); display(fa)"""),
md("## 3 · Figures: one test photo per class (all 10 models; then original vs background-free)"),
code("""m0 = per_image[per_image.training == "original"].groupby("image_id").plant_frac.first()
t2 = test.assign(plant_frac=test.image_id.map(m0)).dropna(subset=["plant_frac"])
pick = t2.loc[t2.groupby("label").apply(lambda g: (g.plant_frac - g.plant_frac.median()).abs().idxmin(), include_groups=False)]
orig_cols = [(m, "original") for m in gradcam.MODELS]
pair_cols = [(m, t) for m in gradcam.NOBG_MODELS for t in ("original", "background-free")]
gradcam.figure(test, IMAGE_ROOT, maps, tfs, sizes, orig_cols, OUT / "fig_gradcam_all_models", pick=pick)
gradcam.figure(test, IMAGE_ROOT, maps, tfs, sizes, pair_cols, OUT / "fig_gradcam_original_vs_nobg", pick=pick)
gradcam.figure(test, IMAGE_ROOT, lmaps, tfs, sizes, orig_cols, OUT / "fig_layercam_all_models", pick=pick)
gradcam.figure(test, IMAGE_ROOT, lmaps, tfs, sizes, pair_cols, OUT / "fig_layercam_original_vs_nobg", pick=pick)
gradcam.figure(test, IMAGE_ROOT, smaps, tfs, sizes, orig_cols, OUT / "fig_scorecam_all_models", pick=pick)
gradcam.figure(test, IMAGE_ROOT, smaps, tfs, sizes, pair_cols, OUT / "fig_scorecam_original_vs_nobg", pick=pick)
display(IPImage(str(OUT / "fig_scorecam_all_models.png"), width=1000))
display(IPImage(str(OUT / "fig_layercam_all_models.png"), width=1000))
display(IPImage(str(OUT / "fig_gradcam_all_models.png"), width=1000))
display(IPImage(str(OUT / "fig_gradcam_original_vs_nobg.png"), width=900))"""),
md("""**Reading it**
* Energy on plant well above plant area → the model looks at the plant (and its lesions), not the background.
* Background-free models should score at least as high as the originals; a big gap means the original model
  partly used the background."""),
code("""shutil.make_archive("/kaggle/working/gradcam_outputs", "zip", OUT)
shutil.rmtree("/kaggle/working/tmp_masks", ignore_errors=True)
print("done")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "07_gradcam.ipynb"
nbf.write(nb, out)
print("wrote", out)
