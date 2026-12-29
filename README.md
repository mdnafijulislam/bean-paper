# Bean and gourd disease classification: rerun code

Code for the revised paper "Deep Learning-Based Automated Identification of Bean and Gourd Crop Diseases".
Everything is rebuilt from scratch: nothing from the earlier Colab notebooks is reused.

Dataset: Mendeley Data, doi:10.17632/w63d7xnrj5.1 (10 class folders, 4,155 images).

## Layout

| Path | What |
| --- | --- |
| `src/beanpaper/config.py` | Class names (as in the dataset), crop, condition, plant part |
| `src/beanpaper/audit.py` | Data audit: scan, duplicates, groups, confound tests, standardization, grouped split |
| `src/beanpaper/audit_plots.py` | Audit figures and contact sheets |
| `src/beanpaper/plot_style.py` | One figure style for the paper (Springer widths, Okabe-Ito colours, PDF + 600 dpi PNG) |
| `notebooks/01_data_audit.ipynb` | Kaggle notebook that runs the audit (built by `tools/build_audit_notebook.py`) |
| `notebooks/03_image_quality.ipynb` | Kaggle notebook (CPU, ~10 min): noise, blur and exposure of every image, per class and source (built by `tools/build_quality_notebook.py`; code in `src/beanpaper/quality.py`) |
| `notebooks/14_app_model.ipynb` | Kaggle notebook (GPU T4 x2): a separate model for the web app, trained on our photos plus three outside sets; the fourth outside set stays locked for the final score (built by `tools/build_appmodel_notebook.py`; code in `src/beanpaper/appmodel.py`). The ten models of the paper do not change |
| `notebooks/15_app_model_v2.ipynb` | Kaggle notebook (GPU T4 x2): trains the web app's model again for photos of other teams and compares it with the present one by a rule fixed in advance (built by `tools/build_appmodel2_notebook.py`; code in `src/beanpaper/appmodel2.py`). The ten models of the paper do not change |
| `tools/` | Notebook builders |

## Step 1: data audit on Kaggle

1. Upload the 10 class folders as a Kaggle Dataset (or add the Mendeley zip).
2. New notebook → File → Import notebook → `notebooks/01_data_audit.ipynb`.
3. Add the dataset as input, turn **Internet on**, CPU is enough. Run all.
4. Download `audit_outputs.zip` from the Output tab. Commit `split_manifest.csv` and
   `audit_report.json` into `data/` in this repo. The manifest is frozen after that;
   every training run reads it.
5. Save the `clean/` folder (standardized images) as a new Kaggle Dataset for training.

What the audit checks:

* Unreadable or non-image files.
* Exact duplicates (MD5) and near duplicates (pHash ≤ 8 and dHash ≤ 10), within and across classes.
  Look at `near_duplicate_pairs.png` and `borderline_pairs.png` to confirm the thresholds.
* Burst shots (phone files named `IMG_YYYYMMDD_HHMMSS`, ≤ 10 s apart in one class).
* Groups = duplicates + near duplicates + bursts. A group never crosses train/val/test.
* Source of every file from the file itself (public dataset PNG vs authors' phone JPG), and which classes mix sources.
* Confound test: can a simple classifier guess the class from file metadata only, or from the image border (background) only? Run on the original files and again after standardization.
* Standardization: EXIF rotation applied, alpha on white, all portrait, short side 768 px,
  4:5 centre crop, JPEG q95 4:4:4, no EXIF. Removes format, resolution and orientation as cues.
* Grouped stratified 70/15/15 split (20 folds: 3 test, 3 val, 14 train), seed 42.

Local run: put the class folders in `data/raw/` and execute the notebook from the repo root.

## Step 2: train and evaluate all models on Kaggle GPU

Notebook: `notebooks/02_train_models.ipynb` (built by `tools/build_train_notebook.py`).

1. Import the notebook in Kaggle. **Session options → Accelerator: GPU T4 x2**, **Internet: On**.
2. **Add Input → Your Work →** the output of the audit notebook (`audit/split_manifest.csv` + `clean/`).
3. First time: set `SMOKE = True` and run (about 5 minutes) to check the setup. Then `SMOKE = False`.
4. Set `MODELS` and **Save Version → Save & Run All**. The list is split over the two GPUs.
5. Split the 10 models over two sessions; add the first session's output as input to the second and its finished runs are reused.

One recipe for every model (`src/beanpaper/train.py`, `models.py`, `data.py`):

| Item | Setting |
| --- | --- |
| Backbones | timm, ImageNet-1k weights (DINOv2 = self-supervised comparison) |
| Head | backbone's own pooling → Dropout 0.3 → Linear(10) |
| Input | 224 px; mean, std, interpolation and crop_pct read from each model's config |
| Train augmentation | RandomResizedCrop (0.7-1.0), h/v flip, rotation ±20°, colour jitter |
| Loss | cross-entropy, balanced class weights (train split), label smoothing 0.1 |
| Stage 1 | backbone frozen (BN fixed), head only, AdamW 1e-3, 5 epochs → "before fine-tuning" snapshot on test |
| Stage 2 | all layers, AdamW, backbone LR from {1e-5, 3e-5, 1e-4} chosen on val, head LR ×10, cosine + 1 epoch warm-up, wd 0.05, ≤30 epochs, early stop on val macro-F1 (patience 7) |
| Custom CNN | from scratch, one stage, ≤60 epochs |
| DINOv2 | linear probe (frozen) |
| Seeds | 42, 123, 2025 |
| Selection | validation only; the test split is used once, at the end |

Aggregation (`src/beanpaper/aggregate.py`): seed mean ± sample SD, stratified bootstrap 95% CI
(2,000 resamples), exact McNemar (per seed and seed-majority) with Holm correction, paired
bootstrap CI of the macro-F1 difference, before/after fine-tuning table, compute table.
