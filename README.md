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
