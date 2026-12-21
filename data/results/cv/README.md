# Grouped 5-fold cross-validation (notebooks 08a and 08b)

All 10 models, seed 42, original training settings. All 4,122 images; the 20 group folds of the main split (StratifiedGroupKFold, seed 42) are regrouped so that no near-duplicate group crosses train, val and test. In each fold: test = 4 group folds (20%), val = the next 3 (15%), train = the rest (65%). Test sets have 795–844 images and together cover every image once.

| Model | Accuracy mean ± SD (%) | Min | Macro-F1 mean ± SD (%) | MCC mean ± SD (%) |
|---|---|---|---|---|
| ConvNeXt-T | 99.85 ± 0.13 | 99.64 | 99.82 ± 0.16 | 99.83 ± 0.15 |
| VGG16 | 99.76 ± 0.01 | 99.75 | 99.69 ± 0.14 | 99.72 ± 0.00 |
| Swin-T | 99.73 ± 0.23 | 99.40 | 99.69 ± 0.25 | 99.69 ± 0.27 |
| MobileNetV3-L | 99.71 ± 0.14 | 99.50 | 99.71 ± 0.18 | 99.67 ± 0.16 |
| ResNet50V2 | 99.66 ± 0.30 | 99.15 | 99.63 ± 0.29 | 99.61 ± 0.34 |
| EfficientNetV2-B0 | 99.66 ± 0.13 | 99.52 | 99.53 ± 0.14 | 99.61 ± 0.15 |
| EfficientNet-B0 | 99.56 ± 0.30 | 99.27 | 99.45 ± 0.33 | 99.50 ± 0.35 |
| DINOv2 ViT-S/14 | 99.21 ± 0.54 | 98.34 | 99.06 ± 0.84 | 99.10 ± 0.61 |
| MobileNetV2 | 99.20 ± 0.46 | 98.53 | 99.07 ± 0.48 | 99.08 ± 0.53 |
| Custom CNN | 98.12 ± 1.03 | 96.70 | 97.79 ± 1.35 | 97.85 ± 1.18 |

## Files
- `cv_runs.csv`: one row per model and fold (50 rows).
- `cv_summary.csv`: mean, SD and min over folds (accuracy, macro-F1, MCC).
- `cv_per_fold_accuracy.csv`: per-fold test accuracy (supplementary table).
- `per_run/fold<k>/<model>/`: test predictions, confusion matrix, per-class metrics and training history.
- `log_part_*_gpu*.log`: Kaggle training logs (part a: ConvNeXt-T, Custom CNN, DINOv2, MobileNetV2, ResNet50V2; part b: the other five).

## Findings
- Every pretrained model stays at or above 99.2% mean accuracy across folds, so the single-split results are not an artefact of one lucky split.
- The Custom CNN is the least stable (96.70–99.62%), in line with its brittleness in the stress tests.
