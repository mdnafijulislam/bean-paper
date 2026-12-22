# Public benchmark: iBean (notebook 04)

iBean (Makerere AI Lab, Uganda): 1,295 field photos of **common bean** (*Phaseolus vulgaris*) leaves, 3 classes, MIT licence. Downloaded from Hugging Face `AI-Lab-Makerere/beans`; the SHA-256 of each file is in `ibean_files.json`. Our crop is shim (*Lablab purpureus*), a different species, so this benchmark tests the **training recipe**, not our trained models. All 10 models use the main experiments' settings (no tuning on iBean), with seeds 42, 123 and 2025.

## Duplicate audit of iBean
Our audit (exact MD5, plus pHash/dHash/colour near duplicates) found **no exact and no near duplicates** in iBean. That means 0 of the 128 official test images and 0 of the 133 validation images have a near duplicate in the training split (`official_split_leakage.csv`). The official split does not leak. The grouped 70/15/15 re-split therefore has single-image groups, so it acts as a second random split with a larger test set (195 images).

## Test accuracy, mean ± SD over 3 seeds (%) (`benchmark_summary.csv`)

| Model | Official split (test n = 128) | Grouped re-split (test n = 195) |
|---|---|---|
| ConvNeXt-T | 96.88 ± 0.78 | 97.44 ± 0.00 |
| Swin-T | 95.83 ± 1.19 | 96.75 ± 0.30 |
| ResNet50V2 | 95.57 ± 1.19 | 95.38 ± 0.51 |
| VGG16 | 95.05 ± 0.90 | 97.44 ± 0.89 |
| EfficientNetV2-B0 | 94.79 ± 1.19 | 93.50 ± 1.94 |
| Custom CNN | 92.71 ± 1.19 | 90.43 ± 1.48 |
| MobileNetV3-L | 91.93 ± 2.74 | 89.40 ± 3.00 |
| DINOv2 ViT-S/14 | 90.62 ± 0.78 | 90.77 ± 0.89 |
| EfficientNet-B0 | 89.32 ± 2.51 | 89.74 ± 2.71 |
| MobileNetV2 | 83.85 ± 2.51 | 86.50 ± 0.78 |

## Published iBean results on the official 128-image test set
These are as compiled in Rhee & Akinyemi, *J. Imaging* 2026, 12:468, Table 8; check each against the original paper before citing it.

| Study | Model | Test acc. (%) | Training augmentation |
|---|---|---|---|
| Elfatimi et al. 2022 | MobileNetV2 | 92.97 | none |
| Singh et al. 2023 | EfficientNetB6 | 91.74 | none |
| Sunyoto et al. 2024 | DenseNet121 | 96.90 | rotation, zoom |
| Karthik et al. 2025 | Transformer + CNN | 97.66 | 13,442 augmented training images |
| Önler 2023 | MobileNetV2 | 99.24 | heavy augmentation |
| Rhee & Akinyemi 2026 | EfficientNetB7 + LSTM | 99.22 | 40× augmented training set |

Rhee & Akinyemi also report 94.36% for their compact CNN-LSTM on their own 905/195/195 re-split, the same sizes as our grouped re-split but not the same images.

## Findings
- With no tuning for iBean, our recipe reaches **96.9%** (ConvNeXt-T) on the official test set. That is above the published no-augmentation baselines (91.7–93.0%), level with Sunyoto et al. (96.9%), and below methods that train on 10–40× offline-augmented sets (97.7–99.2%).
- The model ranking is broadly the same as on our data: ConvNeXt-T, Swin-T and ResNet50V2 are at the top. One difference: MobileNetV2 and EfficientNet-B0 are much weaker on iBean's small field set (1,034 training images).
- iBean's split is free of duplicates, so these numbers are not inflated by leakage.

## Files
`benchmark_runs.csv` (60 runs), `benchmark_summary.csv`, `manifest_official.csv`, `manifest_grouped.csv`, `near_duplicate_pairs.csv` and `exact_duplicates.csv` (both empty), `official_split_leakage.csv`, `official_leaked_vs_clean.csv` (all images are clean), `per_run/`, and the logs.
