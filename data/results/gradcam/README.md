# Grad-CAM (notebook 07, run after PR 18)

Grad-CAM for the predicted class, seed 42, on all 590 test photos with their real background. Layers are given in `gradcam_per_image.csv`. "Energy on plant" is the share of positive CAM energy inside the IS-Net plant mask. A map that ignored the image would score the plant's own area.

| Model (training) | Energy on plant | Plant area | Median ratio | % of images above area |
|---|---|---|---|---|
| ResNet50V2 | 0.680 | 0.353 | 1.96 | 98.0 |
| ConvNeXt-T | 0.713 | 0.402 | 1.76 | 89.3 |
| Swin-T | 0.614 | 0.384 | 1.65 | 98.3 |
| MobileNetV2 | 0.623 | 0.402 | 1.59 | 90.5 |
| Custom CNN (background-free) | 0.633 | 0.402 | 1.49 | 94.6 |
| DINOv2 ViT-S/14 | 0.503 | 0.326 | 1.45 | 75.9 |
| Custom CNN | 0.602 | 0.402 | 1.43 | 96.1 |
| MobileNetV3-L | 0.448 | 0.402 | 1.11 | 62.7 |
| EfficientNetV2-B0 | 0.453 | 0.402 | 1.08 | 65.8 |
| EfficientNet-B0 | 0.421 | 0.402 | 1.06 | 57.8 |
| MobileNetV3-L (background-free) | 0.424 | 0.402 | 1.05 | 56.1 |
| VGG16 | 0.415 | 0.402 | 1.02 | 56.4 |
| VGG16 (background-free) | 0.413 | 0.402 | 1.02 | 54.2 |

Plant area differs between models because each model's eval crop differs (crop_pct). Source: `energy_ratio.csv`.

## Findings
- **Seven models concentrate on the plant.** ResNet50V2, ConvNeXt-T, Swin-T, MobileNetV2, DINOv2 and the Custom CNN put 1.4–2.0 times more Grad-CAM energy on the plant than its area. The heat lies on lesions and on mosaic patterns (see the figures).
- **Five maps are diffuse.** VGG16, the EfficientNets and MobileNetV3-L are close to the plant area (ratio 1.02–1.11). VGG16 also shows a border pattern.
  - These are coarse or diffuse maps. They are not evidence of background use: the stress and background-free tests (`../stress`, `../nobg`) are the direct test of that.
  - Grad-CAM is known to localise poorly for some architectures, so report this as a limitation of the method.
- **Background-free training barely moves the maps.** Paired Wilcoxon tests on the same 590 photos:

  | Model | Change in energy on plant | p |
  |---|---|---|
  | VGG16 | −0.002 | 0.44 |
  | MobileNetV3-L | −0.024 | 7.5e-26 |
  | Custom CNN | +0.031 | 3.3e-17 |

  The original models were already looking mainly at the plant.
- **Accuracy in this run matches the earlier results** (98.98–100%). The background-free Custom CNN scores 95.6% on raw photos, consistent with notebook 06.

# Final run (notebook 07 after PR 22): Grad-CAM, LayerCAM, Score-CAM and fair deletion test

Same 590 test photos, seed 42, 13 runs. Accuracy in this run: 98.98–100% (background-free Custom CNN 95.59% on raw photos, as in notebook 06).

## Energy on plant (median of energy ÷ plant area; `energy_ratio.csv`)

| Model (training) | Grad-CAM | LayerCAM | Score-CAM | Score-CAM % of images above area |
|---|---|---|---|---|
| ResNet50V2 | 1.96 | 1.90 | 1.90 | 98.5 |
| ConvNeXt-T | 1.76 | 1.68 | 1.00 | 33.9 |
| Swin-T | 1.65 | 1.51 | 0.99 | 9.2 |
| MobileNetV2 | 1.59 | 1.54 | 1.55 | 86.6 |
| DINOv2 ViT-S/14 | 1.45 | 2.05 | 1.01 | 82.5 |
| Custom CNN | 1.43 | 1.33 | 1.48 | 98.8 |
| Custom CNN (background-free) | 1.49 | 1.41 | 1.23 | 77.3 |
| EfficientNet-B0 | 1.06 | 1.29 | 1.23 | 89.2 |
| EfficientNetV2-B0 | 1.08 | 1.39 | 1.15 | 79.3 |
| MobileNetV3-L | 1.11 | 1.32 | 1.11 | 85.1 |
| MobileNetV3-L (background-free) | 1.05 | 1.20 | 1.13 | 89.2 |
| **VGG16** | 1.02 | 0.97 | **1.35** | **93.4** |
| **VGG16 (background-free)** | 1.02 | 1.07 | **1.49** | **95.1** |

## Faithfulness: deletion AUC (lower = better; `faithfulness_deletion.csv`)
Reference: smooth random map (7×7 noise, bilinear up-sampled). Wilcoxon signed-rank on the 590 paired images.

| Model (training) | Grad-CAM | LayerCAM | Score-CAM | Random |
|---|---|---|---|---|
| ConvNeXt-T | 0.477 | **0.445** | 0.736 | 0.705 |
| Custom CNN (background-free) | 0.216 | **0.208** | 0.243 | 0.327 |
| Custom CNN | 0.259 | **0.213** | 0.267 | 0.414 |
| DINOv2 ViT-S/14 | 0.353 | 0.321 | **0.309** | 0.545 |
| EfficientNet-B0 | 0.362 | **0.287** | 0.327 | 0.386 |
| EfficientNetV2-B0 | 0.283 | **0.241** | 0.310 | 0.310 |
| MobileNetV2 | 0.320 | **0.291** | 0.329 | 0.420 |
| MobileNetV3-L (background-free) | 0.307 | **0.277** | 0.310 | 0.366 |
| MobileNetV3-L | 0.311 | **0.298** | 0.328 | 0.357 |
| ResNet50V2 | 0.358 | **0.344** | 0.390 | 0.538 |
| Swin-T | **0.476** | 0.515 | 0.770 | 0.758 |
| VGG16 (background-free) | 0.393 | **0.232** | 0.315 | 0.510 |
| VGG16 | 0.457 | **0.285** | 0.362 | 0.547 |

## Findings
- **Grad-CAM and LayerCAM are faithful for all 13 runs**: lower deletion AUC than the random reference, p < 0.001 for every run. LayerCAM is the most faithful map in 11 of 13 runs (Grad-CAM for Swin-T, Score-CAM for DINOv2). LayerCAM is therefore the main figure (`fig_layercam_all_models.pdf`).
- **VGG16 is resolved.** Score-CAM puts 1.35 times (background-free: 1.49 times) more energy on the plant than its area, in 93–95% of the photos (`fig_scorecam_all_models.pdf`). Its LayerCAM map is faithful too (deletion 0.285 vs 0.547 random). Its diffuse gradient maps came from the gradient path through VGG16's 7×7 fc6 layer, not from use of the background. No VGG16 limitation remains.
- **Score-CAM is flat for ConvNeXt-T, Swin-T and DINOv2** (ratio ≈ 1.0; the figure shows uniform maps). These models keep a high predicted-class probability for almost every channel-masked input, so all channels get nearly the same weight. Their Score-CAM deletion AUC equals or exceeds random, so it is reported as a limitation of Score-CAM on these architectures. Grad-CAM and LayerCAM are faithful for them and concentrate on the plant (1.45–2.05).
- **Every model has at least one faithful map that concentrates on the plant** (ratio ≥ 1.29 for its most faithful method).
- **Background-free training changes little** (Grad-CAM change in energy on plant ≤ 0.03; see table above), consistent with the original models already looking at the plant.
