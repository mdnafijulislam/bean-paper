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

Plant area differs between models because each model's eval crop differs (crop_pct). Source: `gradcam_ratio.csv`.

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
