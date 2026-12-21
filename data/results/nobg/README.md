# Background-free control (notebook 06)

## Setup
- **Images.** Every image was replaced by "plant on white", using IS-Net masks. 92 images whose mask covered less than 2% of the frame were dropped (listed in `dropped_images.csv`), leaving 4,030. The test split has 578 images.
- **Models.** VGG16, MobileNetV3-L and the Custom CNN were retrained on seeds 42, 123 and 2025, each with the exact settings of its original run.

## Clean test results (plant-on-white test set, mean ± SD over 3 seeds)

| Model | Accuracy (%) | Macro-F1 (%) |
|---|---|---|
| Custom CNN | 99.42 ± 0.20 | 99.42 ± 0.26 |
| MobileNetV3-L | 99.19 ± 0.10 | 99.09 ± 0.21 |
| VGG16 | 99.13 ± 0.17 | 98.95 ± 0.18 |

**Conclusion:** the plant alone is enough for about 99% accuracy.

## Original vs background-free training
Same 590 stress-test images as notebook 05. Source: `original_vs_nobg.csv`.

| Model | Training | Original photo | Plant on white | Background only | Border only |
|---|---|---|---|---|---|
| VGG16 | original | 100.0 | 97.5 | 32.5 | 10.1 |
| VGG16 | background-free | 99.4 | 99.2 | 18.9 | 16.1 |
| MobileNetV3-L | original | 99.5 | 95.6 | 29.2 | 16.8 |
| MobileNetV3-L | background-free | 99.0 | 99.4 | 17.8 | 18.7 |
| Custom CNN | original | 99.9 | 87.6 | 33.0 | 4.0 |
| Custom CNN | background-free | 95.3 | 99.4 | 20.0 | 24.0 |

- **Raw photos still work.** VGG16 and MobileNetV3-L trained without background still score 99.0–99.4% on raw photos with their original background. The Custom CNN drops to 95.3%.
- **Background-only accuracy falls from about 30% to about 19%.**
  - The remaining accuracy is mostly a default guess: 74% of background-only images are predicted as Gourd_Healthy_Leaf, which makes that class score 87–100% on this variant.
  - Gourd_Gray_Mold and Gourd_Downy_Mildew close-ups add a little more, because their masks keep part of the leaf.
  - Every other class is at or below 11%.

## Robustness of the background-free models
- **VGG16 and MobileNetV3-L** stay at 92–99% under realistic corruptions: noise σ 20, blur 4 px, brightness ×0.4, JPEG quality 10.
- **The Custom CNN is still the weakest model:**
  - blur 4 px: 52%;
  - brightness ×0.4: 33%.
