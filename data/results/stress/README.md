# Stress tests (notebook 05), all 30 checkpoints, 590 test images

These are the Kaggle outputs. `predictions.tar.gz` holds the per-image predictions for every run and variant. `fig_stress.*` was redrawn locally from `stress_summary.csv`, with distinct styles for all 10 models.

## Sanity check
The original variant reproduces the training-time test accuracy for every run. The largest difference is 0.34 percentage points, caused by the 320-px cache.

## Background

Mean accuracy across the 10 models:

| Variant | Accuracy |
|---|---|
| Plant only, on white | 95.6–98.0% (Custom CNN 87.6%) |
| Background only | 28.7–40.6% |
| Border only | 4.0–54.1% |

Chance is 10%.

- **Models mostly use the plant.** Removing the background costs only 2–4 points.
- **The background still carries class information.** On background only, accuracy is about 3–4 times chance. The classes that drive this are:
  - Gourd_Blossom_Rot, which has a blue backdrop (64% mean);
  - Gourd_Healthy (68%);
  - Gourd_Gray_Mold (52%; some of its masks miss part of the leaf).

  For the public images, which already have a white background, "background only" is a blank frame.
- **Border-only accuracy is highest for Swin-T, DINOv2, ConvNeXt-T and ResNet50V2** (about 48–54%). These large-receptive-field models read the photo setup.

## Robustness
- **Pretrained models are stable at realistic levels.** At noise σ ≤ 10, blur ≤ 2 px, brightness ×0.6–1.4 and JPEG q ≥ 20, the drop is under 1 point. Measured image noise is σ 0.4–1.8.
- **DINOv2 is the most robust model.** At noise σ 40 it scores 99.2%, and at blur 8 px it scores 98.2%.
- **The Custom CNN is brittle despite 99.9% clean test accuracy:**
  - brightness ×0.4: 41.6%;
  - blur 8 px: 40.0%;
  - plant on grey: 27.8%.
