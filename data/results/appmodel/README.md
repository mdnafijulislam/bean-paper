# Model of the web app (notebook 14)

Kaggle run of `notebooks/14_app_model.ipynb`, 27 Dec 2026, 30 trainings. The app model is separate from the ten models of the
paper; their results do not change. Training photos: our training split (2,916) plus 2,417 photos of three outside sets
(Hasan 2024, BG-8, EWU 2024). Sirajganj 2025 was locked: not used for training, validation or any choice.

## Choice (rule fixed before the run)

Accuracy on the outside set that was left out, every capture group counts once, mean of seeds 42 and 123, in %.

| model | trained on | BG-8 | EWU | Hasan | mean |
|---|---|---|---|---|---|
| MobileNetV3-L (old app model) | our photos only | 48.0 | 73.9 | 41.4 | 54.4 |
| MobileNetV2 | our photos only | 56.8 | 80.4 | 37.9 | 58.4 |
| ConvNeXt-T | our photos only | 53.3 | 83.1 | 38.2 | 58.2 |
| MobileNetV3-L, no background swap | ours + two outside sets | 58.1 | 56.2 | 20.1 | 44.8 |
| MobileNetV3-L | ours + two outside sets | 67.9 | 66.7 | 31.6 | 55.4 |
| MobileNetV2 | ours + two outside sets | 65.3 | 75.6 | 44.2 | 61.7 |
| **ConvNeXt-T** | ours + two outside sets | 71.7 | 75.5 | 90.3 | **79.2** |

ConvNeXt-T leads the best small model by 17.5 points (5 were required), so it is the app model.

## Final scores (three seeds; the app uses seed 42)

| model | our test (590) | locked set, groups (95% CI) | our test plants on the locked set's backgrounds |
|---|---|---|---|
| ConvNeXt-T, seed 42 | 100% | 83.7% (79.8 to 87.4) | 99.1% |
| ConvNeXt-T, seed 123 | 99.7% | 87.6% (84.1 to 91.0) | 98.1% |
| ConvNeXt-T, seed 2025 | 99.8% | 84.6% (80.8 to 88.3) | 98.9% |

## Reading

1. **The gain is on gourd leaves.** Old app model 610 of 1,724 right, new one 1,357 (`outside_old_and_new.csv`).
2. **Bean leaves did not gain.** 1,296 of 1,708 before, 1,333 now. On the locked set the new model is *worse*: 83.7% against
   90.1% for the old app model and 89.5% (three seeds) for the ConvNeXt-T trained on our photos only. Mosaic leaves of that
   set are often called healthy (55 of 300). The locked set was scored after the choice, so the choice was not changed.
3. **The small models gained little** (MobileNetV2 +3 points, MobileNetV3-L +1). Without the background swap MobileNetV3-L got worse (-10).
4. **Naming the crop helps:** 3,083 of 3,432 outside photos right (90%) instead of 2,690 (78%).
5. **Warnings:** 75% of the outside photos carry one (89% before). It covers 92% of the wrong and 71% of the right answers. Of
   the answers without a warning 93% are right (783 of 846).
6. The scores of the three training sets come from sister models that had not seen the set, not from the weights in the app.
   The Hasan set was photographed in one evening, one class after the other, so its score is less certain than its size suggests.
