# Model of the web app, second training (notebook 15)

Kaggle run of `notebooks/15_app_model_v2.ipynb`, 29 Dec 2026, 24 trainings. Same photos as notebook 14, ConvNeXt-T in all runs.
The ten models of the paper do not change. Weights and features are not in this folder (they are too large).

## Choice (rule fixed before the run)

Photos of the outside set that was left out, mean of 3 sets x 2 seeds, in % (`choice.json`). A new model had to name at least
3 points more photos rightly with no more wrong names, and lose at most 1 point on our own validation photos.

| recipe | limit | right name | wrong name | no name | our validation photos named rightly |
|---|---|---|---|---|---|
| present (notebook 14) | 0.70 | 51.4 | 5.2 | 43.4 | 99.1 |
| new, ImageNet-1k weights | 0.77 | 61.0 | 5.2 | 33.8 | 99.4 |
| **new, ImageNet-22k weights** | 0.81 | **69.0** | 5.0 | 26.0 | 99.5 |

`new_22k` passes and is the app model (seed 42). The limit was chosen on the same photos as the scores.

## Final runs (three seeds, mean)

| model | our test split: right name | locked Sirajganj set: right / wrong / no name |
|---|---|---|
| present | 99.3 | 71.4 / 6.7 / 21.9 |
| new_22k | 99.5 | 80.8 / 7.2 / 12.1 |

## Reading

1. **All 3,432 outside photos, seed 42** (`app_answers.csv`): right names 1,958 to 2,404, wrong names 260 to 205.
2. **The gain is on EWU mosaic leaves** (right 108 to 362 of 559) and Hasan healthy leaves (368 to 489 of 517). Healthy leaves of BG-8 stay
   hard: 41 of 245 right.
3. **Downy mildew of gourd is taken for gray mold** in 127 of the 205 wrong names (104 Hasan, 23 BG-8). On Hasan downy mildew the wrong
   names rose from 37 to 104.
4. **With the crop named** the gain is small: right 2,636 to 2,671, but wrong 189 to 265.
5. **The percentage in the app** (`shown_percent.csv`): 81 to 89% was right in 449 of 597 names, 90% or more in 1,955 of 2,012.
6. The app's check for "bean or gourd at all" is not in these numbers. It refuses 40 of the 600 locked photos.
