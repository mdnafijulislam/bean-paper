# Leak-free test accuracy (rotated, flipped and rescaled copies)

Source: audit notebook 01, run of 23 Dec 2026 (PR 37), on the frozen split that every model was trained on. The split is unchanged: all 4,122 `split` values match the earlier manifest. The manifest gains two columns:
- `copy_group`: frame-level groups plus invariant copies within 4 bits (`rotdup.MAX_D`).
- `leak_free_test`: a test image whose copy group has no train or val member.

## Test subsets
- **full**: all 590 test images.
- **leak_free**: 499 images with no copy in train or val (copies counted transitively through the copy group).
- **dino_strict**: 344 images. This subset also drops any leak-free test image whose nearest train image (DINOv2 ViT-S/14 on the aligned object, averaged over 4 flips) is at least as similar as the least similar *known* copy of that class in val. This is very conservative. It also removes look-alike objects that are not copies: it drops 48 of 61 Bacterial_Pathogen images, although that class has almost no copies.

Accuracy in % on the saved test predictions, mean of 3 seeds:

| model | full | leak_free | dino_strict | leak_free_noBP |
|---|---|---|---|---|
| convnext_tiny | 99.83 | 100.0 | 100.0 | 100.0 |
| custom_cnn | 99.89 | 100.0 | 100.0 | 100.0 |
| dinov2_small | 99.55 | 99.47 | 99.22 | 99.39 |
| efficientnet_b0 | 99.72 | 99.73 | 99.61 | 99.7 |
| efficientnetv2_b0 | 99.89 | 99.87 | 99.81 | 99.85 |
| mobilenetv2 | 99.38 | 99.47 | 99.22 | 99.39 |
| mobilenetv3_large | 99.55 | 99.53 | 99.32 | 99.47 |
| resnet50v2 | 99.6 | 99.6 | 99.42 | 99.54 |
| swin_tiny | 99.89 | 99.93 | 99.9 | 99.92 |
| vgg16 | 100.0 | 100.0 | 100.0 | 100.0 |

Per class (pooled over 30 runs; `n_*` = images):

| label | n_full | full | n_lf | leak_free | n_strict | strict |
|---|---|---|---|---|---|---|
| Bacterial_Pathogen | 62.0 | 100.0 | 61 | 100.0 | 13 | 100.0 |
| Bean_Halo_Blight | 42.0 | 99.13 | 22 | 98.33 | 8 | 95.42 |
| Bean_Healthy | 120.0 | 99.61 | 70 | 99.33 | 45 | 98.96 |
| Bean_No_Disease | 65.0 | 99.18 | 45 | 99.7 | 9 | 98.52 |
| Bean_Yellow_Mosaic | 56.0 | 100.0 | 56 | 100.0 | 41 | 100.0 |
| Gourd_Blossom_Rot | 48.0 | 100.0 | 48 | 100.0 | 47 | 100.0 |
| Gourd_Downy_Mildew | 57.0 | 99.94 | 57 | 99.94 | 54 | 99.94 |
| Gourd_Gray_Mold | 59.0 | 99.83 | 59 | 99.83 | 56 | 99.82 |
| Gourd_Healthy | 23.0 | 99.57 | 23 | 99.57 | 22 | 99.55 |
| Gourd_Healthy_Leaf | 58.0 | 100.0 | 58 | 100.0 | 49 | 100.0 |

## Reading
- Removing the copies does not lower accuracy. Across the 10 models, leak-free accuracy is 99.47–100% against 99.38–100% on the full test set. The DINOv2-strict subset gives 99.22–100%. With Bacterial_Pathogen excluded (its label is unconfirmed), the leak-free range is 99.39–100%.
- Looser hash thresholds give the same picture: 99.45–100% at 6 bits (425 images), 99.39–100% at 8 (381) and 99.30–100% at 10 (331).
- Leak-free 5-fold CV moves by at most 0.16 pp (from `/cv_a`, `/cv_b` predictions; the numbers are in the checklist).
- Halo_Blight is the only weak spot: 98.3% on 22 leak-free images and 95.4% on 8 strict ones. These test sets are small, and the paper says so.
- **DINOv2 cannot tell copies from look-alikes in this data.** On these plain backgrounds, known copies score 0.96–1.00 and distinct leaves 0.95–0.99, so the two ranges overlap. It therefore serves as a conservative bound, not as the definition of a copy.
- **Group sheets** (`sheets/`) were checked by eye. Most copy groups are one leaf or pod in several poses. Some large groups (Healthy g00447 with 145 images, Halo_Blight g00396 with 35) chain several similar leaves. Over-merging only makes the leak-free set stricter, so per-class object counts are lower bounds.
- **Copies by class** (objects = copy groups, a lower bound):

  | Class | Objects / images |
  |---|---|
  | Halo_Blight | 51 / 231 |
  | Healthy | 324 / 991 |
  | No_Disease | 303 / 420 |
  | Bacterial_Pathogen | 396 / 414 |

  The user's own JPG classes and the gourd classes have few or none.
- Stress and background-free results on the leak-free subset are in `stress_by_variant.csv` and `bgfree_by_variant.csv`.
  - On the original images the difference is within 1 pp.
  - Variants that depend on background or class (bg_only, border_only, fg_grey, strong blur/noise) shift by up to 9 pp, because the class mix of the subset changes.
  - Report both.

Decision (user, 23 Dec): keep the trained models and report full and leak-free test results; no retraining.

## Software copies or repeat photographs? (24 Dec 2026)
`tools/check_repeat_photos.py` on the 6 exported groups (48 images, 168 pairs; `repeat_photo_check.csv`). SIFT matches on the object are fitted with a similarity (enough for a software rotation/flip/rescale) and with a homography (also perspective).
- **Controls.** Synthetic rotated/flipped/rescaled copies fit the similarity to 0.06–0.23 px, and the homography gains nothing (ratio ≥ 0.94). Photos of different objects give no match (0 of 18 pairs).
- **Leaf groups** (halo blight g00408, g00409; healthy g00463, g00472): every group is one leaf. Of 89 matched pairs, 85 need 0.24–1.44 px under a similarity (median 0.59) and fit a homography much better (median ratio 0.58). That is a change of perspective, so the camera or the leaf moved between shots. None of the pairs is mirrored. The rotations are about 0°, 90° or 175°, never a random angle. The 90° pairs also show changed lighting and shading on the veins (aligned difference image), so the leaf was turned and photographed again. Four same-pose pairs fit at control level (0.21–0.25 px). They could be repeat shots from a fixed position or re-saved images; 720 px exports cannot tell these apart.
- **Pod groups** (no disease g00780, g00808): these groups join different pods. Only 3 of 28 and 1 of 28 pairs match, and the pods differ in length, colour and stalk. Smooth pods give almost no texture to the hash. Most no-disease pairs sit at the 4-bit limit (0/2/4 bits: 1/24/114 pairs; halo blight 378/210/284; healthy 1,349/1,478/1,508).
- **Reading.** The evidence fits repeat photographs of the same leaf in other positions. It does not fit software augmentation. The paper therefore says "repeat photos of the same object", not "copies". Repeat photos leak in the same way, so the leak-free analysis stays. Over-merged pod groups make the leak-free subset stricter. The object counts, especially for no disease, are lower bounds. The 91 test images "with a repeat in train/val" are an upper bound. No retraining is needed.
