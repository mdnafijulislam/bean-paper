# External test, bottle gourd leaves (notebook 09, no retraining)

All 39 checkpoints (10 models × 3 seeds + 3 background-free × 3 seeds) predict public bottle gourd leaf photos from
other groups. Run of 22 Dec 2026, after PRs 29 and 31 (BG-8 class codes, burst grouping, crop-known accuracy).

**Images** (`external_counts.csv`, `external_images.csv`)

| Set | Our class | Source folder | Described | Distinct files | Bursts | Groups |
|---|---|---|---|---|---|---|
| Hasan et al. 2024 (n67gctmjyj v3) | Gourd_Downy_Mildew | Bottle gourd / Downey mildew | 684 | 684 | 70 | 30 |
| Hasan et al. 2024 | Gourd_Healthy_Leaf | Bottle gourd / Fresh leaf | 518 | 517 | 53 | 42 |
| BG-8 (hvz9xh7c9t v3) | Gourd_Downy_Mildew | GDM (Train Original + Validation + Test) | 286 | 278 | – | 273 |
| BG-8 | Gourd_Healthy_Leaf | GHE (same) | 260 | 245 | – | 245 |

* "Distinct files" counts byte-identical copies once. BG-8 has 8 and 15 fewer distinct files than its description;
  BG-8 files carry no capture time (no EXIF, no time in the name), so its groups come from the hash check only.
* Hasan et al. file names carry the capture time in ms: 70 and 53 bursts of about ten frames; joined with the hash
  groups this gives 30 and 42 groups. Group-weighted accuracy (each group once) is the fair number for Hasan.
* No exact or near duplicate between any external image and our 4,122 images (`near_duplicates_across_datasets.csv`).
* iBean healthy rows (`ibean_healthy`) are computed by the notebook but **not reported**: iBean is common bean, ours is shim.

**Metrics** (mean ± SD over 3 seeds, %): `accuracy` = over all 10 classes (main number); `accuracy_group_weighted`;
`accuracy_same_crop` = argmax over the 5 gourd classes only (crop known, as Mohanty et al. 2016); `accuracy_same_part` =
argmax over the 3 gourd-leaf classes; per-class recall.

**hasan2024**

| Model | Training | accuracy | accuracy_group_weighted | accuracy_same_crop | accuracy_same_part | recall_Gourd_Downy_Mildew | recall_Gourd_Healthy_Leaf |
|---|---|---|---|---|---|---|---|
| MobileNetV3-L | background-free | 42.5 ± 0.3 | 57.6 ± 0.5 | 42.9 ± 0.2 | 43.2 ± 0.1 | 0.1 ± 0.3 | 98.6 ± 1.1 |
| DINOv2 ViT-S/14 | original | 36.4 ± 3.2 | 50.7 ± 3.9 | 36.7 ± 3.2 | 37.2 ± 2.4 | 0.0 ± 0.0 | 84.6 ± 7.5 |
| Swin-T | original | 34.4 ± 2.3 | 44.6 ± 4.2 | 39.7 ± 1.6 | 43.7 ± 2.5 | 0.0 ± 0.0 | 80.0 ± 5.4 |
| MobileNetV2 | original | 32.3 ± 9.2 | 41.6 ± 14.4 | 37.6 ± 4.6 | 47.1 ± 3.8 | 3.1 ± 3.6 | 70.9 ± 25.9 |
| ConvNeXt-T | original | 32.2 ± 8.5 | 42.0 ± 9.4 | 40.2 ± 15.7 | 41.6 ± 16.5 | 3.6 ± 3.7 | 70.1 ± 15.0 |
| Custom CNN | original | 30.8 ± 22.1 | 26.8 ± 19.6 | 30.8 ± 22.1 | 70.9 ± 0.7 | 42.0 ± 29.0 | 16.0 ± 13.0 |
| MobileNetV3-L | original | 30.2 ± 4.0 | 38.8 ± 5.2 | 39.3 ± 1.7 | 42.7 ± 0.4 | 0.6 ± 0.6 | 69.3 ± 9.8 |
| ResNet50V2 | original | 24.8 ± 9.7 | 32.3 ± 12.2 | 50.0 ± 10.9 | 63.7 ± 11.1 | 1.9 ± 0.4 | 55.1 ± 22.7 |
| EfficientNetV2-B0 | original | 24.6 ± 4.2 | 32.3 ± 6.3 | 32.6 ± 9.6 | 36.1 ± 10.6 | 0.9 ± 1.1 | 56.1 ± 8.4 |
| EfficientNet-B0 | original | 16.8 ± 15.4 | 21.0 ± 20.5 | 19.5 ± 17.5 | 25.6 ± 17.6 | 2.0 ± 1.2 | 36.2 ± 37.0 |
| VGG16 | background-free | 14.6 ± 15.6 | 20.4 ± 22.3 | 19.2 ± 19.2 | 24.3 ± 23.3 | 0.7 ± 1.2 | 33.1 ± 37.2 |
| VGG16 | original | 12.4 ± 7.6 | 17.7 ± 10.4 | 12.9 ± 7.0 | 25.7 ± 7.1 | 0.2 ± 0.2 | 28.5 ± 17.5 |
| Custom CNN | background-free | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 9.3 ± 13.7 | 0.0 ± 0.0 | 0.0 ± 0.0 |

**bg8**

| Model | Training | accuracy | accuracy_group_weighted | accuracy_same_crop | accuracy_same_part | recall_Gourd_Downy_Mildew | recall_Gourd_Healthy_Leaf |
|---|---|---|---|---|---|---|---|
| MobileNetV2 | original | 57.2 ± 2.2 | 57.3 ± 2.2 | 71.9 ± 1.6 | 74.4 ± 0.8 | 47.1 ± 2.0 | 68.7 ± 5.7 |
| ConvNeXt-T | original | 55.4 ± 3.8 | 55.2 ± 3.9 | 75.7 ± 5.0 | 83.0 ± 2.0 | 59.5 ± 6.2 | 50.9 ± 6.5 |
| EfficientNet-B0 | original | 53.6 ± 4.4 | 53.6 ± 4.4 | 69.3 ± 4.5 | 72.7 ± 3.9 | 44.8 ± 5.4 | 63.5 ± 3.5 |
| EfficientNetV2-B0 | original | 53.3 ± 3.4 | 53.2 ± 3.3 | 63.7 ± 3.1 | 65.9 ± 2.8 | 44.6 ± 1.9 | 63.1 ± 5.2 |
| ResNet50V2 | original | 51.2 ± 4.4 | 51.0 ± 4.5 | 76.4 ± 5.1 | 79.6 ± 5.0 | 54.0 ± 6.1 | 48.2 ± 9.6 |
| DINOv2 ViT-S/14 | original | 50.3 ± 1.9 | 50.4 ± 2.0 | 60.2 ± 3.3 | 60.6 ± 3.3 | 21.1 ± 4.6 | 83.4 ± 5.3 |
| MobileNetV3-L | original | 47.4 ± 1.6 | 47.2 ± 1.7 | 66.5 ± 2.7 | 71.0 ± 3.1 | 44.8 ± 4.1 | 50.2 ± 8.0 |
| MobileNetV3-L | background-free | 47.0 ± 4.3 | 46.8 ± 4.1 | 59.1 ± 6.7 | 61.4 ± 5.6 | 48.6 ± 6.9 | 45.2 ± 4.3 |
| Custom CNN | background-free | 41.0 ± 4.1 | 40.8 ± 4.0 | 56.5 ± 2.0 | 58.6 ± 0.6 | 37.6 ± 3.3 | 44.9 ± 5.0 |
| Swin-T | original | 38.7 ± 7.7 | 38.8 ± 7.7 | 73.8 ± 4.1 | 82.9 ± 0.8 | 42.6 ± 3.8 | 34.3 ± 13.0 |
| VGG16 | background-free | 35.4 ± 14.0 | 35.2 ± 13.9 | 50.5 ± 19.0 | 63.5 ± 18.7 | 51.1 ± 9.4 | 17.6 ± 19.3 |
| Custom CNN | original | 35.2 ± 1.5 | 35.4 ± 1.6 | 63.1 ± 2.9 | 69.0 ± 2.0 | 16.8 ± 1.8 | 56.2 ± 1.4 |
| VGG16 | original | 34.8 ± 3.8 | 34.5 ± 3.9 | 52.9 ± 7.0 | 76.9 ± 1.9 | 52.4 ± 1.7 | 14.8 ± 6.2 |

**Where the predictions go** (all runs, %; `external_where_predictions_go.csv`)

| Set / true class | Correct | Main wrong targets |
|---|---|---|
| Hasan / Downy Mildew | 4.2 | Bean_Halo_Blight 38.2, Gourd_Gray_Mold 29.2, Gourd_Blossom_Rot 12.2, Bean_Yellow_Mosaic 10.9 |
| Hasan / Healthy Leaf | 53.7 | Gourd_Blossom_Rot 19.3, Gourd_Gray_Mold 11.0 |
| BG-8 / Downy Mildew | 43.5 | Gourd_Gray_Mold 18.7, Bean_Halo_Blight 14.2, Bean_Yellow_Mosaic 8.9, Bean_Healthy 7.7 |
| BG-8 / Healthy Leaf | 49.3 | Bean_Healthy 39.6, Bean_Halo_Blight 6.0 |

**Reading**

* Our gourd-leaf models do not transfer: 12–43% (10 classes) on Hasan, 35–57% on BG-8, against 99%+ on our own
  test set. Knowing the crop raises BG-8 to 50–76% (many errors go to bean classes) but helps little on Hasan, where
  errors stay inside gourd (Gray Mold, Blossom Rot). Downy mildew from Hasan is almost never recognised (0–4% recall,
  except the Custom CNN).
* Training on plant-on-white images helps only MobileNetV3-L on Hasan (30.2 → 42.5%); for VGG16 and the Custom CNN
  it does not. So background is not the whole story: our gourd-leaf classes come from one source (the authors'
  phone photos, one region and a few dates), and other groups' photos differ in camera, light, crop/resizing (Hasan:
  700 × 700) and disease stage.
* This is the same pattern as Mohanty et al. 2016 (99.35% on their own test set, about 31% on outside images) and must
  be reported as a main limitation, not hidden.
