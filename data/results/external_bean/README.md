# External test, shim (bean) leaves (notebook 10, no retraining)

All 39 checkpoints predict public shim leaf photos from other groups, raw and plant-on-white (IS-Net mask, as for
the background-free models). The author identified both sources as shim (*Lablab purpureus*); neither names a
species. Run of 22 Dec 2026.

**Images** (`external_counts.csv`, `groups.csv`, `time_gaps.csv`)

| Set | Our class | Source folder | Described | Distinct files | Bursts (2 s) | Groups |
|---|---|---|---|---|---|---|
| EWU, Rashid et al. 2024 (ykvcrjffzd v1) | Bean_Healthy | Bean / Fresh Leaf | 554 | 549 | 57 | 49 |
| EWU | Bean_Yellow_Mosaic | Bean / Mosaic Virus | 562 | 559 | 62 | 49 |
| Sirajganj, Islam et al. 2025 (6m8ms6ptd4 v1) | Bean_Healthy | Healthy | 300 | 300 | 214 | 213 |
| Sirajganj | Bean_Yellow_Mosaic | Yellow Mosaic | 300 | 300 | 135 | 130 |

* EWU: capture time in the file name (ms), bursts of ~10 frames 0.01–0.2 s apart. EWU is from the same group as
  Hasan et al. (notebook 09). Leaves mostly underside, on black cloth.
* Sirajganj: capture time from EXIF (1 s). Healthy was shot on 17–18 Aug 2025 and Yellow Mosaic on 17–20 Oct 2025
  (the description says 17–18 Oct 2025). Leaves upper side on white paper, like ours.
* No exact or near duplicate with our images. Plant-on-white: masks under 2% of the frame for 46 images (EWU Healthy 3,
  EWU Mosaic 43: small leaves on black cloth), left out of that condition (`mask_dropped.csv`).
* Group sizes are sensitive to the time window on Sirajganj (343 groups at 2 s, 115 at 10 s, 21 at 60 s); the
  group-weighted accuracy, averaged over all runs, stays within 64–85% across windows (`gap_sensitivity.csv`).
* `group_sheet.jpg`: one frame per group, raw and plant-on-white. Sirajganj Yellow Mosaic leaves show pale yellow-green
  speckles and blotches on a dark green leaf: a milder, earlier-looking mosaic than ours or EWU's, but consistent
  with the label; a few leaves also have holes. Use the label as given by the source, report it separately.

**Metrics** (mean ± SD over 3 seeds, %); `accuracy_same_crop` = argmax over the 5 bean classes.

**ewu2024** (raw)

| Model | Training | accuracy | accuracy_group_weighted | accuracy_same_crop | recall_Bean_Healthy | recall_Bean_Yellow_Mosaic |
|---|---|---|---|---|---|---|
| Swin-T | original | 88.4 ± 0.5 | 90.6 ± 0.4 | 89.4 ± 0.3 | 98.2 ± 0.7 | 78.9 ± 1.2 |
| ResNet50V2 | original | 87.0 ± 4.3 | 89.8 ± 3.1 | 88.4 ± 4.0 | 98.2 ± 0.3 | 76.0 ± 8.3 |
| DINOv2 ViT-S/14 | original | 84.4 ± 3.0 | 86.1 ± 2.2 | 87.0 ± 2.2 | 95.7 ± 2.8 | 73.3 ± 8.4 |
| MobileNetV2 | original | 78.3 ± 5.9 | 81.1 ± 4.8 | 90.9 ± 3.7 | 81.8 ± 13.7 | 74.9 ± 3.6 |
| ConvNeXt-T | original | 78.0 ± 4.1 | 81.1 ± 3.6 | 88.7 ± 2.9 | 98.5 ± 0.8 | 57.9 ± 8.4 |
| EfficientNetV2-B0 | original | 69.5 ± 10.3 | 72.8 ± 10.1 | 82.0 ± 3.9 | 74.1 ± 14.3 | 64.9 ± 7.6 |
| MobileNetV3-L | original | 68.3 ± 3.5 | 71.8 ± 3.7 | 74.8 ± 2.4 | 93.1 ± 3.0 | 43.9 ± 9.2 |
| EfficientNet-B0 | original | 55.8 ± 10.9 | 58.1 ± 10.8 | 87.5 ± 1.6 | 51.1 ± 12.9 | 60.4 ± 11.9 |
| MobileNetV3-L | background-free | 45.3 ± 6.9 | 48.5 ± 7.8 | 60.6 ± 7.1 | 74.5 ± 6.3 | 16.7 ± 11.9 |
| VGG16 | original | 29.2 ± 7.4 | 28.6 ± 6.0 | 70.4 ± 3.9 | 38.1 ± 4.1 | 20.5 ± 10.7 |
| VGG16 | background-free | 24.5 ± 14.3 | 24.9 ± 15.1 | 58.8 ± 7.1 | 33.0 ± 30.8 | 16.2 ± 6.4 |
| Custom CNN | background-free | 1.0 ± 1.1 | 1.6 ± 1.6 | 44.4 ± 2.8 | 0.1 ± 0.1 | 1.8 ± 2.2 |
| Custom CNN | original | 0.0 ± 0.1 | 0.0 ± 0.1 | 16.1 ± 12.2 | 0.1 ± 0.1 | 0.0 ± 0.0 |

**ewu2024** (plant_on_white)

| Model | Training | accuracy | accuracy_group_weighted | accuracy_same_crop | recall_Bean_Healthy | recall_Bean_Yellow_Mosaic |
|---|---|---|---|---|---|---|
| ConvNeXt-T | original | 95.5 ± 1.9 | 95.7 ± 1.8 | 97.5 ± 1.1 | 99.4 ± 0.1 | 91.3 ± 4.0 |
| Swin-T | original | 91.1 ± 2.6 | 92.8 ± 2.3 | 91.7 ± 2.7 | 99.1 ± 0.5 | 82.6 ± 5.9 |
| ResNet50V2 | original | 83.6 ± 5.5 | 85.2 ± 5.7 | 86.2 ± 5.5 | 94.7 ± 1.2 | 71.8 ± 12.6 |
| VGG16 | background-free | 79.7 ± 13.1 | 82.6 ± 11.6 | 87.6 ± 2.5 | 95.2 ± 3.3 | 63.2 ± 23.6 |
| VGG16 | original | 78.8 ± 4.5 | 81.1 ± 4.6 | 80.5 ± 4.5 | 91.3 ± 2.1 | 65.5 ± 7.0 |
| DINOv2 ViT-S/14 | original | 76.5 ± 3.6 | 77.1 ± 3.3 | 78.0 ± 4.0 | 95.4 ± 0.7 | 56.5 ± 7.0 |
| MobileNetV2 | original | 74.9 ± 8.4 | 77.7 ± 7.7 | 77.7 ± 7.7 | 74.5 ± 5.0 | 75.3 ± 12.4 |
| EfficientNetV2-B0 | original | 70.9 ± 4.7 | 73.1 ± 5.3 | 75.8 ± 6.1 | 77.4 ± 2.9 | 64.1 ± 7.3 |
| EfficientNet-B0 | original | 65.1 ± 1.5 | 67.0 ± 1.6 | 74.8 ± 5.9 | 87.7 ± 7.6 | 41.3 ± 8.6 |
| MobileNetV3-L | original | 60.5 ± 4.9 | 65.8 ± 5.4 | 61.9 ± 4.2 | 68.4 ± 5.0 | 52.2 ± 10.9 |
| MobileNetV3-L | background-free | 57.4 ± 9.7 | 62.6 ± 9.3 | 64.7 ± 8.4 | 60.4 ± 5.9 | 54.2 ± 20.8 |
| Custom CNN | background-free | 26.6 ± 0.6 | 30.6 ± 1.4 | 32.2 ± 1.6 | 22.7 ± 2.2 | 30.7 ± 2.0 |
| Custom CNN | original | 22.1 ± 8.6 | 23.6 ± 10.1 | 23.9 ± 7.9 | 35.2 ± 10.1 | 8.3 ± 8.7 |

**sirajganj2025** (raw)

| Model | Training | accuracy | accuracy_group_weighted | accuracy_same_crop | recall_Bean_Healthy | recall_Bean_Yellow_Mosaic |
|---|---|---|---|---|---|---|
| Swin-T | original | 86.8 ± 0.5 | 89.7 ± 0.5 | 87.7 ± 0.3 | 100.0 ± 0.0 | 73.6 ± 1.0 |
| ConvNeXt-T | original | 86.4 ± 2.6 | 89.5 ± 1.9 | 87.4 ± 1.4 | 99.8 ± 0.2 | 73.1 ± 5.0 |
| MobileNetV3-L | original | 86.2 ± 2.8 | 88.2 ± 2.6 | 88.6 ± 3.8 | 97.0 ± 2.6 | 75.3 ± 2.9 |
| ResNet50V2 | original | 82.9 ± 8.1 | 86.3 ± 7.0 | 83.2 ± 8.3 | 97.4 ± 3.6 | 68.3 ± 13.2 |
| DINOv2 ViT-S/14 | original | 82.3 ± 7.6 | 85.3 ± 5.6 | 82.3 ± 7.7 | 96.4 ± 1.7 | 68.1 ± 15.1 |
| EfficientNet-B0 | original | 82.1 ± 3.9 | 84.3 ± 2.9 | 88.1 ± 2.6 | 95.4 ± 0.7 | 68.8 ± 8.5 |
| VGG16 | original | 77.3 ± 4.0 | 81.2 ± 4.5 | 86.3 ± 2.3 | 96.7 ± 5.5 | 58.0 ± 6.2 |
| VGG16 | background-free | 77.1 ± 2.3 | 80.6 ± 2.4 | 82.9 ± 6.0 | 94.2 ± 2.5 | 60.0 ± 2.0 |
| EfficientNetV2-B0 | original | 76.4 ± 4.5 | 80.6 ± 3.6 | 81.9 ± 6.0 | 97.4 ± 4.4 | 55.4 ± 8.2 |
| MobileNetV2 | original | 74.7 ± 4.4 | 79.2 ± 4.5 | 79.5 ± 5.7 | 95.4 ± 4.5 | 54.0 ± 5.6 |
| MobileNetV3-L | background-free | 72.8 ± 7.7 | 77.1 ± 7.0 | 77.1 ± 6.1 | 93.1 ± 2.6 | 52.6 ± 12.9 |
| Custom CNN | original | 64.2 ± 8.0 | 60.7 ± 9.0 | 69.8 ± 6.0 | 61.1 ± 12.6 | 67.2 ± 8.4 |
| Custom CNN | background-free | 55.7 ± 7.3 | 52.4 ± 6.9 | 59.7 ± 5.2 | 55.8 ± 5.7 | 55.6 ± 10.4 |

**sirajganj2025** (plant_on_white)

| Model | Training | accuracy | accuracy_group_weighted | accuracy_same_crop | recall_Bean_Healthy | recall_Bean_Yellow_Mosaic |
|---|---|---|---|---|---|---|
| Swin-T | original | 85.8 ± 0.8 | 89.0 ± 0.6 | 85.8 ± 0.8 | 99.8 ± 0.2 | 71.9 ± 1.5 |
| ConvNeXt-T | original | 81.1 ± 2.7 | 85.9 ± 1.9 | 81.1 ± 2.7 | 99.7 ± 0.0 | 62.4 ± 5.4 |
| MobileNetV3-L | background-free | 76.4 ± 5.7 | 77.4 ± 5.9 | 78.7 ± 5.2 | 84.8 ± 5.1 | 68.1 ± 6.4 |
| ResNet50V2 | original | 73.6 ± 16.3 | 76.8 ± 16.0 | 73.6 ± 16.3 | 89.0 ± 13.1 | 58.2 ± 20.1 |
| VGG16 | background-free | 71.2 ± 5.6 | 76.5 ± 4.5 | 75.7 ± 10.0 | 95.2 ± 2.5 | 47.1 ± 10.2 |
| DINOv2 ViT-S/14 | original | 67.8 ± 7.6 | 72.7 ± 6.4 | 68.0 ± 7.4 | 90.6 ± 3.0 | 45.1 ± 13.7 |
| VGG16 | original | 65.3 ± 10.9 | 71.6 ± 8.3 | 66.3 ± 11.6 | 93.1 ± 8.0 | 37.4 ± 23.2 |
| Custom CNN | background-free | 64.9 ± 4.6 | 61.1 ± 4.0 | 64.9 ± 4.6 | 60.3 ± 1.5 | 69.4 ± 7.7 |
| EfficientNetV2-B0 | original | 54.2 ± 6.1 | 64.1 ± 5.4 | 54.4 ± 5.8 | 96.3 ± 3.8 | 12.0 ± 8.4 |
| EfficientNet-B0 | original | 53.6 ± 4.1 | 61.5 ± 3.5 | 53.7 ± 4.1 | 90.2 ± 2.0 | 17.0 ± 6.8 |
| MobileNetV2 | original | 53.4 ± 8.9 | 60.5 ± 9.4 | 53.4 ± 9.0 | 86.4 ± 11.0 | 20.3 ± 9.0 |
| MobileNetV3-L | original | 48.9 ± 3.6 | 55.6 ± 5.2 | 53.0 ± 0.8 | 78.2 ± 11.2 | 19.6 ± 5.7 |
| Custom CNN | original | 36.6 ± 5.4 | 40.3 ± 7.4 | 36.6 ± 5.4 | 59.4 ± 11.5 | 13.7 ± 0.9 |

**Reading**

* Shim leaves transfer much better than gourd leaves. EWU raw: best Swin-T 88.4%, ResNet50V2 87.0%, DINOv2 84.4%;
  plant-on-white: ConvNeXt-T 95.5%, Swin-T 91.1%. Sirajganj raw: 74–87% for the pretrained models.
* Bean_Healthy recall is high almost everywhere (often > 95%); the errors are mostly on mosaic (EWU raw: 25.5% of
  mosaic predictions go to Gourd_Blossom_Rot, which disappears on white background; Sirajganj: to Halo Blight).
* The Custom CNN (from scratch) and VGG16 fail on EWU raw (0–29%), but recover on plant-on-white (VGG16 79–80%):
  the black cloth background throws them off.
* Report EWU and Sirajganj separately, never only pooled.
