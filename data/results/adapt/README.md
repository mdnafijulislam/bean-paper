# Few-shot adaptation (notebook 11)

Kaggle run of `notebooks/11_fewshot_adapt.ipynb`, 22 Dec 2026, 90 jobs. Models: ConvNeXt-T, Swin-T and MobileNetV3-L (seed-42 checkpoints).
- Each external gourd source (Hasan 2024, BG-8) gets k = 5, 10 or 20 support images per class. Each support image comes from a different capture group, and the support is drawn 3 times.
- Fine-tuning runs 200 steps, mixing the support images half and half with our own training images.
- Two controls: k = 0 (no fine-tuning) and "ours-only" (the same 200 steps on our images alone).

Columns: query = the adapted source's images outside the support groups (group-weighted accuracy, %). Other source = the other external set. Ours = our own test set (forgetting check). Values are mean ± SD over 3 draws.

| model | scored source | adapted on | k | query | other source | ours test |
|---|---|---|---|---|---|---|
| convnext_tiny | bg8 | bg8 | 5 | 84.5 ± 2.8 | 69.4 ± 10.7 | 99.8 |
| convnext_tiny | bg8 | bg8 | 10 | 87.6 ± 4.7 | 88.0 ± 5.6 | 99.7 |
| convnext_tiny | bg8 | bg8 | 20 | 92.7 ± 1.0 | 85.4 ± 2.3 | 99.8 |
| convnext_tiny | bg8 | none | 0 | 51.3 ± 0.3 | 44.7 ± 0.0 | 99.8 |
| convnext_tiny | bg8 | ours-only | 0 | 43.8 ± 4.8 | 42.8 ± 11.5 | 99.8 |
| convnext_tiny | hasan2024 | hasan2024 | 5 | 100.0 ± 0.0 | 55.8 ± 2.7 | 99.8 |
| convnext_tiny | hasan2024 | hasan2024 | 10 | 100.0 ± 0.0 | 55.1 ± 1.9 | 99.8 |
| convnext_tiny | hasan2024 | hasan2024 | 20 | 100.0 ± 0.0 | 52.6 ± 1.3 | 99.8 |
| convnext_tiny | hasan2024 | none | 0 | 45.2 ± 1.1 | 51.4 ± 0.0 | 99.8 |
| convnext_tiny | hasan2024 | ours-only | 0 | 43.6 ± 11.6 | 43.8 ± 4.6 | 99.8 |
| mobilenetv3_large | bg8 | bg8 | 5 | 79.5 ± 5.6 | 30.7 ± 8.6 | 99.7 |
| mobilenetv3_large | bg8 | bg8 | 10 | 82.7 ± 4.9 | 50.9 ± 6.9 | 99.8 |
| mobilenetv3_large | bg8 | bg8 | 20 | 93.2 ± 0.1 | 44.5 ± 3.1 | 99.7 |
| mobilenetv3_large | bg8 | none | 0 | 47.0 ± 0.1 | 38.8 ± 0.0 | 99.7 |
| mobilenetv3_large | bg8 | ours-only | 0 | 41.9 ± 1.2 | 27.2 ± 3.7 | 99.8 |
| mobilenetv3_large | hasan2024 | hasan2024 | 5 | 99.1 ± 0.7 | 57.9 ± 0.7 | 99.9 |
| mobilenetv3_large | hasan2024 | hasan2024 | 10 | 100.0 ± 0.0 | 61.2 ± 2.6 | 99.9 |
| mobilenetv3_large | hasan2024 | hasan2024 | 20 | 100.0 ± 0.0 | 60.4 ± 0.7 | 99.9 |
| mobilenetv3_large | hasan2024 | none | 0 | 39.5 ± 1.1 | 47.1 ± 0.0 | 99.7 |
| mobilenetv3_large | hasan2024 | ours-only | 0 | 26.9 ± 3.0 | 41.8 ± 1.1 | 99.8 |
| swin_tiny | bg8 | bg8 | 5 | 88.2 ± 1.7 | 61.0 ± 1.4 | 100.0 |
| swin_tiny | bg8 | bg8 | 10 | 88.7 ± 4.6 | 75.2 ± 5.1 | 99.9 |
| swin_tiny | bg8 | bg8 | 20 | 95.5 ± 1.1 | 79.2 ± 1.0 | 100.0 |
| swin_tiny | bg8 | none | 0 | 31.4 ± 0.2 | 45.3 ± 0.0 | 99.8 |
| swin_tiny | bg8 | ours-only | 0 | 41.5 ± 2.8 | 46.1 ± 1.1 | 99.9 |
| swin_tiny | hasan2024 | hasan2024 | 5 | 97.3 ± 1.2 | 53.3 ± 8.0 | 100.0 |
| swin_tiny | hasan2024 | hasan2024 | 10 | 99.9 ± 0.1 | 58.6 ± 8.4 | 99.9 |
| swin_tiny | hasan2024 | hasan2024 | 20 | 100.0 ± 0.0 | 60.8 ± 2.3 | 100.0 |
| swin_tiny | hasan2024 | none | 0 | 46.6 ± 1.4 | 31.2 ± 0.0 | 99.8 |
| swin_tiny | hasan2024 | ours-only | 0 | 47.4 ± 1.8 | 41.4 ± 2.8 | 99.9 |

## Reading

1. **A few labelled local images close most of the gap on BG-8.** BG-8 accuracy rises from 31–51% (k = 0) to 80–88% at k = 5 and 93–96% at k = 20. It is the more trustworthy of the two adaptation results: its 523 images fall into 518 groups.
2. **The ours-only control does not help** (BG-8 42–44%, Hasan 27–47%). The gain therefore comes from the local images, not from the extra training steps.
3. **There is no forgetting.** Our test accuracy stays at 99.7–100% in every job.
4. **The Hasan within-set result (98–100% from k = 5) is not evidence of learning the disease.**
   - All 1,201 Hasan images were taken on one evening (8 Jan 2024, from the filename timestamps).
   - The healthy leaves were shot from 18:10 to 18:29 and the downy-mildew leaves from 18:49 to 19:01, so each class is one capture session.
   - The session's own cues (light, background, the same few plants) are enough to separate the classes.
   - Report this as an upper bound that is confounded by session, and use it as an example of why a within-dataset score can mislead.
5. **Cross-source transfer is the honest measure for Hasan.**
   - Adapting on BG-8 lifts Hasan accuracy (group-weighted) from 40–47% (k = 0) to 61–88% for ConvNeXt and Swin.
   - MobileNetV3-L reaches only 31–51% on Hasan after adapting on BG-8.
   - Adapting on Hasan moves BG-8 from 31–52% to 53–61%. This is a far smaller gain than in-set adaptation, which fits a session-specific cue that does not travel.

## Effect of the rotated-copy issue (notebook 12)

- Our test set may contain rotated or flipped copies of training images, mainly in Bacterial_Pathogen (bean). Only the **ours test** column depends on that test set, so it stays provisional until the notebook 12 results arrive.
- Everything else here is scored on other groups' images, with no near-duplicates of our data (checked in notebook 09), so it holds as it is.
- The models themselves would be retrained only if the leak is large. In that case, adaptation would be rerun with the new checkpoints for consistency.
