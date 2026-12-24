# Paper checklist: every experiment and result that must be reported

Rule: **every** item below goes into the paper (main text, table, figure or supplementary). When writing, tick each box and note where it went (section, table or figure number). Numbers are copied from the repo files named here, never retyped from memory.
Status: `[ ]` not yet written · `[x]` in the paper (add the location).


**Class display names.** Internal label `Bacterial_Pathogen` is shown as **Bean_Bacterial_Pathogen** in the paper, all final figures and tables, and the web app (`config.DISPLAY_NAMES`, `config.display_name()`). Folders, manifests, checkpoints and result CSVs keep the dataset's labels; state the mapping once in Methods / the data table. Species: all bean classes are shim (*Lablab purpureus*), identified by the authors (the Mojumdar source does not name the species). Disease of Bean_Bacterial_Pathogen still "as labelled in the source dataset".
## 1. Dataset and provenance (Methods: Dataset)
- [ ] **Classes and sources.** 10 classes; 4,154 files.
  - Sources, confirmed by the author 12-22 (matches the file evidence: phone JPGs named IMG_date_time vs renamed PNGs):

    | Class | Plant part | Source | Images (files) |
    |---|---|---|---|
    | Bean_Bacterial_Pathogen | Pod | Mojumdar et al. (PNG, "Bacterial Pathogen N.png") | 418 |
    | Bean_Halo_Blight | Leaf | Mojumdar et al. (PNG, "Halo-Blight N.png") | 250 |
    | Bean_Healthy | Leaf | Mojumdar et al. (PNG, "Good Leaf N.png") 868 + authors' phone (JPG) 132 | 1,000 |
    | Bean_No_Disease | Pod | Mojumdar et al. (PNG, "No disease N.png") | 420 |
    | Bean_Yellow_Mosaic | Leaf | authors' phone (JPG) | 393 |
    | Gourd_Blossom_Rot | Fruit | authors' phone (JPG) | 303 |
    | Gourd_Downy_Mildew | Leaf | authors' phone (JPG) | 404 |
    | Gourd_Gray_Mold | Leaf (confirmed by the author) | authors' phone (JPG) | 399 |
    | Gourd_Healthy | Fruit | authors' phone (JPG) | 161 |
    | Gourd_Healthy_Leaf | Leaf | authors' phone (JPG) | 406 |

  - Mojumdar et al., "Bean Health and Disease Dataset: A Resource for Agricultural Research", Mendeley Data, doi:10.17632/3km9d246z2 (V1 18 Nov 2024: 3,528 images, 10 classes; V3 20 Nov 2025: 3,467 images, 9 classes; collected at Daffodil International University, Dhaka, and Nimshar, Bangladesh). Licence **CC BY 4.0**: reuse and redistribution allowed with credit, a link to the licence, and a note of changes. The author took the images from the latest version, **V3** (doi:10.17632/3km9d246z2.3, published 20 Nov 2025; still the latest on 22 Dec 2026), which was out before our dataset V1 (24 Jun 2026). Cite V3. V3 holds three zips: "Bean Disease.zip" (also in V1), "bean_leaves-20251022T043706Z-1-001.zip" and "beans-20251022T043712Z-1-001.zip". The page gives only totals (3,467 images, 9 classes), no per-class counts, so our counts (868 / 250 / 420 / 418) still have to be matched against the folder counts in the author's download.
  - Paper (Methods and Data availability): cite the Mojumdar dataset with its version DOI, say which classes and how many images come from it, that they were used under CC BY 4.0, and what was changed (selection, renaming, re-encoding to JPEG in the standardised copy).
  - Mendeley V3 of our dataset: same attribution in the description (author list, title, DOI, CC BY 4.0, link to the licence), mark which folders/files are third-party, and list the changes. Our own photos are released by us under CC BY 4.0.
  - Source: `data/audit/audit_report.json`.
- [ ] **Capture dates** from the file names, Feb 2026. Source: `phone_dates_per_class.csv`.
- [ ] **Gourd** is bottle gourd (lau), *Lagenaria siceraria*. The plant part (leaf, pod or fruit) is given per class.
- [ ] **Bacterial Pathogen** is written as "as labelled in the source dataset" until the disease is confirmed by Mojumdar. Do not write "pod blight".
- [ ] **Mendeley V3** has corrected sources (V2 swapped Bean Yellow Mosaic and Bacterial Pathogen). Cite the V3 DOI.

## 2. Audit, deduplication and leak-free split (Methods + Results)
- [ ] **Duplicate removal.** 32 exact duplicates (same class) dropped, leaving 4,122 images.
- [ ] **Near-duplicate grouping.**
  - Hashes: MD5, pHash (≤6), dHash (≤8).
  - Colour distance (≤10) on plant pixels only.
  - Photo bursts within 3 s.
  - Union-find gives 2,970 groups (largest 17), with 0 cross-class near-duplicates.
  - Report 2,586 near-duplicate pairs.
- [ ] **Split.** StratifiedGroupKFold 70/15/15: train 2,916, val 616, test 590. Every class has 12–18% of its images in test. Frozen manifest md5 `1561db6476f2aaaad3ae6b75dbaf1b5a`.
- [x] **Rotation/flip/scale-invariant duplicates** (`src/beanpaper/rotdup.py`, inside audit notebook 01). On the real dataset (audit run 23 Dec), copies are 0-4 bits apart and distinct leaves or pods start at about 6 bits (pair sheet, checked by eye), so MAX_D = 4. At 4 bits, invariant groups out of images: Bacterial_Pathogen 396/426, Halo_Blight 54/288, Healthy 336/1018, No_Disease 304/420; our JPG and gourd classes almost none. Old-split test images with a twin in train/val at 4 bits: Halo_Blight 18/42, Healthy 46/129, No_Disease 19/65, Bacterial_Pathogen 1/62, all others 0. (An earlier statement that Bacterial_Pathogen files 1-30 were about 5 pods came from a local test copy that is NOT the dataset: md5 and size differ from the Drive/Kaggle files. Bacterial_Pathogen is in fact almost free of copies.) The audit also shows the largest groups per class by eye and runs an independent DINOv2 nearest-neighbour check of val/test against train. Paper: report all of this, plus old models' accuracy on the leak-free test subset and the retrained results on the new split; neutral wording (source dataset co-authored by a co-author). Old models on the 499 leak-free test images (of 590): 99.47-100%, versus 99.38-100% on all 590; leaked images 98.9-100%. Leak-free 5-fold CV changes by at most 0.16 pp (custom_cnn 98.13, ConvNeXt 99.85). So the copies did not inflate accuracy measurably. Decision proposed: keep the frozen split and models; report full and leak-free test (manifest column `leak_free_test`, `copy_group`); RESPLIT=True in the audit stays available. DONE 23 Dec: audit kept the frozen split; results and decision (keep models) in `data/results/leakfree/README.md`. Paper: report full, leak-free and DINOv2-strict accuracy, per-class n, threshold sensitivity, group sheets in supplement.
- [ ] **Confound test.** Border-only predicts the source at 0.96 balanced accuracy and the class at 0.59. Source: `confound_tests.csv`.
- [ ] **Source and class are tied in bean** (state plainly in Methods and Limitations): Bean_Bacterial_Pathogen, Bean_Halo_Blight and Bean_No_Disease are Mojumdar-only, Bean_Yellow_Mosaic is authors-only, and only Bean_Healthy has both. So a model could separate Yellow Mosaic from Halo Blight partly by source. Evidence that it does not rely on source (`data/results/source/`, `tools/source_analysis.py`, 30 runs, original test set):
  - Bean_Healthy by source: Mojumdar PNG 99.84% (group-weighted, 95% CI 99.52-100; 95 images, 42 groups); authors' JPG 98.33% (95.56-100; 25 images, 24 groups). CIs overlap; the JPG part is small.
  - Errors on authors' JPG Healthy (12 of 750 predictions): 7 to Yellow Mosaic (same source), 5 to Halo Blight (other source), so not one-sided.
  - Plus: background-free retrain (§6), background-only and border-only stress tests, LayerCAM energy on the plant, and the external shim test (notebook 10: EWU, Sirajganj), where the source is different for every class.
- [ ] **Standardisation.** EXIF orientation, 768 px at 4:5, JPEG q95, EXIF removed. Raw images are kept unchanged.

## 3. Image quality (Methods/Results; justifies no denoising)
- [ ] **Noise.** Immerkær noise σ: median 0.38 for phone images, 1.81 for public images.
- [ ] **Sharpness** (Laplacian variance). The 15 noisy images are flagged. The "blurry" flags are smooth gourd surfaces, not real blur. Source: `quality_*.csv`, `quality_report.json`.
- [ ] **Source cue.** Public images are sharper but noisier, which is a possible source cue. Link this to §6.
- [ ] **No denoising**, justified by the measured σ together with the robustness test in §6.

## 4. Training protocol (Methods)
- [ ] **Models.** 10: VGG16, ResNet50V2, MobileNetV2, MobileNetV3-L, EfficientNet-B0, EfficientNetV2-B0, ConvNeXt-T, Swin-T, DINOv2 ViT-S/14, Custom CNN. Justify each from published literature only.
- [ ] **Schedule.** Two-stage fine-tuning (head, then full); the Custom CNN is trained from scratch.
- [ ] **Loss and model selection.** Class-weighted CE with label smoothing 0.1; best epoch by val macro-F1; no oversampling or GAN.
- [ ] **LR grid** {1e-5, 3e-5, 1e-4} chosen on val (seed 42). Picked: 1e-4, except Swin, Custom CNN and DINOv2 at 3e-5.
- [ ] **Augmentation**, train only and on the fly:
  - RandomResizedCrop 0.7–1.0;
  - horizontal and vertical flips;
  - rotation ±20° with white fill;
  - ColorJitter (0.2, 0.2, 0.1).
- [ ] **Seeds and stack.** Seeds 42, 123 and 2025. Kaggle T4, PyTorch, timm 1.0.30. Configs: `data/results/run_configs/`.
- [ ] **Compute.** Params, GMACs, CPU ms, GPU img/s, training minutes. Source: `table_compute.csv`.

## 5. Main results (Results)
- [ ] **Main table.** Test accuracy, macro-F1 and MCC, mean ± SD over 3 seeds. Source: `table_main_formatted.csv`. Range 99.38–100%.
- [ ] **Bootstrap 95% CI.** Source: `bootstrap_ci_test.csv`.
- [ ] **McNemar.** Holm-corrected; all p = 1.0, so there are no significant differences. Source: `mcnemar_*.csv`.
- [ ] **Paired macro-F1 differences** with bootstrap CI. Source: `paired_diff_ci_macro_f1.csv`.
- [ ] **Before vs after fine-tuning.** Macro-F1 gain of 2–17 points. Source: `table_before_after_finetune.csv`.
- [ ] **The Custom CNN reaches 99.9%.** State plainly: the clean test set is easy, so clean accuracy alone cannot rank models. This motivates §6–§8.

## 6. Stress tests: background and robustness (Results; `data/results/stress/`)
- [ ] **Setup.** All 30 checkpoints on 590 test images × 25 variants.
  - Segmenter: IS-Net general-use, never trained on this data.
  - Background variants skip images whose mask is under 2%: 12 test images.
  - Sanity check: max 0.34 pp difference from the training-time accuracy.
- [ ] **Plant on white / grey.** 95.6–98.0% (Custom CNN 87.6% on white, 27.8% on grey).
- [ ] **Background only.** 28.7–40.6%, against chance 10%.
  - Per class: Gourd_Blossom_Rot (blue backdrop) 64%, Gourd_Healthy 68%, Gourd_Gray_Mold 52%.
  - Public images have a white backdrop, so their background-only image is blank.
  - Source: `stress_background_per_class.csv`.
- [ ] **Border only.** About 48–54% for Swin-T, DINOv2, ConvNeXt-T and ResNet50V2; others are lower.
- [ ] **Mask-check figure and its limitation.** `mask_check.png`. On close-ups, the segmenter can keep only the lesion. Gray Mold is affected.
- [ ] **Robustness.**
  - Noise σ 5–40, blur 1–8 px, brightness ×0.4–1.6, contrast ×0.4–0.8, JPEG q 50–10.
  - Pretrained models lose under 1 point at realistic levels.
  - DINOv2 is the most robust (noise 40: 99.2%; blur 8: 98.2%).
  - MobileNetV3-L drops at noise 40 (37%).
  - The Custom CNN is brittle (brightness ×0.4: 41.6%; blur 8: 40.0%).
  - Figure: `fig_stress.pdf`.

## 7. Background-free control (Results; `data/results/nobg/`)
- [ ] **Setup.**
  - Plant-on-white copies of all images.
  - **92 images dropped** (mask under 2%), listed per class and split in `dropped_images.csv`, leaving 4,030. Test has 578.
  - Classes affected: mostly Gourd_Healthy_Leaf (41) and Gourd_Downy_Mildew (26).
  - VGG16, MobileNetV3-L and Custom CNN × 3 seeds, with the exact original settings.
- [ ] **Clean test (plant-only).** VGG16 99.13 ± 0.17, MobileNetV3-L 99.19 ± 0.10, Custom CNN 99.42 ± 0.20. Source: `nobg_runs.csv`.
- [ ] **Raw photos with background.** VGG16 99.4, MobileNetV3-L 99.0, Custom CNN 95.3.
- [ ] **Background only falls** from about 30% to about 19%.
  - The remainder is a default guess: 74% of predictions are Gourd_Healthy_Leaf.
  - Lesion-only masks on Gray Mold and Downy Mildew close-ups add a little.
  - Source: `original_vs_nobg.csv`, `nobg_background_per_class.csv`.
- [ ] **Robustness of the background-free models.** Source: `stress_summary.csv`, `fig_stress_nobg.pdf`.
- [ ] **Example sheet.** `nobg_examples.png` (supplementary).

## 8. Grad-CAM (Results; `data/results/gradcam/`, see its README for numbers)
- [ ] **Setup.** All 10 models (original), plus VGG16, MobileNetV3-L and Custom CNN trained background-free. Seed 42, all 590 test photos.
  - Layers: CNNs use the last spatial map; Swin-T the final 7×7 stage.
  - DINOv2 uses the last-block input (norm1), with patch tokens arranged as a 16×16 grid.
- [ ] **Energy on plant** vs plant area, overall and per class, for each model.
- [ ] **Figures.** `fig_gradcam_all_models.pdf` (10 models) and `fig_gradcam_original_vs_nobg.pdf` (3 pairs).
- [ ] **Ratio table** (`energy_ratio.csv`, Grad-CAM, LayerCAM and Score-CAM). Energy on plant ÷ plant area: 1.43–1.96 for ResNet50V2, ConvNeXt-T, Swin-T, MobileNetV2, DINOv2 and Custom CNN; 1.02–1.11 (diffuse) for VGG16, the EfficientNets and MobileNetV3-L.
- [ ] **Paired Wilcoxon, original vs background-free.** Change is ≤0.03 for all three models.
- [ ] **Diffuse Grad-CAM (VGG16, EfficientNets, MobileNetV3-L)** is resolved by LayerCAM (EfficientNets, MobileNetV3-L) and Score-CAM (VGG16); report the Grad-CAM numbers too, with the post-activation layer list.
- [ ] **LayerCAM** (Jiang et al. 2021), last layer fused with one stage earlier, all 13 runs. Report energy on plant (per class) and both figures (`fig_layercam_*.pdf`). Result: EfficientNet-B0 1.06→1.29, EfficientNetV2-B0 1.08→1.39, MobileNetV3-L 1.11→1.32, DINOv2 1.45→2.05; VGG16 stays diffuse (0.97). VGG16 is checked with Score-CAM (next item).
- [ ] **Score-CAM** (Wang et al. 2020), gradient-free, all 13 runs (`fig_scorecam_*.pdf`, `scorecam_energy_per_class.csv`). VGG16: ratio 1.35 (background-free 1.49), 93–95% of photos above plant area, so the VGG16 limitation is dropped. Methods: explain why VGG16's gradient maps are diffuse (7×7 fc6 position weights). Report that Score-CAM is flat for ConvNeXt-T, Swin-T and DINOv2 (ratio ≈ 1.0, deletion ≈ random) as a limitation of Score-CAM on those architectures.
- [ ] **Faithfulness (deletion AUC, Petsiuk et al. 2018)**, smooth random reference (7×7 noise up-sampled), Wilcoxon (`faithfulness_deletion.csv`). Grad-CAM and LayerCAM beat random in all 13 runs (p < 0.001); LayerCAM most faithful in 11/13 → LayerCAM is the main heat-map figure. Explain in Methods why a per-pixel random map is not a fair reference.

## 9. Still to run (add results here when done)
- [x] Public benchmark DONE (results `data/results/benchmark/`, see README: official test ConvNeXt-T 96.88 ± 0.78 … MobileNetV2 83.85; no duplicates in iBean; compare with published 91.7–99.2% from Rhee & Akinyemi 2026 Table 8, verify each original). (notebook 04; Methods must say iBean is common bean, Phaseolus vulgaris, a different species from our shim, Lablab purpureus, so it tests the training recipe, not our models, `src/beanpaper/benchmark.py`): iBean (Makerere AI Lab; 1,295 field photos, 3 classes, MIT; from Hugging Face `AI-Lab-Makerere/beans`, SHA-256 recorded). All 10 models × 3 seeds, main-experiment settings, no tuning on iBean. (a) Official split (train 1,034 / val 133 / test 128): compare with published iBean results. (b) Our duplicate audit on iBean: % of official test images with a near duplicate in train, accuracy on leaked vs clean test images. (c) Grouped 70/15/15 re-split. Figure: cross-split duplicate pairs.
  - Why no second (Bangladesh) dataset: Mojumdar et al. (Mendeley 3km9d246z2) is the source of four of our bean classes (Bacterial Pathogen, Halo Blight, No Disease and the PNG part of Healthy), so it is not independent of our data. Say this in Methods.
- [x] Grouped 5-fold cross-validation, **all 10 models** (notebooks 08a/08b, results in `data/results/cv/`): all 4,122 images, the same 20 group folds as the main split; each fold 20% test / 15% val / 65% train (795–844 test images per fold); original settings, seed 42. Test accuracy mean ± SD: ConvNeXt-T 99.85 ± 0.13, VGG16 99.76 ± 0.01, Swin-T 99.73 ± 0.23, MobileNetV3-L 99.71 ± 0.14, ResNet50V2 99.66 ± 0.30, EfficientNetV2-B0 99.66 ± 0.13, EfficientNet-B0 99.56 ± 0.30, DINOv2 99.21 ± 0.54, MobileNetV2 99.20 ± 0.46, Custom CNN 98.12 ± 1.03 (min 96.70). Paper: main CV table (mean ± SD, min; accuracy, macro-F1, MCC from `cv_summary.csv`), per-fold table in supplementary (`cv_per_fold_accuracy.csv`). Point: the single-split ranking holds; only the Custom CNN varies across folds.
- [ ] **External test, no retraining** (results in `data/results/external/README.md`; notebook 09, `src/beanpaper/external.py`): all 39 checkpoints (10 models × 3 seeds + 3 background-free × 3 seeds) predict label-matched public bottle gourd leaves: Hasan et al. 2024 (Mendeley n67gctmjyj, CC BY 4.0: Downey mildew 684, Fresh leaf 518) and BG-8 (Mendeley hvz9xh7c9t v3, CC BY 4.0: Downy Mildew 286, Healthy 260). Only Gourd_Downy_Mildew and Gourd_Healthy_Leaf have public counterparts (no public gourd fruit or gray mould sets). Exact/near-duplicate check against our images and between sets (matches removed); bursts grouped. Report: accuracy over 10 classes (main number), crop-known accuracy (argmax over that crop's 5 classes, as Mohanty et al. 2016, doi:10.3389/fpls.2016.01419: 99.35% own test vs ~31% outside images, ~41-55% with crop known), accuracy within gourd-leaf classes, share predicted as gourd leaf, per-class recall, group-weighted accuracy + 95% bootstrap CI, original vs background-free training, where predictions go. Our bean is shim (Lablab purpureus, confirmed by the author), not common bean: the iBean healthy → Bean_Healthy rows that notebook 09 also computes are **not** reported as an external test.
  - Bursts: Hasan et al. file names carry the capture time to the ms (IMG_YYYYMMDD_HHMMSS_mmm); frames < 2 s apart are one group (about 53 bursts for Fresh leaf and 70 for Downey mildew, from the Mendeley file list). Group-weighted accuracy is the main number. Needs a rerun of notebook 09 after PR for notebook 10 (no re-import).
- [x] **Few-shot adaptation to outside gourd photos** (DONE 23 Dec, results in `data/results/adapt/README.md`: BG-8 from 31–51% to 93–96% at k = 20, no forgetting, ours-only control flat. The Hasan in-set 100% is confounded by session: each class was shot in a separate session the same evening. The ours-test column stays provisional until notebook 12 reports.) (notebook 11, `src/beanpaper/adapt.py`): ConvNeXt-T, Swin-T, MobileNetV3-L (seed 42); k = 5/10/20 support images per class from distinct burst/near-duplicate groups of Hasan or BG-8, 3 draws; query = remaining groups; 200 fine-tuning steps, half our train images per batch. Controls: k = 0 on the same queries, and fine-tuning on our images only. Report same-source query accuracy (10-class, group-weighted, crop-known, per-class recall), cross-source accuracy (adapt on one, test on the other) and our own test accuracy/macro-F1 (forgetting). The no-retraining results stay the main external result. Related: Kudo et al. 2024 (arXiv, few-shot metric domain adaptation for plant disease, +11-29 F1 points with 10 target images per disease).
- [ ] **External test, bean (shim) leaves, no retraining** (results in `data/results/external_bean/README.md`; notebook 10): the same 39 checkpoints on EWU (Rashid et al. 2024, Mendeley ykvcrjffzd v1, CC BY 4.0: Bean/Fresh Leaf 554 → Bean_Healthy, Bean/Mosaic Virus 562 → Bean_Yellow_Mosaic; Blight, Rust and Cowpea not used) and optionally Sirajganj (Islam et al. 2025, Mendeley 6m8ms6ptd4 v1, CC BY 4.0: Healthy Leaf 300, Yellow Mosaic Disease 300; Leaf Spot and Pest Damage not used). Two conditions: raw and plant-on-white (IS-Net, as notebook 06). Report and discuss:
  - Species: neither source names a species; the author identified the EWU and Sirajganj plants as shim (Lablab purpureus) from the photos (confirmed 12-22); state it as the authors' identification.
  - EWU is from the same group as Hasan et al. (Rashid, Hasan, Kamara, Tarin, Rabbi), so the two are not fully independent sources.
  - EWU leaves are shot mostly from the underside on black cloth; our leaves are mostly upper side on white (from the contact sheets). Domain shift: leaf side + background. Plant-on-white separates the background part.
  - EWU bursts: about 58 (Fresh Leaf) and 62 (Mosaic Virus) bursts of ~10 frames, 0.01-0.2 s apart, often zoomed/rotated; grouped by capture time (< 2 s). One leaf may span more than one burst (gaps of 11-30 s), so bursts are an upper bound on distinct leaves; say so. 5 and 3 byte-identical duplicate pairs (Mendeley SHA-256) are removed.
  - Sirajganj: files are named "Healthy (1).jpg", so capture time comes from EXIF (1 s; vivo X200). Leaves are on white paper, upper side, like ours, so the overlap check against our images matters. A leaf can be turned and re-shot within a few seconds (samples 2 and 3: 4 s apart, same leaf), so report group-weighted accuracy at 2, 5, 10, 20 and 60 s windows (`gap_sensitivity.csv`) with the gap distribution (`time_gaps.csv`). The EXIF date of the three samples is 18 Aug 2025, while the Mendeley description says 17-18 Oct 2025; check this on the full set and report it. Sirajganj Yellow Mosaic samples (21-23) show pale stippled patches rather than a clear yellow-green mosaic and could be insect/mite feeding: check the label match on `group_sheet.png` (48 groups per class) before treating it as equivalent to our Bean_Yellow_Mosaic. Always report EWU and Sirajganj separately, never only pooled.
- [ ] Date-held-out test (optional).
- [ ] Web app (MobileNetV3-L): deployment section, latency from `table_compute.csv`.

## 10. Limitations (Discussion), to be stated honestly
- [ ] The test set is easy: clean accuracy is near the ceiling.
- [ ] Background and acquisition cues exist (§6). They are reduced, not fully removed (§7).
- [ ] The segmenter fails on close-ups: 92 dropped images, and Gray Mold masks keep only the lesion.
- [ ] Sources differ in sharpness and noise (§3).
- [ ] Single region and season (Feb 2026); no field test across seasons.
- [ ] The Bacterial Pathogen disease name is unconfirmed.

## 11. Reproducibility (Data/Code availability)
- [ ] Repo with split manifest md5, run configs, all result CSVs and notebooks 01–07.
- [ ] Mendeley V3 DOI, Kaggle notebooks, and the IS-Net model URL with md5.
