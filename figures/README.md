# Paper figures

Data figures are rebuilt with `python tools/make_figures.py` from `data/results/`. Each comes as a vector PDF and a 600 dpi PNG, at Springer widths (84 / 174 mm) in Okabe-Ito colours.

| # | File | Content |
|---|---|---|
| 1 | `fig_workflow` | Study workflow: data → audit → training → in-dataset and out-of-dataset evaluation |
| 2 | `fig_dataset_examples` (notebook 13) | 3 photos per class, with plant part, n and source |
| 3 | `fig_copy_examples` (notebook 13) + `fig_copies_leakage` | Rotated/flipped/rescaled copies. (a) images vs distinct objects; (b) test images with a copy in train/val, by hash threshold; (c) per-class accuracy, full / leak-free / DINOv2-strict |
| 4 | `fig_results` | (a) Test accuracy with 95% CI, full and leak-free; (b) grouped 5-fold CV; (c) CPU latency and parameters |
| 5 | `fig_shortcut` | Shortcut tests (plant on white or grey, border only, background only), original and background-free models |
| 6 | `fig_robustness` | Noise, blur, brightness, contrast and JPEG; pretrained range vs Custom CNN |
| 7 | `data/results/gradcam/fig_layercam_all_models` + `fig_xai_metrics` | LayerCAM maps; attribution energy on the plant, and deletion faithfulness vs random |
| 8 | `fig_external` + `fig_external_where` | Test on 4 public sets from other groups without retraining; where the predictions go |
| 9 | `fig_fewshot` | Few-shot adaptation, k = 0/5/10/20, with control |
| S1 | `figS_ibean` | iBean benchmark, official and grouped split |
| S2 | `data/results/leakfree/sheets/` | Largest copy groups per class, and the DINOv2 nearest pairs |
| S3 | `data/results/gradcam/fig_*cam_original_vs_nobg`, `fig_scorecam_all_models` | Other attribution maps |
| S4 | `data/results/nobg/nobg_examples.png` | Background-removal examples |

## Method figures (draw.io)

Figs. 1-3, 14 and Supplementary Fig. S27 are draw.io diagrams. Open the `.drawio` file at [app.diagrams.net](https://app.diagrams.net) or in the desktop app to change boxes, text, arrows or photos.

| Figure | File | Content |
|---|---|---|
| 1 | `main/Fig1.drawio` | Workflow of the study |
| 2 | `main/Fig2.drawio` | Dataset, audit and grouped split |
| 3 | `main/Fig3.drawio` | Preprocessing and augmentation |
| 14 | `main/Fig14.drawio` | Web app (planned) |
| S27 | `figS_models.drawio` | Model architecture and training |

After a change by hand, export with File > Export as > PDF, or with `python tools/drawio.py FILE.drawio` (vector PDF and 600 dpi PNG at 174 mm width). `tools/make_method.py` wrote the files from the audit and result data; running it again overwrites changes made by hand.
