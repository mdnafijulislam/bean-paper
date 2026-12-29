"""Literature comparison (main Table 1), published transfer tests (main Table 2) and research gaps (main Table 3).

Sources: the project's literature census (Claude Doc "Bean and gourd disease classification: literature review and
research gap analysis", searches of 17-27 Dec 2026 in Google Scholar, IEEE Xplore, Crossref, Consensus, PubMed and
Mendeley Data; Scopus not searched). Every value is as the source reports it; "not in abstract" means only the abstract could
be read and it gives no figure. The last column says how each row was checked. Our own numbers are read from the
committed result files.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "data" / "results"

COLS = ["Study", "Crop and plant part", "Data", "Model", "Reported result", "Split", "Test on other group's data",
        "Read as"]
LIT = [
    # hyacinth bean (Lablab purpureus); no journal article on this crop could be read, so conference papers are kept here
    ("Seethapathy et al. 2025", "Hyacinth bean, leaf (yellow mosaic vs healthy)", "own", "EfficientNet, MobileNetV3",
     "100% (validation)", "within one dataset", "no", "abstract"),
    ("Alahi et al. 2025", "Bean, leaf (healthy vs diseased); species not named, hyacinth bean by our identification",
     "Mojumdar et al. V1, leaf subset, 2,364 (overlaps our data)", "VGG16, VGG19", "99.37% (VGG16, test)",
     "random 80/20, no validation set", "no", "full text"),
    ("Kumar et al. 2026", "Hyacinth bean, leaf", "Sirajganj 2025 (public), 1,200 (over 11,000 after augmentation)", "BeanXNet", "97.77%",
     "within one dataset", "no", "abstract"),
    # common, kidney and faba bean
    ("Abed et al. 2021", "Common bean, leaf", "iBean (public), 1,295", "U-Net + DenseNet121 and four other CNNs", "91.01% (3 classes)",
     "random 60/20/20, each part augmented after the split", "no", "full text"),
    ("Elfatimi et al. 2022", "Common bean, leaf", "iBean (public), 1,296", "MobileNet, MobileNetV2", "92.97% (test)",
     "80/10/10", "no", "full text"),
    ("Girmaw and Muluneh 2024", "Common bean, leaf", "own, 1,766", "12-layer CNN vs AlexNet, GoogLeNet, VGG16", "96%",
     "random 70/15/15", "no", "full text"),
    ("Katumba et al. 2024", "Common bean, leaf", "Makerere set, 15,335 + 2,800 unrelated images", "BeanWatchNet, EfficientNetV2-B0; OOD threshold",
     "90–91%", "70/15/15 within one dataset", "no", "full text"),
    ("Gomez et al. 2024", "Common bean, leaf and pod", "own field images", "YOLOv7, YOLOv8, YOLO-NAS",
     "97.9% mAP (leaf), > 95% (pod)", "70/20/10", "no", "full text"),
    ("Karthik et al. 2025", "Common bean, leaf", "iBean (public), 1,296", "PVT v2 + custom CNN (GCADSN)", "97.66%", "80/10/10, training and validation parts augmented after the split", "no", "full text"),
    ("Ince et al. 2025", "Common bean, leaf", "iBean (public), 1,295", "ViT-B/16 after a cosine-transform filter", "99.56% (cross-validation)",
     "5-fold, grouping not reported", "no", "full text"),
    ("Tamim et al. 2025", "Bean, tomato and chili, leaf", "public sets", "modified MobileNet", "about 98% (bean)",
     "random 70/30 after augmentation", "no", "full text"),
    ("Wang et al. 2025", "Kidney bean", "own, 340 (1,020 after augmentation)", "EfficientNet-B7 features + SGB", "96.26%",
     "80/20 after augmentation", "no", "full text"),
    ("Anirudh et al. 2026", "Common bean, leaf", "Augmented iBean (public)", "CNN, ResNet18, ViT", "99.0%",
     "80/20 of augmented set", "no", "full text"),
    ("Hasan et al. 2026", "Rice, wheat, bean, leaf", "public, 7,037 (868 bean)", "MobileNetV2", "97.87% (all crops)", "70/15/15", "no",
     "full text"),
    ("Hsieh and Shieh 2026", "Faba bean, leaf", "8,021 field images", "VGG16 (frozen) + new head", "92.34%", "80/10/10", "no",
     "full text"),
    ("Liu et al. 2026", "Bean, leaf", "own + public, 2,976 (11,903 with GAN images)", "ZDAM (ZFNet + attention)", "99.02%",
     "3:1:1; synthetic images kept with their source leaf", "no", "full text"),
    ("Potharaju et al. 2026", "Common bean, leaf", "iBean (public)", "ViT-B/16", "97.5%", "iBean split", "no", "full text"),
    ("Rahaman et al. 2026", "5 crops incl. bean", "21,163, field + public, merged", "custom MobileNetV3-L", "99.37%",
     "random 80/10/10", "no", "full text"),
    ("Rhee and Akinyemi 2026", "Common bean, leaf", "iBean (public)", "several CNNs and ViTs", "91.7–99.2%",
     "official iBean split", "no", "full text"),
    ("Satape et al. 2026", "Common bean, leaf", "public, 1,295", "MobileNetV3", "92.19%", "80/10/10", "no", "full text"),
    # bottle gourd (Lagenaria siceraria) and other cucurbits
    ("Nuhash et al. 2025", "Bottle gourd, leaf and fruit", "own, 2,772 (7,000 after augmentation)",
     "10 CNN/ViT + stacking, 4 CAM methods", "99.52%", "70/15/15 after augmentation", "no", "full text"),
    ("Kumar K. and Balaji 2026", "Bottle gourd, common bean and 5 other species, leaf (healthy vs diseased)", "public, 2,815",
     "AgroXAI (Swin-T, 5 seeds, ensemble)", "87.94%", "70/15/15 after duplicate audit", "no", "full text"),
    ("Shivaraj et al. 2026", "Bottle and bitter gourd, leaf (downy mildew)", "Hasan 2024 (public)",
     "VGG19, DenseNet201, MobileNetV2", "100% (42.6% with noise and lighting changes)", "70/15/15 within one dataset", "no",
     "full text"),
    ("Artika and Al Maki 2025", "Bitter gourd, leaf", "own, 2,490", "ResNet50, ResNet101", "98%", "80/20, no validation set reported", "no",
     "full text"),
    ("Joshi et al. 2025", "Bitter gourd, leaf (disease and nutrient deficiency)", "public (OLID I subset), 785 (2,430 after augmentation)", "YOLOv8",
     "mAP50 92.9% (precision 89.6%, recall 86.6%)", "60/25/15, only the training part augmented", "no", "full text"),
    ("Raufer et al. 2025", "Cucumber, leaf and fruit", "public, 1,280", "VGG19", "95.31% (balanced accuracy 97.66%)", "random 70/10/20", "no",
     "full text"),
    ("Bhuria et al. 2026", "Pumpkin, leaf", "2,000, public + field", "DenseNet121 + EfficientNet-B3", "96%", "stratified 80/10/10", "no",
     "full text"),
]


# Plant disease classifiers that were tested outside their own collection (main Table 2)
TCOLS = ["Study", "Crop", "Trained on → tested on", "Accuracy, own test", "Accuracy, other images", "Point relevant to this study",
         "Read as"]
TRANSFER = [
    ("Mohanty et al. 2016", "14 crops", "PlantVillage → two sets of web images", "99.35%", "31.40% and 31.69%",
     "high laboratory accuracy did not transfer", "full text"),
    ("Ahmad et al. 2023", "Corn", "PlantVillage → other corn sets; CD&S without background → all sets pooled",
     "99.50%; 87.52% (best networks)", "45.36%; 81.60% (best networks)",
     "removing the background helped; the pooled set also held images of CD&S", "full text"),
    ("Salman et al. 2025", "several", "PlantVillage → PlantDoc (unsuitable images removed)", "99.96% (trained on the full set)",
     "68% (trained on 200 images per class)", "ViT with a mixture of experts; a plain ViT reached 48%", "full text"),
    ("Mahapatra et al. 2026", "Corn", "PlantVillage → other sets; CD&S without background → other sets", "–", "47.16%; 82.93% (averages)",
     "same network, very different accuracy by training set", "full text"),
    ("Nguyen et al. 2026", "several", "PlantVillage → PlantDoc", "98.7% (DINOv2, frozen); 99.8% (DINOv2, fine-tuned)", "50.6%; 29.4%",
     "best frozen setting 51.1%, EfficientNet-B0 27.7%; frozen features kept the right crop more often, not the right disease", "full text"),
    ("Xiang et al. 2026", "several", "PlantVillage → PlantDoc", "99.73%", "32.05% (ResNet-50)",
     "mean confidence stayed at 79.8%; best frozen network (DINOv2-S) 43.2%", "full text"),
    ("Shrivastava et al. 2026", "several", "New Plant Diseases ↔ PlantDoc", "97.8%; 93.6%", "90.1%; 92.4%",
     "small loss, but calibration error rose from 0.032 to 0.067", "full text"),
    ("Ergün et al. 2026", "Grape", "public vineyard set → own vineyard", "99.6% (cross-validation)", "72.4% (73.8% with ensemble)",
     "calibration error 0.287 on the new images", "full text"),
    ("Mohanty S. S. et al. 2026", "Soybean", "leaf photographs → drone images", "87.08%", "39.72%",
     "96–97% after fine-tuning on drone images", "full text"),
]


def ours() -> tuple:
    m = pd.read_csv(R / "table_test_seed_mean_sd.csv")
    lf = pd.read_csv(R / "leakfree" / "test_accuracy_by_model.csv")
    lo, hi = m.test_accuracy_mean.min() * 100, m.test_accuracy_mean.max() * 100
    return ("This study", "Hyacinth bean leaf and pod; bottle gourd leaf and fruit", "own + Mojumdar et al., 4,122",
            "10 models (CNN, ViT, DINOv2, custom CNN), 3 seeds",
            f"{lo:.2f}–{hi:.2f}% (leak-free: {lf.leak_free.min():.2f}–{lf.leak_free.max():.2f}%)",
            "grouped split + same-object audit", "yes, 4 public sets", "–")


def lit_table() -> pd.DataFrame:
    return pd.DataFrame(LIT + [ours()], columns=COLS)


def _external():
    ex = pd.read_csv(R / "external" / "external_runs.csv")
    e = ex[(ex.training == "original") & ex.set.isin(["hasan2024", "bg8"])].groupby(["set", "model"]).accuracy_group_weighted.mean() * 100
    eb = pd.read_csv(R / "external_bean" / "external_runs.csv")
    b = eb[(eb.training == "original") & (eb.condition == "raw")].groupby(["set", "model"]).accuracy_group_weighted.mean() * 100
    return e, b


def transfer_table() -> pd.DataFrame:
    m = pd.read_csv(R / "table_test_seed_mean_sd.csv").test_accuracy_mean * 100
    e, b = _external()
    r = lambda x: f"{x.min():.1f}–{x.max():.1f}%"  # noqa: E731
    row = ("This study", "Hyacinth bean, bottle gourd", "own + public photographs → four sets of other groups", f"{m.min():.2f}–{m.max():.0f}%",
           f"gourd {r(e)}; bean {r(b)}", "20 local photographs per class raised one gourd set to 93–96%", "–")
    return pd.DataFrame(TRANSFER + [row], columns=TCOLS)


def gap_table() -> pd.DataFrame:
    st = pd.read_csv(R / "stress" / "stress_summary.csv")
    bg = st[st.variant == "bg_only"].accuracy_mean * 100
    lf = pd.read_csv(R / "leakfree" / "test_accuracy_by_model.csv")
    e, b = _external()
    rng = lambda s: f"{s.min():.0f}–{s.max():.0f}%"  # noqa: E731
    mc = pd.read_csv(Path(__file__).resolve().parents[1] / "figures" / "tables" / "mcnemar_all_pairs.csv")
    m = pd.read_csv(R / "table_test_seed_mean_sd.csv")
    cal, xc = pd.read_csv(R / "extra" / "calibration.csv"), pd.read_csv(R / "extra" / "external_confidence.csv")
    rows = [
        ("G1 Source confounding", "No study in Table 1 tests whether the class can be read from the image source (file, size, "
         "background) when sources are merged", "8 background pixels predict PlantVillage classes at 49% (chance 2.6%; Noyan 2022); "
         "shortcut learning (Geirhos et al. 2020)",
         "metadata-only and border-only classifiers; standardisation; plant-only, background-only and border-only tests; "
         "background-free retraining",
         f"metadata predicts the source 100% → 64% after standardisation; background only gives {rng(bg)} (chance 10%), "
         "about 18–20% after background-free retraining"),
        ("G2 Leakage-aware split", "Images are mostly split at random, in some studies after augmentation. Partial controls: a duplicate audit "
         "(Kumar K. and Balaji 2026), nine duplicate files removed (Raufer et al. 2025) and synthetic images kept with their source leaf (Liu et al. 2026). None groups bursts or repeat "
         "photographs of one object", "Correcting leakage cut 98.70% to 32.77% mAP50 (Gerz et al. 2026); "
         "Kapoor and Narayanan 2023", "near-duplicate and burst groups; flip- and rotation-invariant same-object audit; "
         "leak-free and strict subsets",
         f"91 of 590 test images had a photo of the same object in train/val; accuracy without them {lf.leak_free.min():.2f}–{lf.leak_free.max():.2f}% "
         f"(strict {lf.dino_strict.min():.2f}–{lf.dino_strict.max():.2f}%)"),
        ("G3 External validation", "No hyacinth bean or bottle gourd model is tested on another group's images "
         "without retraining", "Accuracy falls to 28–92% on other images (Table 2)",
         "4 public sets of other groups, label-matched, no retraining; few-shot adaptation",
         f"bottle gourd: Hasan {rng(e.xs('hasan2024'))}, BG-8 {rng(e.xs('bg8'))}; hyacinth bean: EWU "
         f"{rng(b.xs('ewu2024'))}, Sirajganj {rng(b.xs('sirajganj2025'))}; 20 BG-8 photos per class raise BG-8 to 93–96%"),
        ("G4 Foundation-model baseline", "No study in Table 1 compares a self-supervised foundation model (e.g. DINOv2)",
         "A frozen DINOv2 probe transferred better than a fully trained EfficientNet-B0 (51% vs 28%, Nguyen et al. 2026) and a frozen ResNet-50 "
         "(43% vs 28%, Xiang et al. 2026)",
         "DINOv2 ViT-S/14 linear probe under the same protocol",
         f"test {m.set_index('model').loc['dinov2_small', 'test_accuracy_mean'] * 100:.2f}%; external: Hasan "
         f"{e.xs('hasan2024')['dinov2_small']:.0f}%, BG-8 {e.xs('bg8')['dinov2_small']:.0f}%, EWU "
         f"{b.xs('ewu2024')['dinov2_small']:.0f}%, Sirajganj {b.xs('sirajganj2025')['dinov2_small']:.0f}%"),
        ("G5 Statistical reporting", "Mostly one run without intervals. Repeated seeds with intervals and corrected tests only in "
         "Kumar K. and Balaji 2026; cross-validation with tests in Ince et al. 2025 and Shivaraj et al. 2026; five repeats with a "
         "paired t-test in Bhuria et al. 2026",
         "Paired tests are standard for comparing classifiers (Dietterich 1998)",
         "3 seeds; bootstrap 95% CI, also by object and capture group; exact McNemar with Holm; grouped 5-fold CV",
         f"no pair of models differs (Holm-adjusted p ≥ {mc.p_holm.min():.2f}, 45 pairs)"),
        ("G6 Calibration", "Calibration error is reported only by Kumar K. and Balaji 2026, on images of the same collection",
         "Confidence stays high while accuracy collapses "
         "under shift (Xiang et al. 2026; Guo et al. 2017)", "expected calibration error (15 bins), temperature scaling, confidence on external images",
         f"ECE {m.test_ece_15_mean.min() * 100:.1f}–{m.test_ece_15_mean.max() * 100:.1f}% on the test set (under-confident), "
         f"{cal.ece_scaled.min():.1f}–{cal.ece_scaled.max():.1f}% after scaling; {xc.ece.min():.0f}–{xc.ece.max():.0f}% on external images"),
        ("G7 Faithful explanations", "Maps are shown on a few images. A quantitative test was found only in Kumar K. and Balaji 2026 (42 images)",
         "Saliency maps can look plausible for random models (Adebayo et al. 2018)",
         "Grad-CAM, LayerCAM, Score-CAM on all test images; energy on the plant; deletion test against random maps",
         "Grad-CAM and LayerCAM beat random maps in every model; Score-CAM is no better than random for ConvNeXt-T, Swin-T "
         "and EfficientNetV2-B0"),
        ("G8 Plant parts", "Few studies cover leaves with pods or fruits", "Pods: Gomez et al. 2024 (one "
         "disease); fruit: Nuhash et al. 2025 (bottle gourd), Raufer et al. 2025 (cucumber)", "leaf, pod and fruit classes in one model",
         "per-class F1 for every part (Fig. 5d)"),
    ]
    return pd.DataFrame(rows, columns=["Gap", "Missing in published work", "Why it matters", "What this study does",
                                       "Result here"])


if __name__ == "__main__":
    print(lit_table().to_string()); print(transfer_table().to_string()); print(gap_table().to_string())
