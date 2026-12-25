"""Literature comparison (main Table 1) and research-gap table (main Table 2).

Sources: the project's literature census (Claude Doc "Bean and gourd disease classification: literature review and
research gap analysis", searches of 17-22 Dec 2026 in Google Scholar, IEEE Xplore, Crossref, Consensus and Mendeley
Data; Scopus not searched). Every value is as the source reports it; "not in abstract" means only the abstract could
be read and it gives no figure. The last column says how each row was checked. Our own numbers are read from the
committed result files.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "data" / "results"

COLS = ["Study", "Crop and plant part", "Data", "Model", "Reported result", "Split", "Test on other group's data",
        "Checked from"]
LIT = [
    # hyacinth bean (Lablab purpureus)
    ("Seethapathy et al. 2025", "Hyacinth bean, leaf (yellow mosaic vs healthy)", "own", "EfficientNet, MobileNetV3",
     "100% (validation)", "within one dataset", "no", "abstract"),
    ("Alahi et al. 2025", "Bean, leaf (healthy vs diseased); species not named, hyacinth bean by our identification",
     "Mojumdar et al. V1, leaf subset, 2,364 (overlaps our data)", "VGG16, VGG19", "99.37% (VGG16, test)",
     "random 80/20, no validation set", "no", "full text"),
    ("Kumar et al. 2026", "Hyacinth bean, leaf", "Sirajganj 2025 (public)", "BeanXNet", "97.77%", "within one dataset", "no",
     "abstract"),
    # common and kidney bean
    ("Elfatimi et al. 2022", "Common bean, leaf", "iBean (public, 1,296)", "MobileNet, MobileNetV2", "not in abstract",
     "iBean split", "no", "abstract"),
    ("Girmaw and Muluneh 2024", "Common bean, leaf", "own, 1,766", "12-layer CNN vs AlexNet, GoogLeNet, VGG16", "96%",
     "random 70/15/15", "no", "full text"),
    ("Katumba et al. 2024", "Common bean, leaf", "own, 15,335 + 2,800 unknown", "BeanWatchNet + OOD threshold",
     "90% on unseen field images", "held-out field images", "partly (same project)", "abstract"),
    ("Gomez et al. 2024", "Common bean, leaf and pod", "own field images", "YOLOv7, YOLOv8, YOLO-NAS",
     "97.9% mAP (leaf), > 95% (pod)", "70/20/10", "no", "full text"),
    ("Karthik et al. 2025", "Common bean, leaf", "iBean (public)", "PVT + GCADSN", "97.66%", "iBean split", "no", "abstract"),
    ("Wang et al. 2025", "Kidney bean", "own, 340 (1,020 after augmentation)", "EfficientNet-B7 features + SGB", "96.26%",
     "80/20 after augmentation", "no", "full text"),
    ("Anirudh et al. 2026", "Common bean, leaf", "Augmented iBean (public)", "CNN, ResNet18, ViT", "99.0%",
     "80/20 of augmented set", "no", "full text"),
    ("Hasan et al. 2026", "Rice, wheat, bean, leaf", "local public", "MobileNetV2", "97.87%", "random", "no", "abstract"),
    ("Rahaman et al. 2026", "5 crops incl. bean", "21,163, field + public, merged", "custom MobileNetV3-L", "99.37%",
     "random 80/10/10", "no", "full text"),
    ("Rhee and Akinyemi 2026", "Common bean, leaf", "iBean (public)", "several CNNs and ViTs", "91.7–99.2%",
     "official iBean split", "no", "full text (Table 8)"),
    # bottle gourd (Lagenaria siceraria)
    ("Rony et al. 2021", "Bottle gourd, leaf", "own field images", "BottleNet18", "93.99%", "random", "no", "abstract"),
    ("Preotee et al. 2024", "Bottle and bitter gourd + 4 crops, leaf", "Hasan 2024 (public)", "VGG19 + XAI",
     "98.90% (all crops)", "within one dataset", "no", "abstract"),
    ("Nuhash et al. 2025", "Bottle gourd, leaf and fruit", "own, 2,772 (7,000 after augmentation)",
     "10 CNN/ViT + stacking, 4 CAM methods", "99.52%", "70/15/15 after augmentation", "no", "full text"),
    ("Khan et al. 2025", "Bottle and bitter gourd + 4 crops, leaf", "Hasan 2024 (public)", "soft-voting ensemble", "97%",
     "within one dataset", "no", "abstract"),
    ("Shivaraj et al. 2026", "Bottle and bitter gourd, leaf (downy mildew)", "Hasan 2024 (public)",
     "VGG19, DenseNet201, MobileNetV2", "100% (42.6% with noise and lighting changes)", "70/15/15 within one dataset", "no",
     "full text"),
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


def gap_table() -> pd.DataFrame:
    st = pd.read_csv(R / "stress" / "stress_summary.csv")
    bg = st[st.variant == "bg_only"].accuracy_mean * 100
    lf = pd.read_csv(R / "leakfree" / "test_accuracy_by_model.csv")
    ex = pd.read_csv(R / "external" / "external_runs.csv")
    e = ex[(ex.training == "original") & ex.set.isin(["hasan2024", "bg8"])].groupby(["set", "model"]).accuracy_group_weighted.mean() * 100
    eb = pd.read_csv(R / "external_bean" / "external_runs.csv")
    b = eb[(eb.training == "original") & (eb.condition == "raw")].groupby(["set", "model"]).accuracy_group_weighted.mean() * 100
    rng = lambda s: f"{s.min():.0f}–{s.max():.0f}%"  # noqa: E731
    mc = pd.read_csv(Path(__file__).resolve().parents[1] / "figures" / "tables" / "mcnemar_all_pairs.csv")
    m = pd.read_csv(R / "table_test_seed_mean_sd.csv")
    rows = [
        ("G1 Source confounding", "No study in Table 1 reports a test of whether the class can be read from the image source "
         "(file, size, background) when sources are merged", "8 background pixels predict PlantVillage classes at 49% "
         "(chance 2.6%; Noyan 2022); shortcut learning (Geirhos et al. 2020)",
         "metadata-only and border-only classifiers; standardisation; plant-only, background-only and border-only tests; "
         "background-free retraining",
         f"metadata predicts the source 100% → 64% after standardisation; background only gives {rng(bg)} (chance 10%), "
         "about 18–20% after background-free retraining"),
        ("G2 Leakage-aware split", "Images are split at random or within one dataset; no study in Table 1 reports grouping "
         "near-duplicates, bursts or repeat photos of the same object", "Correcting leakage cut 98.70% to 32.77% mAP50 (Gerz et al. 2026); "
         "Kapoor and Narayanan 2023", "near-duplicate and burst groups; flip- and rotation-invariant same-object audit; "
         "leak-free and strict subsets",
         f"91 of 590 test images had a photo of the same object in train/val; accuracy without them {lf.leak_free.min():.2f}–{lf.leak_free.max():.2f}% "
         f"(strict {lf.dino_strict.min():.2f}–{lf.dino_strict.max():.2f}%)"),
        ("G3 External validation", "No hyacinth bean or bottle gourd model is tested on another group's images "
         "without retraining", "Lab-trained models fall to 31% on web images (Mohanty et al. 2016)",
         "4 public sets of other groups, label-matched, no retraining; few-shot adaptation",
         f"bottle gourd: Hasan {rng(e.xs('hasan2024'))}, BG-8 {rng(e.xs('bg8'))}; hyacinth bean: EWU "
         f"{rng(b.xs('ewu2024'))}, Sirajganj {rng(b.xs('sirajganj2025'))}; 20 BG-8 photos per class raise BG-8 to 93–96%"),
        ("G4 Foundation-model baseline", "No study in Table 1 compares a self-supervised foundation model (e.g. DINOv2)",
         "A frozen DINOv2 probe transferred better than a fine-tuned EfficientNet-B0 (Nguyen et al. 2026)",
         "DINOv2 ViT-S/14 linear probe under the same protocol",
         f"test {m.set_index('model').loc['dinov2_small', 'test_accuracy_mean'] * 100:.2f}%; external: Hasan "
         f"{e.xs('hasan2024')['dinov2_small']:.0f}%, BG-8 {e.xs('bg8')['dinov2_small']:.0f}%, EWU "
         f"{b.xs('ewu2024')['dinov2_small']:.0f}%, Sirajganj {b.xs('sirajganj2025')['dinov2_small']:.0f}%"),
        ("G5 Statistical reporting", "Single runs; no seeds, confidence intervals or paired tests",
         "Paired tests are standard for comparing classifiers (Dietterich 1998)",
         "3 seeds; bootstrap 95% CI; exact McNemar with Holm; grouped 5-fold CV",
         f"no pair of models differs (Holm-adjusted p ≥ {mc.p_holm.min():.2f}, 45 pairs)"),
        ("G6 Calibration", "No study in Table 1 reports calibration error", "Confidence stays high while accuracy collapses "
         "under shift (Xiang et al. 2026; Guo et al. 2017)", "expected calibration error (15 bins)",
         f"ECE {m.test_ece_15_mean.min() * 100:.1f}–{m.test_ece_15_mean.max() * 100:.1f}% on the test set"),
        ("G7 Faithful explanations", "Grad-CAM shown on a few picked images, never tested",
         "Saliency maps can look plausible for random models (Adebayo et al. 2018)",
         "Grad-CAM, LayerCAM, Score-CAM; energy on the plant; deletion test against random maps",
         "Grad-CAM and LayerCAM beat random maps in every model; Score-CAM is no better than random for ConvNeXt-T, Swin-T "
         "and EfficientNetV2-B0"),
        ("G8 Plant parts", "Almost no study covers leaves with pods and fruits", "Pods: Gomez et al. 2024 (one "
         "disease); fruit: Nuhash et al. 2025 (bottle gourd)", "leaf, pod and fruit classes in one model",
         "per-class F1 for every part (Fig. 4d)"),
    ]
    return pd.DataFrame(rows, columns=["Gap", "Missing in published work", "Why it matters", "What this study does",
                                       "Result here"])


if __name__ == "__main__":
    print(lit_table().to_string()); print(gap_table().to_string())
