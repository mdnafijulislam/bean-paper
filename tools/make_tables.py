"""Draft of every paper table (main T1-T13, supplementary TS1-TS12) as formatted CSV.

    python tools/make_tables.py         # writes figures/tables/T*.csv and figures/tables/index.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from beanpaper.config import CLASSES, PLANT_PART  # noqa: E402
from make_figures import NAME, ORDER, disp  # noqa: E402

R = ROOT / "data" / "results"
A = ROOT / "data" / "audit"
OUT = ROOT / "figures" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
INDEX: list[dict] = []


def put(tid, title, df, note=""):
    df.to_csv(OUT / f"{tid}.csv", index=False)
    INDEX.append({"id": tid, "title": title, "note": note, "file": f"{tid}.csv"})


def pm(m, s, k=2, mul=100):
    return f"{m * mul:.{k}f} ± {s * mul:.{k}f}"


def mlabel(df, col="model"):
    df = df[df[col].isin(ORDER)].copy()
    df["_o"] = df[col].map(ORDER.index)
    return df.sort_values("_o").drop(columns="_o")


def t_dataset():
    man = pd.read_csv(A / "split_manifest.csv")
    g = pd.read_csv(R / "leakfree" / "groups_per_class.csv").set_index("label")
    src = {"public_[37]": "Mojumdar et al. (PNG)", "authors_phone": "Authors (phone JPG)"}
    rows = []
    for c in CLASSES:
        d = man[man.label == c]
        rows.append({"Class": disp(c), "Crop": "Hyacinth bean" if not c.startswith("Gourd") else "Bottle gourd",
                     "Plant part": PLANT_PART[c],
                     "Source": " + ".join(f"{src[s]} {n}" for s, n in d.source_guess.value_counts().items()),
                     "Kept": len(d), "Train": (d.split == "train").sum(), "Val": (d.split == "val").sum(),
                     "Test": (d.split == "test").sum(),
                     "Distinct objects (same-object groups)": int(g.loc[c, "objects"]) if c in g.index else len(d)})
    df = pd.DataFrame(rows)
    df.loc[len(df)] = ["Total", "", "", "", df.Kept.sum(), df.Train.sum(), df.Val.sum(), df.Test.sum(),
                       df.iloc[:, -1].sum()]
    put("T1", "Dataset: classes, plant part, source and grouped split", df,
        "4,154 files; 32 exact duplicates removed. Same-object groups use the 4-bit rotation/flip-invariant hash (a lower bound on distinct objects; look-alike pods can be joined).")


def t_literature():
    df = pd.DataFrame([
        ["Nuhash et al. 2025", "Bottle gourd leaf + fruit", "own", "99.52", "same dataset", "no"],
        ["Preotee et al. 2024 (ICCIT)", "Bottle gourd leaf", "Hasan 2024 (public)", "98.90", "same dataset", "no"],
        ["Khan et al. 2025 (SPICSCON)", "Bottle gourd leaf", "Hasan 2024 (public)", "97", "same dataset", "no"],
        ["Shivaraj et al. 2026", "Bottle gourd", "own", "100 (42.6 under noise/lighting)", "same dataset", "no"],
        ["BeanXNet 2026", "Hyacinth bean leaf", "Sirajganj 2025", "97.77", "same dataset", "no"],
        ["Rhee & Akinyemi 2026 (Table 8)", "iBean (common bean)", "iBean", "91.7–99.2", "official split", "no"],
        ["This work", "Hyacinth bean leaf + pod; bottle gourd leaf + fruit", "own + Mojumdar et al.",
         "99.38–100 (leak-free 99.47–100)", "grouped split + same-object audit", "yes, 4 public sets"],
    ], columns=["Study", "Crop / parts", "Data", "Reported accuracy (%)", "Split", "External test"])
    put("T2", "Comparison with published studies", df,
        "DRAFT: values copied from the literature census; each will be re-checked against the paper before submission.")


def t_hyper():
    rows = []
    for m in ORDER:
        c = json.load(open(R / "run_configs" / f"{m}_seed42.json"))
        rows.append({"Model": NAME[m], "timm weights": c.get("timm_name", "from scratch"), "Mode": c["mode"],
                     "Input": c["img_size"], "Batch": c["batch_size"],
                     "Stage 1 (frozen) epochs / lr": f"{c['stage1_epochs']} / {c['stage1_lr']}" if c["mode"] == "finetune" else "–",
                     "Stage 2 epochs / lr backbone / head": f"{c['stage2_epochs']} / {c['lr_backbone']:g} / {c['lr_head']:g}" if c["mode"] == "finetune"
                     else (f"{c['probe_epochs']} / – / {c['probe_lr']} (linear probe)" if c["mode"] == "linear_probe" else f"{c['scratch_epochs']} / {c['scratch_lr']}"),
                     "Patience": c["scratch_patience"] if c["mode"] == "scratch" else c["patience"],
                     "Weight decay": c["weight_decay"], "Label smoothing": c["label_smoothing"], "Dropout": c["drop_rate"]})
    put("T3", "Training settings (identical for seeds 42, 123, 2025)", pd.DataFrame(rows),
        "AdamW, cosine schedule with 1 warm-up epoch, AMP, class-weighted cross-entropy, model selection on validation macro-F1; augmentation on training images only.")


def t_main():
    t = pd.read_csv(R / "table_test_seed_mean_sd.csv")
    ci = pd.read_csv(R / "bootstrap_ci_test.csv")
    rows = []
    for m in ORDER:
        r = t[t.model == m].iloc[0]
        a = ci[(ci.model == m) & (ci.metric == "accuracy")].iloc[0]
        rows.append({"Model": NAME[m], "Accuracy (%)": pm(r.test_accuracy_mean, r.test_accuracy_sd),
                     "95% CI (bootstrap)": f"{a.ci_low * 100:.2f}–{a.ci_high * 100:.2f}",
                     "Macro-F1 (%)": pm(r.test_macro_f1_mean, r.test_macro_f1_sd),
                     "Balanced acc. (%)": pm(r.test_balanced_accuracy_mean, r.test_balanced_accuracy_sd),
                     "MCC": f"{r.test_mcc_mean:.4f}", "Cohen κ": f"{r.test_cohen_kappa_mean:.4f}",
                     "Macro ROC-AUC": f"{r.test_macro_roc_auc_ovr_mean:.5f}",
                     "Log loss": f"{r.test_log_loss_mean:.3f}", "ECE (%)": f"{r.test_ece_15_mean * 100:.1f}"})
    put("T4", "Test-set results (590 images, mean ± SD over 3 seeds)", pd.DataFrame(rows),
        "High ECE with near-perfect accuracy = under-confidence from label smoothing (Fig. S reliability).")


def t_compute():
    t = mlabel(pd.read_csv(R / "table_compute.csv"))
    put("T5", "Model size and cost", pd.DataFrame({
        "Model": t.label, "Parameters (M)": t.params_M.round(2), "GMACs": t.gmacs.round(2),
        "CPU latency (ms/image)": [f"{a:.1f} ± {b:.1f}" for a, b in zip(t.cpu_ms_mean, t.cpu_ms_sd)],
        "GPU throughput (img/s, T4)": t.gpu_img_s.round(0).astype(int), "Training time (min)": t.train_min_mean.round(1)}),
        "CPU: Kaggle CPU, batch 1, 100 iterations.")


def t_leak():
    t = pd.read_csv(R / "leakfree" / "test_accuracy_by_model.csv")
    t = mlabel(t)
    put("T6", "Accuracy on test subsets without a photo of the same object in train/val (%, mean of 3 seeds)", pd.DataFrame({
        "Model": t.model.map(NAME), "Full test (590)": t.full, "Leak-free (499)": t.leak_free,
        "DINOv2-strict (344)": t.dino_strict, "Leak-free, no Bacterial Pathogen": t.leak_free_noBP}),
        "Leak-free = test images whose same-object group has no train/val member. DINOv2-strict also drops images whose nearest training image is as similar as known repeat photos.")
    lk = pd.read_csv(R / "leakfree" / "old_split_invariant_leak.csv")
    lk = lk[lk.threshold == 4]
    put("TS1", "Repeat photos across the split per class (4-bit invariant hash)", lk.rename(columns={
        "invariant_groups": "same-object groups", "test_with_twin_in_train_or_val": "test images with a repeat in train/val"}))


def t_cv():
    t = pd.read_csv(R / "cv" / "cv_summary.csv")
    put("T7", "Grouped 5-fold cross-validation (%, mean ± SD over folds)", pd.DataFrame({
        "Model": t.label, "Accuracy": [f"{a:.2f} ± {b:.2f}" for a, b in zip(t.test_accuracy_mean, t.test_accuracy_std)],
        "Worst fold acc.": t.test_accuracy_min,
        "Macro-F1": [f"{a:.2f} ± {b:.2f}" for a, b in zip(t.test_macro_f1_mean, t.test_macro_f1_std)],
        "MCC (×100)": [f"{a:.2f} ± {b:.2f}" for a, b in zip(t.test_mcc_mean, t.test_mcc_std)]}))
    put("TS2", "Cross-validation accuracy per fold (%)", pd.read_csv(R / "cv" / "cv_per_fold_accuracy.csv"))


def t_stress():
    st = pd.read_csv(R / "stress" / "stress_summary.csv")
    vs = [("original", "Clean"), ("fg_white", "Plant on white"), ("fg_grey", "Plant on grey"), ("bg_only", "Background only"),
          ("border_only", "Border only"), ("blur_8", "Blur σ 8"), ("noise_40", "Noise σ 40"), ("jpeg_10", "JPEG q10"),
          ("bright_down_0.4", "Brightness ×0.4"), ("contrast_0.4", "Contrast ×0.4")]
    rows = []
    for m in ORDER:
        d = st[st.model == m].set_index("variant")
        rows.append({"Model": NAME[m]} | {lab: f"{d.loc[v, 'accuracy_mean'] * 100:.1f}" for v, lab in vs if v in d.index})
    put("T8", "Stress tests: test accuracy (%) under background removal and corruptions (mean of 3 seeds)", pd.DataFrame(rows),
        "Chance = 10%. All 25 variants in Table S3 and Fig. S stress.")
    w = pd.read_csv(R / "stress" / "stress_accuracy_wide.csv")
    put("TS3", "All stress variants, every model (accuracy)", w)
    put("TS4", "Background-only and border-only accuracy per class (%)", pd.read_csv(R / "stress" / "stress_background_per_class.csv"))


def t_nobg():
    put("T9", "Original vs background-free training (test accuracy %, mean ± SD of 3 seeds)", pd.read_csv(R / "nobg" / "original_vs_nobg.csv"),
        "Background-free models trained on IS-Net plant-on-white images; 92 images whose mask failed were dropped (Table S5).")
    d = pd.read_csv(R / "nobg" / "dropped_images.csv")
    put("TS5", "Images dropped from background-free training (failed masks) per class",
        d.groupby(d.columns[1] if "label" not in d.columns else "label").size().reset_index(name="dropped"))


def t_xai():
    e = pd.read_csv(R / "gradcam" / "energy_ratio.csv")
    f = pd.read_csv(R / "gradcam" / "faithfulness_deletion.csv")
    t = e.merge(f, on=["Model", "training"])
    put("T10", "Explanation quality: energy on plant ÷ plant area (median) and deletion AUC (lower = more faithful)", t[[
        "Model", "training", "gradcam_ratio_median", "layercam_ratio_median", "scorecam_ratio_median",
        "deletion_gradcam", "deletion_layercam", "deletion_scorecam", "deletion_random"]].rename(columns=lambda c: c.replace("_", " ")),
        "All Grad-CAM and LayerCAM deletion curves differ from random (p < 0.001).")


def t_external():
    g = pd.read_csv(R / "external" / "external_summary.csv", header=[0, 1], index_col=[0, 1, 2])
    b = pd.read_csv(R / "external_bean" / "external_summary.csv", header=[0, 1], index_col=[0, 1, 2, 3])
    rows = []
    for (s, mdl, tr), r in g.iterrows():
        rows.append({"Set": {"hasan2024": "Hasan 2024 (bottle gourd)", "bg8": "BG-8 (bottle gourd)"}.get(s, s), "Condition": "raw",
                     "Model": mdl, "Training": tr, "Accuracy (%)": f"{r[('accuracy', 'mean')]:.1f} ± {r[('accuracy', 'std')]:.1f}",
                     "Group-weighted (%)": f"{r[('accuracy_group_weighted', 'mean')]:.1f}",
                     "Crop-known (%)": f"{r[('accuracy_same_crop', 'mean')]:.1f}"})
    for (s, cnd, mdl, tr), r in b.iterrows():
        rows.append({"Set": {"ewu2024": "EWU 2024 (hyacinth bean)", "sirajganj2025": "Sirajganj 2025 (hyacinth bean)"}.get(s, s),
                     "Condition": cnd.replace("_", " "), "Model": mdl, "Training": tr,
                     "Accuracy (%)": f"{r[('accuracy', 'mean')]:.1f} ± {r[('accuracy', 'std')]:.1f}",
                     "Group-weighted (%)": f"{r[('accuracy_group_weighted', 'mean')]:.1f}",
                     "Crop-known (%)": f"{r[('accuracy_same_crop', 'mean')]:.1f}"})
    put("T11", "External test on four public sets from other groups, no retraining (mean ± SD of 3 seeds)", pd.DataFrame(rows),
        "Only label-matched classes scored. Crop-known = prediction restricted to the classes of the right crop.")
    put("TS6", "External sets: images expected and found", pd.concat([pd.read_csv(R / "external" / "external_counts.csv"),
                                                                     pd.read_csv(R / "external_bean" / "external_counts.csv")]))
    w = pd.read_csv(R / "extra" / "where_predictions_go.csv")
    w[CLASSES] = w[CLASSES].round(1)
    put("TS7", "Classes predicted for the external photographs (% of images, mean over the ten original models)",
        w.rename(columns={"condition": "variant"}).replace({"variant": {"raw": "raw photo", "plant_on_white": "plant on white"}}))
    gs = pd.read_csv(R / "external_bean" / "gap_sensitivity.csv").query("training == 'original'").groupby(["set", "condition", "gap_s"]).agg(
        groups=("groups", "mean"), acc=("accuracy_group_weighted", "mean")).reset_index()
    gs["acc"] = (gs.acc * 100).round(1)
    put("TS8", "External hyacinth bean: burst-gap sensitivity (mean over the ten original models)", gs)


def t_adapt():
    a = pd.read_csv(R / "adapt" / "adapt_summary.csv", header=[0, 1], index_col=[0, 1, 2, 3])
    rows = []
    for (src, m, on, k), r in a.iterrows():
        rows.append({"Scored on": src, "Model": NAME.get(m, m), "Adapted on": on, "k per class": k,
                     "Query accuracy (%)": f"{r[('query_accuracy', 'mean')]:.1f} ± {r[('query_accuracy', 'std')]:.1f}",
                     "Group-weighted (%)": f"{r[('query_accuracy_group_weighted', 'mean')]:.1f}"})
    put("T12", "Few-shot adaptation to external bottle-gourd sets (3 draws)", pd.DataFrame(rows),
        "k = 0 rows are controls (no adaptation; or extra training on our data only). Hasan in-set results are confounded by capture session.")


def t_ibean():
    b = pd.read_csv(R / "benchmark" / "benchmark_summary.csv", header=[0, 1], index_col=[0, 1])
    rows = [{"Split": s, "Model": m, "Accuracy (%)": f"{r[('test_accuracy', 'mean')]:.2f} ± {r[('test_accuracy', 'std')]:.2f}",
             "Macro-F1 (%)": f"{r[('test_macro_f1', 'mean')]:.2f}"} for (s, m), r in b.iterrows()]
    put("T13", "Public benchmark iBean (same 10 models and training recipe)", pd.DataFrame(rows),
        "Official split (128 test) and our grouped split (195 test). No duplicates found in iBean.")


def _extra():
    """Tables from tools/extra_checks.py."""
    X = R / "extra"
    nm = lambda d: d.assign(Model=d.model.map(NAME)).set_index("model").loc[ORDER].reset_index(drop=True)  # noqa: E731
    pct = lambda s: s.map("{:.1f}".format)  # noqa: E731
    c = nm(pd.read_csv(X / "calibration.csv"))
    put("TS18", "Calibration on the test set before and after temperature scaling",
        pd.DataFrame({"Model": c.Model, "Accuracy (%)": c.accuracy.map("{:.2f}".format), "Mean confidence (%)": pct(c.confidence),
                      "ECE (%)": pct(c.ece), "Temperature": c.temperature.map("{:.2f}".format),
                      "Mean confidence, scaled (%)": pct(c.confidence_scaled), "ECE, scaled (%)": c.ece_scaled.map("{:.2f}".format)}))
    e, i = pd.read_csv(X / "external_confidence.csv"), pd.read_csv(X / "external_ci.csv")
    sets = {"hasan2024": "Hasan (gourd)", "bg8": "BG-8 (gourd)", "ewu2024": "EWU (bean)", "sirajganj2025": "Sirajganj (bean)"}
    g = pd.read_csv(X / "group_ci.csv").set_index("model").loc[ORDER]
    ci = lambda a, lo, hi, n: f"{a:.{n}f} ({lo:.{n}f}–{hi:.{n}f})"  # noqa: E731
    w = pd.DataFrame({"Model": [NAME[m] for m in ORDER],
                      "Test, by image": [ci(r.accuracy, r.image_low, r.image_high, 2) for r in g.itertuples()],
                      "Test, by object": [ci(r.accuracy, r.group_low, r.group_high, 2) for r in g.itertuples()]})
    for s, t in sets.items():
        x = i[i.set == s].set_index("model").loc[ORDER]
        w[t] = [ci(r.accuracy, r.low, r.high, 1) for r in x.itertuples()]
    put("TS19", "95% confidence intervals of test and external accuracy", w)
    f = pd.DataFrame({"Model": [NAME[m] for m in ORDER]})
    for s, t in sets.items():
        x = e[e.set == s].set_index("model").loc[ORDER]
        f[t] = [f"{r.confidence:.0f} / {r.confidence_wrong:.0f} / {r.ece:.0f}" for r in x.itertuples()]
    put("TS20", "Confidence on external photographs", f)
    lf = pd.read_csv(X / "leakfree_conditions.csv")
    lab = {"original": "original", "fg_white": "plant on white", "fg_grey": "plant on grey", "bg_only": "background only",
           "border_only": "border only", "bright_down": "brightness ×", "bright_up": "brightness ×", "contrast": "contrast ×",
           "blur": "blur radius ", "noise": "noise σ = ", "jpeg": "JPEG quality "}
    name = lambda v: lab.get(v) or lab[v.rsplit("_", 1)[0]] + v.rsplit("_", 1)[1]  # noqa: E731
    put("TS21", "Background and corruption tests on all, leak-free and strict test images",
        pd.DataFrame({"Condition": lf.variant.map(name), "All test images": pct(lf.full), "Leak-free": pct(lf.leak_free),
                      "Strict": pct(lf.strict), "Largest change of one model (points)": pct(lf.largest_change_of_a_model)}))


def t_supp():
    rows = []
    for m in ORDER:
        for s in ["seed42", "seed123", "seed2025"]:
            p = pd.read_csv(R / "main" / m / s / "per_class_test.csv")
            rows.append(p.assign(model=m))
    p = pd.concat(rows).groupby(["model", "class"])[["precision", "recall", "f1"]].mean().reset_index()
    p = mlabel(p); p["model"] = p.model.map(NAME)
    p[["precision", "recall", "f1"]] = (p[["precision", "recall", "f1"]] * 100).round(2)
    put("TS9", "Per-class precision, recall and F1 on the test set (%, mean of 3 seeds)", p)
    put("TS10", "Source-confound tests: classifiers on metadata or border colour only", pd.read_csv(A / "confound_tests.csv"))
    put("TS11", "Image quality per class and source (median [IQR])", pd.read_csv(A / "quality_by_class_source.csv"))
    put("TS12", "Bean_Healthy accuracy by photo source", pd.read_csv(R / "source" / "bean_healthy_by_source.csv"))
    put("TS13", "Paired difference in macro-F1, best model vs others (bootstrap 95% CI)", pd.read_csv(R / "paired_diff_ci_macro_f1.csv"))
    if (OUT / "mcnemar_all_pairs.csv").exists():
        put("TS14", "McNemar tests, all 45 model pairs (majority vote of seeds, Holm)", pd.read_csv(OUT / "mcnemar_all_pairs.csv"))
    put("TS15", "Gain from fine-tuning (test macro-F1 of the stage-1 and stage-2 checkpoints)", pd.read_csv(R / "table_before_after_finetune.csv"))
    put("TS16", "Phone and capture date of the own photos per class (camera tags of the original files)",
        pd.read_csv(A / "phone_camera_per_class.csv"), "No camera tag: re-saved files; the phone was stated by the authors, the date is not known.")
    put("TS17", "Leak-free accuracy per class (%)", pd.read_csv(R / "leakfree" / "test_accuracy_by_class.csv"))
    _extra()


def t_webapp():
    """Values come from the result files of the app repository (webapp_tools/results), copied to data/results/webapp, and from
    the app's own speed test on two phones and an author's PC (speed_devices.json)."""
    acc, sc, sp, off, dev = (json.loads((R / "webapp" / f"{k}.json").read_text()) for k in ("accuracy", "scope", "speed", "offline", "speed_devices"))
    assert dev["model"] == "ConvNeXt-T, notebook 15", "speed_devices.json holds the times of another app model"
    extra = sp["model_ms_with_map"] - sp["model_ms_without_map"]
    share = lambda k, n: f"{k}/{n} ({100 * k / n:.1f}%)"  # noqa: E731
    every = lambda name, how, v: [name, how, v, v, v, v]  # noqa: E731
    comp = lambda name, how, v: [name, how, "–", "–", "–", v]  # noqa: E731
    ms = lambda name, how, k: [name, how, *(f"{d[k]['median']:.0f} ({d[k]['p95']:.0f})" for d in (dev["android"], dev["iphone"], dev["pc"], sp))]  # noqa: E731
    assert acc["shown"] == acc["shown_correct"]
    kinds = {k.split()[0]: v for k, v in sc.items()}
    own, leaf, rest = kinds.pop("bean"), kinds.pop("single"), list(kinds.values())
    n, ok = lambda k: k["photos"], lambda k: k.get("ok", 0)  # noqa: E731
    ans = pd.read_csv(R / "webapp" / "scope_predictions.csv"); ans = ans[ans["kind"].str.startswith("bean or")]
    right = sum(p in f for f, p in zip(ans["file"], ans["app_pred"].where(ans["state"] == "ok", "none")))
    small = json.loads((R / "webapp" / "labelled.json").read_text())["small plant on dark cloth, test"]
    rows = [
        every("Model file (MB)", "ONNX file with the LayerCAM step", f"{sp['model_file_MB']:.1f}"),
        every("First download (MB)", "all files of the app, as sent by the web server", f"{json.loads((R / 'webapp' / 'download.json').read_text())['sent_MB']:.1f}"),
        ["Model start (s)", "after the download", *(f"{t / 1000:.1f}" for t in (dev["android"]["startMs"], dev["iphone"]["startMs"], dev["pc"]["startMs"], sp["model_start_ms_first_visit"]))],
        ms("Whole check of one photo (ms)", f"repeated runs on one {sp['photo'].replace('x', '×')} photo", "total"),
        ms("Opening the photo (ms)", "part of the whole check: JPEG decoding", "decode"),
        ms("Preprocessing (ms)", "part of the whole check: finding the plant, resize and centre crop", "prepare"),
        ms("Model and map (ms)", "part of the whole check: ConvNeXt-T with LayerCAM", "model"),
        comp("Extra time for the map (ms)", "model with and without LayerCAM, difference of medians", f"{extra:.1f}" if extra >= 1 else "not measurable"),
        comp("App ready, later visit (s)", "page opened from the browser cache", f"{sp['ready_ms_later_visit'] / 1000:.2f}"),
        comp("Peak memory (MB)", "browser process that shows the app, after one photo", f"{sp['renderer_peak_memory_MB']:.0f}"),
        comp("Correct class", "590 test photos sent through the app", share(acc["app_correct"], acc["photos"])),
        comp("Same class as in the notebook", "590 test photos, saved test predictions", share(acc["same_class_as_notebook"], acc["photos"])),
        comp("Class shown", "590 test photos; every class shown is right", share(acc["shown"], acc["photos"])),
        comp("Correct class shown, small plants", f"{small['photos']} test photos, plant made small on dark cloth; {small['wrong name']} got a wrong class", share(small["right"], small["photos"])),
        comp("Correct class shown, other groups", f"48 photos of the four external sets (three used in training); {ok(own) - right} got a wrong class", share(right, n(own))),
        comp("Class shown, leaves of other plants", "238 single leaves on white (Flavia)", share(ok(leaf), n(leaf))),
        comp("Class shown, other photos", f"{sum(map(n, rest)):,} photos: other plants, vegetables, scenes, drawings, people, animals, objects", share(sum(map(ok, rest)), sum(map(n, rest)))),
        comp("Works without internet", "second visit with the server switched off", "yes" if off["works_without_network"] else "no"),
    ]
    put("T14", "Web app measurements", pd.DataFrame(rows, columns=["Measurement", "How it was measured", "Redmi Note 11", "iPhone 14 Plus", "Windows PC", "Test computer"]),
        f"Test computer: {sp['cores']} cores, {sp['cpu'].replace('(R)', '')}, {sp['browser']}, {sp['runs']} runs. {dev['android']['device']} (8 cores, 4 GB), {dev['iphone']['device']} and PC "
        f"(4 cores, 8 GB): Chrome 159, {dev['android']['runs']} runs each. One thread, no GPU. Times per photo: median (95th percentile).")


def main():
    for f in [t_dataset, t_literature, t_hyper, t_main, t_compute, t_leak, t_cv, t_stress, t_nobg, t_xai, t_external,
              t_adapt, t_ibean, t_webapp, t_supp]:
        try:
            f(); print("ok", f.__name__)
        except Exception as e:
            print("FAIL", f.__name__, type(e).__name__, e)
    INDEX.sort(key=lambda d: (d["id"].startswith("TS"), int(d["id"].lstrip("TS"))))
    json.dump(INDEX, open(OUT / "index.json", "w"), indent=1)


if __name__ == "__main__":
    main()
