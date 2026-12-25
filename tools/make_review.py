"""Review PDF of the full draft: experiment map, all figures with captions, all tables.

    python tools/make_figures.py && python tools/make_supp.py && python tools/make_tables.py
    python tools/make_review.py OUT.pdf
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "figures"
T = F / "tables"

# (id, file stem, caption, notebook, new in this draft?)
MAIN = [
    ("1", "fig_workflow", "Study workflow: data, audit, training, stress and explanation, out-of-dataset evaluation.", "all", False),
    ("2", "fig_dataset", "Dataset. a, example photos per class (draft thumbnails; final photos from notebook 13). b, images per class by source. c, grouped 70/15/15 split.", "01", True),
    ("3", "fig_copies_leakage", "Repeat photos of the same object in the source data and how many test images have a repeat in train/val; accuracy on the leak-free subsets.", "01, 12", False),
    ("4", "fig_results", "Main results: test accuracy with 95% CI on full, leak-free and DINOv2-strict test; 5-fold CV; CPU latency and size.", "02, 08", False),
    ("5", "fig_confusion_perclass", "a, confusion matrix of ConvNeXt-T (3 seeds pooled). b, per-class F1 of all models.", "02", True),
    ("6", "fig_shortcut", "Shortcut check: accuracy from background only / border only, per class.", "05", False),
    ("7", "fig_robustness", "Robustness to blur, noise, JPEG, brightness, contrast and background removal.", "05, 06", False),
    ("8", "fig_xai_maps", "LayerCAM maps of all 10 models on one test image per class.", "07", True),
    ("9", "fig_xai_metrics", "Explanation quality: energy on plant vs plant area, deletion faithfulness vs random.", "07", False),
    ("10", "fig_external", "External test on four public sets from other groups, no retraining (raw and plant-on-white).", "09, 10", False),
    ("11", "fig_external_where", "Where the external predictions go (misprediction targets).", "09, 10", False),
    ("12", "fig_fewshot", "Few-shot adaptation (k = 5/10/20 per class) with controls and forgetting check.", "11", False),
    ("13", "fig_webapp", "Web app (PLACEHOLDER): upload, result and explanation screens, and how a photo flows through the app.", "web app", True),
]
SUPP = [
    ("S1", "figS_quality", "Image-quality statistics per class and source.", "03", True),
    ("S2", "figS_audit_phash", "Near-duplicate audit: pHash distance of candidate pairs.", "01", True),
    ("S3", "figS_audit_colour", "Near-duplicate audit: colour distance.", "01", True),
    ("S4", "figS_audit_size", "Image size/format by source.", "01", True),
    ("S5", "figS_group_sheets", "Same-object groups per class (photos of one leaf or pod; smooth pods can be over-merged).", "01", True),
    ("S6", "figS_invariant_pairs", "Closest same-object pairs found by the invariant hash.", "01", True),
    ("S7", "figS_nearest", "DINOv2 nearest training image for leak-free test images.", "01", True),
    ("S8", "figS_leakfree_class", "Per-class accuracy on full, leak-free and strict subsets.", "01, 02", True),
    ("S9", "figS_training_curves", "Training/validation accuracy curves, all models and seeds.", "02", True),
    ("S10", "figS_loss_curves", "Loss curves.", "02", True),
    ("S11", "figS_finetune_gain", "Gain from fine-tuning over frozen backbone.", "02", True),
    ("S12", "figS_confusion_all", "Confusion matrices of all 10 models.", "02", True),
    ("S13", "figS_roc_pr", "ROC and precision–recall curves.", "02", True),
    ("S14", "figS_reliability", "Reliability diagrams and ECE.", "02", True),
    ("S15", "figS_tsne", "t-SNE of learned features.", "02", True),
    ("S16", "figS_mcnemar", "McNemar tests, all 45 model pairs.", "02", True),
    ("S17", "figS_cv", "Grouped 5-fold CV per fold, and pooled CV confusion of the weakest model.", "08", True),
    ("S18", "figS_source", "Bean_Healthy accuracy by photo source.", "02 + source analysis", True),
    ("S19", "figS_stress_all", "Every corruption level, every model.", "05", True),
    ("S20", "figS_mask_check", "Plant masks used in the background stress tests.", "05", True),
    ("S21", "figS_nobg_examples", "Background-free training images.", "06", True),
    ("S22", "figS_nobg", "Mask area per class; original vs background-free training.", "06", True),
    ("S23", "figS_gradcam", "Grad-CAM maps, all models.", "07", True),
    ("S24", "figS_scorecam", "Score-CAM maps, all models.", "07", True),
    ("S25", "figS_layercam_nobg", "LayerCAM, original vs background-free models.", "07", True),
    ("S26", "figS_cam_energy", "LayerCAM energy ratio per class.", "07", True),
    ("S27", "figS_gap_sensitivity", "External hyacinth bean: sensitivity to the burst-grouping gap.", "10", True),
    ("S28", "figS_external_bean_groups", "External hyacinth bean sets: capture bursts.", "10", True),
    ("S29", "figS_ibean", "iBean benchmark, official and grouped split.", "04", False),
]
PLACEHOLDER = [
    ("2a", "Final class photos (6 per class, 900 px)", "13"),
    ("3", "Same-object examples at full resolution", "13"),
    ("1", "Illustrated workflow with real photos", "13"),
    ("10", "Example photos of the four external sets", "13"),
    ("13", "Web app screenshots and flow", "web app"),
    ("Table 14", "Web app measurements (proposed list; values from the finished app)", "web app"),
]


def table_html(csv, max_rows=60):
    d = pd.read_csv(csv)
    more = len(d) - max_rows
    d = d.head(max_rows)
    h = d.to_html(index=False, na_rep="", border=0, float_format=lambda v: f"{v:.4g}")
    if more > 0:
        h += f"<p class=note>… {more} more rows in {csv.name}</p>"
    return h


def fig(i, stem, cap, nb, new, prefix="Fig."):
    p = F / f"{stem}.png"
    tag = "<span class=new>NEW</span>" if new else ""
    if not p.exists():
        return f"<div class=fig><p class=miss>{prefix} {i}: {stem} missing</p></div>"
    small = Path("/tmp/review_img") / f"{stem}.jpg"
    small.parent.mkdir(exist_ok=True)
    from PIL import Image
    im = Image.open(p).convert("RGB"); im.thumbnail((2000, 2600)); im.save(small, quality=88)
    return (f"<div class=fig><img src='{small.as_uri()}'><p><b>{prefix} {i}.</b> {html.escape(cap)} "
            f"<i>(notebook {nb})</i> {tag}</p></div>")


def main(out):
    idx = json.load(open(T / "index.json"))
    tm = {t["id"]: t for t in idx}
    rows = "".join(f"<tr><td>Fig. {i}</td><td>{html.escape(c.split('.')[0])}</td><td>{nb}</td><td>{'NEW' if n else ''}</td></tr>"
                   for i, s, c, nb, n in MAIN + SUPP)
    rows += "".join(f"<tr><td>{t['id'].replace('TS', 'Table S').replace('T', 'Table ')}</td><td>{html.escape(t['title'])}</td><td></td><td>NEW</td></tr>"
                    for t in idx)
    ph = "".join(f"<li>{'' if a.startswith('Table') else 'Fig. '}{a}: {html.escape(b)} (notebook {c})</li>" for a, b, c in PLACEHOLDER)
    body = [f"""<h1>Draft figures and tables (basic draft, design pass later)</h1>
<p>Hyacinth bean (<i>Lablab purpureus</i>) and bottle gourd (<i>Lagenaria siceraria</i>) disease recognition.
{len(MAIN)} main figures, {len(SUPP)} supplementary figures, {sum(not t['id'].startswith('TS') for t in idx)} main tables,
{sum(t['id'].startswith('TS') for t in idx)} supplementary tables. NEW = not in the previous draft.</p>
<h2>Placeholders (waiting for notebook 13 or the web app)</h2><ul>{ph}</ul>
<h2>Map: every item</h2><table class=map><tr><th>Item</th><th>Content</th><th>Notebook</th><th></th></tr>{rows}</table>
<h2 class=pb>Main figures</h2>"""]
    body += [fig(*m) for m in MAIN]
    body.append("<h2 class=pb>Main tables</h2>")
    for t in idx:
        if t["id"].startswith("TS"):
            continue
        body.append(f"<div class=tab><p><b>Table {t['id'][1:]}.</b> {html.escape(t['title'])}</p>{table_html(T / t['file'])}"
                    f"<p class=note>{html.escape(t['note'])}</p></div>")
    body.append("<h2 class=pb>Supplementary figures</h2>")
    body += [fig(*m, prefix="Fig.") for m in SUPP]
    body.append("<h2 class=pb>Supplementary tables</h2>")
    for t in idx:
        if t["id"].startswith("TS"):
            body.append(f"<div class=tab><p><b>Table S{t['id'][2:]}.</b> {html.escape(t['title'])}</p>{table_html(T / t['file'], 40)}"
                        f"<p class=note>{html.escape(t['note'])}</p></div>")
    css = """@page{size:A4;margin:12mm}body{font-family:Arial,sans-serif;font-size:9pt;margin:0}h1{font-size:15pt}h2{font-size:12pt;margin-top:14pt}
.pb{page-break-before:always}.fig{page-break-inside:avoid;margin:10pt 0}.fig img{max-width:100%;max-height:225mm}
.fig p{margin:3pt 0}.new{background:#d94801;color:#fff;padding:0 3pt;border-radius:2pt;font-size:7pt}
table{border-collapse:collapse;font-size:6.5pt;margin:3pt 0}td,th{border-bottom:0.5pt solid #ccc;padding:1.5pt 4pt;text-align:left}
th{border-bottom:1pt solid #333}.tab{margin:10pt 0;page-break-inside:avoid}.note{color:#555;font-size:7pt}
.map{font-size:7.5pt}.miss{color:red}"""
    page = F / "_review.html"
    page.write_text(f"<html><head><meta charset=utf-8><style>{css}</style></head><body>{''.join(body)}</body></html>")
    import os
    import subprocess
    chrome = os.environ.get("CHROME", "/opt/pw-browsers/chromium")
    subprocess.run([chrome, "--headless", "--no-sandbox", "--no-pdf-header-footer", f"--print-to-pdf={out}",
                    page.as_uri()], check=True, capture_output=True, timeout=600)
    page.unlink()
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(F / "draft_review.pdf"))
