"""Supplementary Information PDF (one file): map page, Figs S1-S31, Tables S1-S30, all portrait.

    python tools/make_supp.py && python tools/make_tables.py && python tools/make_supplement.py OUT.pdf

Numbering of Figs S1-S29 and Tables S1-S17 is kept from the first full draft; the old main tables that
left the main paper follow as Tables S18-S30.
"""
from __future__ import annotations

import html
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
from beanpaper.config import CLASSES  # noqa: E402
from make_figures import NAME  # noqa: E402
from make_main import ABBR, SHORT  # noqa: E402
from make_review import SUPP  # noqa: E402

F, T = ROOT / "figures", ROOT / "figures" / "tables"
FIGS = SUPP + [("S30", "figS_layercam_all", "LayerCAM maps of all 10 models on one test photo of every class (Fig. 6a shows 6 classes).", "07", True),
               ("S31", "fig_webapp", "Web app (placeholder until the app is built): upload, result and explanation screens and processing flow.", "web app", True),
               ("S32", "figS_copy_examples", "One copy group per class at full resolution; frame colour shows the split of each copy (train blue, validation orange, test green).", "13", True),
               ("S33", "figS_external_examples", "Example photos of the four external test sets (Hasan 2024 and BG-8: bottle gourd; EWU 2024 and Sirajganj 2025: hyacinth bean).", "13", True),
               ("S34", "figS_models", "Model and training schematic: (a) Custom CNN architecture, (b) the shared classification head of the pretrained models, (c) learning-rate schedule of the two stages (from the training code) and the best and last epoch of every run (from the training logs).", "02", True)]
OLD_MAIN = ["T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12", "T13", "T14"]
TABLES = [(f"S{i}", f"TS{i}") for i in range(1, 18)] + [(f"S{17 + k}", t) for k, t in enumerate(OLD_MAIN, start=1)]

SETS = {"hasan2024": "Hasan 2024", "bg8": "BG-8", "ewu2024": "EWU 2024", "sirajganj2025": "Sirajganj 2025",
        "ibean_healthy": "iBean healthy"}
VAR = {"original": "original", "fg_white": "plant on white", "fg_grey": "plant on grey", "bg_only": "background only",
       "border_only": "border only"}
CLS = {c: ("Bean " if not c.startswith("Gourd") else "Gourd ") + SHORT[c].lower() for c in CLASSES}
CLS["Bacterial_Pathogen"] = "Bean bacterial pathogen"
SRC = {"public_[37]": "Mojumdar et al. (PNG)", "authors_phone": "authors (phone JPG)"}


def nice_val(v):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, str):
        for d in (NAME, SETS, VAR, CLS, SRC):
            if v in d:
                return d[v]
        if " vs " in v:
            return " vs ".join(NAME.get(x, x) for x in v.split(" vs "))
        return v.replace("_", " ") if v.count("_") and " " not in v else v
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ""
        if float(v).is_integer() and abs(v) >= 1:
            return f"{int(v)}"
        return f"{v:.3f}" if abs(v) < 1 else f"{v:.2f}"
    return str(v)


def nice_col(c):
    c = str(c)
    if c in ABBR:
        return ABBR[c]
    return {"model": "Model", "label": "Class", "set": "Dataset", "variant": "Images", "source_guess": "Source",
            "a": "Model A", "b": "Model B"}.get(c, c.replace("_", " "))


def table_html(df, max_chars=150):
    df = df.copy()
    cols = list(df.columns)
    lead = [c for c in cols[:2] if df[c].dtype == object] or cols[:1]
    rest = [c for c in cols if c not in lead]
    width = lambda cs: sum(min(28, max(len(nice_col(c)), df[c].map(nice_val).str.len().max() if len(df) else 0)) + 2 for c in cs)  # noqa: E731
    blocks, cur = [], []
    for c in rest:
        if cur and width(lead + cur + [c]) > max_chars:
            blocks.append(cur); cur = []
        cur.append(c)
    if cur:
        blocks.append(cur)
    out = ""
    for k, blk in enumerate(blocks):
        cs = lead + blk
        head = "".join(f"<th>{html.escape(nice_col(c))}</th>" for c in cs)
        body = "".join("<tr>" + "".join(f"<td>{html.escape(nice_val(r[c]))}</td>" for c in cs) + "</tr>" for _, r in df.iterrows())
        tag = f"<p class=blk>part {k + 1} of {len(blocks)}</p>" if len(blocks) > 1 else ""
        out += f"{tag}<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    if any(c in ABBR for c in cols):
        out += "<p class=note>" + ", ".join(f"{ABBR[c]} = {CLS[c].lower()}" for c in CLASSES) + ".</p>"
    return out


MAP = [  # what the user asked for -> where it is now
    ("All main tables of the first draft", "Table 1 (dataset), Tables 2–3 (all models on every test)", "Tables S18–S30 (each old main table, complete)"),
    ("Fig. S1 image quality", "cited in Methods", "Fig. S1, Table S11"),
    ("Fig. S9 training curves", "Fig. 4a (best model)", "Fig. S9 (all 10 models, 3 seeds)"),
    ("Fig. S10 loss curves", "Fig. 4b (best model)", "Fig. S10"),
    ("Fig. S11 fine-tuning gain", "Fig. 3d", "Fig. S11, Table S15"),
    ("Fig. S12 confusion matrices", "Fig. 4c (best model)", "Fig. S12 (all 10 models)"),
    ("Fig. S13 ROC / PR", "Fig. 4e (ROC, all models)", "Fig. S13 (ROC, PR, per class)"),
    ("Fig. S15 t-SNE", "Fig. 4d (best model)", "Fig. S15 (all 10 models)"),
    ("Fig. S16 McNemar", "Fig. 3e (all 45 pairs)", "Fig. S16, Table S14"),
    ("Fig. S17 cross-validation", "Fig. 3b (every fold)", "Fig. S17, Tables S2, S23"),
    ("Fig. S22 background-free", "Fig. 5c", "Fig. S22, Table S25"),
    ("Grad-CAM images of all models", "Fig. 6a (LayerCAM, all 10 models, 6 classes)", "Figs. S23–S26, S30 (all classes, all three methods)"),
    ("Table S2 CV per fold", "Fig. 3b", "Table S2"),
    ("Table S9 per-class metrics", "Fig. 4f (F1, all models)", "Table S9 (precision, recall, F1)"),
    ("Table S14 McNemar", "Fig. 3e", "Table S14"),
    ("Table S15 fine-tuning gain", "Fig. 3d", "Table S15"),
    ("Web app figure and measurements", "–", "Fig. S31, Table S30 (placeholders)"),
    ("Class photos (notebook 13)", "Figs. 1, 2a", "Figs. S32 (copy groups), S33 (external sets)"),
    ("Preprocessing, workflow, system design", "Fig. 1 (overview), Fig. 2 (dataset and preprocessing)", "Fig. S34 (model and training schematic)"),
]


def main(out):
    idx = {t["id"]: t for t in json.load(open(T / "index.json"))}
    css = """@page{size:A4;margin:14mm}body{font-family:Arial,Helvetica,sans-serif;font-size:8.5pt;color:#222}
h1{font-size:14pt;margin:0 0 4pt}h2{font-size:11pt;margin:10pt 0 4pt}.pb{page-break-before:always}
.fig{page-break-inside:avoid;margin:8pt 0 14pt}.fig img{max-width:174mm;max-height:200mm;display:block}
.leg{font-size:8pt;line-height:1.35;max-width:174mm;margin:3pt 0}.tab{margin:8pt 0 16pt}
table{border-collapse:collapse;font-size:6.8pt;width:100%;margin-bottom:4pt}
th{border-top:1.2pt solid #222;border-bottom:0.6pt solid #222;padding:2pt 3pt;text-align:left}
td{padding:1.5pt 3pt;border-bottom:0.3pt solid #e3e3e3}tbody tr:last-child td{border-bottom:1.2pt solid #222}
.note{font-size:7pt;color:#555}.blk{font-size:7pt;color:#555;margin:4pt 0 1pt}.map td,.map th{font-size:7.6pt;padding:2.5pt 4pt}
.ph{color:#B03A2E;font-style:italic}"""
    rows = "".join(f"<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td><td>{html.escape(c)}</td></tr>" for a, b, c in MAP)
    parts = [f"""<h1>Supplementary Information</h1><p>Hyacinth bean (<i>Lablab purpureus</i>) and bottle gourd
(<i>Lagenaria siceraria</i>) disease recognition. {len(FIGS)} supplementary figures and {len(TABLES)} supplementary tables.
Every item is cited in the main text.</p>
<h2>Where each requested item is</h2><table class=map><thead><tr><th>Item asked for</th><th>Main paper</th><th>Supplement (full version)</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class=ph>Placeholders: Fig. S31 and Table S30 (web app).</p>"""]
    parts.append("<h2 class=pb>Supplementary figures</h2>")
    tmp = Path("/tmp/supp_img"); tmp.mkdir(exist_ok=True)
    for i, stem, cap, nb, _ in FIGS:
        p = F / f"{stem}.png"
        if not p.exists():
            parts.append(f"<p class=ph>Fig. {i}: missing ({stem})</p>"); continue
        small = tmp / f"{stem}.jpg"
        im = Image.open(p).convert("RGB"); im.thumbnail((2200, 2600)); im.save(small, quality=90)
        parts.append(f"<div class=fig><img src='{small.as_uri()}'><p class=leg><b>Supplementary Figure {i}.</b> {html.escape(cap)}</p></div>")
    parts.append("<h2 class=pb>Supplementary tables</h2>")
    for sid, tid in TABLES:
        t = idx.get(tid)
        if not t:
            continue
        df = pd.read_csv(T / t["file"])
        parts.append(f"<div class=tab><p class=leg><b>Supplementary Table {sid}.</b> {html.escape(t['title'])}</p>{table_html(df)}"
                     f"<p class=note>{html.escape(t['note'])}</p></div>")
    page = F / "_supp.html"
    page.write_text(f"<html><head><meta charset=utf-8><style>{css}</style></head><body>{''.join(parts)}</body></html>")
    subprocess.run(["/opt/pw-browsers/chromium", "--headless", "--no-sandbox", "--no-pdf-header-footer", f"--print-to-pdf={out}",
                    page.as_uri()], check=True, capture_output=True, timeout=900)
    page.unlink()
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(F / "supplement.pdf"))
