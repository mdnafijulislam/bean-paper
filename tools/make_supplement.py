"""Supplementary Information PDF (one file): map page, supplementary figures and tables, all portrait.

    python tools/make_supp.py && python tools/make_tables.py && python tools/make_supplement.py OUT.pdf

Items are listed under their old numbers (Figs S1-S34, Tables S1-S30) and renumbered at the end, after the items that
moved to the main paper (FIG_TO_MAIN, TAB_TO_MAIN) are taken out; ``renum`` rewrites old references in captions.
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
FIGS = SUPP + [("S30", "figS_layercam_all", "LayerCAM maps of all 10 models on one test photo of every class (Fig. 12a shows 6 classes).", "07", True),
               ("S31", "fig_webapp", "Web app (placeholder until the app is built): upload, result and explanation screens and processing flow.", "web app", True),
               ("S32", "figS_copy_examples", "One same-object group per class (halo blight, healthy, no disease) at full resolution; frame colour shows the split of each image (train blue, validation orange, test green). The leaf groups are one leaf photographed in several positions. The pod group joins several look-alike pods: smooth pods are hard to tell apart with the hash, so pod groups can merge different pods. This only makes the leak-free subset stricter.", "13", True),
               ("S33", "figS_external_examples", "Example photos of the four external test sets (Hasan 2024 and BG-8: bottle gourd; EWU 2024 and Sirajganj 2025: hyacinth bean).", "13", True),
               ("S34", "figS_models", "Model and training schematic: (a) Custom CNN architecture, (b) the shared classification head of the pretrained models, (c) training stages of each model, with the largest number of epochs, early-stopping patience and learning rate (lr), (d) learning-rate schedule of the two stages (solid: seven CNNs, dashed: Swin-T; the backbone is frozen in stage 1) and the best and last epoch of every run (from the training logs).", "02", True)]
OLD_MAIN = ["T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12", "T13", "T14"]
TABLES = [(f"S{i}", f"TS{i}") for i in range(1, 18)] + [(f"S{17 + k}", t) for k, t in enumerate(OLD_MAIN, start=1)]

# Items moved to the main paper (user, 24 Dec): old supplementary number -> main item
FIG_TO_MAIN = {"S9": "Fig. 6", "S10": "Fig. 7", "S11": "Fig. 8", "S12": "Fig. 9", "S15": "Fig. 10", "S17": "Fig. 5", "S31": "Fig. 14"}
TAB_TO_MAIN = {"S14": "Table 6", "S18": "Table 1", "S29": "Table 8", "S30": "Table 9"}
FIG_NEW = {old: f"S{k}" for k, old in enumerate([i for i, *_ in FIGS if i not in FIG_TO_MAIN], start=1)}
TAB_NEW = {old: f"S{k}" for k, old in enumerate([i for i, _ in TABLES if i not in TAB_TO_MAIN], start=1)}
FIGS = [(FIG_NEW[i], *rest) for i, *rest in FIGS if i not in FIG_TO_MAIN]
TABLES = [(TAB_NEW[i], t) for i, t in TABLES if i not in TAB_TO_MAIN]
TABLES += [(f"S{len(TABLES) + k}", f"TS{17 + k}") for k in range(1, 10)]      # added with the manuscript: tools/extra_checks.py, tools/app_supp_tables.py


def renum(text: str) -> str:
    """Rewrite old supplementary references ('Supplementary Fig. S23', 'Table S3', 'Figs. S23–S25') to the new numbers."""
    import re

    def one(kind, num):
        old = f"S{num}"
        new = (FIG_NEW if kind == "F" else TAB_NEW).get(old)
        if new:
            return new
        main = (FIG_TO_MAIN if kind == "F" else TAB_TO_MAIN).get(old)
        return f"[{main} in main]" if main else old

    def sub(m):
        kind = "F" if m.group(1).startswith("Fig") else "T"
        single = re.fullmatch(r"S(\d+)", m.group(2).strip())
        moved = (FIG_TO_MAIN if kind == "F" else TAB_TO_MAIN)
        if single and f"S{single.group(1)}" in moved:
            return moved[f"S{single.group(1)}"] + " of the main text" + m.group(2)[len(m.group(2).rstrip()):]
        nums = re.sub(r"S(\d+)", lambda n: one(kind, n.group(1)), m.group(2))
        return m.group(1) + nums
    return re.sub(r"(Figs?\.\s|Tables?\s)((?:S\d+(?:\s*[–,-]\s*|,\s|\sand\s)?)+)", sub, text)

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
    lead = df.attrs.get("lead") or [c for c in cols[:2] if not pd.api.types.is_numeric_dtype(df[c])] or cols[:1]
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


MAP = [  # what the user asked for -> where it is now (24 Dec layout: 14 figures + 8 tables in main)
    ("Literature review and gap analysis", "Table 1 (published studies, incl. old Table S18), Table 3 (gaps G1–G8)", "–"),
    ("Dataset table", "Table 4; Fig. 2a", "–"),
    ("Preprocessing, workflow, system design", "Fig. 1 (workflow), Fig. 2 (dataset and split), Fig. 3 (preprocessing and augmentation)", "Fig. " + FIG_NEW["S34"] + " (model and training schematic)"),
    ("Old Fig. S9 training curves", "Fig. 6 (all models, 3 seeds)", "–"),
    ("Old Fig. S10 loss curves", "Fig. 7 (all models, 3 seeds)", "–"),
    ("Old Fig. S11 fine-tuning gain", "Fig. 8", "Table " + TAB_NEW["S15"]),
    ("Old Fig. S12 confusion matrices", "Fig. 9 (all 10 models)", "–"),
    ("Old Fig. S15 t-SNE", "Fig. 10 (all 10 models)", "–"),
    ("Old Fig. S17 cross-validation", "Fig. 5", "Tables " + TAB_NEW["S2"] + ", " + TAB_NEW["S23"]),
    ("Old Table S14 McNemar", "Table 6 (all 45 pairs)", "Fig. " + FIG_NEW["S16"]),
    ("Old Table S18 published studies", "Table 1", "–"),
    ("Old Table S29 iBean benchmark", "Table 8", "–"),
    ("Old Table S30 web-app measurements", "Table 9 (placeholder)", "–"),
    ("ROC and per-class F1", "Fig. 4c, d", "Fig. " + FIG_NEW["S13"] + ", Table " + TAB_NEW["S9"]),
    ("Grad-CAM images of all models", "Fig. 12a (LayerCAM, all 10 models, 6 classes)", "Figs. " + ", ".join(FIG_NEW[k] for k in ("S23", "S24", "S25", "S26", "S30"))),
    ("Web app figure and measurements", "Fig. 14 and Table 9 (placeholders)", "–"),
    ("Class photos (notebook 13)", "Figs. 1, 2a, 3", "Figs. " + FIG_NEW["S32"] + " (same-object groups), " + FIG_NEW["S33"] + " (external sets)"),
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
<p class=ph>The web-app figure and measurements are main Fig. 14 and Table 9 (placeholders).</p>"""]
    parts.append("<h2 class=pb>Supplementary figures</h2>")
    tmp = Path("/tmp/supp_img"); tmp.mkdir(exist_ok=True)
    for i, stem, cap, nb, _ in FIGS:
        p = F / f"{stem}.png"
        if not p.exists():
            parts.append(f"<p class=ph>Fig. {i}: missing ({stem})</p>"); continue
        small = tmp / f"{stem}.jpg"
        im = Image.open(p).convert("RGB"); im.thumbnail((2200, 2600)); im.save(small, quality=90)
        parts.append(f"<div class=fig><img src='{small.as_uri()}'><p class=leg><b>Supplementary Figure {i}.</b> {html.escape(renum(cap))}</p></div>")
    parts.append("<h2 class=pb>Supplementary tables</h2>")
    for sid, tid in TABLES:
        t = idx.get(tid)
        if not t:
            continue
        df = pd.read_csv(T / t["file"])
        parts.append(f"<div class=tab><p class=leg><b>Supplementary Table {sid}.</b> {html.escape(renum(t['title']))}</p>{table_html(df)}"
                     f"<p class=note>{html.escape(renum(t['note']))}</p></div>")
    page = F / "_supp.html"
    page.write_text(f"<html><head><meta charset=utf-8><style>{css}</style></head><body>{''.join(parts)}</body></html>")
    subprocess.run(["/opt/pw-browsers/chromium", "--headless", "--no-sandbox", "--no-pdf-header-footer", f"--print-to-pdf={out}",
                    page.as_uri()], check=True, capture_output=True, timeout=900)
    page.unlink()
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(F / "supplement.pdf"))
