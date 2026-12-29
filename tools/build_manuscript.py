"""Manuscript as Word and PDF: MANUSCRIPT_DIR (manuscript.md, legends.md, references.json, CSL) + figures + tables.

    python tools/build_manuscript.py OUTDIR [--supplement] [--methods-last]
    # manuscript.docx, manuscript.pdf, supplementary_information.pdf

Section order: Introduction, Methods, Results, Discussion; --methods-last gives the order that Scientific Reports
recommends (Methods after the Discussion). ``{{FIG2|methods-first}}`` places a figure or table only in that order, so
numbers follow the first citation in both; references are numbered by pandoc.

Text, legends and references are edited in MANUSCRIPT_DIR and stay out of this public repository until the paper is
published; every table is read from the committed result files. Figures come
from figures/main; those that contain photos are not versioned and are taken from FIG_PHOTO_DIR. ``[[...]]`` marks a
placeholder and is printed in red. Needs pandoc and LibreOffice.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import lit_tables  # noqa: E402
from make_main import tables as model_tables  # noqa: E402
from make_figures import NAME, ORDER  # noqa: E402

P = Path(os.environ.get("MANUSCRIPT_DIR", "/mnt/project-files/paper/source"))   # text, legends, references: not in this public repo
FT = ROOT / "figures" / "tables"
PHOTO = Path(os.environ.get("FIG_PHOTO_DIR", "/mnt/project-files/figures/drawio"))
PHOTO_FIGS = {1: "Fig1_workflow.png", 2: "Fig2_dataset_split.png", 3: "Fig3_preprocessing_augmentation.png",
              14: "Fig14_webapp.png"}
SI_IMG = Path(os.environ.get("SI_IMAGE_DIR", "/mnt/project-files/figures/supplement_images"))   # photo panels, not versioned
FIG_WIDTH_CM = {3: 16.2, 4: 16.2, 8: 17.0}                                 # 3 and 4: the legend stays on the same page
TEXT_W, MAX_H = 17.0, 20.5
RED = RGBColor(0xB0, 0x2A, 0x1E)

CITE = {"Seethapathy et al. 2025": "seethapathy2025", "Alahi et al. 2025": "alahi2025", "Kumar et al. 2026": "kumar2026",
        "Abed et al. 2021": "abed2021", "Elfatimi et al. 2022": "elfatimi2022", "Girmaw and Muluneh 2024": "girmaw2024",
        "Katumba et al. 2024": "katumba2024", "Gomez et al. 2024": "gomez2024", "Karthik et al. 2025": "karthik2025",
        "Ince et al. 2025": "ince2025", "Tamim et al. 2025": "tamim2025", "Wang et al. 2025": "wang2025",
        "Anirudh et al. 2026": "anirudh2026", "Hasan et al. 2026": "hasan2026", "Hsieh and Shieh 2026": "hsieh2026",
        "Liu et al. 2026": "zdam2026", "Potharaju et al. 2026": "potharaju2026", "Rahaman et al. 2026": "rahaman2026",
        "Rhee and Akinyemi 2026": "rhee2026", "Satape et al. 2026": "satape2026", "Nuhash et al. 2025": "nuhash2025",
        "Kumar K. and Balaji 2026": "agroxai2026", "Shivaraj et al. 2026": "shivaraj2026", "Artika and Al Maki 2025": "artika2025",
        "Joshi et al. 2025": "joshi2025", "Raufer et al. 2025": "raufer2025", "Bhuria et al. 2026": "bhuria2026",
        "Fenu and Malloci 2022": "fenu2022", "Ahmad et al. 2023": "ahmad2023", "Salman et al. 2025": "salman2025",
        "Mahapatra et al. 2026": "mahapatra2026", "Shrivastava et al. 2026": "shrivastava2026", "Ergün et al. 2026": "ergun2026",
        "Mohanty S. S. et al. 2026": "soymohanty2026", "Noyan 2022": "noyan2022", "Geirhos et al. 2020": "geirhos2020",
        "Gerz et al. 2026": "gerz2026", "Kapoor and Narayanan 2023": "kapoor2023", "Mohanty et al. 2016": "mohanty2016",
        "Nguyen et al. 2026": "nguyen2026", "Dietterich 1998": "dietterich1998", "Xiang et al. 2026": "xiang2026",
        "Guo et al. 2017": "guo2017", "Adebayo et al. 2018": "adebayo2018"}


def cite(text: str) -> str:
    """'Rony et al. 2021' -> 'Rony et al. [@rony2021]' (a year in front of the number is not needed)."""
    for k, key in CITE.items():
        text = text.replace(k, f"{k[:-5]} [@{key}]")
    return text


def pipe(df: pd.DataFrame, widths: list[int], align: str) -> str:
    esc = lambda v: str(v).replace("|", "\\|").replace("<", "\\<").replace(">", "\\>").replace("~", "\\~")  # noqa: E731
    rule = {"l": lambda w: ":" + "-" * w, "c": lambda w: ":" + "-" * w + ":"}
    rows = ["| " + " | ".join(esc(c) for c in df.columns) + " |",
            "|" + "|".join(rule[a](w) for a, w in zip(align, widths)) + "|"]
    rows += ["| " + " | ".join(esc(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def tables() -> dict[int, str]:
    t3, t2 = model_tables()
    lit = lit_tables.lit_table().map(cite)
    gap, transfer = lit_tables.gap_table().map(cite), lit_tables.transfer_table().map(cite)
    t3 = t3.fillna("").rename(columns={t3.columns[-1]: "Objects"})
    t3["Class"] = t3["Class"].str.replace("_", " ")
    t3["Source"] = t3["Source"].str.replace("Mojumdar et al. (PNG)", "public").str.replace("Authors (phone JPG)", "own")
    t4 = t2[["Model", "Accuracy", "Macro-F1", "MCC", "ECE (%)", "Leak-free", "Strict", "5-fold CV"]].rename(
        columns={"ECE (%)": "ECE", "5-fold CV": "CV"})
    t6 = t2[["Model", "Plant on white", "Bg. only", "Noise σ40", "Hasan", "BG-8", "EWU", "Sirajganj"]].rename(columns={
        "Bg. only": "Background only", "Noise σ40": "Noise σ = 40", "Hasan": "Hasan (gourd)", "BG-8": "BG-8 (gourd)",
        "EWU": "EWU (bean)", "Sirajganj": "Sirajganj (bean)"})
    mc = pd.read_csv(FT / "mcnemar_all_pairs.csv")
    t5 = pd.DataFrame({"Model A": mc.a.map(NAME), "Model B": mc.b.map(NAME), "A only": mc.a_only_correct,
                       "B only": mc.b_only_correct, "p": mc.p.map(lambda v: f"{v:.3f}"),
                       "p (Holm)": mc.p_holm.map(lambda v: f"{v:.2f}")})
    t13 = pd.read_csv(FT / "T13.csv")
    w = t13.pivot(index="Model", columns="Split").loc[[NAME[m] for m in ORDER]]
    t7 = pd.DataFrame({"Model": w.index, "Official split, accuracy": w[("Accuracy (%)", "official")].values,
                       "Official split, macro-F1": w[("Macro-F1 (%)", "official")].map("{:.2f}".format).values,
                       "Grouped split, accuracy": w[("Accuracy (%)", "grouped")].values,
                       "Grouped split, macro-F1": w[("Macro-F1 (%)", "grouped")].map("{:.2f}".format).values})
    t8 = pd.read_csv(FT / "T14.csv")
    return {1: pipe(lit, [15, 17, 17, 16, 14, 14, 10, 9], "l" * 8), 2: pipe(transfer, [15, 12, 20, 12, 18, 21, 10], "l" * 7),
            3: pipe(gap, [12, 23, 24, 23, 26], "l" * 5), 4: pipe(t3, [22, 13, 9, 20, 7, 7, 6, 6, 9], "llll" + "c" * 5),
            5: pipe(t4, [18, 14, 10, 8, 7, 10, 9, 14], "l" + "c" * 7), 6: pipe(t5, [22, 22, 10, 10, 10, 12], "ll" + "c" * 4),
            7: pipe(t6, [18, 10, 12, 10, 10, 10, 10, 12], "l" + "c" * 7), 8: pipe(t7, [20, 20, 20, 20, 20], "l" + "c" * 4),
            9: pipe(t8, [24, 32, 13, 12, 12, 17], "ll" + "c" * 4)}


def fig_file(k: int) -> Path:
    f = PHOTO / PHOTO_FIGS[k] if k in PHOTO_FIGS else ROOT / "figures" / "main" / f"Fig{k}.png"
    if not f.exists():
        raise FileNotFoundError(f"figure {k}: {f}")
    return f


def section_order(text: str, methods_last: bool) -> str:
    """Put the Methods section after the Introduction or after the Discussion and keep the matching figure markers."""
    parts = re.split(r"(?m)^(?=## )", text)
    name = lambda p: re.match(r"## ([\w ]+?)(?: \{|\n)", p).group(1)  # noqa: E731
    head, secs = parts[0], {name(p): p for p in parts[1:]}
    methods = secs.pop("Methods")
    after = "Discussion" if methods_last else "Introduction"
    text = head + "".join(p + (methods if k == after else "") for k, p in secs.items())
    keep, drop = ("last", "first") if methods_last else ("first", "last")
    return re.sub(r"\{\{\w+\|methods-" + drop + r"\}\}\n*", "", text).replace(f"|methods-{keep}}}}}", "}}")


def check_order(text: str):
    """Figures and tables must be numbered in the order in which the text cites them first, and be placed in that order."""
    for kind, word in (("FIG", "Figs?"), ("TAB", "Tables?")):
        placed = [int(n) for n in re.findall(r"\{\{" + kind + r"(\d+)\}\}", text)]
        body = re.sub(r"\{\{\w+\}\}", "", text)
        cited = [int(n) for m in re.finditer(rf"(?<!Supplementary ){word}\.? (\d+)[a-f,]*(?: and (\d+))?", body)
                 for n in m.groups() if n]
        first = list(dict.fromkeys(cited))
        if placed != sorted(placed) or first != sorted(first) or set(placed) != set(first):
            raise ValueError(f"{word}: placed {placed}, first cited {first}")


def markdown(tmp: Path, methods_last: bool = False) -> str:
    leg = dict(line.split(": ", 1) for line in (P / "legends.md").read_text().splitlines() if line.strip())
    text = section_order((P / "manuscript.md").read_text(), methods_last)
    check_order(text)
    tabs = tables()
    for k in range(1, 15):
        im = Image.open(fig_file(k)); im = im.convert("RGB")
        w = FIG_WIDTH_CM.get(k, TEXT_W); w = min(w, MAX_H * im.width / im.height)
        im.thumbnail((2400, 3000)); f = tmp / f"fig{k}.jpg"; im.save(f, quality=92)
        block = (f'::: {{custom-style="Figure"}}\n![]({f}){{width={w:.2f}cm}}\n:::\n\n'
                 f'::: {{custom-style="Legend"}}\n{leg[f"FIG{k}"]}\n:::')
        text = text.replace(f"{{{{FIG{k}}}}}", block)
    for k, t in tabs.items():
        text = text.replace(f"{{{{TAB{k}}}}}", f'::: {{custom-style="TableTitle"}}\n{leg[f"TAB{k}"]}\n:::\n\n{t}')
    left = re.findall(r"\{\{\w+\}\}", text)
    if left:
        raise ValueError(f"unfilled: {left}")
    return re.sub(r"\[\[(.+?)\]\]", r'[[\1]]{custom-style="Placeholder"}', text)


# ---------------------------------------------------------------------------- Word layout
def _font(style, size, name="Times New Roman", bold=None, italic=None, color=None):
    f = style.font
    f.name, f.size = name, Pt(size)
    r = style.element.get_or_add_rPr().get_or_add_rFonts()
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        r.set(qn(a), name)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        r.attrib.pop(qn(a), None)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    f.color.rgb = color or RGBColor(0, 0, 0)


def _para(style, before=0, after=6, line=1.15, keep=False, align=None):
    p = style.paragraph_format
    p.space_before, p.space_after, p.line_spacing = Pt(before), Pt(after), line
    p.keep_with_next = keep
    if align is not None:
        p.alignment = align


def _border(cell, **edges):
    tc = cell._tc.get_or_add_tcPr()
    b = tc.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tc.append(b)
    for e, sz in edges.items():
        x = OxmlElement(f"w:{e}")
        for k, v in (("val", "single"), ("sz", str(sz)), ("space", "0"), ("color", "000000")):
            x.set(qn(f"w:{k}"), v)
        b.append(x)


def _page_number(section):
    p = section.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for typ, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        r = p.add_run(); r.font.size = Pt(10)
        if typ:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), typ)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt
        r._r.append(e)


def layout(path: Path):
    d = Document(path)
    s = d.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = Cm(2); s.top_margin = s.bottom_margin = Cm(2)
    _page_number(s)
    for n, sh in enumerate(d.inline_shapes, 1):                      # pandoc limits images to the text width of its own template
        k = min(Cm(FIG_WIDTH_CM.get(n, TEXT_W)) / sh.width, Cm(MAX_H) / sh.height) if sh.width > Cm(14) else 1
        sh.width, sh.height = int(sh.width * k), int(sh.height * k)
    st = {x.name: x for x in d.styles}                               # pandoc's 'Heading 1' is not found by python-docx's alias
    for n in ("Normal", "Body Text", "First Paragraph", "Compact"):
        _font(st[n], 12); _para(st[n], after=6, line=1.2)
    _font(st["Heading 1"], 17, bold=True); _para(st["Heading 1"], after=8, line=1.05)
    _font(st["Heading 2"], 14, bold=True); _para(st["Heading 2"], before=12, after=4, keep=True)
    _font(st["Heading 3"], 12, bold=True); _para(st["Heading 3"], before=8, after=3, keep=True)
    _font(st["Figure"], 12); _para(st["Figure"], before=6, after=3, line=1.0, keep=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    _font(st["Legend"], 10); _para(st["Legend"], after=12, line=1.05)
    _font(st["TableTitle"], 10); _para(st["TableTitle"], before=8, after=3, line=1.05, keep=True)
    _font(st["Bibliography"], 10); _para(st["Bibliography"], after=2, line=1.05)
    st["Placeholder"].font.color.rgb = RED
    st["Hyperlink"].font.color.rgb = RGBColor(0, 0, 0)
    small = {1: 8, 2: 8, 3: 8, 4: 8.5, 6: 8.5}                    # wide tables; the others use 9 pt
    for k, t in enumerate(d.tables, start=1):
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        pr = t._tbl.tblPr
        for tag in ("w:tblStyle", "w:tblBorders"):
            e = pr.find(qn(tag))
            if e is not None:
                pr.remove(e)
        n = len(t.rows)
        for i, row in enumerate(t.rows):
            trp = row._tr.get_or_add_trPr()
            e = OxmlElement("w:cantSplit"); trp.append(e)
            if i == 0 and trp.find(qn("w:tblHeader")) is None:
                trp.append(OxmlElement("w:tblHeader"))
            for c in row.cells:
                if i == 0:
                    _border(c, top=10, bottom=6)
                elif i == n - 1:
                    _border(c, bottom=10)
                for p in c.paragraphs:
                    f = p.paragraph_format
                    f.space_before, f.space_after = Pt(1), Pt(1 if k != 6 else 0.4)
                    f.line_spacing_rule = WD_LINE_SPACING.SINGLE
                    f.keep_with_next = i < n - 1 and k not in (1, 2, 3)
                    for r in p.runs:
                        r.font.size = Pt(small.get(k, 9))
                        if i == 0:
                            r.font.bold = True
        nxt = t._tbl.getnext()
        if nxt is not None and nxt.tag == qn("w:p"):
            ppr = nxt.get_or_add_pPr(); sp = ppr.find(qn("w:spacing"))
            if sp is None:
                sp = OxmlElement("w:spacing"); ppr.append(sp)
            if sp.get(qn("w:before")) is None:
                sp.set(qn("w:before"), "240")
    d.core_properties.title = d.paragraphs[0].text
    d.core_properties.author = ""
    d.save(path)


# ---------------------------------------------------------------------------- Supplementary Information
COLS = {"source_guess": "Source", "target": "Predicted", "name": "Information used", "balanced_accuracy": "Balanced accuracy",
        "chance_balanced": "Chance", "gap_s": "Gap (s)", "acc": "Accuracy", "expected": "Stated by the source", "found": "Used",
        "class": "Class", "training": "Training images", "fg_white": "Plant on white", "fg_grey": "Plant on grey",
        "bg_only": "Background only", "border_only": "Border only", "original": "Original",
        "noise_sigma": "Noise σ", "blur_lapvar": "Laplacian variance", "brightness": "Brightness", "contrast": "Contrast",
        "clip_low": "Black pixels (share)", "clip_high": "White pixels (share)", "fg_frac": "Plant area",
        "test_images": "Test images", "test_groups": "Test groups", "runs": "Runs", "accuracy_all_runs": "Accuracy per image (%)",
        "accuracy_group_weighted": "Group-weighted accuracy (%)", "ci95_low": "95% CI, low", "ci95_high": "95% CI, high",
        "a": "Model A", "b": "Model B", "metric": "Metric", "diff": "Difference", "ci_low": "95% CI, low", "ci_high": "95% CI, high",
        "stage1_macro_f1_mean": "Macro-F1 after stage 1", "stage1_macro_f1_sd": "SD (stage 1)", "gain": "Gain",
        "final_macro_f1_mean": "Macro-F1 after stage 2", "final_macro_f1_sd": "SD (stage 2)",
        "epoch1_val_acc_mean": "Validation accuracy after epoch 1", "n_full": "Images, full", "full": "Accuracy, full",
        "n_lf": "Images, leak-free", "leak_free": "Accuracy, leak-free", "n_strict": "Images, strict", "strict": "Accuracy, strict",
        "phone": "Phone", "source": "Source", "date": "Date", "images": "Images", "dropped": "Images left out", "groups": "Groups", "accuracy": "Accuracy",
        "condition": "Condition", "precision": "Precision", "recall": "Recall", "f1": "F1", "same-object groups": "Same-object groups",
        "test images with a repeat in train/val": "Test images with a repeat in training or validation",
        "Blur σ 8": "Blur radius 8", "Noise σ 40": "Noise σ = 40", "JPEG q10": "JPEG quality 10", "variant": "Images"}
COLS |= {f"fold{k}": f"Fold {k + 1}" for k in range(5)}
COLS |= {f"{a}_{v}": f"{b} {v}" for a, b in (("noise", "Noise σ"), ("blur", "Blur radius"), ("bright_down", "Brightness ×"),
         ("bright_up", "Brightness ×"), ("contrast", "Contrast ×"), ("jpeg", "JPEG quality"))
         for v in "5 10 20 40 1 2 4 8 50 0.8 0.6 0.4 1.2 1.4 1.6".split()}
VALUES = {"metadata_only (size, bytes, format, EXIF)": "file metadata", "border_only (background colour)": "border colour",
          "source_guess": "source", "label": "class", "standardized": "standardised", "finetune": "fine-tuning",
          "macro_f1": "macro-F1", "linear_probe": "linear probe", "scratch": "from scratch"}


def si_table(tid: str) -> pd.DataFrame:
    """Result table with reader-friendly headers and values."""
    asis = tid in {f"TS{k}" for k in range(21, 27)}                  # values already have the right number of decimals
    d = pd.read_csv(FT / f"{tid}.csv", dtype=str if asis else None).drop(columns=["ok", "threshold"], errors="ignore")
    if "label" in d and d["label"].isin(NAME.values()).any():        # some files call the model 'label'
        d = d.rename(columns={"label": "Model"}).drop(columns=["model"], errors="ignore")
    if tid == "T3":                                                  # keep the underscores of the timm names
        d["timm weights"] = d["timm weights"].fillna("none").str.replace("_", "\u2011_")
    if tid == "T10":
        cam = {"gradcam": "Grad-CAM", "layercam": "LayerCAM", "scorecam": "Score-CAM", "random": "random map"}
        d.columns = [f"{cam[c.split()[0]]}, ratio" if c.endswith("ratio median") else f"{cam[c.split()[1]]}, deletion"
                     if c.startswith("deletion") else c for c in d.columns]
    d = d.replace(VALUES)
    lead = [c for c in d.columns[:2] if not pd.api.types.is_numeric_dtype(d[c])] or list(d.columns[:1])
    for c in d.columns[len(lead):]:                                  # the same number of decimals within a column
        if pd.api.types.is_numeric_dtype(d[c]):
            v = d[c].dropna(); n = next(k for k in range(4) if k == 3 or (v - v.round(k)).abs().max() < 1e-9)
            d[c] = [f"{x:.{n}f}" if pd.notna(x) else "–" for x in d[c]]
    d = d.rename(columns=COLS)
    d.attrs["lead"] = [COLS.get(c, c) for c in lead]
    return d


def supplement(out: Path):
    """One PDF with all supplementary figures and tables, numbered as in the text (numbers from make_supplement)."""
    import json

    import make_supplement as S
    leg = dict(line.split(": ", 1) for line in (P / "supplement_legends.md").read_text().splitlines() if line.strip())
    title = (P / "manuscript.md").read_text().splitlines()[0].lstrip("# ")
    by, aff = [s for s in (P / "manuscript.md").read_text().split("## Abstract")[0].splitlines()[1:] if s.strip() and "[[" not in s][:2]
    esc = lambda s: re.sub(r"\(([a-f])\)", r"(<b>\1</b>)", s.replace("&", "&amp;").replace("<", "&lt;"))  # noqa: E731
    css = """@page{size:A4;margin:16mm 16mm 18mm}body{font-family:'Times New Roman','Liberation Serif',serif;font-size:11pt;color:#000}
h1{font-size:16pt;margin:0 0 8pt}h2{font-size:13pt;margin:0 0 8pt}.pb{page-break-before:always}
.fig{display:inline-block;width:100%;page-break-inside:avoid;break-inside:avoid;margin:0 0 18pt}.fig img{max-width:176mm;max-height:215mm;display:block;margin:auto}
.leg{font-size:10pt;line-height:1.3;margin:4pt 0;page-break-after:avoid}.keep{page-break-inside:avoid}.tab{margin:0 0 18pt}thead{display:table-header-group}tr{page-break-inside:avoid}
table{border-collapse:collapse;font-size:8pt;width:100%;margin-bottom:4pt}
th{border-top:1.1pt solid #000;border-bottom:0.6pt solid #000;padding:2pt 3pt;text-align:left}td{padding:1.4pt 3pt}
tbody tr:last-child td{border-bottom:1.1pt solid #000}.note{font-size:9pt}.blk{font-size:9pt;margin:4pt 0 1pt}.ph{color:#b02a1e}"""
    parts = [f"<h1>Supplementary Information</h1><p><b>{title}</b></p>"
             f"<p>{by}<br>{aff}</p>"
             f"<p>This file contains Supplementary Figures S1–S{len(S.FIGS)} and Supplementary Tables S1–S{len(S.TABLES)}. "
             "Class abbreviations: " + ", ".join(f"{S.ABBR[c]}, {S.CLS[c][0].lower() + S.CLS[c][1:]}" for c in S.CLASSES) + ".</p>"]
    tmp = out / "_si"; tmp.mkdir(exist_ok=True)
    for i, stem, *_ in S.FIGS:
        f = PHOTO / "FigS27_models.png" if stem == "figS_models" else S.F / f"{stem}.png"
        f = f if f.exists() else SI_IMG / f"Fig{i}.jpg"
        im = Image.open(f).convert("RGB"); im.thumbnail((2200, 2600)); g = tmp / f"{i}.jpg"; im.save(g, quality=90)
        head, _, rest = esc(leg[i]).partition(". ")
        parts.append(f"<div class=fig><img src='{g.resolve().as_uri()}'><p class=leg><b>Supplementary Figure {i}. "
                     f"{head.rstrip('.')}.</b> {rest}</p></div>")
    parts.append("<h2 class=pb>Supplementary tables</h2>")
    for sid, tid in S.TABLES:
        head, _, note = leg[tid].partition("||")
        d = si_table(tid)
        tab = S.table_html(d, {"T8": 230, "T10": 230, "TS3": 185}.get(tid, 150)).replace("\u2011 ", "_")
        parts.append(f"<div class='tab{' keep' if len(d) < 16 else ''}'><p class=leg><b>Supplementary Table {sid}. {esc(head.strip())}</b></p>"
                     f"{tab}<p class=note>{esc(note.strip())}</p></div>")
    page = tmp / "si.html"
    page.write_text(f"<html><head><meta charset=utf-8><style>{css}</style></head><body>{''.join(parts)}</body></html>")
    pdf = out / "supplementary_information.pdf"
    subprocess.run(["/opt/pw-browsers/chromium", "--headless", "--no-sandbox", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    page.resolve().as_uri()], check=True, capture_output=True, timeout=300)
    shutil.rmtree(tmp)
    print("wrote", pdf)


def main(out: Path, methods_last: bool = False):
    out.mkdir(parents=True, exist_ok=True)
    docx = out / "manuscript.docx"
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "m.md"; src.write_text(markdown(Path(td), methods_last))
        subprocess.run(["pandoc", str(src), "-f", "markdown+pipe_tables", "-t", "docx", "--citeproc", "--bibliography",
                        str(P / "references.json"), "--csl", str(P / "nature-brackets.csl"), "-o", str(docx)], check=True)
        layout(docx)
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(out), str(docx)], check=True,
                       capture_output=True, timeout=300)
    print("wrote", docx, "and", docx.with_suffix(".pdf"))


if __name__ == "__main__":
    out = Path(sys.argv[1]); main(out, "--methods-last" in sys.argv)
    if "--supplement" in sys.argv:
        supplement(out)
