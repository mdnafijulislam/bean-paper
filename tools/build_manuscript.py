"""Manuscript as Word and PDF: MANUSCRIPT_DIR (manuscript.md, legends.md, references.json, CSL) + figures + tables.

    python tools/build_manuscript.py OUTDIR [--supplement] [--methods-last] [--plain-tables]
    # manuscript.docx, manuscript.pdf, supplementary_information.pdf

Section order: Introduction, Methods, Results, Discussion; --methods-last gives the order that Scientific Reports
recommends (Methods after the Discussion). ``{{FIG2|methods-first}}`` places a figure or table only in that order, so
numbers follow the first citation in both; references are numbered by pandoc.

Tables are coloured with a full grid for reading; --plain-tables gives black rules without shading, which the checklist of
Scientific Reports asks for in the final files.

Text, legends and references are edited in MANUSCRIPT_DIR and stay out of this public repository until the paper is
published; every table is read from the committed result files. Figures come
from figures/main; those that contain photos are not versioned and are taken from FIG_PHOTO_DIR. ``[[...]]`` marks a
placeholder and is printed in red. Needs pandoc and LibreOffice.
"""
from __future__ import annotations

import html
import math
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
from PIL import Image, ImageFont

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
FIG_WIDTH_CM = {3: 16.2, 4: 16.2, 8: 15.5}                                 # 3 and 4: the legend stays on the same page
TEXT_W, MAX_H = 17.0, 20.5
CELL_PAD = 0.1                                                      # left and right margin of a table cell, cm
RED = RGBColor(0xB0, 0x2A, 0x1E)

JUSTIFY = WD_ALIGN_PARAGRAPH.JUSTIFY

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


TABLE_PT = (12, 11)                                                  # tables use 12 pt where they fit, otherwise 11 pt, never less (user, 30 Dec)
_SERIF = {b: ImageFont.truetype(f"LiberationSerif-{b}.ttf", 110) for b in ("Regular", "Bold")}   # same widths as Times New Roman


def text_cm(s: str, bold: bool = False, pt: float = 12) -> float:
    """Printed width of a text in cm (the font is loaded at 110 px, so 1 px = pt / 110 points)."""
    s = re.sub(r"\[@\w+\]", "[100]", str(s)).replace("*", "")
    return _SERIF["Bold" if bold else "Regular"].getlength(s) * pt / 110 * 2.54 / 72


STYLE = {"head": "0B5C8A", "grid": "9DBBD0", "band": "EDF4F9", "ours": "FFF1CC", "bean": "E8F3FA", "gourd": "FBEFE3"}   # hex colours
PLAIN = "--plain-tables" in sys.argv
SIZES: list[int] = []                                                # size of each table in the order of the paper, for layout()


def words(s: str) -> list[str]:
    """Pieces between which a line can break (not at a no-break space)."""
    return [w for w in re.split(r"[ \n]|(?<=[a-z]-)(?=[a-z])", str(s)) if w] or [""]


def fit(df: pd.DataFrame, total: float, pad: float, pt: float) -> list[float]:
    """Column widths in cm: every word fits on one line, and the rest of the width goes where it shortens the table most."""
    cols = [[str(c), *map(str, df[c])] for c in df.columns]
    bold = [True] + [str(v).startswith(("This study", "Total")) for v in df.iloc[:, 0]]
    size = [[text_cm(v, b, pt) * 1.03 for v, b in zip(c, bold)] for c in cols]
    low = [max(max(text_cm(w, b, pt) for w in words(v)) for v, b in zip(c, bold)) + pad + 0.06 for c in cols]
    if sum(low) > total + 1e-6:
        raise ValueError(f"table does not fit: {sum(low):.1f} of {total} cm, {dict(zip(df.columns, [round(x, 1) for x in low]))}")

    def lines(w: list[float]) -> float:                              # table height; the soft maximum has no plateau between equal columns
        return sum(sum(max(1.0, s[i] / (x - pad) + 0.3 * (s[i] > x - pad)) ** 8 for s, x in zip(size, w)) ** (1 / 8) for i in range(len(df) + 1))

    def grow(w: list[float]) -> list[float]:
        while total - sum(w) > 0.1:
            now = lines(w)
            gain = [now - lines([x + 0.1 * (i == k) for i, x in enumerate(w)]) for k in range(len(w))]
            k = max(range(len(w)), key=gain.__getitem__)
            if gain[k] < 1e-9:                                       # everything is on one line: share the rest
                return [x + (total - sum(w)) / len(w) for x in w]
            w[k] += 0.1
        return w

    height = lambda w: sum(max(math.ceil(s[i] / (x - pad + 0.05)) for s, x in zip(size, w)) for i in range(len(df) + 1))  # noqa: E731
    full = [max(s) + pad + 0.05 for s in size]
    tries, w = [grow(list(low))], list(low)
    for k in sorted(range(len(low)), key=lambda k: full[k] - low[k]):   # also try with the cheapest columns kept on one line
        w[k] = max(low[k], full[k])
        if sum(w) <= total:
            tries.append(grow(list(w)))
    return min(tries, key=height)


def pipe(df: pd.DataFrame, align: str) -> str:
    nb = lambda v: str(v) if re.search("[A-Za-z]", str(v)) else str(v).replace(" ", "\u00a0")  # noqa: E731
    df = df.map(nb)
    for pt in TABLE_PT:
        try:
            widths = [round(100 * w) for w in fit(df, TEXT_W, 2 * CELL_PAD, pt)]; break
        except ValueError as e:
            print("wrote at", TABLE_PT[1], "pt:", e)
    SIZES.append(pt)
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
    own = (t8.iloc[:, 2:5] == "–").all(axis=1)                       # measured on the test computer only: part b
    t8a, t8b = t8[~own], t8[own].iloc[:, [0, 1, 5]]
    mark = {"full text": "", "abstract": "\u00a0†", "full text, in part": "\u00a0‡", "–": ""}
    col = lit.columns[6]                                             # 'no' for every published study: said in the title
    assert (lit[col][:-1] == "no").all() and lit[col].iloc[-1] == "yes, 4 public sets"
    for d in (lit, transfer):
        d["Study"] += d["Read as"].map(mark)
    lit, transfer = lit.drop(columns=[col, "Read as"]), transfer.drop(columns="Read as")
    crop = t3.columns[1:3]
    t3.insert(1, "Crop, plant part", [f"{a}, {b.lower()}" if a else "" for a, b in zip(t3[crop[0]], t3[crop[1]])])
    t3 = t3.drop(columns=crop)
    return {1: pipe(lit, "l" * 6), 2: pipe(transfer, "l" * 6), 3: pipe(gap, "l" * 5), 4: pipe(t3, "lll" + "c" * 5),
            5: pipe(t4, "l" + "c" * 7), 6: pipe(t5, "ll" + "c" * 4), 7: pipe(t6, "l" + "c" * 7), 8: pipe(t7, "l" + "c" * 4),
            9: f"{part('a', 'Size and time on four devices')}\n\n{pipe(t8a, 'll' + 'c' * 4)}\n\n"
               f"{part('b', 'Measured on the test computer only')}\n\n{pipe(t8b, 'llc')}"}


def part(letter: str, text: str) -> str:
    return f'::: {{custom-style="TableTitle"}}\n(**{letter}**) {text}.\n:::'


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


def _border(cell, color="000000", **edges):
    tc = cell._tc.get_or_add_tcPr()
    b = tc.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tc.append(b)
    for e, sz in edges.items():
        x = OxmlElement(f"w:{e}")
        for k, v in (("val", "single"), ("sz", str(sz)), ("space", "0"), ("color", color)):
            x.set(qn(f"w:{k}"), v)
        b.append(x)


def _fill(cell, color: str):
    s = OxmlElement("w:shd")
    for k, v in (("val", "clear"), ("color", "auto"), ("fill", color)):
        s.set(qn(f"w:{k}"), v)
    cell._tc.get_or_add_tcPr().append(s)


def row_colour(i: int, texts: list[str]) -> str | None:
    """Background of a table body row: our own study, the two crops of the dataset table, otherwise every second row."""
    if texts[0].startswith(("This study", "Total")):
        return STYLE["ours"]
    if len(texts) > 1 and texts[1].startswith(("Hyacinth bean, ", "Bottle gourd, ")) and texts[0].startswith(("Bean ", "Gourd ")):
        return STYLE["bean" if texts[0].startswith("Bean") else "gourd"]
    return STYLE["band"] if i % 2 == 0 else None


def _page_number(section):
    p = section.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for typ, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        r = p.add_run(); r.font.size = Pt(12)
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
    s.footer_distance = Cm(0.9)
    _page_number(s)
    for n, sh in enumerate(d.inline_shapes, 1):                      # pandoc limits images to the text width of its own template
        k = min(Cm(FIG_WIDTH_CM.get(n, TEXT_W)) / sh.width, Cm(MAX_H) / sh.height) if sh.width > Cm(14) else 1
        sh.width, sh.height = int(sh.width * k), int(sh.height * k)
    st = {x.name: x for x in d.styles}                               # pandoc's 'Heading 1' is not found by python-docx's alias
    for n in ("Normal", "Body Text", "First Paragraph", "Compact"):
        _font(st[n], 12); _para(st[n], after=6, line=1.2, align=JUSTIFY if n != "Compact" else None)
    _font(st["Heading 1"], 17, bold=True); _para(st["Heading 1"], after=8, line=1.05, align=WD_ALIGN_PARAGRAPH.LEFT)
    _font(st["Heading 2"], 14, bold=True); _para(st["Heading 2"], before=12, after=4, keep=True)
    _font(st["Heading 3"], 12, bold=True); _para(st["Heading 3"], before=8, after=3, keep=True)
    _font(st["Figure"], 12); _para(st["Figure"], before=6, after=3, line=1.0, keep=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    _font(st["Legend"], 12); _para(st["Legend"], after=12, line=1.05, align=JUSTIFY)
    _font(st["TableTitle"], 12); _para(st["TableTitle"], before=8, after=3, line=1.05, keep=True, align=JUSTIFY)
    _font(st["Bibliography"], 12); _para(st["Bibliography"], after=2, line=1.05, align=JUSTIFY)
    st["Placeholder"].font.color.rgb = RED
    st["Hyperlink"].font.color.rgb = RGBColor(0, 0, 0)
    left = [p for p in d.paragraphs if p.style.name in ("Body Text", "First Paragraph")][:3]
    for p in left:                                                   # authors, affiliation, e-mail
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for p in d.paragraphs:                                           # a long link cannot be divided and would leave wide gaps
        if "http" in p.text or "doi:" in p.text:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for k, t in enumerate(d.tables, start=1):
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        pr = t._tbl.tblPr
        for tag in ("w:tblStyle", "w:tblBorders"):
            e = pr.find(qn(tag))
            if e is not None:
                pr.remove(e)
        mar = OxmlElement("w:tblCellMar")
        for side in ("left", "right"):
            e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), str(round(CELL_PAD * 567))); e.set(qn("w:type"), "dxa"); mar.append(e)
        old = pr.find(qn("w:tblCellMar"))
        if old is not None:
            pr.remove(old)
        look = pr.find(qn("w:tblLook"))
        look.addprevious(mar) if look is not None else pr.append(mar)
        n = len(t.rows)
        for i, row in enumerate(t.rows):
            trp = row._tr.get_or_add_trPr()
            e = OxmlElement("w:cantSplit"); trp.append(e)
            if i == 0 and trp.find(qn("w:tblHeader")) is None:
                trp.append(OxmlElement("w:tblHeader"))
            texts = [c.text for c in row.cells]
            fill = STYLE["head"] if i == 0 else row_colour(i, texts)
            for c in row.cells:
                if not PLAIN:
                    _border(c, STYLE["grid"], top=4, left=4, bottom=4, right=4)
                    if fill:
                        _fill(c, fill)
                elif i == 0:
                    _border(c, top=10, bottom=6)
                elif i == n - 1:
                    _border(c, bottom=10)
                for p in c.paragraphs:
                    f = p.paragraph_format
                    f.space_before, f.space_after = Pt(1 if k != 6 else 0.2), Pt(1.5 if k in (1, 2, 3) else 1 if k != 6 else 0.2)
                    f.line_spacing_rule = WD_LINE_SPACING.SINGLE
                    f.keep_with_next = i < n - 1 and k not in (1, 2, 3, 10)                      # these may run over a page break
                    for r in p.runs:
                        r.font.size = Pt(SIZES[k - 1])
                        if i == 0 or (not PLAIN and fill == STYLE["ours"]):
                            r.font.bold = True
                        if i == 0 and not PLAIN:
                            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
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
    n = next(k for k in range(1, len(d.columns) + 1) if not d.duplicated(list(d.columns[:k])).any())   # columns that identify a row
    if tid == "T11":
        d["Set"] = d["Set"].str.replace(" 2024", "").str.replace(" 2025", "").str.replace("bottle ", "").str.replace("hyacinth ", "")
    if tid == "T3":
        d = d.map(lambda s: s.replace("3e-05", "0.00003") if isinstance(s, str) else s)
    d.attrs["lead"] = [COLS.get(c, c) for c in d.columns[:n]]
    d = d.rename(columns=COLS)
    return d


def si_html(d: pd.DataFrame, total: float = 17.8, pad: float = 0.2) -> str:
    """HTML table at TABLE_PT. Columns that do not fit side by side go into stacked parts that repeat the key columns."""
    import make_supplement as S
    lead = d.attrs["lead"]
    v = pd.DataFrame({S.nice_col(c): d[c].map(S.nice_val) for c in d.columns})
    v = v.map(lambda s: s.replace("\u2011 ", "_") if re.search("[A-Za-z]", s) else re.sub(r"(?<=\d)-(?=\d)", "–" if "[" in s else "-", s).replace(" ", "\u00a0"))
    number = {c: bool(v[c].str.match(r"[\d–(]").all()) for c in v}
    lead, rest = [S.nice_col(c) for c in lead], [S.nice_col(c) for c in d.columns if c not in lead]
    need = {}

    def split(limit: float) -> list[list[str]]:
        out = [[]]
        for c in rest:
            if out[-1] and sum(need[x] for x in lead + out[-1] + [c]) > limit:
                out.append([])
            out[-1].append(c)
        return out

    options = []
    for pt in TABLE_PT:
        need.update({c: max([text_cm(w, True, pt) for w in words(c)] + [text_cm(w, pt=pt) for s in v[c] for w in words(s)]) + pad + 0.05
                     for c in v})
        parts, limit = split(total), total
        while limit > 4 and len(split(limit - 0.2)) == len(parts):   # same number of parts, but of similar width
            limit -= 0.2
            parts = split(limit)
        options.append((len(parts), -pt, parts))
    n, pt, parts = min(options, key=lambda o: o[:2])                 # fewest parts, then the larger text
    pt, out = -pt, ""
    for k, p in enumerate(parts, 1):
        b = v[lead + p]; w = fit(b, total, pad, pt)
        if n > 1:
            out += f"<p class=blk>part {k} of {n}</p>"
        cols = "".join(f"<col style='width:{100 * x / sum(w):.2f}%'>" for x in w)
        out += (f"<table style='font-size:{pt}pt'><colgroup>{cols}</colgroup><thead><tr>"
                + "".join(f"<th class='{'c' * number[c]}'>{html.escape(c)}</th>" for c in b) + "</tr></thead><tbody>"
                + "".join(("<tr class=all>" if r[0] == "all" else "<tr>") + "".join(f"<td class='{'c' * number[c]}{' o' * (len(words(s)) == 1)}'>{html.escape(s)}</td>" for c, s in zip(b, r)) + "</tr>"
                          for r in b.itertuples(index=False, name=None))
                + "</tbody></table>")
    if any(c in S.ABBR for c in d.columns):
        out += "<p class=note>" + ", ".join(f"{S.ABBR[c]} = {S.CLS[c][0].lower() + S.CLS[c][1:]}" for c in S.CLASSES) + ".</p>"
    return out


def supplement(out: Path):
    """One PDF with all supplementary figures and tables, numbered as in the text (numbers from make_supplement)."""
    import json

    import make_supplement as S
    leg = dict(line.split(": ", 1) for line in (P / "supplement_legends.md").read_text().splitlines() if line.strip())
    title = (P / "manuscript.md").read_text().splitlines()[0].lstrip("# ")
    by, aff = [s for s in (P / "manuscript.md").read_text().split("## Abstract")[0].splitlines()[1:] if s.strip() and "[[" not in s][:2]
    esc = lambda s: re.sub(r"\(([a-f])\)", r"(<b>\1</b>)", s.replace("&", "&amp;").replace("<", "&lt;"))  # noqa: E731
    css = """@page{size:A4;margin:16mm 16mm 18mm}body{font-family:'Times New Roman','Liberation Serif',serif;font-size:12pt;color:#000;text-align:justify}h1,h2,.au{text-align:left}
h1{font-size:16pt;margin:0 0 8pt}h2{font-size:13pt;margin:0 0 8pt}.pb{page-break-before:always}
.fig{display:inline-block;width:100%;page-break-inside:avoid;break-inside:avoid;margin:0 0 18pt}.fig img{max-width:176mm;max-height:215mm;display:block;margin:auto}
.leg{font-size:12pt;line-height:1.3;margin:4pt 0;page-break-after:avoid;page-break-inside:avoid}.c{text-align:center}.o{white-space:nowrap}.keep{page-break-inside:avoid}.tab{margin:0 0 18pt}thead{display:table-header-group}tr{page-break-inside:avoid}
table{border-collapse:collapse;table-layout:fixed;width:100%;margin-bottom:4pt;text-align:left}
th{border-top:1.1pt solid #000;border-bottom:0.6pt solid #000;padding:2pt 1mm;text-align:left;vertical-align:bottom}td{padding:1.2pt 1mm;vertical-align:top}
tbody tr:last-child td{border-bottom:1.1pt solid #000}.note{font-size:12pt}.blk{font-size:12pt;margin:4pt 0 1pt;page-break-after:avoid}.ph{color:#b02a1e}"""
    if not PLAIN:
        css += """th,td,tbody tr:last-child td{border:0.6pt solid #%(grid)s}th{background:#%(head)s;color:#fff}
tbody tr:nth-child(even) td{background:#%(band)s}tbody tr.all td{background:#%(ours)s;font-weight:bold}*{-webkit-print-color-adjust:exact;print-color-adjust:exact}""" % STYLE
    parts = [f"<h1>Supplementary Information</h1><p><b>{title}</b></p>"
             f"<p class=au>{by}<br>{aff}</p>"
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
        tab = si_html(d)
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
