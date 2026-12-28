"""Small writer for draw.io files, and their export with draw.io's own rendering engine.

The method figures (Figs. 1-3, 14 and Fig. S27) are draw.io diagrams: ``Diagram`` writes an ordinary ``.drawio`` file in
which every box, arrow, label and photo is a normal draw.io object, so the file can be opened and changed in draw.io.
1 mm of the printed figure is 6 px, so a figure of 174 mm (Springer double column) is 1044 px wide. No text may be smaller than
MIN_FONT (20 px, about 9 pt in print); ``save`` stops with an error if a label is.

``export`` draws the file with draw.io's viewer in headless Chromium and writes a vector PDF and a 600 dpi PNG. It needs the
draw.io web app (folder with ``js/viewer-static.min.js``) in DRAWIO_WEBAPP. After a change by hand in draw.io, run

    python tools/drawio.py FILE.drawio [...]      # FILE.pdf and FILE.png next to it

or use File > Export as > PDF in draw.io itself.
"""
from __future__ import annotations

import base64
import io
import os
import re
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
from PIL import Image

PX_PER_MM = 6
MIN_FONT = 20
FONT, INK, MUTED, LINE = "Arial", "#1F2933", "#5B6673", "#6B7785"


class Diagram:
    def __init__(self, name: str, w: int, h: int):
        self.name, self.w, self.h, self.cells, self.n = name, w, h, [], 1

    # ---- cells
    def _id(self):
        self.n += 1
        return f"c{self.n}"

    def _style(self, kw, base=""):
        return base + "".join(f"{k}={v};" for k, v in kw.items() if v is not None)

    def cell(self, x, y, w, h, value="", parent=None, base="", **kw):
        i = self._id()
        st = self._style({"html": 1, "fontFamily": FONT, "fontSize": MIN_FONT, "fontColor": INK, **kw}, base)
        self.cells.append(f'<mxCell id="{i}" value={quoteattr(value)} style={quoteattr(st)} vertex="1" parent="{parent or 1}">'
                          f'<mxGeometry x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" as="geometry"/></mxCell>')
        return i

    def box(self, x, y, w, h, value="", fill="#FFFFFF", stroke=LINE, parent=None, arc=8, **kw):
        return self.cell(x, y, w, h, value, parent, **{"rounded": 1, "whiteSpace": "wrap", "absoluteArcSize": 1, "arcSize": 2 * arc,
                                                       "fillColor": fill, "strokeColor": stroke, "strokeWidth": 1.5,
                                                       "spacing": 2, **kw})

    def text(self, x, y, w, h, value, parent=None, align="left", valign="middle", size=MIN_FONT, color=INK, bold=False, **kw):
        return self.cell(x, y, w, h, value, parent, "text;", **{"whiteSpace": "wrap", "align": align, "verticalAlign": valign,
                                                                "fontSize": size, "fontColor": color, "fontStyle": 1 if bold else None,
                                                                "spacing": 0, "strokeColor": "none", "fillColor": "none", **kw})

    def panel(self, x, y, w, h, title, color, num=None, size=22, head=38):
        """Titled container; children take coordinates relative to it."""
        i = self.cell(x, y, w, h, title, None, "swimlane;", startSize=head, rounded=1, arcSize=10, absoluteArcSize=1,
                      fillColor=color, strokeColor=color, strokeWidth=2, swimlaneFillColor="#FFFFFF", swimlaneLine=0,
                      fontColor="#FFFFFF", fontSize=size, fontStyle=1, collapsible=0, container=1, spacingLeft=30 if num else 0)
        if num:
            self.cell(8, 6, 26, 26, str(num), i, "ellipse;", fillColor="#FFFFFF", strokeColor="none", fontColor=color,
                      fontStyle=1, spacing=0)
        return i

    def image(self, x, y, w, h, im, parent=None, frame="#C5CCD3", lw=1, px=3.0, quality=90, png=False):
        """Embedded photo, stored at ``px`` pixels per diagram unit (3 = about 460 dpi in print), never enlarged."""
        if isinstance(im, np.ndarray):
            im = Image.fromarray(im)
        im = im.convert("RGB")
        k = min(1.0, w * px / im.width)
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "PNG") if png else im.save(buf, "JPEG", quality=quality, subsampling=0)
        kind = "png" if png else "jpeg"
        # draw.io separates style keys with ';', so its data URIs leave out ';base64'
        return self.cell(x, y, w, h, "", parent, "shape=image;", imageAspect=0, aspect="fixed", imageBorder=frame, strokeWidth=lw,
                         image=f"data:image/{kind},{base64.b64encode(buf.getvalue()).decode()}")

    def svg(self, x, y, w, h, data: bytes, parent=None):
        return self.cell(x, y, w, h, "", parent, "shape=image;", imageAspect=0, aspect="fixed",
                         image=f"data:image/svg+xml,{base64.b64encode(data).decode()}")

    def edge(self, a, b, value="", parent=None, color=LINE, lw=2, out=None, into=None, dashed=False, straight=False, pos=None, **kw):
        """Arrow between two cells; ``out`` / ``into`` are (x, y) connection points from 0 to 1, ``pos`` puts the label along the line (-1 to 1)."""
        st = {"html": 1, "rounded": 1, "endArrow": "block", "endFill": 1, "endSize": 5, "strokeColor": color, "strokeWidth": lw,
              "fontFamily": FONT, "fontSize": MIN_FONT, "fontColor": MUTED, "labelBackgroundColor": "#FFFFFF",
              "edgeStyle": None if straight else "orthogonalEdgeStyle", "dashed": 1 if dashed else None}
        if out:
            st.update(exitX=out[0], exitY=out[1], exitDx=0, exitDy=0)
        if into:
            st.update(entryX=into[0], entryY=into[1], entryDx=0, entryDy=0)
        st.update(kw)
        self.cells.append(f'<mxCell id="{self._id()}" value={quoteattr(value)} style={quoteattr(self._style(st))} edge="1" '
                          f'parent="{parent or 1}" source="{a}" target="{b}"><mxGeometry {"" if pos is None else f'x="{pos}" '}relative="1" as="geometry"/></mxCell>')

    def label(self, letter, title, y, x=4):
        """Panel letter and title of a multi-part figure."""
        self.text(x, y, 24, 30, letter, size=28, bold=True)
        self.text(x + 28, y, self.w - x - 32, 30, title, size=23, bold=True)

    # ---- file
    def save(self, path) -> Path:
        path = Path(path)
        small = [c for c in self.cells if any(float(v) < MIN_FONT for v in re.findall(r"font-?[sS]ize[=:](\d+(?:\.\d+)?)", c))]
        if small:
            raise ValueError(f"{path.name}: text below {MIN_FONT} px: {small[0][:200]}")
        path.write_text(f'<mxfile host="app.diagrams.net"><diagram id="{self.name}" name="{self.name}"><mxGraphModel dx="1200" dy="800" '
                        f'grid="1" gridSize="2" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" '
                        f'pageWidth="{self.w}" pageHeight="{self.h}" background="#FFFFFF" math="0" shadow="0"><root><mxCell id="0"/>'
                        f'<mxCell id="1" parent="0"/>{"".join(self.cells)}</root></mxGraphModel></diagram></mxfile>', encoding="utf-8")
        return path


def two(head, sub, size=MIN_FONT, color=MUTED):
    """Label with a bold first line and a smaller second line."""
    return f'<b>{head}</b><br><font style="font-size:{size}px" color="{color}">{sub}</font>'


def bullets(lines, gap=0):
    return "".join(f'<div style="padding-left:12px;text-indent:-12px;margin-bottom:{gap}px">•&nbsp;{t}</div>' for t in lines)


def export(*files, dpi=600):
    """FILE.pdf (vector) and FILE.png for every .drawio file."""
    web = os.environ.get("DRAWIO_WEBAPP")
    if not web or not (Path(web) / "js" / "viewer-static.min.js").exists():
        raise SystemExit("set DRAWIO_WEBAPP to the draw.io web app folder (it holds js/viewer-static.min.js)")
    subprocess.run(["node", str(Path(__file__).with_name("drawio_export.js")), web, str(PX_PER_MM), *map(str, files)], check=True)
    for f in map(Path, files):
        subprocess.run(["pdftoppm", "-r", str(dpi), "-png", "-singlefile", str(f.with_suffix(".pdf")), str(f.with_suffix(""))], check=True)


if __name__ == "__main__":
    export(*sys.argv[1:])
