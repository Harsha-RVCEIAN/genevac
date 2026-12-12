# -*- coding: utf-8 -*-
import re, sys, os, html
sys.path.insert(0, os.path.dirname(__file__))
import report_content as C
from PIL import Image
_CROP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cropped"); os.makedirs(_CROP, exist_ok=True)
def prep(path):
    if "/results/model_benchmark/figures/" not in path: return path
    im = Image.open(path).convert("RGB"); top = int(im.height * (0.14 if 'fig3c' in path else 0.075))
    out = os.path.join(_CROP, os.path.basename(path)); im.crop((0, top, im.width, im.height)).save(out); return out
for _i, _b in enumerate(C.B):
    if _b[0] == "img": C.B[_i] = (_b[0], prep(_b[1])) + _b[2:]

OUT = C.R + "docs/reports/GENEVAC_SENTINEL_INTEGRATED_REPORT"

TAGS = ["[VERIFIED]", "[REPORTED]", "[ASSUMED]"]

# ============================================================== PDF
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table,
                                TableStyle, Image as RLImage, PageBreak, KeepTogether, Preformatted)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import matplotlib
fd = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DV", os.path.join(fd, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-B", os.path.join(fd, "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-I", os.path.join(fd, "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DV-BI", os.path.join(fd, "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFont(TTFont("DVM", os.path.join(fd, "DejaVuSansMono.ttf")))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

NAVY = colors.HexColor("#1e3a5f"); GREY = colors.HexColor("#555555")
body = ParagraphStyle("body", fontName="DV", fontSize=9, leading=13, spaceAfter=5, alignment=TA_LEFT)
h1s = ParagraphStyle("h1", fontName="DV-B", fontSize=15, leading=19, textColor=NAVY, spaceBefore=10, spaceAfter=7)
h2s = ParagraphStyle("h2", fontName="DV-B", fontSize=11, leading=14, textColor=NAVY, spaceBefore=8, spaceAfter=4)
h3s = ParagraphStyle("h3", fontName="DV-B", fontSize=9.5, leading=12, textColor=colors.black, spaceBefore=5, spaceAfter=3)
cellS = ParagraphStyle("cell", fontName="DV", fontSize=7.2, leading=9.2)
cellH = ParagraphStyle("cellh", fontName="DV-B", fontSize=7.2, leading=9.2, textColor=colors.white)
capS = ParagraphStyle("cap", fontName="DV-I", fontSize=7.8, leading=10, textColor=GREY, spaceAfter=8, spaceBefore=2)
bulS = ParagraphStyle("bul", parent=body, leftIndent=14, bulletIndent=3, spaceAfter=2.5)
codeS = ParagraphStyle("code", fontName="DVM", fontSize=7, leading=9, backColor=colors.HexColor("#f3f4f6"),
                       borderPadding=5, spaceBefore=3, spaceAfter=9)

def mk(t):
    t = html.escape(t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`(.+?)`", r'<font name="DVM" size="8">\1</font>', t)
    for tag, col in (("[VERIFIED]", "#15803d"), ("[REPORTED]", "#1d4ed8"), ("[ASSUMED]", "#b45309")):
        t = t.replace(html.escape(tag), '<font color="%s"><b>%s</b></font>' % (col, tag))
    return t

PAGE_W, PAGE_H = A4
LM = RM = 2.0 * cm
CW = PAGE_W - LM - RM

def footer(c, d):
    c.saveState(); c.setFont("DV", 7.5); c.setFillColor(GREY)
    c.drawString(LM, 1.2 * cm, "GenEvac-Sentinel: Integrated Technical Report")
    c.drawRightString(PAGE_W - RM, 1.2 * cm, "Page %d" % d.page)
    c.restoreState()

def pdf_table(header, rows, widths, caption):
    data = [[Paragraph(mk(h), cellH) for h in header]]
    for r in rows:
        data.append([Paragraph(mk(x), cellS) for x in r])
    t = Table(data, colWidths=[w * CW for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    return [t, Paragraph(mk(caption), capS)]

def build_pdf(path):
    doc = BaseDocTemplate(path, pagesize=A4, leftMargin=LM, rightMargin=RM, topMargin=2*cm, bottomMargin=2*cm,
                          title=C.TITLE + ": " + C.SUBTITLE, author="GenEvac project team")
    doc.addPageTemplates([PageTemplate(id="n", frames=[Frame(LM, 2*cm, CW, PAGE_H - 4*cm, id="f")], onPage=footer)])
    S = []
    # cover
    S.append(Spacer(1, 5.5*cm))
    S.append(Paragraph(C.TITLE, ParagraphStyle("t", fontName="DV-B", fontSize=34, leading=40, textColor=NAVY)))
    S.append(Spacer(1, 6))
    S.append(Paragraph(C.SUBTITLE, ParagraphStyle("st", fontName="DV-B", fontSize=16, leading=21, textColor=colors.black)))
    S.append(Spacer(1, 14))
    S.append(Paragraph(C.TAGLINE, ParagraphStyle("tg", fontName="DV", fontSize=10.5, leading=15, textColor=GREY)))
    S.append(Spacer(1, 3.5*cm))
    for m in C.META:
        S.append(Paragraph(html.escape(m), ParagraphStyle("m", fontName="DV", fontSize=10, leading=15)))
    S.append(PageBreak())
    for blk in C.B:
        k = blk[0]
        if k == "h1": S.append(Paragraph(mk(blk[1]), h1s))
        elif k == "h2": S.append(Paragraph(mk(blk[1]), h2s))
        elif k == "h3": S.append(Paragraph(mk(blk[1]), h3s))
        elif k == "p": S.append(Paragraph(mk(blk[1]), body))
        elif k == "bullets":
            for it in blk[1]: S.append(Paragraph(mk(it), bulS, bulletText="•"))
            S.append(Spacer(1, 3))
        elif k == "code":
            S.append(Preformatted(blk[1], codeS))
        elif k == "table":
            tb = pdf_table(blk[1], blk[2], blk[3], blk[4])
            S.extend([KeepTogether(tb)] if len(blk[2]) <= 12 else tb)
        elif k == "img":
            im = Image.open(blk[1]); w = blk[2] * CW; h = w * im.height / im.width
            maxh = 11.5 * cm
            if h > maxh: w, h = w * maxh / h, maxh
            S.append(KeepTogether([RLImage(blk[1], width=w, height=h), Paragraph(mk(blk[3]), capS)]))
        elif k == "callout":
            inner = [Paragraph("<b>%s</b>" % mk(blk[1]), ParagraphStyle("ct", parent=body, fontSize=8.5, spaceAfter=3))]
            for line in blk[2]:
                inner.append(Paragraph(mk(line), ParagraphStyle("cl", parent=body, fontSize=8.5, leading=12, spaceAfter=2)))
            assumed = "ASSUMED" in blk[1] or "ILLUSTRATIVE" in blk[1] or "PROVISIONAL" in blk[1] or "GAP" in blk[1]
            bg = colors.HexColor("#fef3c7") if assumed else colors.HexColor("#e0f2fe")
            t = Table([[inner]], colWidths=[CW])
            t.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,-1), bg), ("BOX", (0,0), (-1,-1), 0.6, GREY),
                                   ("LEFTPADDING", (0,0), (-1,-1), 8), ("RIGHTPADDING", (0,0), (-1,-1), 8),
                                   ("TOPPADDING", (0,0), (-1,-1), 6), ("BOTTOMPADDING", (0,0), (-1,-1), 4)]))
            S.append(t); S.append(Spacer(1, 8))
        elif k == "pagebreak": S.append(PageBreak())
    doc.build(S)

# ============================================================== DOCX
from docx import Document
from docx.shared import Pt, Cm, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

def shade(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcol); tcPr.append(sh)

def runs(par, text, size=None, color=None, bold_all=False):
    parts = re.split(r"(\*\*.+?\*\*|`.+?`)", text)
    for p in parts:
        if not p: continue
        bold = bold_all; mono = False
        if p.startswith("**") and p.endswith("**"): p = p[2:-2]; bold = True
        elif p.startswith("`") and p.endswith("`"): p = p[1:-1]; mono = True
        # split evidence tags to colour them
        segs = re.split(r"(\[VERIFIED\]|\[REPORTED\]|\[ASSUMED\])", p)
        for s in segs:
            if not s: continue
            r = par.add_run(s); r.bold = bold or s in TAGS
            if mono: r.font.name = "Consolas"
            if size: r.font.size = Pt(size)
            if s == "[VERIFIED]": r.font.color.rgb = RGBColor(0x15, 0x80, 0x3d)
            elif s == "[REPORTED]": r.font.color.rgb = RGBColor(0x1d, 0x4e, 0xd8)
            elif s == "[ASSUMED]": r.font.color.rgb = RGBColor(0xb4, 0x53, 0x09)
            elif color: r.font.color.rgb = color

def add_page_number(section):
    p = section.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("GenEvac-Sentinel: Integrated Technical Report    |    Page "); r.font.size = Pt(8)
    r2 = p.add_run(); r2.font.size = Pt(8)
    for t, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if t:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t); r2._r.append(e)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r2._r.append(e)

def build_docx(path):
    d = Document()
    sec = d.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.0); sec.top_margin = sec.bottom_margin = Cm(2.0)
    st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.paragraph_format.space_after = Pt(5); st.paragraph_format.line_spacing = 1.1
    NAV = RGBColor(0x1e, 0x3a, 0x5f)
    for name, sz in (("Heading 1", 16), ("Heading 2", 12.5), ("Heading 3", 10.5)):
        s = d.styles[name]; s.font.name = "Calibri"; s.font.size = Pt(sz); s.font.bold = True; s.font.color.rgb = NAV
        s.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    add_page_number(sec)
    CWc = 17.0  # cm
    # cover
    for _ in range(6): d.add_paragraph()
    p = d.add_paragraph(); r = p.add_run(C.TITLE); r.bold = True; r.font.size = Pt(38); r.font.color.rgb = NAV
    p = d.add_paragraph(); r = p.add_run(C.SUBTITLE); r.bold = True; r.font.size = Pt(17)
    p = d.add_paragraph(); r = p.add_run(C.TAGLINE); r.font.size = Pt(11); r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    for _ in range(4): d.add_paragraph()
    for m in C.META:
        p = d.add_paragraph(); r = p.add_run(m); r.font.size = Pt(10.5)
    d.add_page_break()
    for blk in C.B:
        k = blk[0]
        if k == "h1": d.add_heading(re.sub(r"\*\*|`", "", blk[1]), level=1)
        elif k == "h2": d.add_heading(blk[1], level=2)
        elif k == "h3": d.add_heading(blk[1], level=3)
        elif k == "p": runs(d.add_paragraph(), blk[1])
        elif k == "bullets":
            for it in blk[1]:
                p = d.add_paragraph(style="List Bullet"); p.paragraph_format.space_after = Pt(2); runs(p, it)
        elif k == "code":
            for line in blk[1].split("\n"):
                p = d.add_paragraph(); p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
                r = p.add_run(line if line else " "); r.font.name = "Consolas"; r.font.size = Pt(7.5)
            d.add_paragraph().paragraph_format.space_after = Pt(2)
        elif k == "table":
            hdr, rows, wid, cap = blk[1], blk[2], blk[3], blk[4]
            t = d.add_table(rows=1, cols=len(hdr)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
            t.autofit = False
            for i, h in enumerate(hdr):
                c = t.rows[0].cells[i]; c.width = Cm(wid[i] * CWc); shade(c, "1E3A5F")
                pp = c.paragraphs[0]; pp.paragraph_format.space_after = Pt(0)
                runs(pp, h, size=8, color=RGBColor(255, 255, 255), bold_all=True)
            for ri, row in enumerate(rows):
                cells = t.add_row().cells
                for i, x in enumerate(row):
                    cells[i].width = Cm(wid[i] * CWc)
                    if ri % 2: shade(cells[i], "F1F5F9")
                    pp = cells[i].paragraphs[0]; pp.paragraph_format.space_after = Pt(0); runs(pp, x, size=8)
            cp = d.add_paragraph(); cp.paragraph_format.space_before = Pt(2)
            runs(cp, cap, size=8.5, color=RGBColor(0x55, 0x55, 0x55))
            for r in cp.runs: r.italic = True
        elif k == "img":
            im = Image.open(blk[1]); w = blk[2] * CWc; h = w * im.height / im.width
            if h > 11.5: w, h = w * 11.5 / h, 11.5
            p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(blk[1], width=Cm(w))
            p.paragraph_format.keep_with_next = True
            cp = d.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            runs(cp, blk[3], size=8.5, color=RGBColor(0x55, 0x55, 0x55))
            for r in cp.runs: r.italic = True
        elif k == "callout":
            assumed = any(x in blk[1] for x in ("ASSUMED", "ILLUSTRATIVE", "PROVISIONAL", "GAP"))
            t = d.add_table(rows=1, cols=1); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
            c = t.rows[0].cells[0]; c.width = Cm(CWc); shade(c, "FEF3C7" if assumed else "E0F2FE")
            pp = c.paragraphs[0]; runs(pp, blk[1], size=9, bold_all=True); pp.paragraph_format.space_after = Pt(2)
            for line in blk[2]:
                q = c.add_paragraph(); q.paragraph_format.space_after = Pt(2); runs(q, line, size=9)
            d.add_paragraph().paragraph_format.space_after = Pt(2)
        elif k == "pagebreak": d.add_page_break()
    d.save(path)

if __name__ == "__main__":
    build_pdf(OUT + ".pdf"); build_docx(OUT + ".docx")
    from pypdf import PdfReader
    print("PDF pages:", len(PdfReader(OUT + ".pdf").pages))
    print(os.path.getsize(OUT + ".pdf") // 1024, "KB pdf;", os.path.getsize(OUT + ".docx") // 1024, "KB docx")
