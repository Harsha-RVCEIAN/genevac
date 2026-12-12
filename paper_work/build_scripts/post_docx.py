import copy, re
from docx import Document
from docx.shared import Pt, Inches, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import docx_meta as M

d = Document("raw.docx")
TNR = "Times New Roman"
sec = d.sections[0]
PW, PH = Inches(8.5), Inches(11)
LM = RM = Inches(0.625); TM = Inches(0.75); BM = Inches(0.9)

def setfont(style, size, bold=None, italic=None, align=None, before=0, after=0, color=True):
    style.font.name = TNR; style.font.size = Pt(size)
    rpr = style.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None: rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"): rf.set(qn(a), TNR)
    if bold is not None: style.font.bold = bold
    if italic is not None: style.font.italic = italic
    if color: style.font.color.rgb = RGBColor(0, 0, 0)
    pf = style.paragraph_format
    pf.space_before = Pt(before); pf.space_after = Pt(after); pf.line_spacing = 1.0
    if align is not None: pf.alignment = align
J = WD_ALIGN_PARAGRAPH.JUSTIFY; C = WD_ALIGN_PARAGRAPH.CENTER; L = WD_ALIGN_PARAGRAPH.LEFT
for n in ("Normal", "Body Text", "First Paragraph", "Compact"):
    setfont(d.styles[n], 10, align=J, after=3)
setfont(d.styles["Heading 1"], 10, bold=False, align=C, before=9, after=4)
setfont(d.styles["Heading 2"], 10, bold=False, italic=True, align=L, before=6, after=2)
setfont(d.styles["Image Caption"], 8, align=J, after=6)
setfont(d.styles["Table Caption"], 8, align=C, before=4, after=3)
setfont(d.styles["Captioned Figure"], 10, align=C, after=2)
for n in ("Heading 1", "Heading 2"):
    d.styles[n].paragraph_format.keep_with_next = True
# small caps for H1
d.styles["Heading 1"].font.small_caps = False

def sect_pr(cols, space=360):
    sp = OxmlElement("w:sectPr")
    t = OxmlElement("w:type"); t.set(qn("w:val"), "continuous"); sp.append(t)
    pg = OxmlElement("w:pgSz"); pg.set(qn("w:w"), str(int(PW.twips if hasattr(PW,'twips') else PW/635))); pg.set(qn("w:h"), str(int(PH/635))); sp.append(pg)
    mg = OxmlElement("w:pgMar")
    for k, v in (("top", TM), ("right", RM), ("bottom", BM), ("left", LM), ("header", Inches(0.4)), ("footer", Inches(0.4)), ("gutter", 0)):
        mg.set(qn("w:" + k), str(int(v / 635)))
    sp.append(mg)
    c = OxmlElement("w:cols"); c.set(qn("w:num"), str(cols)); c.set(qn("w:space"), str(space)); sp.append(c)
    return sp

def break_par(cols):
    p = OxmlElement("w:p"); ppr = OxmlElement("w:pPr")
    sp = OxmlElement("w:spacing"); sp.set(qn("w:before"), "0"); sp.set(qn("w:after"), "0"); sp.set(qn("w:line"), "20"); sp.set(qn("w:lineRule"), "exact")
    ppr.append(sp); ppr.append(sect_pr(cols)); p.append(ppr)
    return p

# ---- page setup of document-level (last) section: two columns
body = d.element.body
final = body.find(qn("w:sectPr"))
for ch in list(final): final.remove(ch)
for ch in sect_pr(2): final.append(ch)

def mkpar(before_el, text="", size=10, bold=False, italic=False, align=C, after=0, before=0, runs=None):
    p = before_el.insert_paragraph_before()
    pf = p.paragraph_format; pf.alignment = align; pf.space_after = Pt(after); pf.space_before = Pt(before); pf.line_spacing = 1.0
    for t, b, i, sz in (runs or [(text, bold, italic, size)]):
        r = p.add_run(t); r.bold = b; r.italic = i; r.font.size = Pt(sz); r.font.name = TNR
        r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), TNR)
    return p

first = d.paragraphs[0]
# ---- title block (single column)
mkpar(first, "GenEvac-Sentinel: Coupling Vision-Based Crowd Counting with Diffusion-Based Trajectory Prediction for Layout-Aware Evacuation Analysis", size=22, align=C, after=10)
authors = [
    [("Pavan R", "Dept. of CSE (AI & ML)|RV College of Engineering|Bangalore, India", "pavanr.ai24@rvce.edu.in"),
     ("Sudhakar S", "Dept. of CSE|RV College of Engineering|Bangalore, India", "sudhakars.cs25@rvce.edu.in"),
     ("Sushanth Nayak", "Dept. of ISE|RV College of Engineering|Bangalore, India", "sushanthnayak.is24@rvce.edu.in")],
    [("Harsha K S", "Dept. of CSE (AI & ML)|RV College of Engineering|Bangalore, India", "harshaks.ai24@rvce.edu.in"),
     ("Sachin Manigandan", "Dept. of CSE|RV College of Engineering|Bangalore, India", "sachinm.cs24@rvce.edu.in"),
     ("Dr. Vinay Hegde", "Professor, Dept. of CSE|RV College of Engineering|Bangalore, India", "vinayvhegde@rvce.edu.in")],
]
# build a borderless table for authors
tbl = d.add_table(rows=2, cols=3)
first._p.addprevious(tbl._tbl)
tblPr = tbl._tbl.tblPr
for row_i, row in enumerate(authors):
    for ci in range(3):
        cell = tbl.rows[row_i].cells[ci]
        cell.paragraphs[0].text = ""
        if ci < len(row):
            nm, dept, em = row[ci]
            p = cell.paragraphs[0]; p.alignment = C; p.paragraph_format.space_after = Pt(0)
            r = p.add_run(nm); r.bold = True; r.font.size = Pt(11); r.font.name = TNR
            for t in (*dept.split('|'), em):
                q = cell.add_paragraph(); q.alignment = C; q.paragraph_format.space_after = Pt(0)
                rr = q.add_run(t); rr.font.size = Pt(9); rr.font.name = TNR
        else:
            pass
# second row: center two authors by merging empty first/last cells trick -> shift: put authors in col 0..1 and leave col 2 empty -> instead move to cols 0,1 with cell merge
# simple: make row 2 use columns 0..2 with first empty cell removed by shifting
r2 = tbl.rows[1].cells
for ci in (0, 1, 2):
    for p in r2[ci].paragraphs: p.clear()
# re-fill row 2 as [empty, Harsha, Sachin] -> visually centred pair
pair = authors[1]
for ci, (nm, dept, em) in zip((0, 1), pair):
    pass
for ci in range(3):
    cell = r2[ci]
    for extra in cell.paragraphs[1:]: extra._p.getparent().remove(extra._p)
    cell.paragraphs[0].text = ""
a, b, c3 = pair
def fill(cell, nm, dept, em):
    p = cell.paragraphs[0]; p.alignment = C; p.paragraph_format.space_after = Pt(0)
    r = p.add_run(nm); r.bold = True; r.font.size = Pt(11); r.font.name = TNR
    for t in (*dept.split('|'), em):
        q = cell.add_paragraph(); q.alignment = C; q.paragraph_format.space_after = Pt(0)
        rr = q.add_run(t); rr.font.size = Pt(9); rr.font.name = TNR
# merge cells so the two authors are centred: use 6 virtual columns -> simpler: put them in cells 0 and 1, with cell 2 holding institution later
fill(r2[0], *a); fill(r2[1], *b); fill(r2[2], *c3)
# no borders
b_ = OxmlElement("w:tblBorders")
for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
    x = OxmlElement("w:" + e); x.set(qn("w:val"), "nil"); b_.append(x)
tblPr.append(b_)
# section break closing the title block (1 column)
first._p.addprevious(break_par(1))

# ---- abstract + keywords at start of 2-col area
def tex2txt(t):
    t = re.sub(r"\\textbf\{(.+?)\}", r"\1", t); t = t.replace("\\%", "%").replace("--", "–").replace("~", " ")
    t = t.replace("\\&", "&")
    return re.sub(r"\s+", " ", t).strip()
mkpar(first, align=J, after=4, runs=[("Abstract—", True, True, 9), (tex2txt(M.ABSTRACT), True, False, 9)])
mkpar(first, align=J, after=4, runs=[("Index Terms—", True, True, 9), (tex2txt(M.KEYWORDS), True, False, 9)])

# ---- wide figures: wrap with section breaks
paras = d.paragraphs
img_idx = [i for i, p in enumerate(paras) if p._p.xpath(".//w:drawing") and p.style.name == "Captioned Figure"]
width_in = [6.3, 6.1, 3.35, 3.35, 2.7, 3.0, 2.7]   # in order of appearance
wide = {0, 1}
for n, i in enumerate(img_idx):
    p = paras[i]
    ext = p._p.xpath(".//wp:extent")[0]; cx, cy = int(ext.get("cx")), int(ext.get("cy"))
    w = Inches(width_in[n]); h = int(w * cy / cx)
    for e in p._p.xpath(".//wp:extent"): e.set("cx", str(int(w))); e.set("cy", str(h))
    for e in p._p.xpath(".//a:ext[@cx]"): e.set("cx", str(int(w))); e.set("cy", str(h))
    p.paragraph_format.keep_with_next = True
# apply breaks in reverse order so indexes stay valid
for n in sorted(wide, reverse=True):
    i = img_idx[n]
    cap = paras[i + 1]
    cap._p.addnext(break_par(1))
    paras[i]._p.addprevious(break_par(2))

# ---- tables (rebuild tblPr in schema order, fixed layout, explicit widths)
import math
COLW = 5040  # twips available in one column (3.5 in)
def mk(tag, **attrs):
    e = OxmlElement("w:" + tag)
    for k, v in attrs.items(): e.set(qn("w:" + k), str(v))
    return e
for t in d.tables:
    if t._tbl is tbl._tbl: continue
    tp = t._tbl.tblPr
    for ch in list(tp): tp.remove(ch)
    tp.append(mk("tblW", w=COLW, type="dxa"))
    tp.append(mk("jc", val="center"))
    bd = mk("tblBorders")
    for e, v in (("top", "single"), ("left", "nil"), ("bottom", "single"), ("right", "nil"), ("insideH", "nil"), ("insideV", "nil")):
        bd.append(mk(e, val=v, sz=6, space=0, color="000000"))
    tp.append(bd)
    tp.append(mk("tblLayout", type="fixed"))
    cm = mk("tblCellMar")
    for e, v in (("top", 20), ("left", 50), ("bottom", 20), ("right", 50)): cm.append(mk(e, w=v, type="dxa"))
    tp.append(cm)
    ncol = len(t.columns)
    # column weights from the longest word / text in each column
    wts = []
    for ci in range(ncol):
        mx = max(len(c.text) for c in (r.cells[ci] for r in t.rows))
        longest = max(len(w) for r in t.rows for w in r.cells[ci].text.split() or [""])
        wts.append(max(min(mx, 22), longest, 4))
    tot = sum(wts); widths = [int(COLW * w / tot) for w in wts]
    widths[0] += COLW - sum(widths)
    grid = t._tbl.find(qn("w:tblGrid"))
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths): gc.set(qn("w:w"), str(w))
    for ri, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        for old in trPr.findall(qn("w:trHeight")): trPr.remove(old)
        trPr.append(mk("cantSplit")); trPr.append(mk("trHeight", val=190, hRule="atLeast"))
        for ci, cell in enumerate(row.cells):
            tcPr = cell._tc.get_or_add_tcPr()
            for old in tcPr.findall(qn("w:tcW")): tcPr.remove(old)
            tcPr.insert(0, mk("tcW", w=widths[ci], type="dxa"))
            tcPr.append(mk("vAlign", val="center"))
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                p.alignment = L if ci == 0 else C
                for r in p.runs:
                    r.font.size = Pt(7.5); r.font.name = TNR
                    if ri == 0: r.bold = True
            if ri == 0:
                for old in tcPr.findall(qn("w:tcBorders")): tcPr.remove(old)
                bb = mk("tcBorders"); bb.append(mk("bottom", val="single", sz=4, space=0, color="000000"))
                tcPr.insert(1, bb)

# ---- caption labels: "TABLE I" above tables, "Fig. n." before figure captions
def roman(n): return ["","I","II","III","IV","V","VI","VII","VIII","IX","X","XI","XII","XIII","XIV"][n]
def italicise(p, on): 
    for r in p.runs: r.italic = on
tn = fn = 0
for p in d.paragraphs:
    sn = p.style.name
    if sn == "Table Caption":
        tn += 1
        for r in p.runs: r.italic = False; r.font.size = Pt(8); r.font.name = TNR; r.font.small_caps = True
        first_run = p.runs[0]
        lab = copy.deepcopy(first_run._r)
        for tx in lab.findall(qn("w:t")): tx.text = "TABLE " + roman(tn)
        br = OxmlElement("w:br")
        first_run._r.addprevious(lab)
        lab_br = OxmlElement("w:r"); lab_br.append(br); first_run._r.addprevious(lab_br)
        p.paragraph_format.keep_with_next = True
        p.alignment = C
    elif sn == "Image Caption":
        fn += 1
        for r in p.runs: r.italic = False; r.font.size = Pt(8); r.font.name = TNR
        first_run = p.runs[0]
        lab = copy.deepcopy(first_run._r)
        for tx in lab.findall(qn("w:t")): tx.text = "Fig. %d. " % fn
        first_run._r.addprevious(lab)
        p.alignment = J if len(p.text) > 95 else C
print("captions:", tn, "tables,", fn, "figures")

# ---- remove list indent weirdness: keep; ensure fonts on all runs
for p in d.paragraphs:
    for r in p.runs:
        if r.font.name is None: r.font.name = TNR

# ---- references
last = d.paragraphs[-1]
h = d.add_paragraph("REFERENCES"); h.style = d.styles["Heading 1"]
for i, t in enumerate(M.REFS, 1):
    p = d.add_paragraph(); p.paragraph_format.alignment = J; p.paragraph_format.left_indent = Inches(0.28); p.paragraph_format.first_line_indent = Inches(-0.28)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("[%d] %s" % (i, t)); r.font.size = Pt(8); r.font.name = TNR

# ---- footer page number
ft = d.sections[-1].footer.paragraphs[0] if d.sections[-1].footer.paragraphs else d.sections[-1].footer.add_paragraph()
d.save("GENEVAC_paper.docx"); print("saved")
