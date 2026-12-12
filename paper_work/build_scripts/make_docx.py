import re, subprocess, copy
s = open("main.tex").read()

# ---------- bibliography
bib = re.search(r"\\begin\{thebibliography\}\{00\}(.*?)\\end\{thebibliography\}", s, re.S).group(1)
items = re.findall(r"\\bibitem\{(.+?)\}\s*(.*?)(?=\\bibitem|\Z)", bib, re.S)
keys = [k for k, _ in items]; num = {k: i + 1 for i, k in enumerate(keys)}
def clean(t):
    t = t.strip()
    t = re.sub(r"\\emph\{(.+?)\}", r"\1", t)
    rep = {"\\'e": "é", "\\\"u": "ü", "\\&": "&", "``": "“", "''": "”", "--": "–", "~": " ", "\\\\": ""}
    for a, b in rep.items(): t = t.replace(a, b)
    t = t.replace("Moln\\'ar", "Molnár").replace("Molnár", "Molnár")
    t = re.sub(r"\\textit\{(.+?)\}", r"\1", t)
    return re.sub(r"\s+", " ", t)
refs = [clean(t) for _, t in items]
s = s[:s.index("\\begin{thebibliography}")] + s[s.index("\\end{thebibliography}") + len("\\end{thebibliography}"):]

# ---------- cites
def cite(m):
    return ", ".join("[%d]" % num[k.strip()] for k in m.group(1).split(","))
s = re.sub(r"\\cite\{(.+?)\}", cite, s)
s = s.replace(" [", " [")  # no-op

# ---------- labels -> numbers
body = s[s.index("\\maketitle") + len("\\maketitle"):s.index("\\end{document}")]
labels = {}
fig_n = tab_n = eq_n = 0
for m in re.finditer(r"\\begin\{(figure\*?|table\*?|equation)\}(.*?)\\end\{\1\}", body, re.S):
    kind = m.group(1).rstrip("*")
    lab = re.search(r"\\label\{(.+?)\}", m.group(2))
    if kind == "figure": fig_n += 1; n = fig_n
    elif kind == "table": tab_n += 1; n = tab_n
    else: eq_n += 1; n = eq_n
    if lab: labels[lab.group(1)] = n
def roman(n): return ["","I","II","III","IV","V","VI","VII","VIII","IX","X","XI","XII","XIII","XIV"][n]
sec = 0; secmap = {}
for m in re.finditer(r"\\section\{(.+?)\}", body): sec += 1
body = re.sub(r"Table~\\ref\{(.+?)\}", lambda m: "Table %s" % roman(labels[m.group(1)]), body)
body = re.sub(r"Fig\.~\\ref\{(.+?)\}", lambda m: "Fig. %d" % labels[m.group(1)], body)
body = re.sub(r"Section~(I+V?|V|VI+)", r"Section \1", body)
body = re.sub(r"Eq\.~\\ref\{(.+?)\}", lambda m: "(%d)" % labels[m.group(1)], body)
# equation numbers inline
def eqfix(m):
    inner = m.group(1)
    lab = re.search(r"\\label\{(.+?)\}", inner); n = labels[lab.group(1)]
    inner = re.sub(r"\\label\{.+?\}", "", inner)
    return "\\begin{equation}%s\\qquad (%d)\\end{equation}" % (inner.strip(), n)
body = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", eqfix, body, flags=re.S)
body = body.replace("\\lVert", "\\|").replace("\\rVert", "\\|").replace("\\operatorname{round}", "\\mathrm{round}")
body = body.replace("\\checkmark", "✓")
# strip layout-only commands
body = re.sub(r"\\resizebox\{\\columnwidth\}\{!\}\{", "", body)
body = re.sub(r"\\end\{tabular\}\}", "\\\\end{tabular}", body)
for cmd in ("\\footnotesize", "\\small", "\\centering"): body = body.replace(cmd, "")
body = re.sub(r"\\setlength\{.+?\}\{.+?\}", "", body)
# split abstract / keywords
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.S).group(1).strip()
kw = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", s, re.S).group(1).strip()
body = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", "", body, flags=re.S)
body = re.sub(r"\\begin\{IEEEkeywords\}.*?\\end\{IEEEkeywords\}", "", body, flags=re.S)
# figure* -> figure
body = body.replace("\\begin{figure*}[t]", "\\begin{figure}").replace("\\end{figure*}", "\\end{figure}")
body = body.replace("\\begin{figure}[t]", "\\begin{figure}").replace("\\begin{table}[t]", "\\begin{table}").replace("\\begin{figure}[H]", "\\begin{figure}").replace("\\begin{table}[!htb]", "\\begin{table}")
body = re.sub(r"\\includegraphics\[width=[^\]]*\]", r"\\includegraphics", body)
# manual section numbering with roman numerals
sec = 0
def secrep(m):
    global sec; sec += 1
    return "\\section{%s. %s}" % (roman(sec), m.group(1).upper())
body = re.sub(r"\\section\{(.+?)\}", secrep, body)
sub = 0; subs = {}
def subrep(m):
    global sub
    return m.group(0)
# subsections lettered per section
out = []; letter = -1
for line in body.split("\n"):
    if line.startswith("\\section{"): letter = -1
    m = re.match(r"\\subsection\{(.+?)\}", line)
    if m:
        letter += 1; line = "\\subsection{%s. %s}" % (chr(65 + letter), m.group(1))
    out.append(line)
body = "\n".join(out)
tex = "\\documentclass{article}\\usepackage{graphicx}\\usepackage{amsmath}\n\\begin{document}\n" + body + "\n\\end{document}\n"
open("docx_in.tex", "w").write(tex)
open("docx_meta.py", "w").write("ABSTRACT=%r\nKEYWORDS=%r\nREFS=%r\n" % (abstract, kw, refs))
