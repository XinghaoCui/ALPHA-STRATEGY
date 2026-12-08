from pathlib import Path
import html
import re
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image, KeepTogether
from reportlab.lib.utils import ImageReader

archive = Path(__file__).resolve().parents[1]
stem = "FINAL_IPCA_ALPHA_RESEARCH_REPORT_CN"
source = (archive / f"{stem}.md").read_text(encoding="utf-8-sig")
pdfmetrics.registerFont(TTFont("YaHei", "C:/Windows/Fonts/msyh.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont("YaHeiBold", "C:/Windows/Fonts/msyhbd.ttc", subfontIndex=0))
pdfmetrics.registerFontFamily("YaHei", normal="YaHei", bold="YaHeiBold")
navy = colors.HexColor("#142D48")
blue = colors.HexColor("#245C80")
styles = {
    "title": ParagraphStyle("title", fontName="YaHeiBold", fontSize=21, leading=30, textColor=navy, spaceAfter=15, wordWrap="CJK", keepWithNext=True),
    "head": ParagraphStyle("head", fontName="YaHeiBold", fontSize=15, leading=22, textColor=blue, spaceBefore=11, spaceAfter=6, wordWrap="CJK", keepWithNext=True),
    "body": ParagraphStyle("body", fontName="YaHei", fontSize=10, leading=16.4, textColor=navy, spaceAfter=7, wordWrap="CJK"),
    "table": ParagraphStyle("table", fontName="YaHei", fontSize=8.8, leading=13.5, textColor=navy, wordWrap="CJK"),
    "thead": ParagraphStyle("thead", fontName="YaHeiBold", fontSize=8.8, leading=13.5, textColor=colors.white, wordWrap="CJK"),
    "caption": ParagraphStyle("caption", fontName="YaHei", fontSize=8.8, leading=14, textColor=blue, spaceBefore=5, spaceAfter=10, wordWrap="CJK"),
}
maths={
    r"p=2.2608\times10^{-4}":"p = 2.2608 × 10<super>−4</super>",
    r"r_{i,t+1}=z_{i,t}'\Gamma_\alpha+z_{i,t}'\Gamma_\beta f_{t+1}+\epsilon_{i,t+1}":"r<sub>i,t+1</sub> = z′<sub>i,t</sub>Γ<sub>α</sub> + z′<sub>i,t</sub>Γ<sub>β</sub>f<sub>t+1</sub> + ε<sub>i,t+1</sub>",
    r"\Gamma_\alpha=0":"Γ<sub>α</sub> = 0",
    r"\Gamma_\alpha":"Γ<sub>α</sub>",
    r"Q_t=Z_t'r_t/N_t":"Q<sub>t</sub> = Z′<sub>t</sub>r<sub>t</sub> / N<sub>t</sub>",
    r"W_t=Z_t'Z_t/N_t":"W<sub>t</sub> = Z′<sub>t</sub>Z<sub>t</sub> / N<sub>t</sub>",
    "N_t":"N<sub>t</sub>",
    r"W_\alpha=2.49056263\times10^{-5}":"W<sub>α</sub> = 2.49056263 × 10<super>−5</super>",
    r"R_{p,t}^{excess}=\alpha_p+\beta_p'F_t+u_t":"R<sub>p,t</sub><super>excess</super> = α<sub>p</sub> + β′<sub>p</sub>F<sub>t</sub> + u<sub>t</sub>",
    r"12\alpha_p":"12α<sub>p</sub>",
    r"p=9.99500\times10^{-4}":"p = 9.99500 × 10<super>−4</super>",
    r"p=6.99650\times10^{-3}":"p = 6.99650 × 10<super>−3</super>",
    "p=0.16435":"p = 0.16435",
}

def formatted(line):
    parts = re.split(r"\\\((.*?)\\\)", line)
    rendered = []
    for i, part in enumerate(parts):
        if i % 2:
            rendered.append(maths[part])
        else:
            part = html.escape(part).replace(chr(96), "")
            rendered.append(re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", part))
    return "".join(rendered)

def paragraph(line, style="body"):
    return Paragraph(formatted(line), styles[style])

width=A4[0]-100
story=[]
lines=iter(source.splitlines())
for raw in lines:
    line=raw.strip()
    if not line:
        continue
    if line.startswith("# "):
        story.append(paragraph(line[2:], "title"))
    elif line.startswith("## "):
        story.append(paragraph(line[3:], "head"))
    elif line.startswith("!["):
        m=re.fullmatch(r"!\[(.+)\]\((.+)\)",line)
        p=archive/m[2]
        w,h=ImageReader(str(p)).getSize()
        iw=min(width,250*w/h)
        story.append(KeepTogether([Image(str(p),width=iw,height=iw*h/w),paragraph(m[1],"caption")]))
    elif line.startswith("|"):
        table=[]
        while line.startswith("|"):
            row=[x.strip() for x in line.strip("|").split("|")]
            if not all(re.fullmatch("[:-]+",x) for x in row):
                table.append([paragraph(x,"table" if table else "thead") for x in row])
            line=next(lines,"").strip()
        cols=len(table[0])
        sizes=[175,*[(width-175)/(cols-1)]*(cols-1)] if cols==6 else [width/cols]*cols
        t=Table(table,colWidths=sizes,repeatRows=1,hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),navy),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#EEF4F7"),colors.white]),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7)]))
        story.append(t)
        if line: story.append(paragraph(line))
    else:
        story.append(paragraph(line))

def page(canvas,doc):
    canvas.setFillColor(blue)
    canvas.setFont("YaHei", 8)
    canvas.drawString(50, A4[1]-30, "ALPHA LAB  /  独立研究复现归档")
    canvas.setStrokeColor(colors.HexColor("#D4DFE7"))
    canvas.line(50, A4[1]-38, A4[0]-50, A4[1]-38)
    canvas.drawRightString(A4[0]-50, 27, str(doc.page))

doc=SimpleDocTemplate(str(archive/f"{stem}.pdf"),pagesize=A4,leftMargin=50,rightMargin=50,topMargin=50,bottomMargin=44,title=source.splitlines()[0][2:],author="AlphaLab")
doc.build(story,onFirstPage=page,onLaterPages=page)
