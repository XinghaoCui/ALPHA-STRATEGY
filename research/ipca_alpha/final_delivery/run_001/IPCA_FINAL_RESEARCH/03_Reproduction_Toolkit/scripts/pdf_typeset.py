"""Paginated Chinese PDF fallback using an installed TrueType font."""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ft2font import FT2Font
from matplotlib.text import Text

INK="#172e41"
ACCENT="#1d6668"
PALE="#e8f2f1"

def export(text,output):
    fonts={f.name:f.fname for f in font_manager.fontManager.ttflist}
    font=next((name for name in ("Microsoft YaHei","Noto Sans CJK SC","SimHei") if name in fonts),None)
    if font is None:
        raise RuntimeError("A Chinese TrueType font is required")
    font_file=next((f.fname for f in font_manager.fontManager.ttflist if f.name==font and f.weight in (400,"normal")),fonts[font])
    cmap=FT2Font(font_file).get_charmap()
    matplotlib.rcParams["pdf.fonttype"]=42
    matplotlib.rcParams["pdf.use14corefonts"]=False
    prop=font_manager.FontProperties(fname=font_file)
    latin=font_manager.FontProperties(family="DejaVu Sans")
    W,H=595.28,841.89
    left,right=51.,544.
    pages=0
    with PdfPages(output,metadata={"Title":text.splitlines()[0].lstrip("# "),"Author":"Alpha Lab"}) as pdf:
        fig=None
        def begin():
            nonlocal fig, ax, y, pages, renderer
            if fig is not None:
                pdf.savefig(fig)
                plt.close(fig)
            fig=plt.figure(figsize=(W/72,H/72),dpi=72,facecolor="white")
            ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(0,H))
            ax.set_axis_off()
            fig.canvas.draw()
            renderer=fig.canvas.get_renderer()
            pages+=1
            ax.text(left,H-35,"ALPHA LAB   /   IPCA 研究复现",fontproperties=prop,fontsize=8.5,color=ACCENT)
            ax.plot([left,right],[H-43,H-43],color="#d6e4e7",lw=.7)
            ax.text(right,31,f"{pages:02}",ha="right",fontproperties=prop,fontsize=8.5,color=ACCENT)
            y=H-60
        def pieces(s):
            chunks=[]
            for char in s:
                f=0 if ord(char) in cmap else 1
                if chunks and chunks[-1][0]==f:
                    chunks[-1]=(f,chunks[-1][1]+char)
                else:
                    chunks.append((f,char))
            return chunks
        def width(s,size):
            return sum(renderer.get_text_width_height_descent(w,(prop if not f else latin).copy().copy(),False)[0]*size/10
                       for f,w in pieces(s))
        def paint(x,baseline,s,size,colour=INK):
            for use_latin,q in pieces(s):
                p=(latin if use_latin else prop).copy()
                p.set_size(size)
                ax.text(x,baseline,q,fontproperties=p,color=colour,va="baseline")
                x+=renderer.get_text_width_height_descent(q,p,False)[0]
        def wrap(s,size,maxwidth):
            line=""
            chunks=re.findall(r"[A-Za-z0-9()_.%+−/]+|[^A-Za-z0-9()_.%+−/]",s)
            result=[]
            for token in chunks:
                if line and token not in "，。；：！？、）" and width(line+token,size)>maxwidth:
                    result.append(line)
                    line=token.lstrip()
                else:
                    line+=token
            return result+[line]
        def ensure(height):
            if y-height<55:
                begin()
        def paragraph(s,size=10.3,leading=17,after=8,color=INK,heading=False):
            nonlocal y
            s=s.replace("**","").replace(chr(96),"")
            lines=wrap(s,size,right-left)
            ensure(len(lines)*leading+after+(63 if heading else 0))
            for s in lines:
                y-=leading
                paint(left,y,s,size,color)
            y-=after
        def table(rows):
            nonlocal y
            n=len(rows[0]); col=(right-left)/n
            height=24
            ensure(height*len(rows)+8)
            for i,row in enumerate(rows):
                y-=height
                ax.add_patch(plt.Rectangle((left,y-5),right-left,height,color=PALE if i==0 else ("#f7fafb" if i%2 else "white"),lw=0))
                for j,cell in enumerate(row):
                    size=9.2
                    while size>7 and width(cell,size)>col-10:
                        size-=.3
                    paint(left+j*col+5,y+3,cell,size)
            y-=12
        def figure(line):
            nonlocal y
            m=re.fullmatch(r"!\[(.*)\]\((.*)\)",line)
            p=output.parent/m[2]
            pixels=plt.imread(p)
            h=(right-left)*pixels.shape[0]/pixels.shape[1]
            ensure(h+49)
            ax.imshow(pixels,extent=(left,right,y-h,y),aspect="auto")
            y-=h+2
            paragraph(m[1].rstrip("。"),9,14,10,color=ACCENT)
        ax=None;y=0;renderer=None
        begin()
        rows=[]
        for line in text.splitlines():
            line=line.strip()
            if line.startswith("|"):
                r=[x.strip() for x in line.strip("|").split("|")]
                if not all(re.fullmatch("[- :]+",x) for x in r):
                    rows.append(r)
                continue
            if rows:
                table(rows)
                rows.clear()
            if line.startswith("## "):
                paragraph(line[3:],13,19,2,ACCENT,True)
            elif line.startswith("# "):
                paragraph(line[2:],22,31,13,INK,True)
            elif line.startswith("!["):
                figure(line)
            elif line:
                paragraph(line)
        if rows:table(rows)
        pdf.savefig(fig)
        plt.close(fig)
    return pages


