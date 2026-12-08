"""在现有浏览器中将终版 Markdown 排版为中文 PDF。"""
import argparse
from html import escape
from pathlib import Path
import re
import subprocess

STYLE = """
@page { size: A4; margin: 16mm 17mm 17mm;
        @bottom-right { content: "Alpha Lab · " counter(page); color: #546774;
                        font: 9pt 'Microsoft YaHei'; } }
body { margin: 0; color: #183049; font: 10pt/1.64 "Microsoft YaHei", sans-serif; }
h1,h2,h3 { line-height: 1.35; break-after: avoid; }
h1 { font-size: 24pt; margin: 6mm 0 2mm; color: #153b56; }
h2 { font-size: 15pt; margin: 0 0 4mm; color: #325970; }
h3 { margin: 5mm 0 1mm; border-bottom: 1px solid #d0dce2; padding-bottom: 1mm; font-size: 13pt; }
p { margin: 0 0 2.8mm; widows: 3; orphans: 3; }
code { font-family: "Microsoft YaHei", sans-serif; color: #164f6d; }
table { border-collapse: collapse; width: 100%; margin: 2mm 0;
        font-size: 8.1pt; break-inside: avoid; font-variant-numeric: tabular-nums; }
th,td { padding: 1.2mm 1mm; text-align: left; border-bottom: 1px solid #d7e1e8; }
th { background: #e9f0f4; color: #173c57; }
figure { margin: 2mm 0 3mm; break-inside: avoid; text-align: center; }
img { width: 100%; max-height: 85mm; object-fit: contain; }
figcaption { font-size: 8.6pt; text-align: left; color: #415964; }
a { color: #16577c; overflow-wrap: anywhere; }
ul { padding-left: 5mm; }
* { print-color-adjust: exact; }
"""

def inline(text):
    parts=re.split(r"(\x60[^\x60]+\x60|\*\*[^*]+\*\*|https?://\S+)",text)
    result=[]
    for part in parts:
        value=escape(part)
        if part.startswith("\x60"):
            value=f"<code>{escape(part[1:-1])}</code>"
        elif part.startswith("**"):
            value=f"<strong>{escape(part[2:-2])}</strong>"
        elif part.startswith("http"):
            value=f'<a href="{value}">{value}</a>'
        result.append(value)
    return "".join(result)

def body(source):
    lines=source.read_text(encoding="utf-8").splitlines()
    page=[]
    i=0
    while i<len(lines):
        line=lines[i]
        i+=1
        if not line:
            continue
        heading=re.fullmatch(r"(#{1,3}) (.+)",line)
        fig=re.fullmatch(r"!\[(.*)\]\(([^)]+)\)",line)
        if heading:
            depth=len(heading[1])
            page.append(f"<h{depth}>{inline(heading[2])}</h{depth}>")
        elif fig:
            image=(source.parent/fig[2]).resolve().as_uri()
            while i<len(lines) and not lines[i]:
                i+=1
            caption=lines[i] if i<len(lines) and lines[i].startswith("图 ") else fig[1]
            if caption!=fig[1]:
                i+=1
            page.append(f'<figure><img src="{image}" alt="{escape(fig[1])}"><figcaption>{inline(caption)}</figcaption></figure>')
        elif line.startswith("|"):
            rows=[line]
            while i<len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i+=1
            table=[]
            for j,row in enumerate(rows):
                if j==1:
                    continue
                tag="th" if j==0 else "td"
                table.append("<tr>"+"".join(f"<{tag}>{inline(cell.strip())}</{tag}>"
                             for cell in row.strip("|").split("|"))+"</tr>")
            page.append("<table>"+"".join(table)+"</table>")
        elif line.startswith("- "):
            items=[line[2:]]
            while i<len(lines) and lines[i].startswith("- "):
                items.append(lines[i][2:])
                i+=1
            page.append("<ul>"+"".join(f"<li>{inline(item)}</li>" for item in items)+"</ul>")
        else:
            page.append(f"<p>{inline(line)}</p>")
    return "\n".join(page)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("pdf",type=Path)
    parser.add_argument("scratch",type=Path)
    parser.add_argument("browser",type=Path)
    a=parser.parse_args()
    a.scratch.mkdir(parents=True,exist_ok=True)
    html=a.scratch/"paper.html"
    html.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
          f"<title>冻结五腿策略的历史净 Alpha</title><style>{STYLE}</style><body>"
          f"{body(a.source)}</body></html>",encoding="utf-8")
    subprocess.run([str(a.browser),"--headless","--disable-gpu","--no-first-run",
           "--disable-background-networking","--no-pdf-header-footer",
           f"--user-data-dir={a.scratch.resolve()/'profile'}",
           f"--print-to-pdf={a.pdf.resolve()}",html.resolve().as_uri()],check=True,timeout=60)
    if not a.pdf.is_file() or a.pdf.stat().st_size<10000:
        raise ValueError("浏览器未生成论文 PDF")

if __name__=="__main__":
    main()

