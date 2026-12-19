import pymupdf as fitz
from pathlib import Path
import json,os
from fontTools.ttLib import TTFont
from PIL import Image
B=Path(__file__).resolve().parent
def main():
 result={};root=Path(os.environ['LOCALAPPDATA'])/'Microsoft/Windows/Fonts'
 result['fontBits']={k:TTFont(root/k)['OS/2'].fsType for k in ['LibertinusSerif-Regular.otf','LibertinusMath-Regular.otf','EBGaramond-SemiBold.otf','SourceHanSerifSC-Regular.otf','SourceHanSerifSC-SemiBold.otf','SourceSans3-Regular.ttf','SourceSans3-Semibold.ttf']}
 assert not any(v&2 for v in result['fontBits'].values())
 for k,n in [('Research_EN',11),('Research_CN',11),('Brief_CN',6)]:
  d=fitz.open(B/(k+'.pdf'));assert len(d)==n
  fonts={};pages=[]
  for p in d:
   for f in p.get_fonts():
    fonts[f[3].split('+')[-1]]=bool(d.extract_font(f[0])[-1])
   assert all(fonts.values())
   z=p.get_text()
   assert chr(65533) not in z and len(z)>145
   lines=[(l['bbox'],''.join(s['text'] for s in l['spans'])) for b in p.get_text('dict')['blocks'] for l in b.get('lines',[])]
   overlaps=[]
   for i,(a,s) in enumerate(lines):
    assert a[0]>44 and a[2]<551 and a[1]>40 and a[3]<826,(k,p.number,a,s)
    for b,t in lines[i+1:]:
     if min(a[2],b[2])-max(a[0],b[0])>7 and min(a[3],b[3])-max(a[1],b[1])>5 and s.strip() and t.strip():overlaps.append((s[:20],t[:20]))
   pages.append(dict(page=p.number+1,chars=len(z),overlaps=overlaps))
  result[k]=dict(fonts=fonts,pages=pages)
  print(k,fonts,[j for j in pages if j['overlaps']][:3])
 for img in (B/'figures').glob('[0-9]*.png'):
  assert Image.open(img).width>2300
  assert img.with_suffix('.svg').stat().st_size>15000 and len(fitz.open(img.with_suffix('.pdf')))==1
 (B/'preflight.json').write_text(json.dumps(result,indent=1,ensure_ascii=False),'utf8')
if __name__=='__main__':main()
