import os,sys,json,subprocess
from pathlib import Path
B=Path(__file__).resolve().parent
os.chdir(B)
head=r'''
#let ink=rgb("#283D65")
#let blue=rgb("#5271D6")
#let grey=rgb("#475978")
#let lav=rgb("#BDB2FF")
#let pale=rgb("#F5F5FA")
#let book=("EB Garamond","Source Han Serif SC")
#let body=("Libertinus Serif","Source Han Serif SC")
#let label=("Source Sans 3","Microsoft YaHei")
#set page(paper:"a4",margin:(x:21mm,top:20mm,bottom:21mm),footer:context [
  #set text(font:label,fill:grey,size:8pt)
  ALPHA LAB    #h(6pt) / #h(6pt) LEV–01 #h(1fr) Capital efficiency   #h(14pt) #counter(page).display()
])
#set text(font:body,fill:rgb("#292933"),size:11pt,lang:if cn {"zh"} else {"en"})
#set par(leading:if cn {0.88em} else {0.65em},justify:true,spacing:0.83em)
#show math.equation: set text(font:"Libertinus Math",fill:ink)
#let section(k,t) = {
  text(font:label,weight:600,size:9pt,fill:blue,tracking:0.65pt,k)
  v(7pt)
  text(font:book,size:21pt,weight:600,fill:ink,t)
  v(6pt)
  line(length:100%,stroke:0.85pt+lav)
  v(7pt)
}
#let sub(t) = block(above:10pt,below:8pt,text(font:book,size:13pt,weight:600,fill:ink,t))
#let note(t) = block(above:11pt,below:11pt,{set par(leading:.5em,justify:false);text(font:label,size:9pt,fill:grey,t)})
#let lead(t) = block(above:6pt,below:12pt,{set par(leading:0.73em);text(font:body,size:12pt,fill:ink,t)})
#let chart(n) = block(above:14pt,below:14pt,image("figures/"+n+".svg",width:100%))
#let pair(a,b) = grid(columns:(1fr,1fr),gutter:8mm,a,b)
#let tab(n,..args) = block(above:12pt,below:12pt,{
 set text(size:10pt)
 set par(leading:0.5em)
 table(columns:(1fr,)+ (auto,)*(n - 1),align:(x,y)=>if x==0 {left} else {right},stroke:none,inset:(x:4pt,y:5pt),table.hline(stroke:.8pt+ink),..args.pos().enumerate().map(((i,v))=>if i < n {table.cell(fill:pale,text(font:label,size:9pt,fill:ink,v))} else {v}),table.hline(stroke:.7pt+ink))
})
'''
def q(v):return json.dumps(v,ensure_ascii=False)
def publish(key):
 cn=key!='Research_EN'
 txt='#let cn='+str(cn).lower()+'\n'+head
 pages=(B/(key+'.txt')).read_text('utf8').strip().split('\n===\n')
 for j,page in enumerate(pages):
  if j:txt+='\n#pagebreak()\n'
  for line in page.splitlines():
   if not line:continue
   a=line.split('|')
   if a[0]=='C':
    txt+=f'''#v(17mm)
#text(font:label,fill:blue,weight:600,tracking:1.2pt,size:11pt,"ALPHA LAB    /    RESEARCH SERIES                                       LEV–01")
#v(17mm)
#text(font:book,weight:600,size:{32 if cn else 37}pt,fill:ink)[{a[1]}]
#v(7pt)
#text(font:body,size:15pt,fill:grey,{q(a[2])})
#v(12mm)
#line(length:100%,stroke:1.4pt+lav)
#v(7pt)
'''
   elif a[0]=='T':txt+='#section('+q(a[1])+','+q(a[2])+')\n'
   elif a[0] in ('F','L','N','S'):txt+='#'+dict(F='chart',L='lead',N='note',S='sub')[a[0]]+'('+q(a[1])+')\n'
   elif a[0]=='B':
    rows=[v.split(';') for v in a[1:]];n=len(rows[0]);assert all(len(v)==n for v in rows)
    txt+='#tab('+str(n)+','+','.join(q(v) for row in rows for v in row)+')\n'
   elif a[0]=='P':
    assert len(a)==5,a
    def col(t,p):return '[#sub('+q(t)+')\n'+p.replace('~','\n\n')+']'
    txt+='#pair('+col(a[1],a[2])+','+col(a[3],a[4])+')\n'
   else:txt+=line+'\n\n'
 Path(key+'.typ').write_text(txt,'utf8')
 subprocess.run(['typst','compile','--font-path',str(Path(os.environ['LOCALAPPDATA'])/'Microsoft/Windows/Fonts'),key+'.typ'],check=True)
 import pymupdf as fitz
 doc=fitz.open(key+'.pdf');print(key,len(pages),len(doc))
 from PIL import Image
 sheet=Image.new('RGB',(4*300,425*((len(doc)+3)//4)),'#DDDFE6')
 for j,p in enumerate(doc):
  pix=p.get_pixmap(matrix=fitz.Matrix(.49,.49));im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples);sheet.paste(im,(300*(j%4)+3,425*(j//4)+4))
 sheet.save(B/(key+'_preview.png'))
if __name__=='__main__':
 for k in sys.argv[1:] or ['Research_CN','Research_EN','Brief_CN']:publish(k)



