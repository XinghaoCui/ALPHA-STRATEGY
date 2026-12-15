import re,json,html
from pathlib import Path
def plain(p):
 s=p.read_bytes().decode('latin1')
 s=re.sub('(?is)<(script|style|ix:header)\\b.*?</\\1>',' ',s)
 return ' '.join(html.unescape(re.sub('<[^>]*>',' ',s)).replace('\x97','-').split())
def scans(s):
 return list(re.finditer(r'(?i)total assets\b[. $:\-–=]*\d[\d,.]*[ $|]*\d[\d,.]*',s))
def docs(i):
 path=Path('cache',str(i)+'_sub.json')
 if not path.exists():return
 d=json.loads(path.read_text())
 for e in d['records']:
  p=Path('cache',e['accessionNumber']+'_'+e['primaryDocument'])
  if p.exists():yield d['cik'],e,p
if __name__=='__main__':
 for i in range(40):
  for c,e,p in docs(i):
   s=plain(p)
   q=scans(s)
   print(i,e['form'],e['reportDate'],[s[m.start():m.end()][:58] for m in q][:5], '4.02' if '4.02' in e['items'] else '')
