from fetch import *
import csv,html
early={r['ACC_NUM']:r for r in csv.DictReader(open('early.csv'))}
for acc,r in early.items():
 doc=acc+'-index.htm'
 data=archive(r['CIK'],acc,doc)
 if not data:continue
 s=' '.join(html.unescape(re.sub('<[^>]*>',' ',data.decode('latin1'))).split())
 print(acc,r['filing'] in s,r['period'] in s,r['CIK'] in s)
for i in [0,21,26,1]:
 sub=json.loads(Path('cache',str(i)+'_sub.json').read_text())
 for e in [e for e in sub['records'] if e['form'] in ('10-K','10-K405')][:2]:
  acc=e['accessionNumber']
  if i==1:
   get('https://www.sec.gov/Archives/edgar/data/1055355/'+acc.replace('-','')+'/'+e['primaryDocument'],acc+'_'+e['primaryDocument'])
   continue
  data=archive(sub['cik'],acc,acc+'-index.htm')
  if not data:continue
  for tr in re.findall(r'(?is)<tr.*?</tr>',data.decode('latin1')):
   if 'EX-13' not in tr:continue
   href=re.search(r'(?i)href="(/Archives/edgar/data/[^"]+)"',tr)
   if href:get('https://www.sec.gov'+href[1],acc+'_EX13_'+href[1].split('/')[-1]);break
