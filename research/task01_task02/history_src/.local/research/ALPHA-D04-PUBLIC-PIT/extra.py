from fetch import *
get('https://www.sec.gov/Archives/edgar/data/36104/000119312520043622/d597518dex13.htm','0001193125-20-043622_EX13_d597518dex13.htm')
for p in root.glob('CIK0001019779*.json'):
 a=json.loads(p.read_text());a=a.get('filings',{}).get('recent',a)
 for d,form,acc,doc in zip(a['filingDate'],a['form'],a['accessionNumber'],a['primaryDocument']):
  if d[:4]=='2002' and form in ('10-Q','10-Q/A'):
   get('https://www.sec.gov/Archives/edgar/data/1019779/'+acc.replace('-','')+'/'+doc,acc+'_'+doc)
archive('1124198','0001017062-01-000119','0001017062-01-000119-index.htm')
archive('1055355','0001206774-06-000471','0001206774-06-000471-index.htm')
