from fetch import *
def supplemental():
 for i,year in [(4,'2004'),(17,'2005'),(27,'2009'),(37,'2016'),(39,'2019'),(1,'2006')]:
  c=json.loads(Path('cache',str(i)+'_sub.json').read_text())['cik']
  for p in Path('cache').glob('CIK'+c+'*.json'):
   a=json.loads(p.read_text());a=a.get('filings',{}).get('recent',a)
   for d,form,acc,doc in zip(a['filingDate'],a['form'],a['accessionNumber'],a['primaryDocument']):
    if i==39 and d[:4] in ['2019','2020'] and form=='10-K':
     data=archive(c,acc,acc+'-index.htm')
     if not data:continue
     for tr in re.findall(r'(?is)<tr.*?</tr>',data.decode('latin1')):
      if 'EX-13' not in tr:continue
      href=re.search(r'(?i)href="(/Archives/edgar/data/[^"]+)"',tr)
      if href:get('https://www.sec.gov'+href[1],acc+'_EX13_'+href[1].split('/')[-1]);break
    elif d[:4]==year and ((i==1 and form=='10-K/A') or (i not in (1,39) and form in ('10-Q','10-Q/A'))):
     get('https://www.sec.gov/Archives/edgar/data/'+str(int(c))+'/'+acc.replace('-','')+'/'+doc,acc+'_'+doc)
if __name__=='__main__':supplemental()
