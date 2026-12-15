from local import *
from inspectfacts import *
from events import nextday,visible
p=pd.read_csv('pilot.csv',dtype={'gvkey':str})
u=pd.read_parquet('row_map.parquet')
b=pd.read_parquet('reports.parquet').set_index('rid')
d=pd.read_parquet(clean,columns=key+['ni','at']).merge(b.reset_index()[key+['rid']],on=key).set_index('rid')
store=[];review=[]
def record(i,rid,cik,e,doc,field,end,typ,token,scale,loc,reason,source='10-K',extra=''):
 val=float(token.replace(',',''))*scale/1e6 if token else np.nan
 half=.5*10**(-len(token.partition('.')[2]))*scale/1e6 if token else np.nan
 D=d.loc[rid,field]
 rec=dict(sample='pilot' if i>=0 else 'positive',pilot_row=i,rid=rid,gvkey=b.at[rid,'gvkey'],datadate=b.at[rid,'datadate'],company=b.at[rid,'conm'],CIK=cik,accession=e['accessionNumber'],filing=e['filingDate'],acceptance=e['acceptanceDateTime'],available=nextday(e['filingDate']),form=e['form'],primary=e['primaryDocument'],period_start='2004-09-26' if field=='ni' else None,period_end=end,field=field,statement=source,locator=loc,scope='issuer balance sheet' if i==19 else 'consolidated issuer',basis=reason,currency='USD',multiplier=scale,original_text=token,usd_m=val,half_ulp_m=half,lo=val-half,hi=val+half,D=D,D_minus_disclosed=D-val,within_printed_interval=(val-half<=D<=val+half) if token else None,event=typ,sha256=sha(doc),evidence_file=str(doc),crosscheck=extra)
 store.append(rec)
def apple():
 ev=[('0001104659-05-058421','a05-20674_110k.htm'),('0001104659-06-051302','a06-17414_18k.htm'),('0001104659-06-084288','a06-25759_210k.htm')]
 for j,(acc,name) in enumerate(ev):
  doc=Path('cache',name);s=plain(doc)
  idx=next(Path('cache').glob(acc+'-index.*'));text=plain(idx)
  dt,at,end=re.search(r'Filing Date (\S+) Accepted (.{19}) Documents \d+ Period of Report (\S+)',text).groups()
  assert end==['2005-09-24','2006-08-03','2006-09-30'][j] and name in text and '0000320193' in text
  assert dt==['2005-12-01','2006-08-04','2006-12-29'][j]
  e=dict(accessionNumber=acc,filingDate=dt,acceptanceDateTime=at+' ET',form='8-K' if j==1 else '10-K',primaryDocument=name)
  if not j:assert at.startswith('2005-11-30')
  for fld,term,a,adjust,c in [('ni','Net income','1,335','7','1,328'),('at','Total assets','11,551','35','11,516')]:
   desc='Item 8 consolidated earnings' if fld=='ni' else 'Item 8 consolidated balance sheet'
   if j==0:
    pat=term+r' \$ ('+a+r') \$ '+('276' if fld=='ni' else '8,050')
    m=list(re.finditer(pat,s,re.I))[-1];tok=m[1]
    assert 'September 24, 2005' in s
   elif j==1:
    m=re.search('September 29, 2002 should no longer be relied upon',s);tok=None
    assert 'August 3, 2006' in s and '4.02' in text
    desc='Item 4.02; public announcement 2006-08-03'
   else:
    m=re.search(term+r' \$ ('+a+r') (?:\$ )?\(('+adjust+r') \) \$ ('+c+r')',s,re.I)
    assert int(m[1].replace(',',''))-int(m[2])==int(m[3].replace(',',''))
    tok=m[3];desc='Restatement table FY2005; adjustment -'+adjust
   record(-1,2308,'0000320193',e,doc,fld,'2005-09-24',['A','void','C'][j],tok,1e6,'normalized char '+str(m.start()),'Net income only, not ib' if fld=='ni' else 'Total assets at fiscal close',desc,'index_sha256='+sha(idx))
 ev=[(r['filing'],dict(A='original',void='void',C='restate')[r['event']],r['usd_m'],1e6) for r in store if r['field']=='ni']
 assert [visible(ev,'2005-09-24',t) for t in ['2006-06-30','2006-09-29','2007-01-31']]==[1335,None,1328]
# Manually reviewed exceptions for unlabeled balance sheet totals, reverse column order and unit scale.
exceptions={0:('34,720,718',''),3:('748,950','748,950'),8:('15,283,254','15,283,254'),13:('87,371,000','87,371,000'),22:('3,044.8','3,044.8'),27:('4,825,249','4,890,131')}
def total(i,s,end,j):
 pattern=r'(?i)ABAXIS, INC. BALANCE SHEETS' if i==19 else r'(?i)consolidated (?:balance sheets?|statements? of financial (?:condition|position))\b'
 s=s.replace('\ufeff',' ').replace('\u200b',' ')
 for z in re.finditer(pattern,s):
  v=s[z.end():z.end()+3600];head=v[:440]
  if end[:4] not in head or 'assets' not in head.lower():continue
  if i not in (2,21,26) and not re.search(r'(?i)cash|current assets',head):continue
  if i in exceptions:
   tok=exceptions[i][j]
   k=v.find(tok)
   if k<0 or k>2450:continue
   k+=z.end()
  else:
   m=re.search(r'(?i)\btotal assets\b[. $:\-–=]*([\d,]+(?:\.\d+)?)(?:[ $|]+([\d,]+(?:\.\d+)?))?',v)
   if not m or m.start()>3500 or not m[1+j]:continue
   tok=m[1+j];k=m.start()+z.end()
  if re.search('thousands',head,re.I):scale=1000
  elif re.search('millions',head,re.I):scale=1000000
  elif i in (2,9,13,19,20,26):scale=1
  else:continue
  if not (i in exceptions) and i!=2 and j and head.find(str(int(end[:4])+1))>head.find(end[:4]):continue
  return tok,scale,k,head[:130]
def pilots():
 for i,r in p.iterrows():
  end=None
  for c,e,path in docs(i):
   alt=list(Path('cache').glob(e['accessionNumber']+'_EX13_*'))
   if alt:path=alt[0]
   s=plain(path)
   if e['form']=='8-K' or ('/A' in e['form'] and not (i==1 and '174,548' in s)):
    review.append([i,e['form'],e['accessionNumber'],e['reportDate'],e['filingDate'],'review separately']);continue
   if i==1 and 'December 31, 2005' in s[:4000]:end='2005-12-31'
   if end is None:end=e['reportDate']
   if abs((pd.Timestamp(end)-pd.Timestamp(r.datadate)).days)>8:continue
   j=int(e['reportDate']!=end and not(i==1 and '2006-03' in e['filingDate']))
   if j and not 300<(pd.Timestamp(e['reportDate'])-pd.Timestamp(end)).days<421:continue
   result=total(i,s,end,j)
   if not result:review.append([i,e['form'],e['accessionNumber'],e['reportDate'],e['filingDate'],'manual required']);continue
   tok,scale,k,head=result
   cp=Path('cache',c+'_Assets.json')
   cross='no same accession concept'
   if cp.exists():
    obj=json.loads(cp.read_text())
    assert obj['tag']=='Assets' and int(obj['cik'])==int(c)
    q=[a for a in obj['units']['USD'] if a['accn']==e['accessionNumber'] and a['end']==end and a['filed']==e['filingDate']]
    if q:
     assert all(abs(a['val']-float(tok.replace(',',''))*scale)<1 for a in q),(i,tok,q)
     cross='us-gaap:Assets USD '+sha(cp)
   record(i,r.rid,c,e,path,'at',end,'first_verified' if '/A' in e['form'] else 'AC'[j],tok,scale,'normalized char '+str(k)+' column '+end,'Issuer total; consolidated perimeter unresolved' if i==19 else 'Consolidated asset total; fiscal close; period per filing','Balance sheet' if i==19 else 'Consolidated balance sheet',cross)
   review.append([i,e['form'],e['accessionNumber'],e['reportDate'],e['filingDate'],head])
 pd.DataFrame(review,columns=['pilot','form','accession','report','filed','header']).to_csv('review.csv',index=False)
def quarters():
 for i,yr in [(4,2004),(17,2005),(21,2002),(27,2009),(37,2016)]:
  a=next(t for t in store if t['pilot_row']==i and t['event']=='A')
  c=a['CIK']
  for path in Path('cache').glob('CIK'+c+'*.json'):
   doc=json.loads(path.read_text());doc=doc.get('filings',{}).get('recent',doc)
   for row in zip(*doc.values()):
    e=dict(zip(doc,row))
    if not e['filingDate'].startswith(str(yr)) or e['form']!='10-Q':continue
    f=Path('cache',e['accessionNumber']+'_'+e['primaryDocument'])
    if not f.exists():continue
    s=plain(f)
    term={4:'5,293,323',17:'955,486',27:'4,845,881',37:'2,799,188'}.get(i)
    if i==21:term='206,625'
    m=re.search(r'(?i)consolidated balance sheets?.{0,170}?'+str(yr-1)+r'.{0,1200}?'+term,s)
    if not m:print('quarter not found',i,f);continue
    assert 'thousands' in s[m.start():m.start()+550].lower()
    record(i,a['rid'],c,e,f,'at',a['period_end'],'comparison',term,1000,'normalized char '+str(m.end()-len(term)),'Prior annual close in quarterly comparative column','Quarterly consolidated balance sheets')
if __name__=='__main__':
 apple();pilots();quarters()
 fl=Path('cache/0001017062-01-000119.txt')
 s=plain(fl);e=json.loads(Path("cache/6_sub.json").read_text())["records"][0]
 assert 'Consolidated Balance Sheet At October 31, 2000' in s and '$ 3,652,734 $ 4,886,117' in s
 record(6,p.iloc[6].rid,'0001124198',e,fl,'at','2000-10-31','A','3,652,734',1000,'EX13 normalized char '+str(s.index('$ 3,652,734 $ 4,886,117')),'Pre-spin perimeter unresolved; next balance sheets use December','Consolidated balance sheet')
 f=pd.DataFrame(store);save(f,'D04_FACT_VINTAGES')
 print(f[f.event!='comparison'].pivot(index=['pilot_row','company','D'],columns='event',values='usd_m').to_string())
