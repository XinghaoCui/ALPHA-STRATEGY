from fetch import *
import csv
from datetime import date,timedelta
def getjson(route,filename=None):
 b=get(route,filename)
 return json.loads(b) if b else {}
def rows(d):
 return [dict(zip(d,r)) for r in zip(*d.values())] if 'form' in d else []
def one(i,r):
 c={6:'1124198',7:'',18:'1091735',24:'1087294',39:'36104'}.get(i,r['CIK'] or r['candidate_cik'])
 if not c.isdigit():return
 c=c.zfill(10);end=date.fromisoformat(r['datadate'])
 base='https://data.sec.gov/submissions/'
 v=getjson(base+'CIK'+c+'.json')
 if not v:return
 assert int(v['cik'])==int(c)
 sub=v['filings'];a=rows(sub['recent'])
 for g in sub['files']:
  if g['filingTo']>=str(end) and g['filingFrom']<=str(end+timedelta(days=780)):a.extend(rows(getjson(base+g['name'])))
 a=[e for e in a if str(end)<=e['filingDate']<=str(end+timedelta(days=780)) and ('10K' in e['form'].replace('-','') or '4.02' in e['items'])]
 a=sorted({e['accessionNumber']:e for e in a}.values(),key=lambda e:e['filingDate'])
 Path('cache',str(i)+'_sub.json').write_text(json.dumps(dict(cik=c,name=v['name'],records=a),indent=1))
 if end.year>=2009:getjson('https://data.sec.gov/api/xbrl/companyconcept/CIK'+c+'/us-gaap/Assets.json',c+'_Assets.json')
 originals=[e for e in a if e['form'] in ('10-K','10-K405','10-KSB','10KSB') and e['reportDate'] and abs((date.fromisoformat(e['reportDate'])-end).days)<=8]
 if len(originals)!=1:return
 first=originals[0]
 later=[e for e in a if e['form'] in ('10-K','10-K405','10-KSB') and e['reportDate'] and 300<(date.fromisoformat(e['reportDate'])-end).days<421]
 for e in [first]+later[:1]+[e for e in a if '4.02' in e['items'] or (e['form'].endswith('/A') and e['reportDate']==first['reportDate'])][:3]:
  acc=e['accessionNumber'];doc=e['primaryDocument']
  if not doc or '/' in doc:continue
  get('https://www.sec.gov/Archives/edgar/data/'+str(int(c))+'/'+acc.replace('-','')+'/'+doc,acc+'_'+doc)
if __name__=='__main__':
 sample=list(csv.DictReader(open('pilot_links.csv')))
 for i in map(int,sys.argv[1:]):one(i,sample[i])
