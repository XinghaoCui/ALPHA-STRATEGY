import urllib.request as u,urllib.error as err,hashlib,time,json,os,sys,re,datetime,email.utils
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
root=Path('cache');root.mkdir(exist_ok=True)
log=Path('access.jsonl')
ua=os.getenv('SEC_USER_AGENT')
if not ua or not re.search(r'\S+@\S+\.\S+',ua):sys.exit('BLOCKED no SEC contact')
last=0
class StopRedirect(u.HTTPRedirectHandler):
 def redirect_request(self,*a):return None
client=u.build_opener(StopRedirect)
def get(route,filename=None):
 global last
 assert route.startswith(('https://www.sec.gov/','https://data.sec.gov/'))
 path=root/(filename or route.split('/')[-1])
 records=[json.loads(i) for i in log.read_text().splitlines()] if log.exists() else []
 if path.exists():
  data=path.read_bytes()
  assert any(v['url']==route and v['sha256']==hashlib.sha256(data).hexdigest() for v in records)
  return data
 if any(v['status']==403 for v in records):sys.exit('STOP 403')
 for trial in range(3):
  budget=290*1024**2-sum(v['bytes'] for v in records)
  if budget<10*1024**2:sys.exit('budget')
  time.sleep(max(0,0.95-(time.monotonic()-last)))
  last=time.monotonic()
  data=b'';retry=0;received=0
  tmp=path.with_suffix(path.suffix+'.partial')
  meta=tmp.with_suffix(tmp.suffix+'.json')
  info=json.loads(meta.read_text()) if meta.exists() else {}
  headers={'User-Agent':ua}
  offset=tmp.stat().st_size if tmp.exists() and info.get('url')==route and info.get('validator') else 0
  if offset:headers.update({'Range':f'bytes={offset}-','If-Range':info['validator']})
  try:
   with client.open(u.Request(route,headers=headers),timeout=15) as r:
    status=r.status
    limit=min(65000000 if route.endswith('lookup-data.txt') else 16000000,budget)
    validator=r.headers.get('ETag','')
    if not validator or validator.startswith('W/'):validator=r.headers.get('Last-Modified','')
    if r.status==206:
     match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',r.headers.get('Content-Range',''))
     if not offset or not match or int(match[1])!=offset or validator!=info['validator']:raise ValueError('range mismatch')
     total=int(match[3])
    elif r.status==200:
     offset=0;total=int(r.headers.get('Content-Length','0'))
    else:raise ValueError('unexpected response')
    if total>limit:sys.exit('object too large')
    with tmp.open('ab' if offset else 'wb') as stream:
     meta.write_text(json.dumps(dict(url=route,validator=validator)))
     while received+offset<limit:
      chunk=r.read(min(65536,limit-offset-received))
      if not chunk:break
      stream.write(chunk);received+=len(chunk)
    if total and tmp.stat().st_size!=total:raise EOFError('incomplete')
    if not total and tmp.stat().st_size==limit:raise ValueError('unknown size limit')
    data=tmp.read_bytes()
    if path.suffix=='.json':json.loads(data)
    status=200
  except err.HTTPError as exc:
   status=exc.code;data=exc.read(65536);received=len(data)
   a=exc.headers.get('Retry-After','0')
   retry=int(a) if a.isdigit() else max(0,email.utils.parsedate_to_datetime(a).timestamp()-time.time())
  except Exception as exc:status=type(exc).__name__
  rec=dict(time=datetime.datetime.now().astimezone().isoformat(),url=route,status=status,bytes=received,sha256=hashlib.sha256(data).hexdigest())
  with log.open('a') as f:print(json.dumps(rec),file=f)
  print(path,status,len(data),flush=True);records.append(rec)
  if status==200:tmp.replace(path);return data
  if status==429 and trial<2 and retry<=45:time.sleep(max(retry,5*2**trial));continue
  if status==404:return None
  if status in (500,502,503,504,'TimeoutError','URLError','IncompleteRead','EOFError') and trial<2 and retry<=45:time.sleep(max(3*2**trial,retry));continue
  if status not in (403,429):return None
  sys.exit('STOP '+str(status))
apple=[('0001104659-05-058421','a05-20674_110k.htm'),('0001104659-06-051302','a06-17414_18k.htm'),('0001104659-06-084288','a06-25759_210k.htm')]
def archive(cik,acc,doc):
 return get('https://www.sec.gov/Archives/edgar/data/'+str(int(cik))+'/'+acc.replace('-','')+'/'+doc)
if __name__=='__main__':
 for acc,doc in apple:
  archive(320193,acc,doc)
  archive(320193,acc,acc+'-index.'+('html' if '18k' in doc else 'htm'))
