from pathlib import Path
import sys,os,json,hashlib,ast,time,shutil,platform
B=Path(__file__).resolve().parent
os.chdir(B)
R=B.parent;O=R/'ALPHA-D04-PUBLIC-PIT';F=R/'ALPHA-DATA-LEDGER-FINAL';A=R/'ALPHA-DATA-01';U=A/'artifacts'
P=R/'ALPHA-DATA-LEDGER-REFINE-PHASE2';L=R/'ALPHA-LEDGER-02'
V=R.parent/'V10-20261212-01';S=R.parents[2]/'ALPHA-STRATEGY-LATEST';D=Path(__import__("os").environ["ALPHA_DATA"])
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
for v in ('NUMBA_CACHE_DIR','MPLCONFIGDIR','JOBLIB_TEMP_FOLDER','TEMP','TMP'):
 q=B/'work'/v;q.mkdir(exist_ok=True,parents=True);os.environ[v]=str(q)
import pandas as pd,numpy as np
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,d):
 p=Path(p);q=p.with_suffix('.new');q.write_text(json.dumps(d,ensure_ascii=False,indent=2,default=str),encoding='utf8');q.replace(p)
def log(*v):
 s=time.strftime('%Y-%m-%d %H:%M:%S')+' '+' '.join(map(str,v))
 print(s,flush=True)
 with open('run.log','a',encoding='utf8') as f:print(s,file=f)
def csv(p,**kw):return pd.read_csv(p,float_precision='round_trip',**kw)
def save(q,p):
 p=Path(p);tmp=p.with_suffix('.partial');q.to_parquet(tmp,index=False,compression='zstd');tmp.replace(p)
def use(path,functions,scope):
 for n in ast.parse(path.read_text(encoding='utf-8-sig')).body:
  if isinstance(n,ast.FunctionDef) and n.name in functions or isinstance(n,ast.Assign) and any(getattr(t,'id',None) in functions for t in n.targets):
   exec(compile(ast.Module([n],[]),str(path),'exec'),scope)
def locked():
 a=read(A/'VERSION_MANIFEST.json');o=read(O/'D04_MANIFEST.json');f=read(F/'FINAL_FREEZE_MANIFEST.json')
 sig={}
 def add(p,expected=None):
  p=Path(p).resolve()
  if str(p) not in sig:sig[str(p)]=sha(p)
  if expected:assert sig[str(p)]==expected,(p,sig[str(p)],expected)
 for p in [O/'D04_MANIFEST.json',A/'VERSION_MANIFEST.json',F/'FINAL_FREEZE_MANIFEST.json',L/'VERSION_MANIFEST.json',L/'K9_MARGINAL_REPORT_CN.md',D/'Raw/crsp_daily_raw/_delist.parquet',D/'AlphaCatalog/START_HERE_CN.md',V/'SEAL.sha256',R/'ALPHA-DATA-LEDGER-REFINE/ledger_stats.py',Path(sys.executable).parents[1]/'Lib/site-packages/ipca/ipca.py',*Path('approved').glob('*')]:add(p)
 for k in ['D04_TESTS.csv','early.csv','decision_versions.csv','D04_FACT_VINTAGES.parquet','D04_FILING_LINKS.parquet','REPRODUCE_CN.md','base.parquet','reports.parquet','row_map.parquet','universe.parquet','mapped.parquet','sel6.parquet','selF1.parquet','raw6.parquet','rawF1.parquet','z6.parquet','zF1.parquet','rawV.parquet','rawAPPLE.parquet','local.py','timing.py','version.py']:
  add(O/k,(o['code'] if k.endswith('.py') else o['files'])[k])
 for k,h in o['inputs'].items():add(k,h)
 for k,h in a['input_sha256'].items():
  if Path(k).name in ['ipca_full.py','ipca_kselect.py','ipca_portfolio.py','ipca_full_gamma_20100101.csv','ipca_full_ols_holdings_20100101.csv']:add(k,h)
 for k in [A/'assemble.py',U/'K9_TARGETS.parquet',S/'results/ipca_full_choice_20100101.csv',S/'results/ipca_full_meta_20100101.csv',L/'run_ledger02.py',L/'ledger.py',L/'reconcile.py',L/'report_metrics.py']:add(k)
 for k,h in f['frozen_inputs'].items():add(k,h)
 for k,h in f['outputs'].items():
  if 'TASK03' not in k:add(F/k,h)
 return sig
def start():
 lock=locked()
 doc=dict(sha256=lock,paths=['S0 DATA01 and FINAL no fit','S0R F0 refit','S1 F1 refit','S2 F1+Apple at ni refit','S3 F1+Apple+five at refit diagnostics only'],K=9,max_iter=100,iter_tol=1e-5,init='IPCA portfolio SVD, no random draw or seed in original fit',train_end='2006-11-30',cutoff='2007-01-31',tol=1e-12,execution_tol=1e-10,account='only S2 if S0R reproducible and attributable executable difference beyond tolerances. Fixed FINAL budget. 2015-02 to 2025-11, 1e6',zip_sha256='df6afb15403822e43d3c2e2b30eae0e065a09a3494d6e28fab0d3d3d070778df',python=sys.version,numpy=np.__version__,pandas=pd.__version__,executable=sys.executable)
 if Path('LOCK.json').exists():assert read('LOCK.json')==doc
 else:dump('LOCK.json',doc)
 log('LOCK',len(lock),sha('LOCK.json'))
def mark(stage,paths):
 dump(stage+'.ok',dict(lock=sha('LOCK.json'),files={str(p):sha(p) for p in paths}))
def ready(stage):
 if not Path(stage+'.ok').exists():return False
 d=read(stage+'.ok');assert d['lock']==sha('LOCK.json') and all(sha(k)==v for k,v in d['files'].items()),stage
 return True
if __name__=='__main__':start()
