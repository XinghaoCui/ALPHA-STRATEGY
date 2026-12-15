"""Local-only checkpoint runner. Never launches a second complete account from a sealed directory."""
from common import *
import subprocess
def verify():
 m=read('MANIFEST.json')
 for p,h in m['files'].items():
  assert sha(B/p)==h,p
 before=read('LOCK.json')['sha256']|read('account_pre.json')
 after=locked()|{k:sha(k) for k in read('account_pre.json')}
 assert before==after==read('AFTER.json')
 print('Verified',len(before),'inputs and',len(m['files']),'files.')
def resume():
 if Path('MANIFEST.json').exists():return verify()
 def call(*args):subprocess.run([sys.executable,'-B','-X','utf8',*args],cwd=B,check=True)
 start()
 if not ready('S0R'):call('refit.py','S0','S0R')
 if not ready('inputs'):call('inputs.py')
 call('refit.py','S1','S2','S3')
 call('compare.py')
 call('diagnostics.py')
 if not ready('account'):
  assert not (B/'S2_account/FINAL_V10_ACCOUNT_DAILY.parquet').exists(),'Inspect existing terminal daily receipt prior to any restart'
  call('account.py')
 if ready('account'):
  call('reconcile_shadow.py')
  call('hold.py')
  call('verify.py')
def seal():
 if Path('MANIFEST.json').exists():return verify()
 steps=['S0','S0R','inputs','S1','S2','S3','account','compare','reconciliation','hold','verify','diagnostics']
 assert all(ready(s) for s in steps)
 assert csv('TESTS.csv').result.eq('PASS').all()
 assert Path('D04B_REPORT_CN.md').is_file()
 # Exclude volatile training and temporary file caches.
 fs={p.relative_to(B).as_posix():sha(p) for p in sorted(B.rglob('*')) if p.is_file() and 'work' not in p.relative_to(B).parts and '__pycache__' not in p.parts and p.name!='MANIFEST.json'}
 from importlib.metadata import version
 meta=dict(run_id='ALPHA-D04-B',status='COMPLETED_PENDING_INDEPENDENT_REVIEW',created=time.strftime('%Y-%m-%dT%H:%M:%S%z'),protocol=sha('LOCK.json'),input_before=['LOCK.json','account_pre.json'],input_after='AFTER.json',hashes=len(read('AFTER.json')),files=fs,checkpoints=steps,versions={k:version(k) for k in ['numpy','pandas','ipca','numba','scipy','pyarrow','duckdb']},seed=None,initialization='deterministic SVD of managed portfolio Q',training_order=['S0R','S1','S2','S3'],account='single S2 FINAL engine plus 19-day S2 prefix verification',frozen='S0 loaded, not fitted; FINAL read only',pointer_check='V10 seal, upstream K choice and meta, DATA01, REFINE02, FINAL manifests. No separate mutable production pointer in the referenced input chain.',task03='HOLD_PENDING_USER_REVIEW',deployment=False,downloads=0,tests=len(csv('TESTS.csv')),commands=['common.py','approved/d04b_events.py ../ALPHA-D04-PUBLIC-PIT/D04_FACT_VINTAGES.parquet','refit.py S0 S0R','inputs.py','refit.py S1 S2 S3','account.py','reconcile_shadow.py','compare.py','hold.py','verify.py','diagnostics.py','replay.py --seal','replay.py --verify'])
 dump('MANIFEST.json',meta)
 verify()
if __name__=='__main__':
 if sys.argv[1:]==['--seal']:seal()
 elif sys.argv[1:]==['--resume']:resume()
 elif sys.argv[1:]==['--verify']:verify()
 else:raise SystemExit('Choose --verify or --resume')
