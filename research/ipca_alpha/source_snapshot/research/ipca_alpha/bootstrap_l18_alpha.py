"""Resumable paper-normalized alpha bootstrap; no package BS_Walpha call."""
from l18_core import *
import pandas as pd,json,argparse,traceback
from threadpoolctl import threadpool_limits
from joblib import Parallel,delayed,parallel_config

def peak_memory_mb():
 import ctypes
 from ctypes import wintypes
 class PMC(ctypes.Structure):
  _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
 v=PMC();v.cb=ctypes.sizeof(v);kernel=ctypes.windll.kernel32;kernel.GetCurrentProcess.restype=wintypes.HANDLE
 fn=ctypes.windll.psapi.GetProcessMemoryInfo;fn.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD];fn.restype=wintypes.BOOL
 return v.PeakWorkingSetSize/1048576 if fn(kernel.GetCurrentProcess(),ctypes.byref(v),v.cb) else float('nan')

def draw(K,index,attempt,Q,W,N,G,F,pilot=False):
 with threadpool_limits(limits=1):
  seed=int(np.random.SeedSequence([20261203,K,index,attempt,int(pilot)]).generate_state(1)[0]);rng=np.random.default_rng(seed)
  C=G[:,:K]@F+G[:,K,None];D=Q-np.einsum('ijt,jt->it',W,C)
  source=rng.integers(len(N),size=len(N));mult=rng.standard_t(5,len(N))*np.sqrt(3/5)
  null=np.einsum('ijt,jt->it',W,G[:,:K]@F)
  qb=null+D[:,source]*(N[source]/N)[None,:]*mult
  start=time.time()
  try:
   f=fit(qb,W,N,K,True,initial=G.copy())
   if not f['converged']:raise RuntimeError('ALS fixed-point convergence failed')
   dg=diagnostics(f)
   if max(dg['alpha_orth_error'],dg['beta_orth_error'],dg['ident_fitted_error'])>1e-7:raise RuntimeError('Identification gate failed')
   obj=sse(qb,W,N,coefficients(f));second_diff=np.nan
   if True:
    alt=fit(qb,W,N,K,True,seed=0)
    if not alt['converged']:raise RuntimeError('Pilot extra start did not converge')
    obj2=sse(qb,W,N,coefficients(alt));second_diff=abs(obj-obj2)
    if obj2<obj:f=alt
    # Distinct converged local solutions are recorded; retain the lower objective.
   return dict(K=K,draw=index,attempt=attempt,seed=seed,valid=True,W_alpha=float(f['G'][:,-1]@f['G'][:,-1]),iterations=f['iterations'],gap=f['gap'],seconds=time.time()-start,error='',second_start_objective_diff=second_diff,peak_worker_memory_mb=peak_memory_mb())
  except Exception as e:return dict(K=K,draw=index,attempt=attempt,seed=seed,valid=False,W_alpha=np.nan,iterations=0,gap=np.nan,seconds=time.time()-start,error=repr(e),second_start_objective_diff=np.nan)

def main(pilot):
 moments=np.load(OUT/'moments.npz');Q,W,N=[moments[x] for x in ['Q','W','N']]
 distribution=OUT/('pilot_distribution.csv' if pilot else 'bootstrap_distribution.csv');diagnostics_file=OUT/('pilot_diagnostics.csv' if pilot else 'bootstrap_diagnostics.csv')
 done=pd.read_csv(distribution).to_dict('records') if distribution.exists() else []
 logs=pd.read_csv(diagnostics_file).to_dict('records') if diagnostics_file.exists() else []
 target=50 if pilot else 1000
 if not pilot:
  assert json.loads((OUT/'pilot_validation.json').read_text())['passed']
 for K in ([5] if pilot else [5,6,4,8]):
  model=np.load(OUT/f'fit_K{K}_unrestricted.npz');G,F=model['G'],model['F']
  existing={int(r['draw']) for r in done if int(r['K'])==K}
  with parallel_config(backend='loky',n_jobs=(2 if pilot else 6),inner_max_num_threads=1):
   for a in range(0,target,10):
    pending=[i for i in range(a,min(target,a+10)) if i not in existing]
    if not pending:continue
    for attempt in range(3):
     batch=Parallel()(delayed(draw)(K,i,attempt,Q,W,N,G,F,pilot) for i in pending)
     logs.extend(batch)
     for r in batch:
      if r['valid']:done.append(r);existing.add(r['draw'])
     pd.DataFrame(logs).to_csv(diagnostics_file,index=False);pd.DataFrame(done).to_csv(distribution,index=False)
     pending=[r['draw'] for r in batch if not r['valid']]
     if not pending:break
    if pending:raise RuntimeError(f'K{K} failed after 3 bounded attempts: {pending}; inference stopped')
    failures=sum(not r['valid'] for r in logs if r['K']==K);attempts=sum(r['K']==K for r in logs)
    if attempts>=20 and failures/attempts>.1:raise RuntimeError(f'K{K} substantial failure rate; inference unreliable')
    print('PILOT' if pilot else 'FORMAL','K',K,'valid',len(existing),'/',target,'failures',failures,flush=True)
 if pilot:
  first=done[0];m=np.load(OUT/'fit_K5_unrestricted.npz');again=draw(5,int(first['draw']),int(first['attempt']),Q,W,N,m['G'],m['F'],True)
  assert again['valid'] and abs(again['W_alpha']-first['W_alpha'])<1e-12
  info=dict(passed=True,valid_draws=50,reproducibility_error=abs(again['W_alpha']-first['W_alpha']),mean_seconds=float(np.mean([x['seconds'] for x in done])),workers=2,nested_parallelism=False,seed=20261203,normalization='unnormalized source residual divided by target N',note='pilot p-values are not final inference')
  (OUT/'pilot_validation.json').write_text(json.dumps(info,indent=2),encoding='utf-8');print('PILOT GATE PASS',flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');args=ap.parse_args();main(args.pilot)
