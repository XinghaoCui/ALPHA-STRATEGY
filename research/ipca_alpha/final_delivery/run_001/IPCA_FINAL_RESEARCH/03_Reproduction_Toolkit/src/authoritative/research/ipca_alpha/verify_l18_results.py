"""Verify serialized models, complete checkpoints and deterministic replay."""
from l18_core import *
from bootstrap_l18_alpha import draw
import pandas as pd,json
from threadpoolctl import threadpool_limits

def main():
 b=pd.read_csv(OUT/'bootstrap_distribution.csv');test=pd.read_csv(OUT/'alpha_test_summary.csv');mom=np.load(OUT/'moments.npz');Q,W,N=[mom[k] for k in ['Q','W','N']];checks=[]
 assert len(b)==4000 and not b.duplicated(['K','draw']).any() and b.seed.nunique()==4000
 for K in [5,6,4,8]:
  for kind in ['restricted','unrestricted']:
   f=np.load(OUT/f'fit_K{K}_{kind}.npz');G,F=f['G'],f['F'];assert G.shape==(19,K+int(kind=='unrestricted')) and F.shape==(K,292)
   assert np.max(abs(G[:,:K].T@G[:,:K]-np.eye(K)))<1e-9
   if kind=='unrestricted':assert np.max(abs(G[:,:K].T@G[:,K]))<1e-9
  f=np.load(OUT/f'fit_K{K}_unrestricted.npz');row=b[(b.K==K)&(b.draw==0)].iloc[0]
  replay=draw(K,0,int(row.attempt),Q,W,N,f['G'],f['F'],False)
  assert replay['valid'] and abs(replay['W_alpha']-row.W_alpha)<1e-12
  v=b[b.K==K];assert len(v)==1000
  observed=float(f['G'][:,-1]@f['G'][:,-1]);p=(1+int((v.W_alpha>=observed).sum()))/1001
  assert abs(test[test.K==K].p_adjusted.iloc[0]-p)<1e-12
  checks.append(dict(K=K,replay_maxdiff=abs(replay['W_alpha']-row.W_alpha),valid_draws=len(v),p_adjusted=p,passed=True))
 (OUT/'final_verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(checks)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
