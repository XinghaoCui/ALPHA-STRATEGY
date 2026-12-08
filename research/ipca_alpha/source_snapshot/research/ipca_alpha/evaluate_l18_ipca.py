"""Independent stock-level audit of saved estimates; no fitting or bootstrap."""
from l18_core import *
import pandas as pd,json
from threadpoolctl import threadpool_limits

def main():
 d=pd.read_parquet(ROOT/'results/independent_ipca_alpha/phase2/l18_panel.parquet');d=d[d.label_available].sort_values(['formation_date','permno'])
 X=d[NAMES].to_numpy(dtype=float);y=d.excess_return.to_numpy(dtype=float);dates=pd.DatetimeIndex(sorted(d.formation_date.unique()));t=dates.get_indexer(d.formation_date)
 original=pd.read_csv(OUT/'model_fit_summary.csv');audits=[]
 for K in [5,6,4,8]:
  for kind in ['restricted','unrestricted']:
   f=np.load(OUT/f'fit_K{K}_{kind}.npz');G,F=f['G'],f['F'];a=G[:,K] if kind=='unrestricted' else np.zeros(len(NAMES))
   prediction=np.sum((X@G[:,:K])*F[:,t].T,axis=1)+X@a
   predicted=X@(G[:,:K]@F.mean(1)+a)
   direct=float(np.sum((y-prediction)**2));r2=1-direct/np.sum(y*y);pr2=1-np.sum((y-predicted)**2)/np.sum(y*y)
   ref=original[(original.K==K)&(original.model==kind)].iloc[0]
   assert abs(direct-ref.SSE)<1e-7 and abs(r2-ref.stock_Total_R2)<1e-10 and abs(pr2-ref.stock_Predictive_R2)<1e-10
   audits.append(dict(K=K,model=kind,direct_sse=direct,sse_difference=direct-ref.SSE,total_r2=r2,predictive_r2=pr2,observations=len(y),same_sample=True))
 pd.DataFrame(audits).to_csv(OUT/'independent_evaluation_audit.csv',index=False)
 print('INDEPENDENT MODEL EVALUATION PASS')
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
