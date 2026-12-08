from l18_core import *
import pandas as pd,json,hashlib,inspect
from threadpoolctl import threadpool_limits
EXPECTED='e2812b3e2caf56dbb9455df66740bc686a49f6e1fddef61bfb30a66fd68f5591'
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 assert (OUT/'synthetic_validation.json').exists()
 path=ROOT/'results/independent_ipca_alpha/phase2/l18_panel.parquet';assert hashlib.sha256(path.read_bytes()).hexdigest()==EXPECTED
 d=pd.read_parquet(path);assert len(d)==784100 and d.label_available.sum()==783228 and d.formation_date.nunique()==292
 d=d[d.label_available].sort_values(['formation_date','permno']).reset_index(drop=True)
 assert not d.duplicated(['formation_date','permno']).any()
 dates=pd.DatetimeIndex(sorted(d.formation_date.unique()));ti=dates.get_indexer(d.formation_date)
 X=d[NAMES].to_numpy(dtype=np.float64);y=d.excess_return.to_numpy(dtype=np.float64)
 assert np.isfinite(X).all() and np.isfinite(y).all() and (X[:,0]==1).all()
 N=np.bincount(ti).astype(float);L=len(NAMES);T=len(N);Q=np.empty((L,T));W=np.empty((L,L,T))
 ranks=[]
 for t in range(T):
  z=X[ti==t];r=y[ti==t];Q[:,t]=z.T@r/N[t];W[:,:,t]=z.T@z/N[t]
  ranks.append(dict(formation_date=dates[t],N=N[t],rank=np.linalg.matrix_rank(W[:,:,t]),condition=np.linalg.cond(W[:,:,t])))
 np.savez_compressed(OUT/'moments.npz',Q=Q,W=W,N=N,yy=y@y,dates=dates.to_numpy())
 pd.DataFrame(ranks).to_csv(OUT/'moment_diagnostics.csv',index=False)
 pd.DataFrame([dict(K=k,formation_date=date,fixed_factor=1.0) for k in [5,6,4,8] for date in dates]).to_csv(OUT/'fixed_factors.csv',index=False)
 spec=dict(instruments=NAMES,K_order=[5,6,4,8],primary=5,alpha_regularization=0.,tol=1e-8,max_iter=2000,bootstrap_valid_draws=1000,pilot_draws=50,master_seed=20261203,bootstrap='unnormalized whole-date residual vectors; target normalized perturbation D_source*N_source/N_target * t5*sqrt(3/5)',observations=len(d),months=T,panel_sha256=EXPECTED,scope='in-sample native strategy zscore L18+constant; not strict KPS replication',estimator='installed package _fit_ipca loop and raw Ft/Gamma solves; corrected identification wrapper')
 spec.update({'objective': 'sum_stock_month (r_excess - Z Gamma F)^2; moment equations weighted by N_t', 'float_dtype': 'float64', 'constant_instrument': 'explicit column equal to 1; not standardized', 'unrestricted_fixed_factor': 'separate row of ones, K latent + 1 fixed; n_factors remains K', 'restricted_Gamma_shape': '19 x K', 'unrestricted_Gamma_shape': '19 x (K+1)', 'Gamma_alpha_shape': '19 x 1', 'observed_starts': [0, 101, 202], 'bootstrap_starts': 2, 'formal_workers': 6, 'worker_blas_threads': 1, 'checkpoint_batch': 10, 'retry_policy': 'max3 attempts; deterministic new attempt seed/resample; stop if failed-attempt rate exceeds10% after20 attempts', 'formation_start': '2001-07-31', 'formation_end': '2025-10-31', 'final_realization': '2025-12-01', 'missing_labels_excluded': 872, 'transform_recomputed_after_label_filter': False})
 (OUT/'model_specification.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')
 convergence=[];ids=[];summary=[];ga=[];gb=[];lf=[];econ=[];alpha_month=[]
 for K in [5,6,4,8]:
  fits={}
  for kind,intercept in [('restricted',False),('unrestricted',True)]:
   filename=OUT/f'fit_K{K}_{kind}.npz'
   candidates=[]
   for seed in [0,101,202]:
    initial=np.column_stack([fits['restricted']['G'],np.zeros(L)]) if intercept and seed==0 else None
    f=fit(Q,W,N,K,intercept,seed=seed,initial=initial)
    C=coefficients(f);objective=sse(Q,W,N,C,float(y@y));dg=diagnostics(f)
    convergence.append(dict(K=K,model=kind,start=seed,iterations=f['iterations'],gap=f['gap'],converged=f['converged'],seconds=f['seconds'],SSE=objective))
    pd.DataFrame(convergence).to_csv(OUT/'convergence_diagnostics.csv',index=False)
    print(K,kind,seed,'iter',f['iterations'],'gap',f['gap'],'SSE',objective,flush=True)
    if f['converged']:candidates.append((objective,f))
   if not candidates:raise RuntimeError(f'No converged start: {K} {kind}; bootstrap prohibited')
   objective,f=min(candidates,key=lambda a:a[0]);fits[kind]=f
   G,F=f['G'],f['F'];C=coefficients(f);P=G[:,:K]@np.repeat(F.mean(1)[:,None],T,axis=1)+(G[:,K,None] if intercept else 0)
   direct=0.;pred_direct=0.;predictions=np.empty(len(d));alphas=np.empty(len(d))
   for t in range(T):
    mask=ti==t;direct+=np.sum((y[mask]-X[mask]@C[:,t])**2);pred_direct+=np.sum((y[mask]-X[mask]@P[:,t])**2)
    alphas[mask]=X[mask]@G[:,K] if intercept else 0
   assert abs(direct-objective)<1e-8
   managed_fit=np.einsum('ijt,jt->it',W,C);managed_pred=np.einsum('ijt,jt->it',W,P)
   row=dict(K=K,model=kind,n=len(d),months=T,stock_Total_R2=1-direct/(y@y),stock_Predictive_R2=1-pred_direct/(y@y),managed_Total_R2=1-np.sum((Q-managed_fit)**2)/np.sum(Q**2),managed_Predictive_R2=1-np.sum((Q-managed_pred)**2)/np.sum(Q**2),SSE=direct,normalized_objective_error=abs(direct-objective),W_alpha=float(G[:,K]@G[:,K]) if intercept else 0.)
   summary.append(row);ids.append(dict(K=K,model=kind,**diagnostics(f)))
   np.savez_compressed(filename,G=G,F=F,SSE=direct,iterations=f['iterations'],gap=f['gap'])
   for j,nm in enumerate(NAMES):
    if intercept:ga.append(dict(K=K,characteristic=nm,coefficient=G[j,K]))
    for k in range(K):gb.append(dict(K=K,model=kind,characteristic=nm,factor=k+1,coefficient=G[j,k]))
   for t,date in enumerate(dates):
    for k in range(K):lf.append(dict(K=K,model=kind,formation_date=date,factor=k+1,value=F[k,t]))
    if intercept:
     a=alphas[ti==t];alpha_month.append(dict(K=K,formation_date=date,mean=a.mean(),mean_abs=np.abs(a).mean(),rms=np.sqrt(np.mean(a*a)),std=a.std(ddof=1),q05=np.quantile(a,.05),q50=np.quantile(a,.5),q95=np.quantile(a,.95)))
   if intercept:
    econ.append(dict(K=K,mean=alphas.mean(),mean_abs=np.abs(alphas).mean(),rms=np.sqrt(np.mean(alphas**2)),std=alphas.std(ddof=1),q01=np.quantile(alphas,.01),q05=np.quantile(alphas,.05),median=np.quantile(alphas,.5),q95=np.quantile(alphas,.95),q99=np.quantile(alphas,.99)))
  assert sse(Q,W,N,coefficients(fits['unrestricted']))<=sse(Q,W,N,coefficients(fits['restricted']))+1e-8
  for filename,rows in [('model_fit_summary.csv',summary),('identification_diagnostics.csv',ids),('gamma_alpha.csv',ga),('gamma_beta.csv',gb),('latent_factors.csv',lf),('alpha_economic_magnitude.csv',econ),('alpha_monthly.csv',alpha_month)]:pd.DataFrame(rows).to_csv(OUT/filename,index=False)
 print('ALL MODELS SAVED',flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
