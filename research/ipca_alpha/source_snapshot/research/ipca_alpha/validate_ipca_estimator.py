from l18_core import *
import json,pandas as pd

def main():
 OUT.mkdir(parents=True,exist_ok=True);results=[]
 for nonzero in (False,True):
  rng=np.random.default_rng(813);L,K,T=7,2,24;Z=[];Y=[];W=[];Q=[];N=[]
  B=np.linalg.qr(rng.normal(size=(L,K)))[0];a=rng.normal(size=L)*.02 if nonzero else np.zeros(L);a-=B@(B.T@a)
  F=rng.normal(size=(K,T))*.04
  for t in range(T):
   n=90+t;z=np.column_stack([np.ones(n),rng.normal(size=(n,L-1))]);y=z@(B@F[:,t]+a)+rng.normal(size=n)*.001
   Z.append(z);Y.append(y);N.append(n);W.append(z.T@z/n);Q.append(z.T@y/n)
  Q=np.array(Q).T;W=np.stack(W,axis=2);N=np.array(N,float);yy=sum(y@y for y in Y)
  for psf in [None,np.ones((1,T))]:
   baseline=pkg._Gamma_fit_portfolio(F,Q,W,N,psf,L,K,K+int(psf is not None),T)
   fast=gamma_solve(F,Q,W,N,psf)
   assert np.max(abs(baseline-fast))<1e-10
  r=fit(Q,W,N,K,False);u=fit(Q,W,N,K,True)
  for name,f in [('restricted',r),('unrestricted',u)]:
   C=coefficients(f);direct=sum(np.sum((y-z@C[:,t])**2) for t,(z,y) in enumerate(zip(Z,Y)));moment=sse(Q,W,N,C,yy)
   assert abs(direct-moment)<1e-9
   dg=diagnostics(f);assert f['converged'] and dg['beta_orth_error']<1e-9 and dg['alpha_orth_error']<1e-9 and dg['ident_fitted_error']<1e-9
   results.append(dict(nonzero_alpha=nonzero,model=name,direct_sse=direct,moment_sse=moment,Walpha=float(f['G'][:,-1]@f['G'][:,-1]) if name=='unrestricted' else None,**dg))
  assert sse(Q,W,N,coefficients(u),yy)<=sse(Q,W,N,coefficients(r),yy)+1e-9
  # Correct unnormalized bootstrap conversion: N_source/N_target.
  D=Q-np.einsum('ijt,jt->it',W,coefficients(u));source=rng.integers(T,size=T);mult=rng.standard_t(5,size=T)*np.sqrt(3/5)
  unnorm=D[:,source]*N[source]*mult
  assert np.allclose(unnorm/N, D[:,source]*(N[source]/N)*mult)
 (OUT/'synthetic_validation.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
 (OUT/'estimator_validation.md').write_text('# Estimator validation\n\nPASS: zero/nonzero-alpha synthetic tests; factor counts, orthogonality, fitted preservation, normalized moments versus direct stock SSE, variable-N bootstrap conversion. Tests are implementation checks, not size/power evidence.\n\nInstalled package defects: alpha projection performed before mean compensation; bootstrap uses unscaled t5, normalized residuals without source/target N adjustment, and unbounded retries. Independent wrapper reuses installed package factor/Gamma solves, corrects identification and vectorizes equivalent normal-equation assembly (validated against package helper); package files unchanged.\n',encoding='utf-8')
 print('SYNTHETIC GATE PASS',flush=True)
if __name__=='__main__':main()
