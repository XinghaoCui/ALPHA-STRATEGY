"""Audited wrapper: package moment ALS solves, fitted-value preserving identification."""
import numpy as np,time
from ipca import InstrumentedPCA
import ipca.ipca as pkg
from config import ROOT
OUT=ROOT/'results/independent_ipca_alpha/l18_alpha_test'
NAMES=['constant']+'size mom rev bm gp ag accr lev ep roe roa cfo_at ato pm capx_at issuance accr_bs rd_at'.split()
def identify(G,F,K):
 before=G[:,:K]@F+(G[:,K:] if G.shape[1]>K else 0)
 B,R=np.linalg.qr(G[:,:K]);F=R@F
 if G.shape[1]>K:
  a=G[:,K].copy();projection=B.T@a;F=F+projection[:,None];a=a-B@projection
 else:a=None
 eigen,U=np.linalg.eigh(F@F.T);U=U[:,np.argsort(eigen)[::-1]]
 B=B@U;F=U.T@F
 sign=np.where(F.mean(axis=1)<0,-1.,1.);B*=sign;F*=sign[:,None]
 G=np.column_stack([B,a]) if a is not None else B
 after=B@F+(a[:,None] if a is not None else 0)
 error=float(np.max(np.abs(before-after)))
 return G,F,error
def gamma_solve(F,Q,W,N,PSF):
 # Same package normal equations and package linear solver, vectorized assembly.
 L,T=Q.shape;H=np.vstack([F,PSF]) if PSF is not None else F;J=H.shape[0]
 outer=np.einsum('kt,lt->klt',H,H).reshape(J*J,T)
 den=((W*N).reshape(L*L,T)@outer.T).reshape(L,L,J,J).transpose(0,2,1,3).reshape(L*J,L*J)
 num=((Q*N)@H.T).reshape(L*J,1)
 return pkg._numba_solve(den,num).reshape(L,J)
class AuditedIPCA(InstrumentedPCA):
 def _ALS_fit_portfolio(self,G,Q,W,N,PSF=None,**kwargs):
  K=self.n_factors;L,T=Q.shape
  if PSF is None:F=np.column_stack([pkg._Ft_fit_portfolio(G,W[:,:,t],Q[:,t]) for t in range(T)])
  else:F=np.column_stack([pkg._Ft_fit_PSF_portfolio(G,W[:,:,t],Q[:,t],PSF[:,t],K,K+1) for t in range(T)])
  raw=gamma_solve(F,Q,W,N,PSF)
  new,F,err=identify(raw,F,K)
  self.steps=getattr(self,'steps',0)+1;self.ident_error=max(getattr(self,'ident_error',0.),err)
  return new,F

def fit(Q,W,N,K,intercept,seed=0,initial=None,tol=1e-8,max_iter=2000):
 m=AuditedIPCA(n_factors=K,intercept=intercept,alpha=0.,n_jobs=1,max_iter=max_iter,iter_tol=float(tol))
 m.n_factors_eff=K+int(intercept);m.PSFcase=intercept;m.metad={'T':Q.shape[1]};m.steps=0;m.ident_error=0.
 if initial is None:
  if seed==0:initial=np.linalg.svd(Q,full_matrices=False)[0][:,:m.n_factors_eff]
  else:initial=np.linalg.qr(np.random.default_rng(seed).normal(size=(Q.shape[0],m.n_factors_eff)))[0]
 psf=np.ones((1,Q.shape[1])) if intercept else None
 started=time.time()
 G,F=m._fit_ipca(Q=Q,W=W,val_obs=N,PSF=psf,Gamma=initial,quiet=True)
 # An additional ALS step independently measures the actual fixed-point gap.
 check,Fcheck=m._ALS_fit_portfolio(G,Q,W,N,PSF=psf)
 gap=float(np.max(np.abs(check-G)))
 if not intercept:gap=max(gap,float(np.max(np.abs(Fcheck-F))))
 return dict(G=G,F=F,iterations=m.steps-1,gap=gap,converged=bool(gap<=tol*2),seconds=time.time()-started,ident_error=m.ident_error)
def coefficients(fit):
 G,F=fit['G'],fit['F'];K=F.shape[0]
 return G[:,:K]@F+(G[:,K,None] if G.shape[1]>K else 0)
def sse(Q,W,N,C,yy=0.):return float(yy+np.sum(N*(-2*np.sum(C*Q,axis=0)+np.einsum('it,ijt,jt->t',C,W,C))))
def diagnostics(f):
 G,F=f['G'],f['F'];K=F.shape[0];M=F@F.T/F.shape[1]
 return dict(beta_orth_error=float(np.max(abs(G[:,:K].T@G[:,:K]-np.eye(K)))),alpha_orth_error=float(np.max(abs(G[:,:K].T@G[:,K]))) if G.shape[1]>K else 0.,factor_offdiag=float(np.max(abs(M-np.diag(np.diag(M))))),factor_ordered=bool(np.all(np.diff(np.diag(M))<=1e-10)),factor_means_positive=bool((F.mean(1)>=-1e-12).all()),ident_fitted_error=f['ident_error'],latent_count=K,fixed_count=int(G.shape[1]>K),fixed_factor_value=1.)
