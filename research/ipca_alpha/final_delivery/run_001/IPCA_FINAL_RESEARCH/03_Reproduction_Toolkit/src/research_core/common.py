"""Frozen inputs and common Phase 7.4–7.6 numerical contracts."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from config import ROOT
RES=ROOT/"results"
P72=RES/"portfolio_alpha_phase7_2_20261208/run_003"
P73=RES/"portfolio_alpha_phase7_3_20261208/run_002"
P62=RES/"portfolio_ipca_alpha/phase6_2_replay_20261208/run_002"
P71=RES/"portfolio_ipca_alpha/phase7_1_specification_20261208/run_002"
OLD=RES/"fiveleg_improvement_20261201"
OUT=RES/"independent_ipca_alpha/phase7_4_to_7_6_20261208"
MONTHS=pd.period_range("2015-02","2025-11",freq="M")
TRAIN=pd.period_range("2001-08","2015-01",freq="M")
LAGS=(4,6,12)
LEGS=["core","small","wq40Q","neissQ","ipca"]
COMP=[*LEGS,"shared"]
CORE=ROOT/"research/ipca_alpha"
# All executed numerical modules belong to this toolkit.

def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))

def save(p,x):
    with Path(p).open("x",encoding="utf8") as f:
        json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def verify(h):
    for p,d in h.items():
        if sha(p)!=d:
            raise RuntimeError(f"Frozen hash mismatch: {p}")

def initialize():
    assert Path.cwd().resolve()==ROOT and sys.dont_write_bytecode
    assert Path(sys.prefix).resolve()==ROOT/".venv_ipca"
    h=load(P73/"input_hashes.json")
    m=load(P73/"phase73_reproducibility_manifest.json")
    h.update({str(P73/p):x for p,x in m["outputs"].items()})
    h.update(m["scripts"])
    for p in [P73/"phase73_reproducibility_manifest.json",P73/"SHA256SUMS.txt",
              P62/"core_scaling_and_hedge.csv",P62/"05_daily_portfolio_ledger.parquet",
              P62/"08_ipca_holdings_mapping.parquet",P71/"net_session_mapping_diagnostic.parquet"]:
        h.setdefault(str(p),sha(p))
    verify(h)
    OUT.mkdir(exist_ok=True)
    for i in range(1,1000):
        d=OUT/f"run_{i:03}"
        try:
            d.mkdir()
            break
        except FileExistsError:
            continue
    for name in ("phase7_4","phase7_5","phase7_6","validation"):
        (d/name).mkdir()
    save(d/"frozen_inputs.json",h)
    print(d,flush=True)

def check_run(d):
    assert Path.cwd().resolve()==ROOT and sys.dont_write_bytecode and d.parent==OUT
    return load(d/"frozen_inputs.json")

def ledger():
    p=pd.read_csv(OLD/"p03_pb/p03_ledger_monthly.csv")
    p["month"]=pd.to_datetime(p.realized_month,format="mixed").dt.to_period("M")
    return p.set_index("month",verify_integrity=True).sort_index()

def frozen():
    f=pd.read_csv(P72/"ipca_factor_returns.csv").query("K==5").pivot(index="month",columns="factor",values="return_decimal")
    assert f.index.tolist()==MONTHS.astype(str).tolist()
    y=ledger().loc[MONTHS].excess_total.to_numpy()
    g=np.load(P72/"natural_month_K5_restricted_training_fit.npz",allow_pickle=False)["G"]
    return y,f.to_numpy(),g

def samples():
    spec=load(P72/"ipca_model_specification.json")
    manifest=load(P72/"input_manifest.json")
    names=spec["instruments"]
    f=pd.read_parquet(P72/"natural_month_label_audit.parquet",columns=["formation_date","permno","natural_excess","return_month_end"])
    f=f[f.natural_excess.notna()]
    a=pd.read_parquet(RES/"independent_ipca_alpha/phase2_5_missing_data/final_return_eligibility_20261204/M1_candidate_A.parquet",columns=["formation_date","permno",*names])
    f=f.merge(a,on=["formation_date","permno"],validate="one_to_one")
    f["m"]=f.return_month_end.dt.to_period("M")
    assert len(f)==783206
    return {m:(z[names].to_numpy(float),z.natural_excess.to_numpy(float),z.permno.to_numpy(int))
            for m,z in f.groupby("m")}

def moments(x):
    z,r,_=x
    return z.T@r/len(r),z.T@z/len(r),len(r),float(r@r)

def vector_data(s):
    mt=[moments(s[m]) for m in TRAIN]
    me=[moments(s[m]) for m in MONTHS]
    q,w,n,yy=zip(*mt)
    train=np.stack(q,axis=1),np.stack(w,axis=2),np.array(n,dtype=float),np.array(yy)
    q,w,_,_=zip(*me)
    return train,(np.stack(q),np.stack(w))

def factor(g,q,w):
    den=g.T@w@g
    rhs=(q@g)[...,None]
    return np.linalg.solve(den,rhs).squeeze(-1)

def ols(y,f):
    X=np.column_stack([np.ones(len(f)),f])
    Q,R=np.linalg.qr(X,mode="reduced")
    if np.linalg.matrix_rank(R)!=X.shape[1]:
        raise ValueError("Rank-deficient regression")
    b=np.linalg.solve(R,Q.T@y)
    u=y-X@b
    bread=np.linalg.solve(R,np.eye(X.shape[1]))
    return X,b,u,bread@bread.T

def hac_cross(X,U,inv,lag):
    # Each component's intercept is a linear functional of its score vector.
    S=(X@inv[:,0])[:,None]*U
    V=S.T@S
    for j in range(1,lag+1):
        a=S[j:].T@S[:-j]
        V+=(1-j/(lag+1))*(a+a.T)
    return V

def summary(y,f,tag,lags=LAGS):
    X,b,u,bread=ols(y,f)
    out=[]
    for lag in lags:
        se=float(np.sqrt(hac_cross(X,u[:,None],bread,lag)[0,0]))
        assert se>0 and np.isfinite(se)
        t=float(b[0]/se)
        lo,hi=b[0]+np.array([-1,1])*norm.ppf(.975)*se
        out.append(dict(component=tag,n=len(y),lag=lag,alpha=b[0],alpha_bp=1e4*b[0],annualized_alpha=12*b[0],
                        se=se,t=t,p=2*norm.sf(abs(t)),ci_low=lo,ci_high=hi,annual_ci_low=12*lo,annual_ci_high=12*hi,
                        r2=1-u@u/np.dot(y-y.mean(),y-y.mean()),residual_std=u.std(ddof=1),mean_contribution=y.mean(),
                        design_rank=X.shape[1],**{f"beta_F{i}":v for i,v in enumerate(b[1:],1)}))
    return out,b,u


if __name__=="__main__":
    initialize()


