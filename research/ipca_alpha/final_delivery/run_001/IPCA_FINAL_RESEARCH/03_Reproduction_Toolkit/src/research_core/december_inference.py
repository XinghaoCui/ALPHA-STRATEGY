"""Recompute 131-month K5 inference using the identical 162-month training draws."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from threadpoolctl import threadpool_limits
from exclusion import OUT, stats
from common import OUT as HIST_OUT, frozen, ledger, load, P72, ols, hac_cross
from bootstrap import index

def main():
    y,_,_=frozen()
    y=np.r_[y,ledger().loc[pd.Period("2025-12"),"excess_total"]]
    instruments=load(P72/"ipca_model_specification.json")["instruments"]
    z=pd.read_parquet(OUT/"NOVEMBER_2025_FORMATION_SNAPSHOT.parquet")
    labels=pd.read_parquet(OUT/"december_2025_extension/natural_month_label_audit.parquet").dropna(subset=["natural_excess"])
    x=z.merge(labels,on=["permno","formation_date"],validate="one_to_one")
    z=x[instruments].to_numpy()
    r=x.natural_excess.to_numpy()
    point=pd.read_csv(OUT/"DECEMBER_2025_HISTORY_EXTENSION.csv").query("K==5").iloc[0]
    rows=[]
    for L in (6,12,24):
        for file in sorted((Path(os.environ["IPCA_REFIT_BOOTSTRAP"])/f"checkpoints/L{L}").glob("*.npz")):
            with np.load(file,allow_pickle=False) as d:
                for j,(g,f,ti) in enumerate(zip(d["G"],d["F"],d["train"])):
                    i=int(file.stem)+j
                    entropy, train, _=index(L,i)
                    np.testing.assert_array_equal(train,ti)
                    rng=np.random.default_rng(np.random.SeedSequence([*entropy,131]))
                    ix=((rng.integers(131,size=(131+L-1)//L)[:,None]+np.arange(L))%131).ravel()[:131]
                    b=z@g
                    fc=np.linalg.lstsq(b,r,rcond=None)[0]
                    fa=np.vstack([f,fc])
                    design,beta,u,inv=ols(y[ix],fa[ix])
                    se=float(np.sqrt(hac_cross(design,u[:,None],inv,4)[0,0]))
                    rows.append(dict(L=L,i=i,alpha=beta[0],se=se,december_factor_rank=np.linalg.matrix_rank(b),
                                     december_factor_condition=np.linalg.cond(b)))
        print("December bootstrap block",L,flush=True)
    a=pd.DataFrame(rows)
    assert len(a)==6000 and a.december_factor_rank.eq(5).all()
    a.to_csv(OUT/"DECEMBER_BOOTSTRAP_DRAWS.csv",index=False)
    r=[]
    for L,b in a.groupby("L"):
        delta=b.alpha-point.alpha
        t=delta/b.se
        lo,hi=np.quantile(b.alpha,[.025,.975])
        tlo,thi=np.quantile(t,[.025,.975])
        r.append(dict(L=L,draws=len(b),alpha_bp=point.alpha_bp,p=(1+(delta.abs()>=abs(point.alpha)).sum())/(len(b)+1),
                      p_studentized=(1+(t.abs()>=abs(point.t)).sum())/(len(b)+1),percentile_low_bp=lo*1e4,
                      percentile_high_bp=hi*1e4,basic_low_bp=(2*point.alpha-hi)*1e4,basic_high_bp=(2*point.alpha-lo)*1e4,
                      studentized_low_bp=(point.alpha-thi*point.se)*1e4,studentized_high_bp=(point.alpha-tlo*point.se)*1e4))
    pd.DataFrame(r).to_csv(OUT/"DECEMBER_BOOTSTRAP_INFERENCE.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

