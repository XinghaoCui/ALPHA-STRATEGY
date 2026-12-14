"""Rebuild the additional bootstrap directly from sampled month indices."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

D=Path(__file__).resolve().parent/"out"
T=1e-12
BASE="mih_12_15"


def stats(r,rf):
    e=r-rf
    sh=e.mean(axis=-1)/e.std(axis=-1,ddof=1)*np.sqrt(12.)
    c=np.expm1(np.log1p(r).mean(axis=-1)*12)
    return np.stack([sh,c],axis=-1)


def verify():
    load=lambda name:pd.read_csv(D/name,float_precision="round_trip",low_memory=False)
    table=load("evidence.csv")
    rows=load("monthly.csv")
    worst=0.
    total=0
    for mode in ("core","fixed","adaptive","stress"):
        for p in (["V0"] if mode=="core" else ["V0","V10"]):
            tab=rows[rows["mode"]==mode]
            wide=tab.pivot(index="month",columns="spec",values=p.lower())
            cash=tab[tab.spec==BASE].set_index("month").rf
            byspec={s:j for j,s in enumerate(wide.columns)}
            groups=["m","i","h","mi","mh","ih","mih"]
            contrasts={}
            for k in "mih":
                others=[s for s in groups if k not in s]
                for label,bases in [("third",others[-1:]),("all",others)]:
                    pairs=[]
                    for s in bases:
                        composite=next(g for g in groups if set(g)==set(s+k))
                        for r in ["flat"]+[str(i)+"_"+str(j) for i in [8,10,12,15] for j in [0,10,15,20]]:
                            pairs.append((byspec[composite+"_"+r],byspec[s+"_"+r]))
                    contrasts["add_"+k+"_"+label]=pairs
            for suffix in ["flat","12_0","12_10","12_20","8_15","10_15","15_15"]:
                contrasts["12_15_minus_"+suffix]=[(byspec[g+"_12_15"],byspec[g+"_"+suffix]) for g in groups]
            for name in byspec:
                if name!=BASE:
                    contrasts[name]=[(byspec[name],byspec[BASE])]
            windows=dict(full=("2015-02","2025-11"))
            if mode=="core":
                windows.update(train=("2005-01","2009-12"),validation=("2010-01","2014-12"))
            for period,(left,right) in windows.items():
                data=wide.loc[left:right]
                years=pd.PeriodIndex(data.index,freq="M").year
                n=len(data)
                r=data.to_numpy().T
                rf=cash.loc[data.index].to_numpy()
                def sample(idx):
                    return stats(r[:,idx],rf[idx])
                obs=sample(np.arange(n))
                omit=np.stack([sample(years!=y) for y in years.unique()],axis=1)
                for b in [6,12,18]:
                    ref=table[(table["mode"]==mode)&(table.portfolio==p)&
                          (table.period==period)&(table.block==b)].set_index("label")
                    if not ref.index.is_unique or set(ref.index)!=set(contrasts):
                        raise ValueError("contrast set")
                    starts=np.random.default_rng(20261214).integers(n,size=(5000,-(-n//b)))
                    ix=np.hstack([(col[:,None]+np.arange(b))%n for col in starts.T])[:,:n]
                    boot=np.concatenate([sample(j) for j in np.array_split(ix,50)],axis=1)
                    for name,pairs in contrasts.items():
                        a,v=map(list,zip(*pairs))
                        point=(obs[a]-obs[v]).mean(axis=0)
                        dx,dy=(boot[a]-boot[v]).mean(axis=0).T
                        dl=(omit[a]-omit[v]).mean(axis=0)[:,0]
                        gl=(omit[a]-omit[v]).mean(axis=0)[:,1]
                        expected=dict(months=n,n_pairs=len(a),ds=point[0],dc=point[1],
                            loo_positive=sum(dl>T),loo_low=min(dl),loo_high=max(dl),loo_count=len(dl),
                            loo_cagr_positive=sum(gl>T),loo_cagr_low=min(gl),loo_cagr_high=max(gl),
                            sh_win=(dx>T).mean(),sh_tie=(abs(dx)<=T).mean(),cagr_win=(dy>T).mean(),
                            cagr_tie=(abs(dy)<=T).mean(),both_win=((dx>T)&(dy>T)).mean())
                        for col,z in (("ds",dx),("dc",dy)):
                            for tag,x in zip(("lo","med","hi"),np.percentile(z,[2.5,50,97.5])):
                                expected[col+"_"+tag]=x
                        err=np.abs(ref.loc[name,list(expected)].to_numpy(float)-list(expected.values()))
                        if not np.isfinite(err).all() or err.max()>1e-10:
                            raise ValueError((mode,p,period,b,name,list(expected)[err.argmax()],err.max()))
                        worst=max(worst,float(err.max()))
                        total+=1
    if total!=len(table):
        raise ValueError("excess rows")
    return dict(status="PASS",n=total,max_error=worst,
        sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
            [D/"evidence.csv",D.parent/"evidence.py",D.parent/"SUPPLEMENT.md",Path(__file__)]})


if __name__=="__main__":
    result=verify()
    (D/"audit_evidence.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)
