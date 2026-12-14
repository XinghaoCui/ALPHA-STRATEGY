"""Descriptive paired sensitivity. Input = verified saved months. No winner or rank."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from design import BASE, TEST, TRAIN, GROUPS, digest, require

OUT=Path(__file__).resolve().parent/"out"
TOL=1e-12


def contrasts(names):
    """Fixed contrast matrix. All paired columns enter each common bootstrap draw."""
    definitions={}
    risks=[f"{t}_{c}" for t in (8,10,12,15) for c in (10,15,20,0)]+["flat"]
    for s in "mih":
        pairs=[(g,g.replace(s,"")) for g in GROUPS if s in g and len(g)>1]
        for tag,par in (("all",pairs),("third",pairs[:1])):
            definitions["add_"+s+"_"+tag]=[(a+"_"+r,b+"_"+r) for a,b in par for r in risks]
    for r in ["flat","8_15","10_15","15_15","12_10","12_20","12_0"]:
        definitions["12_15_minus_"+r]=[(g+"_12_15",g+"_"+r) for g in GROUPS]
    weights=np.zeros((len(names),len(definitions)))
    counts=[]
    for j,items in enumerate(definitions.values()):
        counts.append(len(items))
        for k,l in items:
            weights[names.get_loc(k),j]+=1/len(items)
            weights[names.get_loc(l),j]-=1/len(items)
    require(counts==[51,17]*3+[7]*7 and np.allclose(weights.sum(0),0.),"fixed contrasts")
    return list(definitions),np.array(counts),weights


def samples(n,length):
    starts=np.random.default_rng(20261214).integers(0,n,(5000,(n+length-1)//length))
    idx=((starts[:,:,None]+np.arange(length))%n).reshape(5000,-1)[:,:n]
    counts=np.zeros((5000,n))
    np.add.at(counts,(np.arange(5000)[:,None],idx),1.)
    return counts


def analyze(mode,period,portfolio,z,names):
    p=z.pivot(index="month",columns="spec",values=portfolio.lower()).loc[:,names]
    rf=z.loc[z.spec==BASE].set_index("month").rf.loc[p.index]
    r=p.to_numpy()
    e=r-rf.to_numpy()[:,None]
    logs=np.log1p(r)
    n=len(e)
    ref=names.get_loc(BASE)
    labels,counts,matrix=contrasts(names)
    def stats(weights):
        size=weights.sum(axis=1,keepdims=True)
        totals=weights@e
        sd=np.sqrt((weights@(e**2)-totals**2/size)/(size-1))
        require(np.isfinite(sd).all() and sd.min()>0,"variance")
        sr=np.sqrt(12)*totals/size/sd
        cagr=np.expm1(12/size*(weights@logs))
        return sr-sr[:,[ref]],cagr-cagr[:,[ref]]
    def combine(delta):
        return np.column_stack([delta,delta@matrix])
    years=np.array([int(x[:4]) for x in p.index])
    leave=(years[None,:]!=np.unique(years)[:,None]).astype(float)
    s,c=stats(np.vstack([np.ones(n),leave]))
    ds,dc=combine(s),combine(c)
    out=[]
    for length in (12,6,18):
        bs,bc=stats(samples(n,length))
        x,y=combine(bs),combine(bc)
        q=np.quantile(x,[.025,.5,.975],axis=0)
        g=np.quantile(y,[.025,.5,.975],axis=0)
        df=pd.DataFrame(dict(mode=mode,period=period,portfolio=portfolio,months=n,block=length,
            label=list(names)+labels,kind=["vs_base"]*len(names)+["mean_pair"]*len(labels),
            n_pairs=np.r_[np.ones(len(names),int),counts],ds=ds[0],dc=dc[0],
            ds_lo=q[0],ds_med=q[1],ds_hi=q[2],dc_lo=g[0],dc_med=g[1],dc_hi=g[2],
            sh_win=(x>TOL).mean(axis=0),sh_tie=(abs(x)<=TOL).mean(axis=0),
            cagr_win=(y>TOL).mean(axis=0),cagr_tie=(abs(y)<=TOL).mean(axis=0),
            both_win=((x>TOL)&(y>TOL)).mean(axis=0),
            loo_count=len(leave),loo_positive=(ds[1:]>TOL).sum(axis=0),
            loo_low=ds[1:].min(axis=0),loo_high=ds[1:].max(axis=0),
            loo_cagr_positive=(dc[1:]>TOL).sum(axis=0),
            loo_cagr_low=dc[1:].min(axis=0),loo_cagr_high=dc[1:].max(axis=0)))
        out.append(df[df.label!=BASE])
    return pd.concat(out,ignore_index=True)


def main():
    manifest=json.loads((OUT/"manifest.json").read_text(encoding="utf8"))
    for file in ("monthly.csv","pairs.csv","registry.csv"):
        require(manifest["outputs"][file]==digest(OUT/file),file)
    require(all(json.loads((OUT/f).read_text(encoding="utf8"))["status"]=="PASS" for f in
                ("audit.json","audit_extra.json")),"unaudited source")
    read=lambda name:pd.read_csv(OUT/(name+".csv"),float_precision="round_trip",low_memory=False)
    months=read("monthly")
    reg=read("registry")
    pieces=[]
    for mode in ("core","fixed","adaptive","stress"):
        names=pd.Index(reg.spec if mode in ("fixed","stress") else reg.spec[reg.spec!="cash"])
        windows={"full":TEST}
        if mode=="core":
            windows={"train":TRAIN,"validation":pd.period_range("2010-01","2014-12",freq="M").astype(str),**windows}
        for period,calendar in windows.items():
            rows=months[(months["mode"]==mode)&months.month.isin(calendar)]
            require(set(rows.month)==set(calendar) and len(rows)==len(names)*len(calendar),"period")
            for portfolio in (("V0",) if mode=="core" else ("V0","V10")):
                pieces.append(analyze(mode,period,portfolio,rows,names))
    result=pd.concat(pieces,ignore_index=True)
    require(np.isfinite(result.select_dtypes("number")).all().all(),"nonfinite result")
    key=["mode","period","portfolio","label"]
    require(not result.duplicated(key+["block"]).any(),"duplicate path")
    saved=read("pairs").rename(columns={"spec":"label"}).set_index(key).sort_index()
    comp=result.query("period=='full' and block==12 and kind=='vs_base'").set_index(key).sort_index()
    require(comp.index.equals(saved.index),"paired scope")
    fields=["ds","dc","ds_lo","ds_hi","dc_lo","dc_hi"]
    gap=float(abs(comp[fields]-saved[fields]).max().max())
    require(gap<1e-10,"existing bootstrap mismatch")
    result.to_csv(OUT/"evidence.csv",index=False)
    print("Paired distributions",len(result),"max gap",gap)


if __name__=="__main__":
    main()
