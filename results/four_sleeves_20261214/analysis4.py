"""已登记的配对、风险与机制统计，先固化选择再使用。"""
import json
import math
import itertools
import numpy as np
import pandas as pd
import metrics
import run as ab
from design import TEST,TRAIN,require,digest
from universe import KEYS,BRIDGE


def selection_audit(out):
    lock=json.loads((out/"lock.json").read_text(encoding="utf8"))
    require(lock["through"]=="2009-12" and all(digest(out/f)==h for f,h in lock["files"].items()),"训练锁")
    a=pd.read_csv(out/"training.csv",float_precision="round_trip")
    b=pd.read_csv(out/"monthly.csv",float_precision="round_trip")
    reg=pd.read_csv(out/"registry.csv")
    candidates=reg.loc[reg.selectable,["leg","spec"]]
    require(len(candidates)==23 and len(a)==60*len(candidates),"候选数")
    for leg,rows in candidates.groupby("leg"):
        scores={}
        for name in rows.spec:
            m=a.loc[(a.leg==leg)&(a.spec==name)]
            n=b.loc[(b.leg==leg)&(b.spec==name)&b["mode"].eq("solo")&b.month.isin(TRAIN)]
            require(list(m.month)==list(n.month)==list(TRAIN),"选择混入后段")
            np.testing.assert_allclose(m.v0,n.v0,rtol=0,atol=1e-10)
            x=m.v0-m.rf
            scores[name]=x.mean()/x.std()*np.sqrt(12.)
        best=next(k for k,s in scores.items() if s>=max(scores.values())-1e-12)
        require(best==lock["chosen"][leg],"独立选择复核")
    for mode in ("fixed","clean","adaptive","stress","solo"):
        keys=reg.loc[(reg.leg!="joint")&~reg.spec.isin(["half","cash"])] if mode=="solo" else reg
        counts=b.loc[b["mode"]==mode].groupby(["leg","spec"]).size()
        require(set(counts.index)==set(zip(keys.leg,keys.spec)) and counts.eq(251 if mode=="solo" else 130).all(),"缺少规格")
    old=ab.REF
    ref=pd.read_csv(old,float_precision="round_trip")
    ref=ref.loc[ref.variant=="replace_small_ibes6"].sort_values("formation_date")
    x=b.loc[b["mode"].eq("fixed") & b.leg.eq("joint") & b.spec.eq("all15")]
    np.testing.assert_allclose(x.v0,ref.net,atol=1e-10,rtol=0)


def decay(c,score,key,dates):
    # 信号分十组，在下一收盘等权建仓，分月追踪原始买入并持有资产；
    # 每组固定一元分母，无再平衡；不能把这些毛收益当作账本净收益。
    for t in dates:
        j=c.dates.get_loc(t)
        s=score.loc[t].where(c.d.univ.loc[t]).dropna()
        bucket=pd.qcut(s.rank(method="first"),10,labels=False)
        ix=c.cols.get_indexer(s.index)
        start=c.valid[j][ix].astype(float)
        value=start.copy()
        for h in range(1,7):
            i=j+h-1
            if i>=len(c.dates) or c.dates[i]>dates[-1]:
                break
            gain=value*c.gain[i][ix]
            value*=c.drift[i][ix]
            for g in range(10):
                k=bucket.to_numpy()==g
                yield dict(spec=key,formation_date=t,age=h,bucket=g+1,n=int(k.sum()),
                           observed=start[k].mean(),increment=gain[k].mean())


def draws(n,block):
    starts=np.random.default_rng(20261214).integers(n,size=(5000,math.ceil(n/block)))
    idx=((starts[:,:,None]+np.arange(block))%n).reshape(5000,-1)[:,:n]
    return np.bincount((idx+n*np.arange(5000)[:,None]).ravel(),minlength=n*5000).reshape(5000,n)


def bootstrap(r,rf,months,block):
    years=pd.PeriodIndex(months,freq="M").year.to_numpy()
    keep=years!=np.unique(years)[:,None]
    w=np.vstack([np.ones(len(months)),keep,draws(len(months),block)])
    n=w.sum(axis=1,keepdims=True)
    e=r-rf
    mean=(w@e.T)/n
    sd=np.sqrt(((w@(e**2).T)-n*mean**2)/(n-1))
    require(np.isfinite(sd).all() and sd.min()>0,"区块退化")
    return mean*np.sqrt(12)/sd,np.expm1(12/n*(w@np.log1p(r).T)),len(keep)


def pairs(leg,mode,pf,period,ids,stats,block,deletions,months):
    sr,cagr,y=stats
    edges=[(x,ids[0]) for x in ids[1:]]
    if leg=="wq40Q":
        edges+=[(x,"pit") for x in ids if x not in ("pit","legacy")]
        edges+=[("original","raw"),("original_full","pit_full"),("original_monthly","pit_monthly"),
                ("relative","original"),("level","original"),("weighted","original"),
                ("hrank","raw"),("vrank","raw"),("hrank_w","original"),("vrank_w","original")]
        edges+=[(x+"_monthly",x) for x in BRIDGE]
    if leg=="ibes":
        edges+=[("near_pair","old_pair"),("front","back")]
    for a,b in dict.fromkeys(edges):
        ia,ib=ids.get_loc(a),ids.get_loc(b)
        ds=sr[:,ia]-sr[:,ib]
        dc=cagr[:,ia]-cagr[:,ib]
        if block==12:
            for j,year in enumerate(pd.PeriodIndex(months,freq="M").year.unique(),1):
                deletions.append(dict(leg=leg,mode=mode,portfolio=pf,period=period,spec=a,ref=b,
                                      year=int(year),ds=ds[j],dc=dc[j]))
        bs,bc=ds[1+y:],dc[1+y:]
        p=(1+(abs(bs-ds[0])>=abs(ds[0])-1e-12).sum())/5001
        sl,su=np.quantile(bs,[.025,.975])
        cl,cu=np.quantile(bc,[.025,.975])
        yield dict(leg=leg,mode=mode,portfolio=pf,period=period,block=block,spec=a,ref=b,
            ds=ds[0],dc=dc[0],ds_lo=sl,ds_hi=su,dc_lo=cl,dc_hi=cu,
            sh_win=(bs>1e-12).mean(),cagr_win=(bc>1e-12).mean(),
            both_win=((bs>1e-12)&(bc>1e-12)).mean(),loo_count=y,
            loo_positive=int((ds[1:1+y]>1e-12).sum()),p=p if abs(ds[0])>=1e-12 else 1.)


def interactions(stats,ids):
    sr,cg,n=stats
    rows=[]
    for metric,arr in (("sharpe",sr),("cagr",cg)):
        def get(mask):
            return arr[:,ids.get_loc("all"+str(mask))]
        def collect(effect,label,x):
            q=x[n+1:]
            rows.append(dict(metric=metric,kind=effect,leg=label,delta=x[0],
                lo=np.quantile(q,.025),hi=np.quantile(q,.975),positive=(q>1e-12).mean()))
        total=np.zeros(len(arr))
        for i,name in enumerate(KEYS):
            avg=np.zeros(len(arr))
            for mask in range(16):
                if mask&(1<<i):
                    continue
                avg+=(get(mask|(1<<i))-get(mask))/(4*math.comb(3,mask.bit_count()))
            collect("shapley",name,avg)
            total+=avg
        require(np.max(abs(total-get(15)+get(0)))<1e-10,"边际和")
        for i,j in itertools.combinations(range(4),2):
            x,y=1<<i,1<<j
            collect("both_given_rest",list(KEYS)[i]+"+"+list(KEYS)[j],
                    get(15)-get(15-x)-get(15-y)+get(15-x-y))
    return rows


def analyze(full,out,ref):
    deletions=[]
    tabs,comparisons,annual,states=[],[],[],[]
    for (leg,mode),part in full.groupby(["leg","mode"],sort=False):
        base=ref[leg] if mode!="solo" else KEYS[leg]
        names=pd.Index([base]+[x for x in part.spec.unique() if x!=base])
        alias=pd.Index([metrics.BASE,*names[1:]])
        months=metrics.CORE if mode=="solo" else TEST
        f=part.set_index(["spec","month"]).reindex(pd.MultiIndex.from_product([names,months]))
        require(len(part)==len(f) and not f.isna().any().any(),"完整性")
        data={k:f[k].to_numpy(float).reshape(len(names),-1) for k in metrics.FIELDS if k in f}
        for k in set(metrics.FIELDS)-set(data):
            data[k]=np.zeros_like(data["v0"])
        j=months.get_loc("2015-02")
        windows=dict(full=slice(j,None),early=slice(j,j+60),late=slice(-70,None))
        if mode=="solo":
            windows.update(train=slice(0,60),validation=slice(60,120))
        for pf in (("V0",) if mode=="solo" else ("V0","V10")):
            for period,win in windows.items():
                stats=metrics._summary(mode,alias,pf,period,data,win)
                stats=stats.drop(columns=["mean_lev","mean_sigma","mean_hedge_beta","cap_hits","wm","wi","wh"])
                r,rf=data[pf.lower()][:,win],data["rf"][0,win]
                # 与逐行复算的36月窗口使用同一内存排列。
                roll=metrics._sharpe(np.lib.stride_tricks.sliding_window_view(np.ascontiguousarray(r-rf),36,axis=1))
                stats["roll36_sharpe_win"]=(roll>roll[0]).mean(1)
                tabs.append(stats.assign(leg=leg,spec=names))
                if period in ("early","late"):
                    continue
                primary=(mode,pf,period)==("fixed","V10","full")
                for block in ((6,12,18) if primary else (12,)):
                    bs=bootstrap(r,rf,months[win],block)
                    comparisons.extend(pairs(leg,mode,pf,period,names,bs,block,deletions,months[win]))
                    if primary and block==12 and leg=="joint":
                        pd.DataFrame(interactions(bs,names)).to_csv(out/"interactions.csv",index=False)
                if primary:
                    mkt=data["mkt"][0,win]
                    for label,mask in (("up",mkt>rf),("down",mkt<=rf),("base_loss",r[0]<rf)):
                        states.append(pd.DataFrame(dict(spec=names,leg=leg,state=label,n=int(mask.sum()),
                            mean_excess=(r-rf)[:,mask].mean(1),mean_delta=(r-r[0])[:,mask].mean(1))))
            for x in metrics._yearly(mode,alias,pf,{k:v[:,-130:] for k,v in data.items()},TEST):
                annual.append(x.assign(leg=leg,spec=names))
    pd.DataFrame(deletions).to_csv(out/"leave_year.csv",index=False)
    paired=pd.DataFrame(comparisons)
    ix=paired["mode"].eq("fixed")&paired.portfolio.eq("V10")&paired.period.eq("full")&(paired.block==12)
    paired.loc[ix,"holm"]=metrics._holm(paired.loc[ix,"p"].to_numpy())
    paired.to_csv(out/"pairs.csv",index=False)
    for label,frames in (("summary",tabs),("yearly",annual),("states",states)):
        pd.concat(frames).to_csv(out/(label+".csv"),index=False)
    x=full.loc[full["mode"].isin(["solo","fixed"])].copy()
    x["spec"]=x.leg+":"+x.spec
    x.loc[x["mode"]=="solo","mode"]="core"
    ab.attribution(x,out)
    attr=pd.read_csv(out/"attribution.csv",float_precision="round_trip")
    attr[["leg","spec"]]=attr.spec.str.split(":",n=1,expand=True)
    attr.loc[attr["mode"]=="core","mode"]="solo"
    attr.to_csv(out/"attribution.csv",index=False)
    cols=["leg","spec","month","v10","v0","mkt","rf"]
    wealth=full.loc[full["mode"]=="fixed",cols].copy()
    for col in cols[3:]:
        wealth[col]=(wealth[col]+1).groupby([wealth.leg,wealth.spec]).cumprod()
    wealth.to_csv(out/"wealth.csv",index=False)

