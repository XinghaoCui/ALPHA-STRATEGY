"""生成可解释的独立信号和截面目标。选择器不接收评价期损益。"""
import numpy as np
import pandas as pd
import run as ab
import balance
from design import require
from research_ibes_fiveleg_ablation import ibes_target
from data_loader import load_crsp

KEYS = {"core":"mih", "ibes":"base", "wq40Q":"pit", "neissQ":"base"}
BRIDGE = ("pit", "original", "raw", "weighted")
LABELS = dict(core="核心",ibes="分析师",wq40Q="价量",neissQ="净发行",joint="组合")


def shares(d):
    # 对齐原生产 float32 输入和含首尾的交易日窗口。
    raw = load_crsp(columns=["date","permno","shrout","cfacshr"],float32=True)
    raw["adj"] = raw.shrout * raw.cfacshr
    return raw.pivot(index="date",columns="permno",values="adj").reindex_like(d.close)


def issuance(d, adj):
    adj = adj.loc[:d.rebal[-1]].to_numpy()
    days = d.close.index.get_indexer(d.rebal)
    def change(n, lag=0):
        a, b = days-lag, days-lag-n+1
        u,v = adj[a.clip(0)],adj[b.clip(0)]
        with np.errstate(divide="ignore",invalid="ignore"):
            y = -np.log(u/v)
        y[(b<0)[:,None] | (u<=0) | (v<=0) | ~np.isfinite(y)] = np.nan
        return pd.DataFrame(y,index=d.rebal,columns=d.close.columns).where(d.univ)
    base = change(252)
    yield "base","252日净发行",True,base
    for n in (63,126,504):
        yield f"n{n}",f"{n}日净发行",True,change(n)
    yield "skip","252日整体滞后21日",True,change(252,21)
    recent, old = change(126), change(127,125)
    yield "old","只用远端126个间隔",False,old
    yield "accel","近段减远段（发行减速）",False,recent-old
    yield "persistent","取近远两段的较低分",False,np.minimum(recent,old)
    yield "smooth","连续三次月末均值",False,base.rolling(3).mean()
    yield "skip63","252日整体滞后63日",False,change(252,63)
    common = change(504).notna() & base.notna() & recent.notna() & change(63).notna()
    for n in (63,126,252,504):
        yield f"common{n}",f"四窗共同覆盖{n}日",False,change(n).where(common)
    yield "exact252","两端相距252交易日",False,change(253)


def momentum(d):
    z,hist = ab.signals(d)
    for key in ("mih","mi","mh","ih","m","i","h","rank"):
        s = "mih" if key=="rank" else key
        w = ab.trailing_mix(hist,s,"iv36",d.rebal[:-1])
        fields = {k:v.rank(axis=1,pct=True)-.5 for k,v in z.items()} if key=="rank" else z
        label = "分位代替标准分" if key=="rank" else "＋".join(
            dict(m="价格",i="日内",h="高点")[x] for x in s)
        yield key,label,key!="rank",ab.composite(fields,w,s,False).reindex(d.rebal)


def tails(score,eligible,leg,q):
    if leg=="ibes" and q==20:
        return ibes_target(score,eligible)
    if leg!="ibes" and q==10:
        return ab.ecm.weighted_decile_target(score,eligible,score.index,weighting="equal")
    v = score[eligible & np.isfinite(score)]
    if len(v)<(100 if leg=="ibes" else 50):
        return pd.Series(dtype=float)
    if leg=="ibes":
        lo,hi=v.quantile([q/100,1-q/100])
        l,s=v.index[v>hi],v.index[v<lo]
        if v.nunique()<5 or min(len(l),len(s))<20:
            return pd.Series(dtype=float)
    else:
        group=pd.qcut(v.rank(method="first"),100//q,labels=False)
        l,s=group.index[group==100//q-1],group.index[group==0]
    return pd.concat([pd.Series(1/len(l),index=l),pd.Series(-1/len(s),index=s)])


def buffered(target,prev,score,eligible,q):
    # 持有宽度可达原先的1.5倍，仍按当月入选目标人数封顶。
    if prev.empty or target.empty:
        return target
    rank=score[eligible].dropna().rank(pct=True)
    result=[]
    for sign in (1,-1):
        fresh=target.index[sign*target>0]
        old=prev.index[sign*prev>0]
        priority=(rank if sign>0 else 1-rank).sort_values(ascending=False,kind="stable")
        keep=priority.index[(priority>1-1.5*q/100)&priority.index.isin(old)]
        ids=keep.append(fresh.difference(keep,sort=False).intersection(priority.index,sort=False))
        ids=priority.index[priority.index.isin(ids)]
        selected=keep.append(ids.difference(keep,sort=False))[:len(fresh)]
        require(len(selected)==len(fresh),"缓冲人数")
        result.append(pd.Series(sign/len(fresh),index=selected))
    return pd.concat(result)


def defaults(leg):
    return (1 if leg in ("core","ibes") else 3,20 if leg=="ibes" else 10)


def inventory(d,last,t,prev):
    """仅将上次有执行价、到本次决策日仍有余额的旧仓送进缓冲带。"""
    if last is None or prev.empty:
        return prev
    i,j=d.close.index.get_loc(last)+1,d.close.index.get_loc(t)
    require(i<=j,"缓冲期成交时序")
    px=d.close.iloc[i].reindex(prev.index)
    path=d.ret.iloc[i+1:j+1,d.ret.columns.get_indexer(prev.index)].fillna(0.)
    return prev[(px>0)&np.isfinite(px)&(1.+path).prod().ne(0.)]


def targets(d,leg,score,freq,q,method,groups,offset=0):
    result={}
    last=None
    prev=pd.Series(dtype=float)
    for t in d.rebal[:-1]:
        if (t.month-offset)%freq:
            continue
        s=score.loc[t]
        m=d.mcap.loc[t]
        elig=d.univ.loc[t] & m.gt(0) if leg=="ibes" else d.univ.loc[t]
        w=tails(s,elig,leg,q)
        if len(w):
            if method=="buffer":
                w=buffered(w,inventory(d,last,t,prev),s,elig,q)
            if method=="sqrt":
                a=m[w.index].astype(float).pow(.5)
                require(a.gt(0).all(),"非正市值")
                w=np.sign(w)*a/a.groupby(np.sign(w)).transform("sum")
            if method in ("industry","size"):
                g=groups[method][t]
                if len(g.reindex(w.index[w>0]).dropna().unique()) and set(g.reindex(w.index[w>0]).dropna()) & set(g.reindex(w.index[w<0]).dropna()):
                    w=balance.matched(w,g)[0]
                else:
                    w=pd.Series(dtype=float)
        require(w.index.is_unique and np.isfinite(w).all() and
                (w.empty or (abs(w.sum())<1e-9 and abs(w.abs().sum()-2)<1e-9)),"持仓错误")
        result[t]=prev=w
        last=t
    return result


