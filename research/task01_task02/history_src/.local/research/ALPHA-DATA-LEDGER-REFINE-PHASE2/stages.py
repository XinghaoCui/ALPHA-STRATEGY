"""Use the corrected daily account for fixed one-change research comparisons."""
from pathlib import Path
import argparse
import sys
import warnings

from run import CACHE, D01, OUT, csv, np, pd, run, start
from run_ledger02 import BUDGET, LEGS, HEDGE_FEE, stock_mark
from scipy.stats import rankdata

SOURCE=Path(__import__("os").environ["STRATEGY"])
SYNC=Path(__import__("os").environ["ALPHA_RISK_SOURCE"])
WINDOW=SOURCE/"results/window_layer_20261204"
sys.path[:0]=[str(SYNC),str(SOURCE)]
from fiveleg_variant_utils import decile_target
from fiveleg_ibes_allocation import own_risk_weights


def latest_wq(market):
    path=OUT/"WQ_LATEST_TARGETS.parquet"
    if path.exists():
        return pd.read_parquet(path)
    score=pd.read_parquet(D01/"Modified_WQ40Q_SCORES.parquet")
    targets=pd.read_parquet(D01/"Modified_WQ40Q_TARGETS.parquet")
    dates,ids=market.days,market.ids
    me=dates[~dates.to_period("M").duplicated(keep="last")]
    loc=dates.get_indexer(me)
    caps=pd.DataFrame(market.mvel1[loc],index=me,columns=ids)
    pools=caps.where((abs(market.prc[loc])>=5)&np.isfinite(market.adjclose[loc])).rank(
        axis=1,ascending=False,method="first").le(3000)
    high=np.load(CACHE/"high.npy",mmap_mode="r")
    mask=pools.to_numpy()
    changes=[]; all_rows=[]
    for date,g in score.groupby("date"):
        i=dates.get_loc(date)
        used_dates=np.arange(i-9,i+1)
        visible=mask[np.searchsorted(loc,used_dates,side="right")-1]
        ranks=[]
        for arr in (high,market.vol):
            values=arr[used_dates]
            ranked=np.full_like(values,np.nan,dtype=float)
            for j in range(10):
                pick=visible[j]&np.isfinite(values[j])
                ranked[j,pick]=rankdata(values[j,pick])/pick.sum()
            ranks.append(ranked)
        valid=np.isfinite(ranks[0])&np.isfinite(ranks[1])
        use=valid.sum(axis=0)>=8
        for rank in ranks:
            use &= (np.max(rank,axis=0,initial=-np.inf,where=valid)
                    -np.min(rank,axis=0,initial=np.inf,where=valid))>32*np.finfo(float).eps
        center=[]
        for rank in ranks:
            view=np.where(valid[:,use],rank[:,use],np.nan)
            center.append(np.where(valid[:,use],view-np.nanmean(view,axis=0),0))
        x,y=center
        s=pd.Series(np.nan,index=ids)
        s.iloc[use]=-np.sum(x*y,axis=0)/np.sqrt(np.sum(x*x,axis=0)*np.sum(y*y,axis=0))
        s=s.where(pools.loc[date])
        w=decile_target(s,pools.loc[date],ids)
        old=g.set_index("permno").score_new
        u=targets[targets.date.eq(date)].set_index("permno").weight_new.dropna()
        a,b=u.align(w,fill_value=0)
        changes.append(dict(date=date,old_scores=old.count(),new_scores=s.count(),
                            joint_scores=(s.notna()&old.reindex(ids).notna()).sum(),
                            score_mae=(old-s).abs().mean(),score_corr=old.corr(s),
                            old_selected=u.ne(0).sum(),new_selected=w.ne(0).sum(),
                            weight_l1=(a-b).abs().sum(),changed_targets=(a-b).abs().gt(1e-12).sum()))
        all_rows.append(w[w.ne(0)].rename("weight").reset_index().assign(date=date))
    pd.DataFrame(changes).to_csv(OUT/"WQ_POOL_COMPARISON.csv",index=False)
    result=pd.concat(all_rows,ignore_index=True)
    result.to_parquet(path,index=False)
    return result


def replace_target(instructions,target,leg,fixed,market):
    lookup={t:g.set_index("permno").weight for t,g in target.groupby("date")}
    rows=[]
    for decision,g in instructions[instructions.leg.eq(leg)].groupby("date"):
        assert g.formation.nunique()==g.action.nunique()==1
        formation,action=g.iloc[0][["formation","action"]]
        w=lookup[formation].copy()
        if action=="warm_start_shares":
            # Match the frozen starting-holdings convention for this pool.
            left,right=market.days.get_indexer([formation,decision])
            ix=market.ids.get_indexer(w.index)
            delret=np.load(CACHE/"delret.npy",mmap_mode="r")
            active=~np.isfinite(delret[left:right+1,ix]).any(axis=0)
            factor=market.cfacshr[left:right+1,ix]
            price=np.abs(market.prc[left:right+1,ix])
            valid=(factor>0)&(price>0)
            last=np.where(valid,np.arange(len(factor))[:,None],-1).max(axis=0)
            assert (last[active]>=0).all() and (price[0,active]>0).all()
            w.iloc[~active]=0.
            w.iloc[active]*=factor[0,active]/factor[last[active],np.flatnonzero(active)]/price[0,active]
        size=.9*fixed.loc[decision,BUDGET[LEGS.index(leg)]]
        if leg=="Core":
            size*=fixed.loc[decision,"core_leverage"]
        rows.append(w.mul(size).rename("new").reset_index().assign(
            date=decision,formation=formation,leg=leg,action=action,old=np.nan))
    return pd.concat([instructions[~instructions.leg.eq(leg)],*rows],ignore_index=True)


def frozen_leg_targets(wq):
    targets={}
    for leg in LEGS:
        if leg in {"Core","K9"}:
            t=pd.read_parquet(D01/f"{leg}_REBUILT_TARGETS.parquet")
        elif leg=="Modified_WQ40Q":
            t=wq
        else:
            t=pd.read_parquet(D01/f"{leg}_TARGETS.parquet",
                              columns=["date","permno","weight_new"]).rename(columns={"weight_new":"weight"})
        targets[leg]={d:g.set_index("permno").weight.dropna() for d,g in t.groupby("date")}
    return targets


def natural(market,wq):
    path=OUT/"REALIZED_NATURAL_LEGS.csv"
    if path.exists():
        return pd.read_csv(path,index_col=0).set_axis(pd.period_range("2010-02",periods=190,freq="M"))
    dates=market.days
    me=dates[~dates.to_period("M").duplicated(keep="last")]
    core=csv(D01/"CORE_FROZEN_RISK.csv",index_col=0,parse_dates=True)
    market_ret=csv(WINDOW/"window_layer_core_market_daily.csv",index_col=0,parse_dates=True).mktrf
    target=frozen_leg_targets(wq)
    first=dates.get_loc(pd.Timestamp("2009-12-31"))
    end=dates.searchsorted(pd.Timestamp("2025-11-30"),side="right")
    pos=np.zeros((5,len(market.ids)))
    mark=np.nan_to_num(abs(market.prc[first,market.pos]).astype(float))
    factor=np.nan_to_num(market.cfacshr[first,market.pos].astype(float))
    nav=np.ones(5); futures=0.
    rows=[]
    forming=dates.get_indexer(me)
    for i in range(first+1,end):
        prior=nav.copy()
        date=dates[i]
        formation=dates[i-1]
        refresh=(i-1) in forming
        if refresh:
            goals=pos.copy()
            for l,leg in enumerate(LEGS):
                w=target[leg].get(formation)
                # No IBES position until its saved initial forecast is available.
                if w is None:
                    continue
                ix=market.ids.get_indexer(w.index)
                scale=core.loc[formation,"leverage"] if l==0 else 1.
                goals[l,mark>0]=0.
                good=mark[ix]>0
                goals[l,ix[good]]=w[good]*prior[l]*scale/mark[ix[good]]
        px,_,ret,split,event,er,eligible=market.session(i,factor)
        hedge_gain=futures*market_ret.loc[date]
        for l,leg in enumerate(LEGS):
            updated,newmark,_,_,pnl=stock_mark(pos[l:l+1],mark,split,px,ret,event,er)
            pos[l]=updated[0]
            nav[l]+=pnl.sum()
            if refresh and formation in target[leg]:
                delta=np.where(eligible,goals[l]*split-pos[l],0.)
                pos[l]+=delta
                nav[l]-=.001*np.dot(abs(delta),newmark)
        nav[0]+=hedge_gain
        if refresh and formation in target["Core"]:
            hedge=-prior[0]*core.loc[formation,"leverage"]*core.loc[formation,"beta"]
            nav[0]-=HEDGE_FEE*abs(hedge-futures)
            futures=hedge
        mark=newmark
        rows.append((date,*((nav/prior)-1)))
    daily=pd.DataFrame(rows,columns=["date",*BUDGET]).set_index("date")
    m=(1+daily).groupby(daily.index.to_period("M")).prod()-1
    m=m.loc["2010-02":"2025-11"]
    assert (m.index==pd.period_range("2010-02","2025-11",freq="M")).all()
    assert np.isfinite(m.values).all()
    m.rename_axis("realized_month").to_csv(path)
    return m


def budget(natural_monthly,original):
    full=own_risk_weights(natural_monthly)
    for date in full.index[::6]:
        truncated=natural_monthly.loc[:date]
        changed=natural_monthly.copy()
        later=changed.index>date
        changed.loc[later]=changed.loc[later]*2+.13
        independent=1/truncated.tail(36).std()
        np.testing.assert_allclose(full.loc[date],independent/independent.sum(),atol=2e-15,rtol=0)
        np.testing.assert_allclose(own_risk_weights(truncated).iloc[-1],full.loc[date],atol=2e-15,rtol=0)
        np.testing.assert_allclose(own_risk_weights(changed).loc[date],full.loc[date],atol=2e-15,rtol=0)
    w=full.loc[original.index.to_period("M")].set_axis(original.index)
    w.to_csv(OUT/"OWN_RISK_W5.csv")
    pd.concat({"H8":original,"OWN":w},axis=1).to_csv(OUT/"BUDGET_COMPARISON.csv")
    return w


def main(paths):
    market,instr,fixed,w=start(OUT)
    wq=latest_wq(market)
    revised=replace_target(instr,wq,"Modified_WQ40Q",fixed,market)
    revised.to_parquet(OUT/"REFINE02_V10_TARGET_INSTRUCTIONS.parquet",index=False)
    if "B" in paths:
        run("B",market,revised,fixed,w,OUT)
    if any(p in paths for p in ("C","D","REFINE02")):
        own=budget(natural(market,wq),w)
        if "C" in paths:
            run("C",market,revised,fixed,own,OUT)
        if "REFINE02" in paths:
            run("REFINE02",market,revised,fixed,own,OUT)
        if "D" in paths:
            from core_challenger import reconstruct
            candidate,risk=reconstruct(market)
            controlled=fixed.copy()
            controlled["core_leverage"]=risk.leverage
            controlled["core_beta"]=risk.beta
            challenger=replace_target(revised,candidate,"Core",controlled,market)
            challenger.to_parquet(OUT/"CORE_V2_TARGET_INSTRUCTIONS.parquet",index=False)
            run("D",market,challenger,controlled,own,OUT)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="*",default=["B","C","D","REFINE02"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        main(p.parse_args().paths)
