"""Bounded full-depth audit using daily-derived holding returns and fixed formation."""
from ast import literal_eval
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from phase45 import formation_panel
from phase46b_keys import ROOT, digest, resources
from pilot import membership, moments, solve

BASE=Path("results/aptree_alpha_20261204")
OUT=BASE/"phase_04_08_v12/run_001"
PREV=BASE/"phase_04_07/run_001"
EVENTS=Path("cache/aptree_alpha/phase_04_07/run_001/crsp_daily_raw/_delist.parquet")
POLICY=json.loads((OUT/"PILOT_CONFIG.json").read_text(encoding="utf-8-sig"))

def paths():
    return [tuple(zip(columns,sides))
            for d in range(5)
            for columns in product(range(3),repeat=d)
            if not (d==4 and len(set(columns))==1)
            for sides in product((False,True),repeat=d)]

def holding_returns(pf, ids, calendar, groups, events, end):
    """Qualify complete windows, including evidenced early terminal paths."""
    columns=["permno","date","tot_ret","ret","delret","delret_imputed"]
    parts=[]
    for chunk in pf.iter_batches(row_groups=groups,batch_size=32768,columns=columns,use_threads=False):
        frame=chunk.to_pandas()
        parts.append(frame.loc[frame.permno.isin(ids)&frame.date.between(calendar[0],calendar[-1])])
    day=pd.concat(parts,ignore_index=True)
    if day.duplicated(["permno","date"]).any() or not day.date.isin(calendar).all():
        raise ValueError("Unexpected daily key or session")
    finite=np.isfinite(day.tot_ret)&day.tot_ret.ge(-1)
    aggregate=day.assign(gross=1+day.tot_ret.where(finite)).groupby("permno").agg(
        rows=("date","size"),good=("gross","count"),value=("gross","prod"),last=("date","max"))
    terminal=day.loc[day.delret.notna()].merge(events,on="permno",suffixes=("_clean","_event"))
    terminal=terminal.loc[terminal.delistingdt.ge(terminal.date)&
                          terminal.delistingdt.sub(terminal.date).dt.days.le(365)&(
                            np.isclose(terminal.delret_clean,terminal.delret_event,atol=1e-10,rtol=0) |
                            (terminal.delret_imputed & terminal.delret_event.isna()))].copy()
    verified=terminal.loc[~terminal.permno.duplicated(keep=False)&terminal.delistingdt.le(end)
                          &terminal.date.eq(terminal.permno.map(aggregate["last"]))]
    expected=pd.Series(len(calendar),index=ids)
    expected.loc[verified.permno]=calendar.searchsorted(verified.date,side="right")
    risky=day.loc[day.delret.notna(),"permno"].unique()
    qualified=aggregate.reindex(ids)
    ok=qualified.good.eq(expected)&qualified.rows.eq(expected)&~(
        qualified.index.isin(risky)&~qualified.index.isin(verified.permno))
    result=qualified.value.sub(1).where(ok)
    reason=np.select([ok,~qualified.index.isin(aggregate.index),qualified.index.isin(risky)],
                     ["complete_or_verified_terminal","no_rows","unverified_terminal"],
                     default="incomplete_sessions")
    return result,reason

def node_values(mask,cap,ret):
    c=cap[mask]
    r=ret[mask]
    if len(c)==0:
        return [np.nan]*7
    valid=np.isfinite(r)
    weight=c/c.sum()
    missing=float(weight[~valid].sum())
    known=float(weight[valid]@r[valid])
    conditional=float(c[valid]@r[valid]/c[valid].sum()) if valid.any() else np.nan
    if valid.any():
        assert abs(conditional*(1-missing)-known)<1e-12
    return [missing,known if valid.all() else np.nan,conditional,
            *[known+scenario*missing for scenario in POLICY["scenarios"]]]

def pruning(train,validation,k,grid=((.001,0.),(.003,.25))):
    """Validation-selected sparse SDF; same objective as existing solver."""
    solutions=[]
    for ridge,shift in grid:
        mu,target,cov=moments(train,ridge,shift)
        penalties=np.linspace(.02,.95,26)*max(abs(target))
        for penalty in penalties:
            w,kkt=solve(cov,target,penalty)
            n=int(np.count_nonzero(w))
            if not n:
                continue
            f=validation@w
            if f.std(ddof=1)==0:
                continue
            sharpe=float(f.mean()/f.std(ddof=1))
            solutions.append((abs(n-k),-sharpe,kkt,ridge,shift,penalty,w,mu))
    if not solutions:
        raise ValueError("No admissible sparse candidate")
    distance,neg,kkt,ridge,shift,penalty,w,mu=min(solutions,key=lambda row:row[:3])
    sdf=1-(train-mu)@w
    assert abs(sdf.mean()-1)<1e-12
    return w,dict(target=k,selected=int(np.count_nonzero(w)),target_distance=distance,
                  validation_sharpe=-neg,kkt=kkt,ridge=ridge,shift=shift,
                  penalty=penalty,training_sdf_mean=sdf.mean())

def global_pool(fit,validation,stage_one_groups,k_first,k_global):
    """Fit each subspace independently, retaining original candidate labels."""
    selected=set()
    for group in stage_one_groups:
        w,_=pruning(fit[:,group],validation[:,group],k_first)
        selected.update(np.asarray(group)[w!=0].tolist())
    picked=np.array(sorted(selected))
    if len(picked)<2:
        raise ValueError("Insufficient first-stage assets")
    weights,diagnostic=pruning(fit[:,picked],validation[:,picked],k_global)
    return picked,weights,diagnostic

def run():
    begin=time.perf_counter()
    ram,_=resources()
    old=pd.read_csv(PREV/"PILOT_BEFORE_AFTER_COMPARISON.csv")
    prior=pd.read_csv(PREV/"NODE_RETURN_RECONCILIATION.csv")
    old_exceptions=pd.read_csv(PREV/"UNRESOLVED_SECURITY_MONTHS.csv")
    ff=pd.read_parquet(ROOT/"CRSP/ff_factors_daily.parquet")
    archive=pd.read_parquet(EVENTS,columns=["permno","delistingdt","delret"])
    archive["delistingdt"]=pd.to_datetime(archive.delistingdt)
    pf=pq.ParquetFile(ROOT/"CRSP/crsp_clean_daily.parquet")
    labels=paths()
    assert len(labels)==1507
    benchmark=[]
    stock=[]
    timeline=[]
    for row in old.itertuples():
        started=time.perf_counter()
        period=pd.Period(row.month)
        formation=ff.loc[ff.date.lt(period.start_time),"date"].max()
        daily_ff=ff[ff.date.between(period.start_time,period.end_time)]
        calendar=pd.DatetimeIndex(daily_ff.date)
        rf=float(np.prod(1+daily_ff.rf)-1)
        panel,x,info=formation_panel(ROOT,formation,period.end_time.normalize())
        assert len(panel)==row.eligible_before
        qualified,reasons=holding_returns(pf,panel.index,calendar,info["groups"],archive,period.end_time.normalize())
        cap=panel.LME.to_numpy()
        ret=qualified.to_numpy()
        missing=~np.isfinite(ret)
        frame=panel.loc[missing,["LME","OP","Investment"]].copy()
        frame["reason"]=reasons[missing]
        frame["month"]=row.month
        frame["prior_missing"]=frame.index.isin(old_exceptions.loc[old_exceptions.month.eq(row.month),"permno"])
        frame["market_cap_pct_rank"]=panel.LME.rank(pct=True).loc[frame.index]
        stock.append(frame.reset_index())
        for path in labels:
            mask=membership(x,path)
            vals=node_values(mask,cap,ret)
            benchmark.append([row.month,str(path),len(path),mask.sum(),rf,*vals])
        timeline.append(dict(month=row.month,n=len(panel),missing=int(missing.sum()),
           missing_cap=float(cap[missing].sum()/cap.sum()),seconds=time.perf_counter()-started,
           peak=resources()[1]))
        print(row.month,"qualified",int((~missing).sum()),"/",len(panel),flush=True)
    names=["month","path","depth","stocks","rf","missing","A","B","C_minus100","C_minus30","C_zero","C_plus100"]
    b=pd.DataFrame(benchmark,columns=names)
    b.to_csv(OUT/"FULL_DEPTH_REAL_RETURNS.csv",index=False)
    b.merge(prior[["month","node","before_gross"]],left_on=["month","path"],right_on=["month","node"],
            validate="one_to_one").to_csv(OUT/"PILOT_79_COMPARISON.csv",index=False)
    pd.concat(stock).to_csv(OUT/"INCOMPLETE_SECURITY_MONTHS.csv",index=False)
    pd.DataFrame(timeline).to_csv(OUT/"PILOT_RESOURCE_COVERAGE.csv",index=False)
    common,result=diagnose(b)
    meta=dict(real_months=len(old),labels=len(labels),strict_complete_columns_at_depth_le_2=len(common),
              second_stage_synthetic=result,seconds=time.perf_counter()-begin,
              available_bytes=ram,peak_process_bytes=resources()[1])
    (OUT/"measurements.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")

def diagnose(b):
    pools=b[b.depth.le(2)].copy()
    tables={v:pools.assign(excess=(pools[v]-pools.rf)/np.sqrt(2.**pools.depth)).pivot(index="month",columns="path",values="excess")
            for v in ["A","B","C_minus100","C_minus30","C_zero","C_plus100"]}
    # Common observed sample for comparisons, without using test period or P03.
    common=tables["A"].columns[tables["A"].notna().all()]
    changes=[]
    base=tables["B"].to_numpy()
    for v in ["C_minus100","C_minus30","C_zero","C_plus100"]:
        alt=tables[v].to_numpy()
        changes.append(dict(spec=v,columns=alt.shape[1],
            max_mean_difference=float(np.max(abs(alt.mean(0)-base.mean(0)))),
            max_cov_difference=float(np.max(abs(np.cov(alt,rowvar=False)-np.cov(base,rowvar=False))))))
    pd.DataFrame(changes).to_csv(OUT/"MOMENT_SENSITIVITY.csv",index=False)
    selected=[]
    summaries=[]
    for v in ["B","C_minus100","C_minus30","C_zero","C_plus100"]:
        table=tables[v]
        w,diag=pruning(table.iloc[:21].to_numpy(),table.iloc[21:].to_numpy(),10)
        summaries.append(dict(spec=v,**diag))
        selected.extend(dict(spec=v,path=p,weight=value) for p,value in zip(table.columns,w))
    pd.DataFrame(summaries).to_csv(OUT/"FIRST_STAGE_DIAGNOSTICS.csv",index=False)
    pd.DataFrame(selected).to_csv(OUT/"SDF_WEIGHT_SENSITIVITY.csv",index=False)
    rng=np.random.default_rng(12)
    toy=rng.normal(.004,.04,(90,12))
    picked,w,result=global_pool(toy[:60],toy[60:],[np.arange(8),np.arange(4,12)],5,5)
    assert len(picked)==len(w)
    return common,result

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--fit-only",action="store_true",help="Reconcile saved bounded returns with depth-scaled diagnostics")
    if p.parse_args().fit_only:
        start=time.perf_counter()
        common,result=diagnose(pd.read_csv(OUT/"FULL_DEPTH_REAL_RETURNS.csv"))
        details=dict(seconds=time.perf_counter()-start,strict_common_columns=len(common),
                     second_stage_synthetic=result)
        (OUT/"fit_only_measurements.json").write_text(json.dumps(details,indent=2),encoding="utf-8")
    else:
        run()
