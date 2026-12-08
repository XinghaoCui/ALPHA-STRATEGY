"""Canonical L10 dated real-data validation and 36-subspace engineering smoke."""
from itertools import combinations
from pathlib import Path
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from canonical_features import CANONICAL, market_characteristics, accounting_characteristics
from daily_production_pilot import ROOT, EVENTS, holding_returns, node_values, paths
from phase45 import formation_panel
from phase46b_keys import resources

OUT=Path(os.environ.get("ALPHA_L10_VALIDATION_OUTPUT","results/aptree_alpha_20261204/phase_04_10_l10/run_001"))
SUBSPACES=list(combinations(CANONICAL[1:],2))
FORMATIONS=["1984-12","1999-06","2008-12","2014-06"]
FUND_FIELDS=["gvkey","datadate","pdate","fdate","at","revt","cogs","xint","xsga","seq",
             "ceq","lt","txditc","pstk","pstkl","pstkrv","csho","ajex","act","che","lct","dlc","txp"]

def manifest():
    specs=dict(primary="B",principal_sensitivity="C_minus30",
               additional=["C_minus100","C_zero","C_plus100"],min_stocks=20,max_missing_weight=.02,
               screen="apply to all training and validation months, always before observing test",
               test_missing="fixed labels and weights; report 2% breaches, no ex-post reselection; undefined node yields undefined factor",
               root="LME",labels_per_cross_section=1507,
               cross_sections=[dict(id=f"XS{i:02d}",features=["LME",*cols])
                               for i,cols in enumerate(SUBSPACES,1)])
    assert len(SUBSPACES)==36 and len(set(SUBSPACES))==36
    (OUT/"CROSS_SECTION_MANIFEST.json").write_text(json.dumps(specs,indent=2),encoding="utf-8")

def stock_data(day_dataset,ids,sessions,start,close):
    select=ds.field("date").between(start,close) if hasattr(ds.field("date"),"between") else (
        (ds.field("date")>=start)&(ds.field("date")<=close))
    scanner=day_dataset.scanner(columns=["permno","date","tot_ret","mktcap","prc","turnover","shrout","delret"],
                         filter=select&ds.field("permno").isin(ids.tolist()),use_threads=False,batch_size=65536)
    day=scanner.to_table().to_pandas()
    if day.duplicated(["permno","date"]).any() or not day.date.isin(sessions).all():
        raise ValueError("Unqualified dated stock observation")
    day["month"]=day.date.dt.to_period("M")
    calendar=sessions.to_period("M")
    expected=pd.Series(calendar).value_counts()
    grouped=day.assign(gross=(1+day.tot_ret).where(np.isfinite(day.tot_ret)&day.tot_ret.ge(-1))).groupby(["permno","month"])
    monthly=grouped.gross.agg(["prod","count"])
    monthly["ret"]=monthly["prod"].sub(1).where(
        monthly["count"].eq(monthly.index.get_level_values("month").map(expected)) &
        ~grouped.delret.count().gt(0))
    endpoints=day[day.date.isin(pd.Series(sessions,index=calendar).groupby(level=0).max())]
    return day,monthly.ret,endpoints.set_index(["permno","month"],verify_integrity=True)

def annual_inputs(panel,close):
    year=close.year-1 if close.month>=6 else close.year-2
    links=pd.read_parquet(ROOT/"Compustat/link.parquet",columns=["gvkey","permno","linkdt","linkenddt"])
    links=links.loc[links.permno.isin(panel.index)&links.linkdt.le(close)&links.linkenddt.ge(close)]
    links=links.loc[~links.permno.duplicated(keep=False)]
    annual=pd.read_parquet(ROOT/"Compustat/clean/comp_funda.parquet",columns=FUND_FIELDS,
         filters=[("gvkey","in",links.gvkey.unique().tolist())])
    annual=annual.loc[annual.datadate.dt.year.isin([year-1,year])&
        (annual.datadate+pd.DateOffset(months=6)).le(close)&
        ~annual.pdate.gt(close)&~annual.fdate.gt(close)].copy()
    annual["year"]=annual.datadate.dt.year
    annual=annual.sort_values("datadate").drop_duplicates(["gvkey","year"],keep="last")
    return year,links.set_index("permno").gvkey,annual.set_index(["gvkey","year"])

def panel_for(formation,ff,dataset,pf,events,sample_size=160):
    current=ff[ff.date.dt.to_period("M").eq(formation)]
    close=current.date.max()
    holding=formation+1
    calendar=pd.DatetimeIndex(ff.loc[ff.date.dt.to_period("M").eq(holding),"date"])
    panel,_,info=formation_panel(ROOT,close,holding.end_time.normalize())
    ids=panel.index
    if sample_size is not None:
        ids=panel.sort_values(["LME"]).iloc[np.linspace(0,len(panel)-1,sample_size,dtype=int)].index
    demo=panel.loc[ids]
    start=(formation-59).start_time
    sessions=pd.DatetimeIndex(ff.loc[ff.date.between(start,close),"date"])
    day,monthly,endpoints=stock_data(dataset,ids,sessions,start,close)
    year,links,annual=annual_inputs(demo,close)
    ff_month=current.set_index("date")
    realized,_=holding_returns(pf,ids,calendar,info["groups"],events,holding.end_time.normalize())
    rows=[]
    for permno, stock_daily in day.groupby("permno"):
        recent=stock_daily.loc[stock_daily.month.eq(formation)].set_index("date")
        history=monthly.loc[permno]
        latest=endpoints.loc[(permno,formation)]
        past=endpoints.loc[permno]
        price=abs(past.prc.get(formation-12,np.nan))
        rf=ff_month.rf.reindex(recent.index)
        # v10 precomputed daily turnover includes exchange-period volume correction.
        # Reconstitute comparable adjusted volume in shares at each daily share count.
        volume=(recent.turnover*recent.shrout*1000).sum(min_count=len(recent))
        if not np.isfinite(history.get(formation,np.nan)):
            volume=np.nan
        market=market_characteristics(history,formation,latest.mktcap,price,
                  ff_month.reindex(recent.index),recent.tot_ret.where(recent.delret.isna())-rf,volume,latest.shrout*1000)
        # Algebraically independent check on the actual source inputs.
        if np.isfinite(market["r12_2"]):
            r=history.reindex(pd.period_range(formation-11,formation-1,freq="M"))
            np.testing.assert_allclose(market["r12_2"],np.expm1(np.log1p(r).sum()),atol=1e-12)
        if np.isfinite(market["LT_Rev"]):
            r=history.reindex(pd.period_range(formation-59,formation-12,freq="M"))
            np.testing.assert_allclose(market["LT_Rev"],np.expm1(np.log1p(r).sum()),atol=1e-12)
        g=links.get(permno)
        accounting={}
        if (g,year) in annual.index:
            current_report=annual.loc[(g,year)]
            prior_report=annual.loc[(g,year-1)] if (g,year-1) in annual.index else None
            december=past.mktcap.get(pd.Period(f"{year}-12"),np.nan)/1000
            accounting=accounting_characteristics(current_report,prior_report,december,close)
            for name in ("OP","Investment"):
                np.testing.assert_allclose(accounting[name],demo.loc[permno,name],atol=1e-12,equal_nan=True)
        rows.append(dict(formation=str(formation),formation_date=close.date(),permno=permno,
                         holding=str(holding),holding_return=realized.loc[permno],**market,**accounting))
    return pd.DataFrame(rows)

def evaluate_month(panel,triplet,rf):
    """Use the previous depth-four median, path and return logic on one stored panel."""
    arr=panel.loc[:,triplet].to_numpy()
    cap=panel.LME.to_numpy()
    ret=panel.holding_return.to_numpy()
    masks={():np.ones(len(panel),dtype=bool)}
    cache={}
    table=[]
    for path in paths():
        if path:
            parent=path[:-1]
            axis,side=path[-1]
            key=(parent,axis)
            if key not in cache:
                valid=masks[parent]&np.isfinite(arr[:,axis])
                cutoff=np.median(arr[valid,axis]) if valid.any() else np.nan
                cache[key]=valid&(arr[:,axis]<=cutoff),valid&(arr[:,axis]>cutoff)
            masks[path]=cache[key][int(side)]
        mask=masks[path]
        numbers=node_values(mask,cap,ret)
        count=int(mask.sum())
        eligible=count>=20 and numbers[0]<=.02
        scale=np.sqrt(2.**len(path))
        table.append([str(path),len(path),count,numbers[0],eligible,*[(r-rf)/scale for r in numbers[1:]]])
    return table

def main():
    started=time.perf_counter()
    available,_=resources()
    manifest()
    path=ROOT/"CRSP/crsp_clean_daily.parquet"
    dataset=ds.dataset(path)
    pf=pq.ParquetFile(path)
    ff=pd.read_parquet(ROOT/"CRSP/ff_factors_daily.parquet")
    events=pd.read_parquet(EVENTS,columns=["permno","delistingdt","delret"])
    events["delistingdt"]=pd.to_datetime(events.delistingdt)
    feature_frames=[]
    for month in FORMATIONS:
        frame=panel_for(pd.Period(month),ff,dataset,pf,events)
        feature_frames.append(frame)
        print(month,len(frame),frame[list(CANONICAL)].count().to_dict(),flush=True)
    panel=pd.concat(feature_frames,ignore_index=True)
    panel.to_parquet(OUT/"L10_VALIDATION_PANEL.parquet",index=False)
    coverage=panel.groupby("formation")[list(CANONICAL)].count()
    coverage.to_csv(OUT/"L10_REAL_COVERAGE.csv")
    if not coverage.sum().gt(0).all():
        raise ValueError("At least one canonical feature unavailable in real validation")
    diagnostics=[]
    final=feature_frames[-1]
    rf=float(np.prod(1+ff.loc[ff.date.dt.to_period("M").eq(pd.Period(final.holding.iloc[0])),"rf"])-1)
    for i,names in enumerate(SUBSPACES,1):
        triplet=["LME",*names]
        start=time.perf_counter()
        rows=evaluate_month(final,triplet,rf)
        table=pd.DataFrame(rows,columns=["path","depth","members","missing_weight","eligible",
            "A","B","C_minus100","C_minus30","C_zero","C_plus100"])
        table.insert(0,"cross_section",f"XS{i:02d}")
        assert len(table)==1507 and table.path.is_unique
        table.to_parquet(OUT/f"XS{i:02d}_SMOKE.parquet",index=False)
        diagnostics.append(dict(cross_section=f"XS{i:02d}",feature_2=names[0],feature_3=names[1],
            formation=final.formation.iloc[0],paths=len(table),non_empty=int(table.members.gt(0).sum()),
            eligible=int(table.eligible.sum()),conditional_returns=int(table.B.notna().sum()),
            seconds=time.perf_counter()-start))
    pd.DataFrame(diagnostics).to_csv(OUT/"CROSS_SECTION_SMOKE.csv",index=False)
    summary=dict(formation_months=FORMATIONS,stocks=len(panel),subspaces=len(diagnostics),
                 elapsed_seconds=time.perf_counter()-started,available_bytes=available,peak_bytes=resources()[1],
                 code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/"VALIDATION_RUN.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary),flush=True)

if __name__=="__main__":
    main()


