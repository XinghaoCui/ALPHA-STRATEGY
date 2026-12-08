"""Sequential, checkpointed Canonical L10 formation panels for pre-test fitting."""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from canonical_real_validation import ROOT, EVENTS, FUND_FIELDS, CANONICAL, OUT
from canonical_market_cache import CACHE
from daily_production_pilot import holding_returns
from phase46b_keys import resources

PANEL=Path("cache/aptree_alpha/canonical_l10_panels_v1")

def annual_characteristics(reports,assets,formation,year):
    prior=reports.loc[reports.year.eq(year-1)].set_index("gvkey")
    current=reports.loc[reports.year.eq(year)].set_index("gvkey")
    a=assets.join(current,on="gvkey")
    b=assets[["gvkey"]].join(prior,on="gvkey")
    pref=a.pstkrv.combine_first(a.pstkl).combine_first(a.pstk).fillna(0)
    book=a.seq.combine_first(a.ceq+pref).combine_first(a["at"]-a["lt"])+a.txditc.fillna(0)-pref
    book=book.where(book.gt(0))
    ac=(a["act"]-a.che-a.lct-a.dlc-a.txp)
    bc=(b["act"]-b.che-b.lct-b.dlc-b.txp)
    an=(a.csho*a.ajex).where((a.csho*a.ajex).gt(0))
    bn=(b.csho*b.ajex).where((b.csho*b.ajex).gt(0))
    out=pd.DataFrame(index=assets.index)
    out["BEME"]=book/assets.december_me.where(assets.december_me.gt(0))
    out["OP"]=(a.revt-a.cogs-a.xint-a.xsga)/book
    out["Investment"]=a["at"]/b["at"].where(b["at"].gt(0))-1
    out["AC"]=(ac/an-bc/bn)/(book/an)
    return out

def assemble(test=False):
    global PANEL
    if test:
        freeze=OUT/"BENCHMARK_FREEZE_MANIFEST.json"
        if not freeze.is_file() or not json.loads(freeze.read_text(encoding="utf-8"))["frozen"]:
            raise ValueError("Score window requires a successful benchmark freeze")
        PANEL=Path("cache/aptree_alpha/canonical_l10_test_panels_v1")
    start=time.perf_counter()
    available,_=resources()
    PANEL.mkdir(parents=True,exist_ok=True)
    ff=pd.read_parquet(ROOT/"CRSP/ff_factors_daily.parquet",columns=["date","rf"])
    ff["month"]=ff.date.dt.to_period("M")
    calendar={month:pd.DatetimeIndex(g.date) for month,g in ff.groupby("month")}
    security=pd.read_parquet(ROOT/"Compustat/raw/crsp_secinfo.parquet",
                     columns=["permno","secinfostartdt","secinfoenddt","securitytype",
                              "securitysubtype","usincflg","primaryexch","tradingstatusflg"])
    link=pd.read_parquet(ROOT/"Compustat/link.parquet",columns=["gvkey","permno","linkdt","linkenddt"])
    reports=pd.read_parquet(ROOT/"Compustat/clean/comp_funda.parquet",columns=FUND_FIELDS)
    reports["year"]=reports.datadate.dt.year
    reports["eligible_date"]=reports.datadate+pd.DateOffset(months=6)
    events=pd.read_parquet(EVENTS,columns=["permno","delistingdt","delret"])
    events["delistingdt"]=pd.to_datetime(events.delistingdt)
    parquet=pq.ParquetFile(ROOT/"CRSP/crsp_clean_daily.parquet")
    dc=parquet.schema.names.index("date")
    bounds=[(g.column(dc).statistics.min,g.column(dc).statistics.max) for g in
            [parquet.metadata.row_group(i) for i in range(parquet.metadata.num_row_groups)]]
    per_year={}
    for held_year in (range(2015,2026) if test else range(1985,2015)):
        yr=held_year-1
        wanted=set(range(yr-5,yr+2))
        per_year={key:value for key,value in per_year.items() if key in wanted}
        for y in sorted(wanted-set(per_year)):
            per_year[y]=pd.read_parquet(CACHE/f"{y}.parquet").set_index(["month","permno"])
        market=pd.concat(per_year.values())
        for holding in pd.period_range(f"{held_year}-01",f"{held_year}-12",freq="M"):
            if test and holding<pd.Period("2015-02"):
                continue
            output=PANEL/f"{holding}.parquet"
            if output.exists():
                continue
            formation=holding-1
            close=calendar[formation][-1]
            cap=market.loc[str(formation)].copy()
            cap=cap.loc[cap.mktcap.gt(0)]
            status=security.loc[security.permno.isin(cap.index)&security.secinfostartdt.le(close)&
                security.secinfoenddt.ge(close)]
            eligible=(status.securitytype.eq("EQTY")&status.securitysubtype.eq("COM")&
                status.usincflg.eq("Y")&status.primaryexch.isin(["N","A","Q"])&
                status.tradingstatusflg.eq("A")&~status.permno.duplicated(keep=False))
            cap=cap.loc[cap.index.isin(status.loc[eligible,"permno"])]
            ids=cap.index
            f=pd.DataFrame(index=ids)
            f["LME"]=cap.mktcap
            f["ST_Rev"]=cap.strict_return
            f["IdioVol"]=cap.idio_vol
            f["Lturnover"]=cap.corrected_volume/(1000*cap.shrout.where(cap.shrout.gt(0)))
            def product_window(last,count):
                values=np.column_stack([market.loc[str(p),"strict_return"].reindex(ids).to_numpy()
                          for p in pd.period_range(end=last,periods=count,freq="M")])
                return np.prod(1+values,axis=1)-1
            price=market.loc[str(formation-12),"prc"].reindex(ids)
            f["r12_2"]=np.where(price.abs().gt(0),product_window(formation-1,11),np.nan)
            f["LT_Rev"]=product_window(formation-12,48)
            year=formation.year-1 if formation.month>=6 else formation.year-2
            lm=link.loc[link.permno.isin(ids)&link.linkdt.le(close)&link.linkenddt.ge(close)]
            lm=lm.loc[~lm.permno.duplicated(keep=False)].set_index("permno")
            assets=pd.DataFrame({"gvkey":lm.gvkey.reindex(ids),
                             "december_me":market.loc[f"{year}-12","mktcap"].reindex(ids)/1000})
            dates=reports.loc[reports.year.isin([year-1,year])&reports.eligible_date.le(close)&
               ~reports.pdate.gt(close)&~reports.fdate.gt(close)].sort_values("datadate").drop_duplicates(["gvkey","year"],keep="last")
            f=f.join(annual_characteristics(dates,assets,close,year))
            end=holding.end_time.normalize()
            groups=[i for i,(lo,hi) in enumerate(bounds) if lo<=end and hi>=close]
            f["holding_return"],_=holding_returns(parquet,ids,calendar[holding],groups,events,end)
            f=f.loc[:,[*CANONICAL,"holding_return"]]
            f.insert(0,"formation_date",close)
            f.insert(1,"holding",str(holding))
            if len(f)<20 or not f.index.is_unique:
                raise ValueError("Unqualified monthly panel")
            tmp=output.with_suffix(".tmp")
            f.reset_index().to_parquet(tmp,index=False)
            tmp.replace(output)
        print(held_year,"panel coverage",len(list(PANEL.glob("*.parquet"))),flush=True)
    stats=dict(seconds=time.perf_counter()-start,available=available,peak=resources()[1],
               shards=len(list(PANEL.glob("*.parquet"))))
    (OUT/("TEST_PANEL_RESOURCES.json" if test else "HISTORICAL_PANEL_RESOURCES.json")).write_text(json.dumps(stats,indent=2),encoding="utf-8")
    print(json.dumps(stats))

if __name__=="__main__":
    import sys
    assemble(test="--test" in sys.argv)

