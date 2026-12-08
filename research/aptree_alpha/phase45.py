"""Bounded real-data formation/return audit, not a production AP benchmark."""
import itertools
import ctypes
import json
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pilot import FEATURES, membership, portfolio


def formation_panel(root, formation, end):
    pf=pq.ParquetFile(root/"CRSP/crsp_clean_daily.parquet")
    date_column=pf.schema.names.index("date")
    groups=[i for i in range(pf.metadata.num_row_groups)
            if pf.metadata.row_group(i).column(date_column).statistics.min<=end
            and pf.metadata.row_group(i).column(date_column).statistics.max>=formation]
    if not groups or len(groups)>4:
        raise ValueError(f"Expected one to four overlapping date groups, got {groups}")
    parts=[]
    for batch in pf.iter_batches(row_groups=groups,batch_size=16384,
                                 columns=["permno","date","mktcap","tot_ret"],use_threads=False):
        frame=batch.to_pandas()
        parts.append(frame[frame.date.between(formation,end)])
    daily=pd.concat(parts,ignore_index=True)
    if daily.duplicated(["permno","date"]).any():
        raise ValueError("Duplicate pilot daily key")
    market=daily[daily.date==formation][["permno","mktcap"]].set_index("permno")
    market=market[market.mktcap.gt(0)]
    sec=pd.read_parquet(root/"Compustat/raw/crsp_secinfo.parquet",
                       columns=["permno","secinfostartdt","secinfoenddt","securitytype",
                                "securitysubtype","usincflg","primaryexch","tradingstatusflg"])
    sec=sec[sec.permno.isin(market.index)&sec.secinfostartdt.le(formation)&sec.secinfoenddt.ge(formation)]
    eligible=sec.securitytype.eq("EQTY") & sec.securitysubtype.eq("COM") & sec.usincflg.eq("Y")
    eligible &= sec.primaryexch.isin(["N","A","Q"]) & sec.tradingstatusflg.eq("A")
    observed=len(market)
    ambiguous=int(sec.loc[sec.permno.duplicated(keep=False),"permno"].nunique())
    market=market.loc[market.index.isin(sec.loc[eligible&~sec.permno.duplicated(keep=False),"permno"])]
    # The repository links are effective on report dates. This diagnostic only
    # accepts a unique link spanning the formation date.
    links=pd.read_parquet(root/"Compustat/link.parquet",columns=["permno","gvkey","linkdt","linkenddt"])
    links=links[links.permno.isin(market.index)&links.linkdt.le(formation)&links.linkenddt.ge(formation)]
    links=links[~links.permno.duplicated(keep=False)]
    if links.empty:
        raise ValueError("No unique effective accounting links in pilot")
    report_year=formation.year-1 if formation.month>=6 else formation.year-2
    fields=["gvkey","datadate","at","revt","cogs","xint","xsga","seq","ceq","lt","txditc",
            "pstk","pstkl","pstkrv","pdate","fdate"]
    annual=pd.read_parquet(root/"Compustat/clean/comp_funda.parquet",columns=fields,
                          filters=[("gvkey","in",links.gvkey.unique().tolist())])
    annual=annual[annual.datadate.dt.year.isin([report_year-1,report_year])].copy()
    raw_prior_year=int(annual.datadate.dt.year.eq(report_year).sum())
    annual=annual[annual.datadate+pd.DateOffset(months=6)<=formation]
    late_pdate=annual.pdate.gt(formation)
    late_fdate=annual.fdate.gt(formation)
    excluded_late_pdate=int((late_pdate & annual.datadate.dt.year.eq(report_year)).sum())
    excluded_late_fdate=int((late_fdate & annual.datadate.dt.year.eq(report_year)).sum())
    annual=annual.loc[~(late_pdate|late_fdate)].copy()
    annual["year"]=annual.datadate.dt.year
    annual=annual.sort_values("datadate").drop_duplicates(["gvkey","year"],keep="last")
    current=annual[annual.year.eq(report_year)].set_index("gvkey")
    preferred=current.pstkrv.combine_first(current.pstkl).combine_first(current.pstk).fillna(0)
    equity=current.seq.combine_first(current.ceq+preferred).combine_first(current["at"]-current["lt"])
    book=equity+current.txditc.fillna(0)-preferred
    current["OP"]=(current.revt-current.cogs-current.xint-current.xsga)/book.where(book>0)
    prior_assets=annual.loc[annual.year.eq(report_year-1)].set_index("gvkey")["at"].reindex(current.index)
    current["Investment"]=current["at"]/prior_assets.where(prior_assets>0)-1
    panel=market.join(links.set_index("permno")[["gvkey"]]).join(current[["OP","Investment"]],on="gvkey")
    panel=panel.rename(columns={"mktcap":"LME"})
    july=daily[daily.date.gt(formation)].copy()
    realized=(1+july.set_index("permno").tot_ret).groupby(level=0).prod(min_count=1)-1
    panel=panel.join(realized.rename("realized"))
    if not np.isfinite(july.tot_ret).all():
        bad=july.loc[~np.isfinite(july.tot_ret),"permno"]
        panel.loc[panel.index.isin(bad),"realized"]=np.nan
    features=panel[list(FEATURES)].to_numpy(float)

    return panel, features, dict(groups=groups, observed=observed, ambiguous=ambiguous,
        eligible=len(panel), linked=len(links), fiscal_candidates=raw_prior_year,
        fiscal_available=len(current), pdate_known=int(current.pdate.notna().sum()),
        pdate_after_formation=excluded_late_pdate,
        fdate_after_formation=excluded_late_fdate)

def memory():
    kernel=ctypes.windll.kernel32
    info=(ctypes.c_ulonglong*8)()
    info[0]=64
    if not kernel.GlobalMemoryStatusEx(ctypes.byref(info)):
        raise ctypes.WinError()
    handle=kernel.GetCurrentProcess
    handle.restype=ctypes.c_void_p
    counters=(ctypes.c_size_t*9)()
    counters[0]=ctypes.sizeof(counters)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(handle()),ctypes.byref(counters),ctypes.sizeof(counters)):
        raise ctypes.WinError()
    return int(info[2]),int(counters[1])

def source_stamp(root):
    import hashlib
    files=["CRSP/crsp_clean_daily.parquet","Compustat/raw/crsp_secinfo.parquet",
           "Compustat/link.parquet","Compustat/clean/comp_funda.parquet"]
    stamps=[(p,(root/p).stat().st_size,(root/p).stat().st_mtime_ns) for p in files]
    code=b"".join(Path(__file__).with_name(p).read_bytes() for p in ("phase45.py","pilot.py"))
    return hashlib.sha256(repr(stamps).encode()+code).hexdigest()

def inspect(root, month):
    begin=time.perf_counter()
    free,_=memory()

    # Actual trading dates come from the local daily market file.
    ff=pd.read_parquet(root/"CRSP/ff_factors_daily.parquet",columns=["date","rf"])
    prior=ff.loc[ff.date.lt(month.start_time),"date"].max()
    rf=(1+ff.loc[ff.date.between(month.start_time,month.end_time),"rf"]).prod()-1
    panel, features, summary=formation_panel(root,prior,month.end_time.normalize())
    cap=panel.LME.to_numpy(float)
    ret=panel.realized.to_numpy(float)
    routine_start=time.perf_counter()
    # All 79 paths of the existing engineering specification.
    nodes=[]
    def walk(path, members, thresholds):
        mask=membership(features,path)
        assert np.array_equal(members,np.flatnonzero(mask))
        n=len(members)
        value=None
        error=None
        if n and np.isfinite(ret[members]).all():
            value=portfolio(mask,cap,ret)
            reference=sum(float(cap[i]*ret[i]) for i in members)/sum(float(cap[i]) for i in members)
            error=abs(value-reference)
            assert error<1e-12
        nodes.append(dict(month=str(month),path=str(path),depth=len(path),stocks=n,
            cap_share=float(cap[members].sum()/cap.sum()),thresholds=thresholds,
            missing=int((~np.isfinite(ret[members])).sum()),gross=value,error=error,
            scaled_excess=None if value is None else (value-rf)/2**(len(path)/2)))
        used={column for column,_ in path}
        for j in range(3):
            if j in used:
                continue
            valid=members[np.isfinite(features[members,j])]
            cutoff=float(np.median(features[valid,j])) if len(valid) else None
            if cutoff is None:
                left,right=valid,valid
            else:
                left=valid[features[valid,j]<=cutoff]
                right=valid[features[valid,j]>cutoff]
            assert np.array_equal(np.sort(np.r_[left,right]),valid)
            walk(path+((j,False),),left,thresholds+[cutoff])
            walk(path+((j,True),),right,thresholds+[cutoff])
    walk((),np.arange(len(panel)),[])
    summary.update(month=str(month),formation=str(prior.date()),ram_available=free,
        cap_sum=float(cap.sum()),missing=int(panel.realized.isna().sum()),
        missing_cap_share=float(cap[~np.isfinite(ret)].sum()/cap.sum()),
        **{f"{c}_count":int(np.isfinite(panel[c]).sum()) for c in FEATURES},
        **{f"{c}_cap_share":float(cap[np.isfinite(panel[c])].sum()/cap.sum()) for c in FEATURES})
    if str(month)=="2014-07":
        summary["forensic_ids"]=[int(i) for i in panel.index[panel.realized.isna()]]
    summary.update(seconds=time.perf_counter()-begin,node_seconds=time.perf_counter()-routine_start,
                   peak_process_bytes=memory()[1])
    return dict(summary=summary,nodes=nodes)

def main():
    root=Path(os.environ.get("ALPHA_DATA_ROOT","E:/Alpha lab data/Data"))/"Data"
    out=Path("results/aptree_alpha_20261204/phase_04_05/run_001")
    cache=Path("cache/aptree_alpha/phase_04_05")/source_stamp(root)
    cache.mkdir(parents=True,exist_ok=True)
    months=[m for start in ("1985-07","1999-10","2008-09","2014-02")
            for m in pd.period_range(start,periods=6,freq="M")]
    months=sorted(set(months)|set(pd.period_range("1986-01",periods=3,freq="M")))
    all_rows=[]
    for month in months:
        path=cache/f"{month}.json"
        if path.exists():
            result=json.loads(path.read_text(encoding="utf-8"))
            if result["summary"]["month"]!=str(month) or (
                    "nodes" in result and len(result["nodes"])!=79):
                raise ValueError(f"Malformed checkpoint {path}")
        else:
            try:
                result=inspect(root,month)
            except ValueError as error:
                result=dict(summary=dict(month=str(month),error=str(error)),nodes=[])
            if result["nodes"]:
                tmp=path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result,allow_nan=False),encoding="utf-8")
                tmp.replace(path)
        all_rows.append(result)
        print(month,result["summary"].get("eligible"),result["summary"].get("missing"),flush=True)
    summary=pd.DataFrame([row["summary"] for row in all_rows])
    nodes=pd.DataFrame([node for row in all_rows for node in row["nodes"]])
    summary.to_csv(out/"MONTHLY_DATA_COVERAGE.csv",index=False)
    summary.reindex(columns=["month","observed","eligible","ambiguous","cap_sum"]).to_csv(out/"SECURITY_UNIVERSE_COVERAGE.csv",index=False)
    summary.reindex(columns=["month","linked","fiscal_candidates","fiscal_available","pdate_known","pdate_after_formation","fdate_after_formation","OP_count","Investment_count"]).to_csv(out/"FUNDAMENTAL_AVAILABILITY.csv",index=False)
    summary.reindex(columns=["month","ram_available","peak_process_bytes","seconds","node_seconds"]).to_csv(out/"PILOT_RUNTIME_MEMORY.csv",index=False)
    nodes.to_csv(out/"NODE_RETURN_RECONCILIATION.csv",index=False)
    nodes.assign(resolved=nodes.gross.notna()).groupby(["month","depth"]).agg(
        paths=("path","size"),resolved=("resolved","sum"),min_stocks=("stocks","min"),
        median_cap_share=("cap_share","median")).to_csv(out/"NODE_COVERAGE_BY_DEPTH.csv")
    print("cache_files",len(list(cache.glob("*.json"))),"cache_bytes",sum(p.stat().st_size for p in cache.glob("*.json")))

if __name__=="__main__":
    main()



