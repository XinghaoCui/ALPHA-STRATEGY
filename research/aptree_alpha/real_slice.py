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

def main():
    started=time.perf_counter()
    root=Path(os.environ.get("ALPHA_DATA_ROOT","E:/Alpha lab data/Data"))/"Data"
    out=Path("results/aptree_alpha_20261204/phase_01_04/run_001")
    formation=pd.Timestamp("2014-06-30")
    end=pd.Timestamp("2014-07-31")
    pf=pq.ParquetFile(root/"CRSP/crsp_clean_daily.parquet")
    date_column=pf.schema.names.index("date")
    groups=[i for i in range(pf.metadata.num_row_groups)
            if pf.metadata.row_group(i).column(date_column).statistics.min<=end
            and pf.metadata.row_group(i).column(date_column).statistics.max>=formation]
    if not groups or len(groups)>3:
        raise ValueError(f"Expected one to three overlapping date groups, got {groups}")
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
    market=market.loc[market.index.isin(sec.loc[eligible&~sec.permno.duplicated(keep=False),"permno"])]
    # The repository links are effective on report dates. This diagnostic only
    # accepts a unique link spanning the formation date.
    links=pd.read_parquet(root/"Compustat/link.parquet",columns=["permno","gvkey","linkdt","linkenddt"])
    links=links[links.permno.isin(market.index)&links.linkdt.le(formation)&links.linkenddt.ge(formation)]
    links=links[~links.permno.duplicated(keep=False)]
    if links.empty:
        raise ValueError("No unique effective accounting links in pilot")
    fields=["gvkey","datadate","at","revt","cogs","xint","xsga","seq","ceq","lt","txditc",
            "pstk","pstkl","pstkrv"]
    annual=pd.read_parquet(root/"Compustat/clean/comp_funda.parquet",columns=fields,
                          filters=[("gvkey","in",links.gvkey.unique().tolist())])
    annual=annual[annual.datadate.dt.year.isin([2012,2013])].copy()
    annual=annual[annual.datadate+pd.DateOffset(months=6)<=formation]
    annual["year"]=annual.datadate.dt.year
    annual=annual.sort_values("datadate").drop_duplicates(["gvkey","year"],keep="last")
    current=annual[annual.year.eq(2013)].set_index("gvkey")
    preferred=current.pstkrv.combine_first(current.pstkl).combine_first(current.pstk).fillna(0)
    equity=current.seq.combine_first(current.ceq+preferred).combine_first(current["at"]-current["lt"])
    book=equity+current.txditc.fillna(0)-preferred
    current["OP"]=(current.revt-current.cogs-current.xint-current.xsga)/book.where(book>0)
    prior_assets=annual.loc[annual.year.eq(2012)].set_index("gvkey")["at"].reindex(current.index)
    current["Investment"]=current["at"]/prior_assets.where(prior_assets>0)-1
    panel=market.join(links.set_index("permno")[["gvkey"]]).join(current[["OP","Investment"]],on="gvkey")
    panel=panel.rename(columns={"mktcap":"LME"})
    july=daily[daily.date.gt(formation)].copy()
    realized=(1+july.set_index("permno").tot_ret).groupby(level=0).prod(min_count=1)-1
    panel=panel.join(realized.rename("realized"))
    features=panel[list(FEATURES)].to_numpy(float)
    pd.DataFrame([dict(formation_date=formation.date(),scope="extended_bounded_june_july_2014",
                       feature=c,eligible=len(panel),available=int(np.isfinite(panel[c]).sum()))
                  for c in FEATURES]).to_csv(out/"characteristic_coverage.csv",index=False)
    results=[]
    for depth in (0,1,2,3):
        for columns in itertools.permutations(range(3),depth):
            for directions in itertools.product([False,True],repeat=depth):
                path=tuple(zip(columns,directions))
                mask=membership(features,path)
                status="ok"
                value=None
                try:
                    value=portfolio(mask,panel.LME.to_numpy(),panel.realized.to_numpy())
                except ValueError:
                    status="unresolved_held_return" if mask.any() else "empty"
                results.append(dict(path=str(path),stock_count=int(mask.sum()),raw_monthly_return=value,
                                    status=status))
    pd.DataFrame(results).to_csv(out/"real_slice_pilot.csv",index=False)
    get_handle=ctypes.windll.kernel32.GetCurrentProcess
    get_handle.restype=ctypes.c_void_p
    counters=(ctypes.c_size_t*9)()
    counters[0]=ctypes.sizeof(counters)
    peak=None
    if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(get_handle()),ctypes.byref(counters),ctypes.sizeof(counters)):
        peak=counters[1]
    summary=dict(row_groups=groups, formation_date=str(formation.date()), eligible=len(panel),
                 held_missing=int(panel.realized.isna().sum()), candidate_status=pd.Series(
                     [r["status"] for r in results]).value_counts().to_dict(),
                 elapsed_seconds=time.perf_counter()-started, peak_working_set_bytes=peak)
    (out/"real_slice_resource.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(f"Eligible at formation: {len(panel)}. Nonempty resolved paths: "
          f"{sum(r['status']=='ok' for r in results)}/{len(results)}")

if __name__=="__main__":
    main()




