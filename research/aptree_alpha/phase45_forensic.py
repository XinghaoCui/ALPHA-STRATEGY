"""Extract dated source evidence for the three original July 2014 cases."""
import json
import os
from pathlib import Path
import sys

import pandas as pd

from phase45 import formation_panel

def main():
    root=Path(os.environ.get("ALPHA_DATA_ROOT","E:/Alpha lab data/Data"))/"Data"
    out=Path("results/aptree_alpha_20261204/phase_04_05/run_001")
    formation=pd.Timestamp("2014-06-30")
    end=pd.Timestamp("2014-07-31")
    panel,_,info=formation_panel(root,formation,end)
    ids=panel.index[panel.realized.isna()].tolist()
    if len(ids)!=3:
        raise ValueError(f"Original cases changed: {ids}")
    evidence={}
    for edition,base in [("extended",root),("legacy",root/"_legacy")]:
        daily=pd.read_parquet(base/"CRSP/crsp_clean_daily.parquet",
            filters=[("permno","in",ids),("date",">=",pd.Timestamp("2014-06-01")),
                     ("date","<=",pd.Timestamp("2014-08-31"))])
        daily.to_csv(out/f"case_{edition}_daily_evidence.csv",index=False)
        evidence[edition]=daily
    sec=pd.read_parquet(root/"Compustat/raw/crsp_secinfo.parquet",filters=[("permno","in",ids)])
    sec.to_csv(out/"case_security_history.csv",index=False)
    for name in ("crsp_stkdelists","crsp_endpoint_daily_with_status","crsp_endpoint_security_history"):
        data=pd.read_csv(root/f"{name}.csv")
        evidence[name]=data[data.permno.isin(ids)]
        evidence[name].to_csv(out/f"case_{name}.csv",index=False)
    raw_cache=Path("cache/aptree_alpha/phase_04_05/raw_forensic")
    raw_fields=["permno","date","ticker","primaryexch","prc","ret","delflg"]
    raw=pd.concat([pd.read_parquet(raw_cache/f"2014-{month}.parquet",columns=raw_fields,
                                 filters=[("permno","in",ids)]) for month in ("06","07")])
    raw.to_csv(out/"case_raw_archive_evidence.csv",index=False)
    cases=[]
    for permno in ids:
        extended=evidence["extended"].query("permno == @permno")
        legacy=evidence["legacy"].query("permno == @permno")
        status=sec.query("permno == @permno and secinfostartdt <= @end and secinfoenddt >= @formation")
        row=extended.loc[extended.date.eq(formation)].iloc[0]
        events=evidence["crsp_stkdelists"].query("permno == @permno")
        cases.append(dict(permno=permno,formation=str(formation.date()),holding_month="2014-07",
            formation_price=row.prc,formation_ret=row.ret,formation_tot_ret=row.tot_ret,
            formation_delret=row.delret,formation_exchcd=row.exchcd,
            extended_rows_july=int(extended.date.gt(formation).mul(extended.date.le(end)).sum()),
            legacy_rows_july=int(legacy.date.gt(formation).mul(legacy.date.le(end)).sum()),
            last_extended_before_july=str(extended.loc[extended.date.le(formation),"date"].max()),
            next_extended_date=str(extended.loc[extended.date.gt(end),"date"].min()),
            status_intervals=status[["secinfostartdt","secinfoenddt","primaryexch","tradingstatusflg",
                                     "sharetype","securitytype","securitysubtype","ticker","cusip"]].to_json(orient="records",date_format="iso"),
            ciz_delist_records=events.to_json(orient="records"),
            endpoint_rows=int((evidence["crsp_endpoint_daily_with_status"].permno==permno).sum()),
            source_row_groups=str(info["groups"]),
            classification="delisting_related_merger" if not events.empty else
                "delisting_related_subtype_unverified",
            july_return_recoverable="no",
            raw_archive_july_rows=int(((raw.permno==permno)&raw.date.gt(formation)).sum())))
    pd.DataFrame(cases).to_csv(out/"MISSING_RETURN_CASES.csv",index=False)
    print(pd.DataFrame(cases).to_string(index=False))

if __name__=="__main__":
    main()

