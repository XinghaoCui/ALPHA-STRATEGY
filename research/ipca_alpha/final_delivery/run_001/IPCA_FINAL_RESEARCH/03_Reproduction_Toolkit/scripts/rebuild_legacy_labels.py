"""Recompute original delayed trading-window labels from the configured clean daily data."""
import argparse
import json
import os
from pathlib import Path
import sys
import duckdb
import numpy as np
import pandas as pd
from reproduce import D,SOURCE,PANEL,require,emit,env,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for s in ("evidence-root","data-root","features","output"):
        p.add_argument(f"--{s}",type=Path,required=True)
    a=p.parse_args()
    env()
    a.evidence_root=a.evidence_root.resolve()
    a.data_root=a.data_root.resolve()
    a.output=a.output.resolve()
    assert not a.output.is_relative_to(a.data_root) and (
        not a.output.is_relative_to(a.evidence_root) or a.output.is_relative_to(D.parent))
    a.output.mkdir(parents=True,exist_ok=False)
    a.verified={}
    rows=json.loads((D/"09_Project_Manifest/BASELINE_INPUT_HASH_MANIFEST.json").read_text(encoding="utf8"))["files"]
    a.input_hashes={Path(q["relative_path"]).as_posix():q["sha256"] for q in rows if q["scope"]!="data"}
    a.data_hashes={Path(q["relative_path"]).as_posix():q["sha256"] for q in rows if q["scope"]=="data"}
    base=pd.read_parquet(require(a,PANEL/"M1_candidate_A.parquet"),columns=[
        "permno","formation_date","execution_date","realization_date","raw_stock_return","matched_rf_return","label_available"])
    variant_b=pd.read_parquet(require(a,PANEL/"M1_candidate_B.parquet"),columns=["permno","formation_date","label_available"])
    k=["formation_date","permno"]
    base=base.merge(variant_b,on=k,validate="one_to_one",suffixes=("_A","_B"))
    ff=pd.read_parquet(require(a,Path("CRSP/ff_factors_daily.parquet"),True),columns=["date","rf"]).sort_values("date")
    daily=require(a,Path("CRSP/crsp_clean_daily.parquet"),True)
    con=duckdb.connect(config={"threads":2,"memory_limit":"1GB","temp_directory":str(a.output/"scratch")})
    index=pd.DatetimeIndex(ff.date)
    dates=(ff.assign(m=ff.date.dt.to_period("M")).groupby("m").date.max())
    cohorts=[]
    for year,h in base.groupby(base.formation_date.dt.year,sort=True):
        feat=a.features/f"{year}.parquet"
        fs=json.loads((a.features/f"{year}.json").read_text(encoding="utf8"))
        assert fs["status"]=="PASS" and sha(feat)==fs["sha256"]
        feat=pd.read_parquet(feat)
        m=feat[k].merge(h,on=k,validate="one_to_one")
        assert len(m)==len(feat)==len(h)
        a0=index.get_indexer(m.formation_date)
        next_dates=dates.loc[m.formation_date.dt.to_period("M")+1].to_numpy()
        b0=index.get_indexer(next_dates)
        assert (a0>=0).all() and (b0>=0).all()
        m["entry"]=index[a0+1]
        m["exit"]=index[b0+1]
        assert m.entry.equals(m.execution_date) and m.exit.equals(m.realization_date)
        rates=ff.set_index("date").rf
        timed=m[["entry","exit"]].drop_duplicates().copy()
        timed["rf"]=[(1+rates.loc[(rates.index>r.entry)&(rates.index<=r.exit)]).prod()-1 for r in timed.itertuples()]
        m=m.merge(timed,on=["entry","exit"],validate="many_to_one")
        np.testing.assert_allclose(m.rf,m.matched_rf_return,atol=1e-12,rtol=0)
        con.register("m",m[k+["entry","exit"]])
        rows0=con.execute("""SELECT m.formation_date,m.permno,
            list(c.tot_ret ORDER BY c.date) FILTER (WHERE c.tot_ret IS NOT NULL) AS daily_returns,
            count(c.tot_ret) AS returns_seen
          FROM read_parquet(?) c JOIN m ON m.permno=c.permno AND c.date>m.entry AND c.date<=m.exit
          WHERE c.date BETWEEN ? AND ? AND c.exchcd IN (1,2,3)
          GROUP BY m.formation_date,m.permno""",
          [str(daily),m.entry.min().to_pydatetime(),m.exit.max().to_pydatetime()]).df()
        rows0["stock_return"]=rows0.pop("daily_returns").map(lambda seq: float(np.prod(np.float32(1)+np.asarray(seq,dtype=np.float32))-np.float32(1)) if isinstance(seq,np.ndarray) and seq.size else np.nan)
        m=m.merge(rows0,on=k,how="left",validate="one_to_one")
        delta=(m.stock_return-m.raw_stock_return).abs()
        cohort=dict(year=int(year),n=len(m),a_labels=int(m.label_available_A.sum()),
                    b_labels=int(m.label_available_B.sum()),max_return_abs_difference=float(delta.max()),
                    availability_differences=int((m.stock_return.notna()!=m.label_available_A).sum()))
        cohorts.append(cohort)
        m[k+["entry","exit","stock_return","rf","label_available_A","label_available_B","returns_seen"]].to_parquet(
            a.output/f"{year}.parquet",index=False)
        pd.DataFrame(cohorts).to_csv(a.output/"LEGACY_LABEL_VALIDATION.csv",index=False)
        print(cohort,flush=True)
    match=all(z["availability_differences"]==0 and z["max_return_abs_difference"]<=1e-12 for z in cohorts)
    emit(a.output/"receipt.json",dict(keys=sum(z["n"] for z in cohorts),matches_original_A=match,
                                     B_policy="apply explicitly registered A/B label-eligibility mask",
                                     window="(next-close entry, next-close exit]",verified=a.verified))
    if not match:
        raise SystemExit("Old-window reproduced counterfactual differs from the frozen labels; see detailed results.")

if __name__=="__main__":
    main()


