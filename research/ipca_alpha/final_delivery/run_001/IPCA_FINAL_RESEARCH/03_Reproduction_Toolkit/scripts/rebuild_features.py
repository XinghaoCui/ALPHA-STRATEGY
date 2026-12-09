"""Rebuild dated L18 inputs from clean CRSP and Compustat runs, one year at a time."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from reproduce import SOURCE,T,D,PANEL,require,emit,env

def prepare_year(year,dl,prod,links,fa,reports,expected):
    import characteristics as ch
    from factors import prepare
    start="2000-01-03" if year==2001 else f"{year-1}-01-01"
    end=min(f"{year+1}-02-07","2025-12-31")
    d=prepare(start=start,end=end,top_univ=3000)
    years=pd.DatetimeIndex(expected.formation_date.unique()).sort_values()
    assert len(years)>0 and years.isin(d.rebal).all()
    d.rebal=years
    d.univ=d.univ.reindex(years)
    original=dl.crsp_monthend_me
    ch.crsp_monthend_me=lambda **kwargs: original(start=f"{year}-01-01",end=end,**kwargs)
    ch.load_comp=lambda *args,columns=None,**kwargs:fa[columns].copy()
    chars=ch.all_chars_ext(d)
    names=list(chars)
    records=[]
    for t in years:
        ii=d.close.columns[d.univ.loc[t].to_numpy()]
        records.append(pd.DataFrame({"t":t,"permno":ii,**{k:v.loc[t,ii].to_numpy() for k,v in chars.items()}}))
    raw=pd.concat(records,ignore_index=True).replace([np.inf,-np.inf],np.nan)
    me=ch.crsp_monthend_me(decisions=years)
    original_accounts=dl.merge_comp_crsp(fa,me,link=links)
    linked=raw[["t","permno"]].merge(links[["permno","gvkey","linkdt","linkenddt"]],on="permno",how="left")
    active=linked[linked.t.ge(linked.linkdt)&linked.t.le(linked.linkenddt)][["t","permno","gvkey"]]
    assert not active.duplicated(["t","permno"]).any()
    left=raw[["t","permno"]].merge(active,on=["t","permno"],how="left",validate="one_to_one")
    left["gvkey"]=left.gvkey.fillna("__NO_UNIQUE_GVKEY__").astype(str)
    new=pd.merge_asof(left.sort_values(["t","permno"]),reports,left_on="t",right_on="avail",
                      by=["permno","gvkey"],direction="backward")
    new["qualified"]=new.datadate.notna()&(new.t-new.datadate).dt.days.le(dl.COMP_MAX_AGE_DAYS["a"])
    old=original_accounts[["date","permno","gvkey","datadate"]].rename(columns={"date":"t"})
    old["old_qualified"]=old.datadate.notna()&(old.t-old.datadate).dt.days.le(dl.COMP_MAX_AGE_DAYS["a"])
    check=raw[["t","permno"]].merge(old,on=["t","permno"],how="left",validate="one_to_one").merge(
         new[["t","permno","qualified","gvkey","datadate","avail"]],on=["t","permno"],validate="one_to_one",suffixes=("_old","_new"))
    prev=check.old_qualified.fillna(False)
    assert not (check.qualified & (~prev|check.gvkey_old.ne(check.gvkey_new)|check.datadate_old.ne(check.datadate_new))).any()
    raw.loc[prev&~check.qualified,ch.ALL_FUND_CHARS]=np.nan
    raw["accounting_available_at"]=check.avail
    for n in ch.ALL_FUND_CHARS:
        raw[n]=raw[n].fillna(raw.groupby("t")[n].transform("median"))
    frame=ch.standardize(raw.dropna(subset=names).reset_index(drop=True),names).rename(columns={"t":"formation_date"})
    frame["constant"]=1.
    key=["formation_date","permno"]
    test=frame.set_index(key).sort_index()
    ref=expected.set_index(key).sort_index()
    pd.testing.assert_index_equal(test.index,ref.index)
    assert not test.accounting_available_at.gt(test.index.get_level_values("formation_date")).any()
    errors=(test[names]-ref[names]).abs().max()
    return frame,errors.to_dict()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence-root",type=Path,required=True)
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    env()
    a.evidence_root=a.evidence_root.resolve()
    a.data_root=a.data_root.resolve()
    a.output=a.output.resolve()
    assert not a.output.is_relative_to(a.data_root) and (
        not a.output.is_relative_to(a.evidence_root) or a.output.is_relative_to(D.parent))
    a.output.mkdir(parents=True,exist_ok=True)
    os.environ["IPCA_EVIDENCE_ROOT"]=str(a.evidence_root)
    os.environ["IPCA_DATA_ROOT"]=str(a.data_root)
    os.environ["MPLCONFIGDIR"]=str(a.output/"mpl")
    prod=T/"src/authoritative"
    sys.path[:0]=[str(SOURCE),str(prod)]
    from config import PATHS
    import data_loader as dl
    dl.CRSP_PATH=PATHS["crsp"]; dl.FF_PATH=PATHS["ff"]; dl.COMP_FUNDA_PATH=PATHS["annual"]
    dl.COMP_FUNDQ_PATH=PATHS["quarterly"];dl.COMP_LINK_PATH=PATHS["link"]
    import characteristics as ch
    from l18_core import NAMES
    from threadpoolctl import threadpool_limits
    import hashlib
    manifest=json.loads((D/"09_Project_Manifest/BASELINE_INPUT_HASH_MANIFEST.json").read_text(encoding="utf8"))
    a.data_hashes={Path(x["relative_path"]).as_posix():x["sha256"] for x in manifest["files"] if x["scope"]=="data"}
    a.input_hashes={Path(x["relative_path"]).as_posix():x["sha256"] for x in manifest["files"] if x["scope"]!="data"}
    a.verified={}
    for path in PATHS.values():
        require(a,path.relative_to(a.data_root),True)
    fa=dl.load_comp("a",columns=ch.FUND_COLS+ch.EXT_FUND_COLS)
    links=pd.read_parquet(PATHS["link"])
    reports=fa.copy()
    reports["gvkey"]=reports.gvkey.astype(str)
    reports=dl.add_avail(dl.attach_permno(reports.sort_values(["gvkey","datadate"]),links),"a").sort_values(["avail","permno","datadate"])
    ref=pd.read_parquet(require(a,PANEL/"M1_candidate_A.parquet"),columns=["formation_date","permno",*NAMES])
    from reproduce import sha
    contract=dict(inputs=a.verified,source=sha(Path(__file__)),tolerance=2e-5)
    mp=a.output/"contract.json"
    if mp.exists():
        assert json.loads(mp.read_text())==contract
    else:
        emit(mp,contract)
    rows=[]
    with threadpool_limits(limits=1):
        for year,expected in ref.groupby(ref.formation_date.dt.year,sort=True):
            receipt=a.output/f"{year}.json"
            part=a.output/f"{year}.parquet"
            if receipt.exists():
                r=json.loads(receipt.read_text(encoding="utf8"))
                assert sha(part)==r["sha256"]
            else:
                f,e=prepare_year(year,dl,prod,links,fa,reports,expected)
                diff=max(e.values())
                f.to_parquet(part,index=False)
                r=dict(year=int(year),n=len(f),max_abs_diff=diff,detail=e,sha256=sha(part),
                       status="PASS" if diff<2e-5 else "FAIL")
                emit(receipt,r)
            rows.append(r)
            print(year,r["status"],r["n"],r["max_abs_diff"],flush=True)
    pd.DataFrame(rows).to_csv(a.output/"clean_feature_reconstruction.csv",index=False)
    if any(x["status"]!="PASS" for x in rows):
        raise SystemExit("Feature reconstruction parity failed. Candidate years retained.")
    emit(a.output/"receipt.json",dict(rows=sum(r["n"] for r in rows),passes=len(rows),all_instruments=True))
if __name__=="__main__":
    main()
