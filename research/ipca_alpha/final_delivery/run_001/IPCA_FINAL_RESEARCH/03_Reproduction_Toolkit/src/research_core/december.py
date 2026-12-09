"""Rebuild the final two formation snapshots and keep December separate."""
from pathlib import Path
import sys
import importlib.util
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import os
from config import DATA_ROOT as DATA
from exclusion import OUT
from exclusion import identify, stats
from common import P72, MONTHS, frozen, ledger, load

def main():
    import data_loader as dl
    from config import PATHS
    dl.CRSP_PATH=PATHS["crsp"]; dl.FF_PATH=PATHS["ff"]; dl.COMP_FUNDA_PATH=PATHS["annual"]
    dl.COMP_FUNDQ_PATH=PATHS["quarterly"]; dl.COMP_LINK_PATH=PATHS["link"]
    import characteristics as ch
    from factors import prepare
    from factor_eval import forward_returns_delayed
    d=prepare(start="2024-01-01",end="2025-12-31",top_univ=3000)
    d.rebal=d.rebal[d.rebal>=pd.Timestamp("2025-01-01")]
    d.univ=d.univ.reindex(d.rebal)
    original=dl.crsp_monthend_me
    ch.crsp_monthend_me=lambda start=None,end=None,decisions=None:original(
        start="2025-01-01",end="2025-12-31",decisions=decisions)
    fa=dl.load_comp("a",columns=ch.FUND_COLS+ch.EXT_FUND_COLS)
    ch.load_comp=lambda *args,columns=None,**kwargs:fa[columns].copy()
    all_dates=d.rebal
    dates=pd.DatetimeIndex(pd.to_datetime(["2025-10-31","2025-11-28"]))
    d.rebal=dates.append(all_dates[-1:])
    d.univ=d.univ.reindex(d.rebal)
    chars=ch.all_chars_ext(d)
    raw=[]
    for t in dates:
        ii=d.close.columns[d.univ.loc[t].to_numpy()]
        raw.append(pd.DataFrame({"t":t,"permno":ii,**{k:v.loc[t,ii].to_numpy() for k,v in chars.items()}}))
    raw=pd.concat(raw,ignore_index=True)
    names=list(chars)
    raw=raw.replace([np.inf,-np.inf],np.nan)
    links=pd.read_parquet(DATA/"Compustat/link.parquet")
    reports=fa.copy()
    reports["gvkey"]=reports.gvkey.astype(str)
    reports=reports.sort_values(["gvkey","datadate"])
    reports=dl.add_avail(dl.attach_permno(reports,links),"a").sort_values(["avail","permno","datadate"])
    me=ch.crsp_monthend_me(decisions=dates)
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
        new[["t","permno","qualified","gvkey","datadate","avail"]], on=["t","permno"],validate="one_to_one",suffixes=("_old","_new"))
    old_ok=check.old_qualified.fillna(False)
    assert not (check.qualified & (~old_ok | check.gvkey_old.ne(check.gvkey_new) |
                                  check.datadate_old.ne(check.datadate_new))).any()
    changed=old_ok&~check.qualified
    raw.loc[changed,ch.ALL_FUND_CHARS]=np.nan
    raw["accounting_available_at"]=check.avail
    for n in ch.ALL_FUND_CHARS:
        raw[n]=raw[n].fillna(raw.groupby("t")[n].transform("median"))
    z=ch.standardize(raw.dropna(subset=names).reset_index(drop=True),names)
    print("identity cases removed",int(changed.sum()),flush=True)
    z["constant"]=1.
    z["formation_date"]=z.t
    assert not z.accounting_available_at.gt(z.formation_date).any()
    names=["constant",*names]
    manifest=load(P72/"input_manifest.json")
    old=pd.read_parquet(P72.parents[1]/"independent_ipca_alpha/phase2_5_missing_data/final_return_eligibility_20261204/M1_candidate_A.parquet",columns=["formation_date","permno",*names])
    t=pd.Timestamp("2025-10-31")
    x=z[z.t.eq(t)].set_index("permno").sort_index()
    y=old[old.formation_date.eq(t)].set_index("permno").sort_index()
    pd.testing.assert_index_equal(x.index,y.index)
    parity=(x[names]-y[names]).abs().max().rename("max_abs_delta")
    parity.to_csv(OUT/"DECEMBER_FORMATION_OCTOBER_PARITY.csv")
    np.testing.assert_allclose(x[names],y[names],atol=2e-5,rtol=0)
    print("October validation",len(x),flush=True)
    t=pd.Timestamp("2025-11-28")
    new=z[z.t.eq(t)][["formation_date","permno","accounting_available_at",*names]].copy()
    assert len(new)>2500 and new[names].notna().all().all()
    new.to_parquet(OUT/"NOVEMBER_2025_FORMATION_SNAPSHOT.parquet",index=False)
    ffp=DATA/"CRSP/ff_factors_daily.parquet"
    ff=pd.read_parquet(ffp,columns=["date","rf"]).sort_values("date")
    fz=importlib.util.spec_from_file_location("phase72",Path(__file__).with_name("natural_month.py"))
    module=importlib.util.module_from_spec(fz)
    fz.loader.exec_module(module)
    p=ledger().reset_index()
    tmp=OUT/"december_2025_extension"
    tmp.mkdir(exist_ok=True)
    ev=DATA/"Supplement_data_IPCA/crsp_stkdelists_allpermno_2000_2025.csv"
    frame,_=module.labels(tmp,new,ff,p,DATA/"CRSP/crsp_clean_daily.parquet",ev)
    valid=frame[frame.natural_excess.notna()]
    yf,_,_=frozen()
    yy=np.r_[yf,ledger().loc[pd.Period("2025-12"),"excess_total"]]
    rows=[]
    override=os.getenv("IPCA_CLEAN_NATURAL")
    for k in (5,6):
        gp=Path(override)/f"reestimated_natural_K{k}.npz" if override else P72/f"natural_month_K{k}_restricted_training_fit.npz"
        g=np.load(gp,allow_pickle=False)["G"]
        b=valid[names].to_numpy()@g
        f,diag=identify(b,valid.natural_excess.to_numpy(),np.sum((new[names].to_numpy()@g)**2))
        assert diag["identified"]
        ref=pd.read_csv(P72/"ipca_factor_returns.csv").query("K==@k").pivot(index="month",columns="factor",values="return_decimal")
        np.testing.assert_array_equal(ref.index,MONTHS.astype(str))
        historical=np.load(Path(override)/f"realized_K{k}.npy",allow_pickle=False) if override else ref.to_numpy()
        row=stats(yy,np.vstack([historical,f]),"historical_december_extension")
        rows.append(dict(K=k,october_parity_n=len(x),formation_n=len(new),eligible_n=len(valid),
                         month="2025-12",trace_ratio=diag["trace_ratio"],condition=diag["cond"],**row))
    pd.DataFrame(rows).to_csv(OUT/"DECEMBER_2025_HISTORY_EXTENSION.csv",index=False)
    print("December eligible",len(valid),"formation",len(new),flush=True)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()



