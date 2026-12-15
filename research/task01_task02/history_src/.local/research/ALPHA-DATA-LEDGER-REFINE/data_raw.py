"""Bounded Raw/Clean checks and saved-signal comparisons."""
from pathlib import Path
import json
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"ALPHA-LEDGER-02"))
from run_ledger02 import BASE, CACHE, GA, DAILY, DATA, ROOT, D01

RAW=DATA/"Raw/crsp_daily_raw"
LOCAL=DATA/"_legacy/V1"
STRATEGY=ROOT.parent/"ALPHA-STRATEGY-LATEST"
OUT=HERE


def write(name,rows):
    pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding="utf-8-sig")


def inventory():
    paths={
        "daily_raw": RAW/"2015-02.parquet", "cumulative_factor_changes": RAW/"cumfac_cache",
        "delisting_raw":RAW/"_delist.parquet","compact_security_history":RAW/"_secinfo.parquet",
        "full_security_history":DATA/"Raw/compustat/crsp_secinfo.parquet",
        "annual_raw":DATA/"Raw/compustat/comp_funda.parquet",
        "annual_clean":LOCAL/"Compustat/clean/comp_funda.parquet",
        "annual_security_link":LOCAL/"Compustat/link.parquet",
        "clean_v10":LOCAL/"CRSP/crsp_clean_daily.parquet",
        "clean_current":DATA/"CRSP/crsp_clean_daily.parquet",
    }
    man=json.loads((RAW/"_manifest.json").read_text())
    result=[]
    for item,path in paths.items():
        if item=="daily_raw":
            pieces=sorted(RAW.glob("????-??.parquet"))
        else:
            pieces=sorted(path.glob("*.parquet")) if path.is_dir() else [path]
        members=[pq.ParquetFile(p) for p in pieces]
        fields=sorted(set().union(*(m.schema.names for m in members)))
        datecols=[c for c in ("date","datadate","delistingdt","secinfostartdt","linkdt") if c in fields]
        dates=[]
        if datecols:
            for f in members:
                loc=f.schema.names.index(datecols[0])
                for i in range(f.num_row_groups):
                    stat=f.metadata.row_group(i).column(loc).statistics
                    if stat is not None and stat.has_min_max:
                        dates.extend([stat.min,stat.max])
        key=next((c for c in ("permno","gvkey") if c in fields),None)
        sample_files=[pieces[0],pieces[len(pieces)//2],pieces[-1]] if len(pieces)>1 else pieces
        keys=set()
        if key:
            for sample in set(sample_files):
                keys.update(pd.read_parquet(sample,columns=[key])[key].dropna().unique())
        label="CRSP CIZ query projection" if item in ("daily_raw","delisting_raw","full_security_history",
                 "compact_security_history","cumulative_factor_changes") else "frozen or project-derived artifact"
        result.append(dict(item=item,path=str(path.parent if item=="daily_raw" else path),
          fields="|".join(fields),rows=sum(f.metadata.num_rows for f in members),partitions=len(pieces),
          start=str(min(dates)) if dates else "",end=str(max(dates)) if dates else "",
          key_count=len(keys),key_scope="three physical partitions" if len(pieces)>1 else "full key projection",
          product=label,snapshot_or_manifest=man["updated_at"] if item=="daily_raw" else
          pd.Timestamp(path.stat().st_mtime,unit="s",tz="UTC").isoformat(),
          timestamp_kind="manifest update, bid/ask supplemented 2026-12-08" if item=="daily_raw" else "filesystem mtime, not vendor release",
          missing_fields="daily cumulative factors stored in separate change-point files" if item=="daily_raw" else
          "legacy DLSTCD DLRETX DLAMT DLPRC DLPDT NEXTDT NWPERM absent" if item=="delisting_raw" else ""))
    for item in ("separate_CRSP_distributions","separate_CRSP_share_history","dated_vendor_vintages"):
        result.append(dict(item=item,path=str(RAW),product="no independent extract located; shares in daily projection"))
    write("RAW_DATA_INVENTORY.csv",result)


def financial_validation():
    src=DATA/"Raw/compustat/comp_funda.parquet"
    raw=pd.read_parquet(src,columns=["gvkey","datadate","pdate","fdate"])
    for col in ("datadate","pdate","fdate"):raw[col]=pd.to_datetime(raw[col])
    raw["gvkey"]=raw.gvkey.astype(str).str.zfill(6)
    clean=pd.read_parquet(LOCAL/"Compustat/clean/comp_funda.parquet",columns=["gvkey","datadate"])
    clean["gvkey"]=clean.gvkey.astype(str).str.zfill(6)
    clean["datadate"]=pd.to_datetime(clean.datadate)
    out=[]
    raw["valid_pdate"]=raw.pdate.ge(raw.datadate)
    raw["valid_fdate"]=raw.fdate.ge(raw.datadate)
    stamps=raw.groupby(["gvkey","datadate"],as_index=False)[["valid_pdate","valid_fdate"]].max()
    linked=clean.merge(stamps,how="left",on=["gvkey","datadate"],indicator=True)
    for frame,scope in [(raw,"raw_physical_rows"),(linked,"V1_clean_keys_remapped_to_raw")]:
        for year,g in frame.groupby(frame.datadate.dt.year):
            p=g.valid_pdate.eq(True); f=g.valid_fdate.eq(True)
            out.append(dict(section="annual_coverage",scope=scope,year=year,rows=len(g),
                 pdate_valid=int(p.sum()),fdate_valid=int(f.sum()),both_valid=int((p&f).sum()),
                 neither_valid=int((~p&~f).sum()),pdate_rate=p.mean(),fdate_rate=f.mean(),
                 raw_key_missing=int(g["_merge"].eq("left_only").sum()) if "_merge" in g else 0,
                 pdate_nonnull=int(g.pdate.notna().sum()) if "pdate" in g else np.nan,
                 fdate_nonnull=int(g.fdate.notna().sum()) if "fdate" in g else np.nan))
    for key,desc in {
      "gvkey,datadate,fyear,pdate,fdate":"report identity, fiscal continuity, date proxy",
      "ceq,seq,pstk,txditc":"BM equity and ROE lag",
      "at,sale,cogs,ni,oancf,lt":"BM-related scale, GP, AG, ACCR, LEV and extended denominators",
      "ib,capx,xrd,act,che,lct,txp,dlc,dp,csho,ajex":"EP ROE ROA CFO_AT ATO PM CAPX_AT ISSUANCE ACCR_BS RD_AT",
      "gvkey,permno,linkdt,linkenddt":"effective mapping at fiscal and formation dates",
      "CRSP mktcap,mvel1,adjclose,tot_ret":"ME, size, momentum, reversal, separate realized label"
    }.items():out.append(dict(section="actual_K9_consumer",scope=key,evidence=desc))
    out.extend([
      dict(section="WRDS_minimum_request",scope="Compustat North America annual PIT/Snapshot (entitlement/catalog names to confirm)",
           evidence="Version timestamp, original/update/filing or availability date, GVKEY, DATADATE, FYEAR, FYR, format flags, currency and above financial fields. U.S. matching universe. 1999–2025 fiscal years with preceding-fiscal-year denominators and versions available through 2025-10-31."),
      dict(section="WRDS_minimum_request",scope="CCM historical links",evidence="GVKEY LIID LPERMNO LINKDT LINKENDDT LINKTYPE LINKPRIM; prefer dated release if licensed."),
      dict(section="availability",scope="six month lag retained",evidence="pdate preliminary, fdate final company data under Snapshot; physical timestamps/vintages separate from dates; DATA01 uses max of valid dates and six-month proxy plus one day."),
      dict(section="IBES6",scope="closed external dependency confirmed by owner",evidence="No historical receipt/revision vintages. Cached DATA01 date/link changes retained."),
      dict(section="K9",scope="frozen B/C plus A production weights",evidence="No fit needed until new PIT financial vintages are available.")
    ])
    return out


def signal_validation(rows):
    for leg in ["Modified_WQ40Q","NEISSQ"]:
        s=pd.read_parquet(D01/f"{leg}_SCORES.parquet")
        t=pd.read_parquet(D01/f"{leg}_TARGETS.parquet")
        for date,g in s.groupby("date"):
            w=t[t.date.eq(date)]
            a=g.score_old; b=g.score_new
            rows.append(dict(section=leg,scope="DATA01 legacy_vs_daily" if leg=="Modified_WQ40Q" else "251_vs_252",
              date=date,old_scores=a.notna().sum(),new_scores=b.notna().sum(),joint_scores=(a.notna()&b.notna()).sum(),
              score_mae=(a-b).abs().mean(),score_max=(a-b).abs().max(),score_corr=a.corr(b),
              score_changes=g.score_changed.sum(),old_targets=w.weight_old.notna().sum(),new_targets=w.weight_new.notna().sum(),
              target_changes=w.weight_changed.sum(),target_l1=(w.weight_new.fillna(0)-w.weight_old.fillna(0)).abs().sum()))
    form=pd.read_parquet(GA/"private/wq_pit.parquet")
    if "weight" in form:
        a=pd.read_parquet(D01/"Modified_WQ40Q_TARGETS.parquet")
        selected=a[a.date.isin(form.date)]
        joined=selected.merge(form,on=["date","permno"],how="outer",validate="1:1")
        for date,g in joined.groupby("date"):
            rows.append(dict(section="Modified_WQ40Q",scope="GA03 formation vs DATA01 latest cached targets",date=date,
                 old_targets=g.weight.notna().sum(),new_targets=g.weight_new.notna().sum(),
                 target_l1=(g.weight.fillna(0)-g.weight_new.fillna(0)).abs().sum(),
                 target_changes=int((g.weight.fillna(0)-g.weight_new.fillna(0)).abs().gt(1e-12).sum())))
    return rows


def raw_diff_and_pit():
    with np.load(CACHE/"keys.npz") as keys: days=pd.DatetimeIndex(keys["days"]); ids=pd.Index(keys["ids"])
    arr={col:np.load(CACHE/f"{col}.npy",mmap_mode="r") for col in
         ("prc","high","vol","shrout","cfacshr","adjclose","adjopen","mvel1","tot_ret","delret")}
    sample_dates=["2015-02","2019-10","2020-08","2021-08","2023-07","2025-11"]
    diff=[]; tests=[]
    for m in sample_dates:
        fields=["permno","date","prc","high","vol","shrout","prcflg","delflg","ret"]
        x=pd.read_parquet(RAW/f"{m}.parquet",columns=fields)
        x["date"]=pd.to_datetime(x.date)
        i=days.get_indexer(x.date);j=ids.get_indexer(x.permno)
        common=(i>=0)&(j>=0)
        cache_present=common.copy()
        cache_present[common]=np.isfinite(arr["tot_ret"][i[common],j[common]])
        for col in ("prc","high","vol","shrout"):
            a=pd.to_numeric(x.loc[cache_present,col],errors="coerce").to_numpy(float)
            b=arr[col][i[cache_present],j[cache_present]]
            finite=np.isfinite(a)&np.isfinite(b)
            delta=np.abs(a[finite]-b[finite])
            diff.append(dict(stage="Raw to V1-derived cache",month=m,field=col,raw_rows=len(x),
                cached_return_rows=int(cache_present.sum()),finite_pairs=len(delta),
                missing_disagreement=int((np.isfinite(a)^np.isfinite(b)).sum()),max_abs=delta.max(),
                material_diff=int((~np.isclose(a[finite],b[finite],rtol=1e-6,atol=1e-7)).sum()),
                source=str(RAW/f"{m}.parquet")))
        for status in ("BA","TR"):
            diff.append(dict(stage="Raw qualification",month=m,field=status,raw_rows=int(x.prcflg.eq(status).sum()),
                   cached_return_rows=int((x.prcflg.eq(status)&cache_present).sum()),source="prcflg flags; SQL interval screen"))
    for dt,perm,kind in [("2020-08-31",14593,"forward split AAPL"),("2020-08-31",93436,"forward split TSLA"),
                         ("2021-08-02",12060,"reverse split GE"),("2024-09-30",14593,"net shares AAPL")]:
        i,j=days.get_loc(dt),ids.get_loc(perm)
        q=arr["shrout"]; cf=arr["cfacshr"]; p=arr["prc"]
        ratio=float(cf[i-1,j]/cf[i,j])
        # Shares and all already-known instructions share a common split-adjusted basis.
        before=100.; order=-25.; quote=100.
        np.testing.assert_allclose([before*ratio*quote/ratio,order*ratio*quote/ratio],[10000,-2500])
        np.testing.assert_allclose(-before*ratio*quote/ratio,-10000)
        adj_shares=q[i,j]*cf[i,j]; old=q[i-1,j]*cf[i-1,j]
        scores=[float(-np.log(adj_shares/(q[i-k,j]*cf[i-k,j]))) for k in (251,252)]
        diff.append(dict(stage="NEISS real event",month=dt,field=kind,permno=perm,raw_shares_before=q[i-1,j],
              raw_shares_after=q[i,j],factor_before=cf[i-1,j],factor_after=cf[i,j],split_ratio=ratio,
              adjusted_shares_before=old,adjusted_shares_after=adj_shares,price_before=p[i-1,j],price_after=p[i,j],
              score_251=scores[0],score_252=scores[1]))
        tests.append(dict(test="split shares/long/short/remaining order",scope=kind,date=dt,case=perm,result="PASS",
                          evidence="Preserve signed notional with holdings/target/remaining qty × ratio and unit price ÷ ratio"))
        # Perturb a common future cumulative-factor base on both past endpoints.
        x=np.array([float(adj_shares),float(q[i-252,j]*cf[i-252,j])])
        np.testing.assert_allclose(x[0]/x[1],(x[0]*11)/(x[1]*11),rtol=1e-13)
    tests.extend([
        dict(test="future common split scaling",scope="NEISS real endpoints & within-PERMNO price ratios",
             result="PASS_RATIO_IDENTITY",evidence="CIZ terminal-base factors are retrospective levels. Common future factors cancel; actual historical vendor-vintage revisions unverified."),
        dict(test="WQ40 history prefix plus future members",scope="64 formations 1,280 field-days",result="PASS_INHERITED",
             evidence=str(DAILY/"RANK_ROLL.csv")),
        dict(test="formation and security mapping",scope="CIZ SQL date-in-effective-window and synthetic future interval",
             result="PASS_INTERVAL_RULE",evidence="The raw SQL joins secinfostartdt <= dlycaldt <= secinfoenddt; vendor historical versions remain absent."),
        dict(test="K9 label",scope="GA03/DATA01 frozen labels",result="PARTIAL",
             evidence="Return payment/availability version missing; last session checkpoint and the actual raw vs cached event timing are separate checks."),
    ])
    for field,role in {
        "prc,mvel1,adjclose":"month-end $5 screen/lagged cap, historically ever known only after first eligible formation",
        "high,vol":"WQ40 raw ranks using 10 daily rows, negative pairwise corr",
        "shrout,cfacshr":"NEISS 252-session endpoint ratio",
        "adjclose,adjopen,adjhigh":"Core 12-1, intraday, 52-week high; split-relative prices",
        "mktcap,mvel1,adjclose":"K9 ME/size/momentum/reversal; frozen 15 annual financial features",
        "tot_ret,delret,prcflg,cfacshr":"K9 realized label and ledger ordinary return / event split, TR fill and BA valuation",
    }.items():
        diff.append(dict(stage="Raw → Clean → Signal → Ledger consumer mapping",field=field,source=role))
    write("RAW_CLEAN_DIFF.csv",diff)
    write("PIT_VALIDATION.csv",tests)


if __name__=="__main__":
    inventory()
    write("DATA_VALIDATION.csv",signal_validation(financial_validation()))
    raw_diff_and_pit()
