"""Small event-key projections and direct PIT perturbations."""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from data_raw import CACHE, DAILY, GA, DATA, HERE, RAW, LOCAL, STRATEGY

sys.path.insert(0,str(HERE.parent/"ALPHA-LEDGER-02"))
from run_ledger02 import D01, Market


def main():
    with np.load(CACHE/"keys.npz") as keys:
        days=pd.DatetimeIndex(keys["days"]); ids=pd.Index(keys["ids"])
    delret=np.load(CACHE/"delret.npy",mmap_mode="r")
    total=np.load(CACHE/"tot_ret.npy",mmap_mode="r")
    factor=np.load(CACHE/"cfacshr.npy",mmap_mode="r")
    px=np.load(CACHE/"prc.npy",mmap_mode="r")
    raw_events=pd.read_parquet(RAW/"_delist.parquet")
    raw_events.delistingdt=pd.to_datetime(raw_events.delistingdt)
    book=pd.read_parquet(HERE/"DELISTING_EVENT_AUDIT.parquet")
    held=book[book.account.eq("L2_V10_ACCOUNT")&book.held_net].copy()
    events=held[["date","permno","cached_event_date","last_trade_or_prior_session"]]
    event_days=pd.concat([events[["date","permno"]],events[["cached_event_date","permno"]].rename(
            columns={"cached_event_date":"date"}),events[["last_trade_or_prior_session","permno"]].rename(
            columns={"last_trade_or_prior_session":"date"})]).dropna().drop_duplicates()
    con=duckdb.connect(config={"threads":2,"memory_limit":"1300MB"})
    files=[str(RAW/f"{m}.parquet") for m in event_days.date.dt.to_period("M").unique()]
    con.register("event_days",event_days)
    physical=con.execute("""SELECT x.permno, x.date, x.delflg, x.ret AS raw_daily_return, x.prcflg
       FROM read_parquet(?) x JOIN event_days y ON x.date=y.date AND x.permno=y.permno""",[files]).df()
    physical["date"]=pd.to_datetime(physical.date)
    assert not physical.duplicated(["date","permno"]).any()
    held=held.merge(physical,on=["date","permno"],how="left",validate="1:1")
    ii=days.get_indexer(held.date); jj=ids.get_indexer(held.permno)
    held["cache_total"]=total[ii,jj]
    held["same_day_cached_dl"]=delret[ii,jj]
    held["expected_unique_composition"]=(1+held.raw_daily_return.fillna(0))*(1+held.same_day_cached_dl)-1
    # The ordinary-return inverse cannot recover RET when DLRET is exactly -1.
    clipped=held.same_day_cached_dl.eq(-1)&held.raw_daily_return.notna()
    tests=[dict(test="recover ordinary return with DLRET = -100%",scope="L2_V10_ACCOUNT",
                result="DETERMINISTIC_LOSS_OF_COMPONENT" if clipped.any() else "NO_OBSERVED_CASE",
                rows=int(clipped.sum()),amount=float(held.loc[clipped,"economic_price_value"].abs().sum()),
                evidence="run_ledger02.py Market.session sets RET NaN when DLRET=-1 even when Raw ordinary RET is present. Preserve ordinary RET separately.")]
    diff=[]
    for flag,g in held.groupby(held.delflg.fillna("no_raw_day")):
        comp=g.cache_total.notna()&g.expected_unique_composition.notna()&g.raw_daily_return.notna()
        match=np.isclose(g.loc[comp,"cache_total"],g.loc[comp,"expected_unique_composition"],rtol=0,atol=1e-6)
        diff.append(dict(stage="held event Raw to Clean and Ledger",field=flag,raw_rows=len(g),
             finite_pairs=int(comp.sum()),material_diff=int((~match).sum()),
             source="L2 V10 actual held event date; ordinary Raw RET × separately matched DLRET"))
    diff.append(dict(stage="held event Raw to Clean and Ledger",field="DLRET -100% ordinary RET discarded",
                     raw_rows=int(clipped.sum()),source="Frozen inverse composite is unidentifiable at -100%; raw row had ordinary RET."))

    panel=pd.read_parquet(GA/"k9/original.parquet",columns=["t","permno","ret"])
    panel=panel.loc[panel.t.lt("2007")&panel.ret.notna()].copy()
    months=days[~days.to_period("M").duplicated(keep="last")]
    loc=days.get_indexer(months)
    close=pd.Series(loc[1:]+1,index=months[:-1])
    panel["start_ix"]=panel.t.map(pd.Series(loc+2,index=months))
    panel["end_ix"]=panel.t.map(close)
    cutoff=days.get_loc(months[months>="2007"][0])
    panel=panel[panel.end_ix.le(cutoff)]
    # For this diagnostic only, use the same 63-session candidate window as LEDGER02.
    windows=[]
    for g in raw_events[raw_events.delistingdt.between("2001-01-01","2025-11-30")].itertuples():
        j=ids.get_indexer([g.permno])[0]
        if j<0:continue
        case=days.searchsorted(g.delistingdt)
        first=max(0,case-63)
        match=np.flatnonzero(np.isfinite(delret[first:case+1,j]))
        if len(match) and first+match[-1]<case:
            windows.append(dict(permno=g.permno,cache_ix=first+match[-1],raw_ix=case))
    w=pd.DataFrame(windows,columns=["permno","cache_ix","raw_ix"]).drop_duplicates()
    joined=panel.merge(w,on="permno",how="inner")
    obs=joined.cache_ix.between(joined.start_ix,joined.end_ix)
    leaked=obs & joined.raw_ix.gt(joined.end_ix)
    tests.append(dict(test="K9 label includes earlier cached DLRET across settlement cutoff",
              scope="65 archived training months",rows=int(leaked.sum()),
              result="FAIL_PIT" if leaked.any() else "NO_OBSERVED_CROSSING",
              evidence=f"{int(obs.sum())} archived label rows overlap earlier cached event candidate; raw event dates only, vendor arrival unobserved"))
    tests.append(dict(test="future delist dates vs cache",scope="2001–2025 on frozen cache IDs",
             rows=len(w),result="EARLIER_CACHE_CANDIDATES" if len(w) else "NO_OBSERVED_EARLY_DATE",
             evidence="Match latest nonmissing cached DLRET within previous 63 sessions; repeated events require identity proof"))

    securities=pd.read_parquet(D01/"V10_TARGET_INSTRUCTIONS.parquet",columns=["permno"]).permno.unique()
    market=Market(securities)
    for name,date,permno in [("TSLA","2020-08-31",93436),("GE","2021-08-02",12060)]:
        day=days.get_loc(date); j=market.ids.get_loc(permno)
        prior=market.cfacshr[day-1,market.pos].astype(float)
        s=market.session(day,prior.copy())
        future=market.cfacshr[day,market.pos].astype(float)
        expected=prior[j]/future[j]
        np.testing.assert_allclose(s[3][j],expected,rtol=0,atol=1e-12)
        # Prior session is evaluated before the future split factor is observed.
        f0=market.cfacshr[day-2,market.pos].astype(float)
        a=market.session(day-1,f0.copy())
        original_factor=market.cfacshr

        class FutureFactor:
            def __getitem__(self,key):
                value=original_factor[key]
                return value*9 if key[0]==day else value

        market.cfacshr=FutureFactor()
        try:
            b=market.session(day-1,f0.copy())
        finally:
            market.cfacshr=original_factor
        np.testing.assert_array_equal(a[3],b[3])
        tests.append(dict(test="frozen split session and history prefix",scope=name,date=date,case=permno,result="PASS",
                          evidence=f"Market.session reads current factor only; local split ratio {expected:g}; Raw/LEAN quantity/notional check"))
    mapping=pd.read_parquet(DATA/"Raw/compustat/crsp_secinfo.parquet",columns=[
        "permno","secinfostartdt","secinfoenddt","primaryexch","tradingstatusflg"])
    for c in ["secinfostartdt","secinfoenddt"]: mapping[c]=pd.to_datetime(mapping[c])
    cut=pd.Timestamp("2020-08-31")
    z=mapping[mapping.permno.isin([14593,93436,12060])].copy()
    z=z.dropna(subset=["secinfostartdt"])
    pick=lambda q:q[q.secinfostartdt.le(cut)&q.secinfoenddt.ge(cut)].sort_values(
        ["permno","secinfostartdt"]).drop_duplicates("permno",keep="last")
    before=pick(z)
    future=z[z.secinfostartdt.gt(cut)].assign(primaryexch="FUTURE",tradingstatusflg="X")
    pd.testing.assert_frame_equal(before,pick(pd.concat([z[z.secinfostartdt.le(cut)],future])))
    tests.append(dict(test="future security mapping flags",scope="AAPL TSLA GE real history",
        date=cut,rows=len(before),result="PASS",evidence="Use effective intervals and latest start; perturb only records whose start follows cutoff"))
    # Direct single-session perturb of the frozen event classifier, without altering arrays.
    candidate=w[w.raw_ix>=days.searchsorted(pd.Timestamp("2010-01-01"))]
    for hit in candidate.head(20).itertuples():
        if hit.permno not in market.ids:continue
        j=market.ids.get_loc(hit.permno)
        if j not in market.backdated.get(hit.cache_ix,{}):continue
        before=market.cfacshr[hit.cache_ix-1,market.pos].astype(float)
        first=market.session(hit.cache_ix,before.copy())
        saved=market.backdated[hit.cache_ix].pop(j)
        try:
            truncated=market.session(hit.cache_ix,before.copy())
        finally:
            market.backdated[hit.cache_ix][j]=saved
        if first[4][j]!=truncated[4][j]:
            tests.append(dict(test="delete future raw delist match, frozen cache retained",scope="production ledger branch",
                              case=hit.permno,date=days[hit.cache_ix],result="FAIL_PIT",
                              evidence=f"Future raw match on {days[hit.raw_ix].date()} changes earlier event/eligibility; recompute from ordinary RET without backward join"))
            break
    # Force the raw date of one genuine single-event row one session into the
    # future, leaving the stored Clean return as it was. Then truncate that
    # new future raw row and run the actual classifier on the earlier session.
    sample=held[held.same_day_cached_dl.notna() & held.event_marked].iloc[0]
    idx=days.get_loc(sample.date); j=market.ids.get_loc(sample.permno)
    ordinary=market.cfacshr[idx-1,market.pos].astype(float)
    due=market.events[idx].pop(j)
    tagged=market.backdated.get(idx,{}).pop(j,None)
    try:
        market.backdated.setdefault(idx,{})[j]=sample.same_day_cached_dl
        full=market.session(idx,ordinary.copy())
        market.backdated[idx].pop(j)
        truncated=market.session(idx,ordinary.copy())
    finally:
        market.events[idx][j]=due
        if tagged is not None:
            market.backdated[idx][j]=tagged
    assert not full[4][j] and truncated[4][j]
    tests.append(dict(test="perturbed future raw date, followed by history truncate",scope="local mechanism using real cached same-day event",
        case=int(sample.permno),date=sample.date,result="FAIL_PIT_MECHANISM",amount=sample.claim,
        evidence="Full cache plus artificial future link suppresses earlier fallback; truncating just the future raw record triggers fallback. No early-date held cases in observed L2."))
    pd.DataFrame(tests).to_csv(HERE/"PIT_RAW_EVENT_CHECKPOINT.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(diff).to_csv(HERE/"RAW_EVENT_DIFF_CHECKPOINT.csv",index=False,encoding="utf-8-sig")
    print(pd.DataFrame(tests).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
