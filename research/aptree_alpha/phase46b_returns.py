"""Phase 4.6B conditional return arithmetic and prior-pilot failure attribution."""
from pathlib import Path
import time

import numpy as np
import pandas as pd

from phase45 import formation_panel
from phase46b_keys import OUT, ROOT, resources
from pilot import membership
from ast import literal_eval

IDS=[12883,13791,45241]
PREVIOUS=Path("results/aptree_alpha_20261204/phase_04_05/run_001")

def compound(returns):
    return float(np.prod(1+np.asarray(returns,dtype=float))-1)

def case_review(events):
    old=Path("results/aptree_alpha_20261204/phase_04_06/run_001")
    source=pd.read_csv(old/"BROAD_DELISTING_CASES.csv")
    daily=pd.read_csv(PREVIOUS/"case_extended_daily_evidence.csv")
    status=pd.read_csv(PREVIOUS/"case_security_history.csv")
    timeline=[]
    figures=[]
    for permno in IDS:
        event=source.query("permno == @permno").iloc[0]
        frame=daily.query("permno == @permno").sort_values("date")
        closing=frame.loc[frame.date.eq("2014-06-30")].iloc[0]
        prior=frame.loc[frame.date.lt("2014-06-30"),"tot_ret"]
        june_regular=compound([*prior,closing.ret])
        june_clean=compound([*prior,closing.tot_ret])
        terminal=float(event.delret)
        np.testing.assert_allclose((1+june_regular)*(1+terminal),1+june_clean,atol=1e-12)
        np.testing.assert_allclose((1+closing.ret)*(1+terminal)-1,closing.tot_ret,atol=1e-12)
        snapshots=status[status.permno.eq(permno)]
        active=snapshots[(snapshots.secinfostartdt<="2014-06-30")&(snapshots.secinfoenddt>="2014-06-30")]
        july=snapshots[(snapshots.secinfostartdt<="2014-07-01")&(snapshots.secinfoenddt>="2014-07-01")]
        timeline.append(dict(permno=permno,last_regular_date=closing.date,last_regular_price=closing.prc,
            formation_cutoff="2014-06-30 close, academic diagnostic",delistingdt=event.delistingdt,
            deldlydt=event.deldlydt,delamtdt=event.delamtdt,delret=terminal,action=event.delactiontype,
            payment=event.delpaymenttype,successor=event.delpermno,distribution_amount=event.deldivamt,
            distribution_type=event.deldistype,next_price=event.delnextprc,raw_last_daily_flag="N",
            native_monthly_flag=None,native_june=None,native_july=None,clean_june=june_clean,
            clean_july=None,formation_status="|".join(active.tradingstatusflg),
            july_first_status="|".join(july.tradingstatusflg),
            july_end_status="no active interval observed"))
        figures.append(dict(permno=permno,r1_june=None,r1_july=None,r2_june_regular=june_regular,
            r2_july_terminal_component=terminal,r2_july_new_holding_return=None,
            r3_june_clean=june_clean,r3_july_missing=True,
            june_r2_minus_r3=june_regular-june_clean,
            combined_wealth_r2=(1+june_regular)*(1+terminal),
            combined_wealth_r3=1+june_clean))
    pd.DataFrame(timeline).to_csv(OUT/"DELISTING_EVENT_TIMELINE.csv",index=False)
    frame=pd.DataFrame(figures)
    frame.to_csv(OUT/"JUNE_JULY_RETURN_RECONCILIATION.csv",index=False)
    # This is an equal-capital June-start forensic basket, with no July rebalance.
    june_regular=1+frame.r2_june_regular
    combined=frame.combined_wealth_r2.mean()
    rows=[]
    for version,june,july,both,note in [
        ("R1",None,None,None,"native rows unavailable"),
        ("R2",june_regular.mean()-1,combined/june_regular.mean()-1,combined-1,
         "terminal-only July component on existing positions; hypothetical identical reinvestment"),
        ("R3",frame.r3_june_clean.mean(),None,frame.combined_wealth_r3.mean()-1,
         "backdated June; combined wealth is June terminal proceeds with zero further accrual assumption")]:
        rows.append(dict(version=version,basket="equal capital June-start; three security diagnostics",
                         june_return=june,july_return_or_component=july,
                         combined_return_assumed=both,note=note))
    pd.DataFrame(rows).to_csv(OUT/"RETURN_SPECIFICATION_COMPARISON.csv",index=False)

def failures(events):
    begin=time.perf_counter()
    free,_=resources()
    monthly=pd.read_csv(PREVIOUS/"MONTHLY_DATA_COVERAGE.csv")
    nodes=pd.read_csv(PREVIOUS/"NODE_RETURN_RECONCILIATION.csv")
    rows=[]
    summaries=[]
    for month, prior in nodes.groupby("month"):
        period=pd.Period(month,freq="M")
        formation=pd.Timestamp(monthly.loc[monthly.month.eq(month),"formation"].iloc[0])
        panel,features,_=formation_panel(ROOT,formation,period.end_time.normalize())
        assert len(panel)==monthly.loc[monthly.month.eq(month),"eligible"].iloc[0]
        cap=panel.LME.to_numpy()
        ret=panel.realized.to_numpy()
        month_records=[]
        errors=[]
        for row in prior.itertuples():
            mask=membership(features,literal_eval(row.path))
            assert mask.sum()==row.stocks
            bad=mask&~np.isfinite(ret)
            if np.isfinite(row.gross):
                replay=float(cap[mask]@ret[mask]/cap[mask].sum())
                np.testing.assert_allclose(replay,row.gross,rtol=0,atol=1e-12)
                errors.append(abs(replay-row.gross))
                continue
            ids=panel.index[bad].tolist()
            match=events[events.permno.isin(ids)&events.delistingdt.between(
                formation,period.end_time.normalize())]
            matched=set(match.permno)
            affected_weight=float(cap[bad].sum()/cap[mask].sum()) if mask.any() else 0.0
            if not mask.any():
                reason="empty_node"
            elif not matched:
                reason="no_realized_return_and_no_matching_local_event"
            elif len(matched)<len(ids):
                reason="mixed_delisting_and_unexplained_missing"
            else:
                reason="dated_delisting_event_matched_return_policy_pending"
            record=dict(month=month,node=row.path,cause=reason,affected_securities=len(ids),
                        affected_weight=affected_weight,permnos=" ".join(map(str,ids)),
                        event_matched_permnos=" ".join(map(str,sorted(matched))),resolved=False,
                        uncertainty="production timing and holdings policy not verified")
            rows.append(record)
            month_records.append(record)
        summaries.append(dict(month=month,prior_nodes=len(prior),prior_calculable=prior.gross.count(),
            replay_nodes=len(prior),replay_calculable=len(prior)-len(month_records),
            eligible=len(panel),eligible_change=0,formation_cap=float(cap.sum()),
            missing_formation_cap=float(cap[~np.isfinite(ret)].sum()),
            max_abs_replay_difference=max(errors,default=None),
            mean_abs_replay_difference=float(np.mean(errors)) if errors else None,
            promoted_r1_or_r2_nodes=0))
        print(month,len(month_records),flush=True)
    assert len(rows)==729
    pd.DataFrame(rows).to_csv(OUT/"NODE_FAILURE_CLASSIFICATION.csv",index=False)
    pd.DataFrame(summaries).to_csv(OUT/"PILOT_VERSION_COMPARISON.csv",index=False)
    (OUT/"PILOT_REPLAY_RESOURCES.txt").write_text(
        f"available_bytes={free}\npeak_process_bytes={resources()[1]}\nseconds={time.perf_counter()-begin}\n")

def main():
    events=pd.read_csv(ROOT/"Supplement_data_IPCA/crsp_stkdelists_allpermno_2000_2025.csv",
                       parse_dates=["delistingdt"])
    case_review(events)
    failures(events)

if __name__=="__main__":
    main()

