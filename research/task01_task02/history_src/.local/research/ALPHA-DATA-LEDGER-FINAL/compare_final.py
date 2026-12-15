"""Saved-output reconciliation, account comparisons and fixed-event fee timing."""
from run_final import HERE,OUT,P2,FINAL,BASELINE
from run_ledger02 import BASE,INITIAL,csv,np,pd
from reconcile_final import capital_readback,interest_tables
from report_metrics import daily_to_month,measure
import analyze as phase2_analyze


def account_metrics(data,event,mode,con):
    month=daily_to_month(data.reset_index())
    factors=csv(BASE/"d02/monthly_factors.csv",index_col=0)
    assert len(month)==130 and month.index.equals(factors.index)
    np.testing.assert_allclose(month.rf,factors.rf,rtol=0,atol=1e-12)
    nav=data.net_asset.copy()
    nav.attrs["first_return_multiplier"]=nav.iloc[0]/INITIAL
    stats=measure(month,factors[["mktrf","smb","hml","rmw","cma","umd"]],mode,"V10_ACCOUNT",nav)
    kept=event[event.settled_date.isna()]
    utilization=data.required_margin/data.collateral_equity
    stock_gross=(data.long+data.short)/data.net_asset
    month["coverage"]=1-month.unfilled/month.requested
    month["post_delist_borrow"]=data.groupby("month").post_delist_borrow.sum()
    month["cash_settlement"]=data.groupby("month").claim_cash_received.sum()
    m=con[con.leg.eq("NET")].groupby("month")[["external","eligible_submitted","fill"]].sum()
    np.testing.assert_allclose(month.coverage,m.fill/m.external,rtol=0,atol=1e-12)
    stats.update(end_nav=nav.iloc[-1],post_delist_borrow=data.post_delist_borrow.sum(),
        settled_events=int(event.settled_date.notna().sum()),released_loans=int(event.release_date.notna().sum()),
        open_loans=int((event.loan_shares.gt(0)&event.release_date.isna()).sum()),
        closing_retired_collateral=data.retired_short_collateral.iloc[-1],
        closing_retired_restricted_cash=1.15*data.retired_short_collateral.iloc[-1],
        pending_receivable=kept.claim.clip(lower=0).sum(),pending_payable=kept.claim.clip(upper=0).sum(),
        pending_events=len(kept),pending_age_max_days=(data.index[-1]-kept.date).dt.days.max(),
        cumulative_cash_in=data.cumulative_cash_in.iloc[-1],cumulative_cash_out=data.cumulative_cash_out.iloc[-1],
        margin_utilization_mean=utilization.mean(),margin_utilization_peak=utilization.max(),
        stock_gross_mean=stock_gross.mean(),free_cash_ratio_mean=(data.free_cash/data.net_asset).mean(),
        buying_power_mean=data.buying_power.mean(),buying_power_min=data.buying_power.min(),
        financed_days=int(data.loan.gt(0).sum()),coverage=m.fill.sum()/m.external.sum(),
        submitted_fill=m.fill.sum()/m.eligible_submitted.sum(),worst_month=month.coverage.idxmin(),
        worst_month_coverage=month.coverage.min(),
        net_parent_orders=int(con.loc[con.side.eq("all_unique"),"parents"].sum()))
    return stats,month.assign(account=mode)


def event_scenarios(d,events):
    sessions=d.index
    short=events[events.loan_shares.gt(0)].copy()
    start=sessions.searchsorted(short.date,side="right")
    after_cash=short.settled_date.notna()
    results=[]
    for setting in ("through_sample","cash_plus_0d","cash_plus_5_weekdays","cash_plus_30d","cash_plus_90d"):
        if setting=="through_sample":
            due=pd.Series(pd.NaT,index=short.index)
        elif setting=="cash_plus_5_weekdays":
            due=short.settled_date+pd.offsets.BDay(5)
        else:
            lag=int(setting.removeprefix("cash_plus_").removesuffix("d"))
            due=short.settled_date+pd.Timedelta(days=lag)
        release=sessions.searchsorted(due)
        valid=release<len(sessions)
        until=np.where(valid,release+1,len(sessions))
        if setting=="cash_plus_5_weekdays":
            np.testing.assert_array_equal(np.flatnonzero(valid),np.flatnonzero(short.release_date.notna()))
            np.testing.assert_array_equal(sessions[release[valid]],short.loc[valid,"release_date"])
        count=until-start
        assert (count>=0).all()
        cost=np.dot(count,short.loan_basis*short.annual_tier)/252
        results.append(dict(section="fixed_event_loan_sensitivity",account="V10-REFINE02-FINAL",
            case=setting,events=len(short),eligible_after_cash=int(after_cash.sum()),released_within_window=int(valid.sum()),
            accrued_sessions=count.sum(),post_delist_borrow_usd=cost,
            terminal_loan_basis_usd=short.loc[~valid,"loan_basis"].sum()))
        if setting=="cash_plus_5_weekdays":
            np.testing.assert_allclose(cost,d.post_delist_borrow.sum(),atol=1e-7,rtol=0)
    return results


def event_comparison(both):
    rows=[]
    for label,d,event in both:
        for (kind,verdict),g in event.groupby(["payment_kind","cash_evidence"],dropna=False):
            settled=g.settled_date.notna()
            released=g.release_date.notna()
            pending=g.loc[~settled]
            rows.append(dict(section="account_events",account=label,case=verdict,payment_kind=kind,
                events=len(g),gross_original_claim_usd=g.claim.abs().sum(),net_original_claim_usd=g.claim.sum(),
                settled_events=int(settled.sum()),settled_in_usd=g.claim[settled].clip(lower=0).sum(),
                settled_out_usd=-g.claim[settled].clip(upper=0).sum(),open_claims_abs_usd=pending.claim.abs().sum(),
                open_receivable_usd=pending.claim.clip(lower=0).sum(),open_payable_usd=-pending.claim.clip(upper=0).sum(),
                age_median_days=(d.index[-1]-pending.date).dt.days.median(),released_within_window=int(released.sum()),
                released_basis_usd=g.loc[released,"loan_basis"].sum(),terminal_loan_basis_usd=g.loc[~released,"loan_basis"].sum()))
    _,d,event=both[-1]
    rows.extend(event_scenarios(d,event))
    pd.DataFrame(rows).to_csv(HERE/"DELISTING_FINAL_COMPARISON.csv",index=False,encoding="utf-8-sig")


def main():
    base, old, old_interest=capital_readback(P2,BASELINE)
    daily, new, new_interest=capital_readback(OUT,FINAL)
    assert (OUT/f"{FINAL}_COMPLETE").is_file()
    assert base.index.equals(daily.index) and len(daily)==2724
    assert not new.duplicated(["date","permno"]).any() and new.ciz_deldlydt.notna().all()
    paid=new.settled_date.notna()
    released=new.release_date.notna()
    assert new.loc[paid,"cash_evidence"].eq("ciz_cash_final_consistent").all()
    assert new.loc[paid,"settled_date"].ge(new.loc[paid,"model_cash_information_date"]).all()
    assert new.loc[released,"loan_shares"].gt(0.).all()
    assert new.loc[released,"release_date"].ge(new.loc[released,"settled_date"]+pd.offsets.BDay(5)).all()
    old["cash_evidence"]="REFINE02_five_weekdays_from_event"
    interest_tables([(base,old,old_interest),(daily,new,new_interest)])
    old_orders=pd.read_parquet(P2/"REFINE02_ORDER_STATS.parquet")
    new_orders=pd.read_parquet(OUT/f"{FINAL}_ORDERS.parquet")
    cons=phase2_analyze.order_stats("FINAL",new_orders,daily.reset_index())
    cons.to_parquet(OUT/"FINAL_ORDER_ATTRIBUTION.parquet",index=False)
    # Scope the existing independent verifier to the new account's directory only.
    phase2_analyze.OUT=OUT
    recon=phase2_analyze.reconcile("FINAL",daily.reset_index(),new,new_orders)
    previous=pd.read_parquet(P2/f"{BASELINE}_RECON.parquet").drop(columns="date").abs().max().to_dict()
    a,month_a=account_metrics(base,old,"V10-REFINE02",old_orders)
    b,month_b=account_metrics(daily,new,"V10-REFINE02-FINAL",cons)
    a.update(previous)
    b.update(recon)
    merged=pd.DataFrame([a,b])
    numeric=merged.select_dtypes(include="number").columns
    change=(merged[numeric].iloc[1]-merged[numeric].iloc[0]).to_frame().T
    change.insert(0,"path","FINAL_minus_REFINE02")
    pd.concat([merged,change],ignore_index=True).to_csv(HERE/"FINAL_ACCOUNT_COMPARISON.csv",index=False,encoding="utf-8-sig")
    pd.concat([month_a,month_b]).rename_axis("month").to_csv(OUT/"FINAL_MONTHLY.csv",encoding="utf-8-sig")
    event_comparison([("V10-REFINE02",base,old),("V10-REFINE02-FINAL",daily,new)])
    print("Final NAV",b["end_nav"],"cash events",b["settled_events"],"loan releases",b["released_loans"],"diff",recon,flush=True)


if __name__=="__main__":
    main()
