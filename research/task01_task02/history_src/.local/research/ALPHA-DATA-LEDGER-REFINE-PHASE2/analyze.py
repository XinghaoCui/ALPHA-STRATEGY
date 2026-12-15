"""Independent readback, order statistics and fixed-event sensitivity bridges."""
import argparse
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import duckdb
from run import OUT,HERE,LEDGER,csv
from run_ledger02 import BASE,BUDGET,INITIAL,TOL
from report_metrics import measure,daily_to_month
from reconcile import check_day
from events import payment_kind

PHASE1=HERE.parent/"ALPHA-DATA-LEDGER-REFINE"
sys.path.insert(0,str(PHASE1))
from ledger_stats import order_stats,long_stats,borrow_tiers

PATHS=("R0","R1","R2","R3","B","C","D","REFINE02")


def files(path,kind):
    return ((LEDGER/"artifacts"/f"L2_V10_ACCOUNT_{kind}.parquet") if path=="R0"
            else (OUT/f"{path}_V10_ACCOUNT_{kind}.parquet"))


def inputs(path):
    daily=pd.read_parquet(files(path,"DAILY"))
    if path=="R0":
        cols=["account","held_net","date","permno","claim","ledger_event_return","value_source","raw_return_available",
              "cached_delret","delactiontype","delreasontype","delpaymenttype","delstatustype",
              "economic_price_value","model_prior_short_notional","prev_shares","split"]
        evt=pd.read_parquet(PHASE1/"DELISTING_EVENT_AUDIT.parquet",columns=cols)
        evt=evt[evt.account.eq("L2_V10_ACCOUNT")&evt.held_net].copy()
        evt.rename(columns=dict(delactiontype="action",delreasontype="reason",delpaymenttype="payment",
                       delstatustype="status",ledger_event_return="delret",value_source="valuation_source"),inplace=True)
        evt["signed_exit_shares"]=evt.prev_shares*evt.split
        evt["loan_basis"]=evt.model_prior_short_notional
        evt["loan_shares"]=(-evt.signed_exit_shares).clip(lower=0)
        for name in ["settled_date","cash_proxy_date","release_date"]:
            evt[name]=pd.NaT
        evt["release_policy"]="frozen_model_ends_fee"
        daily["positive_claims"]=evt.claim.clip(lower=0).groupby(evt.date).sum().reindex(daily.date,fill_value=0).cumsum().to_numpy()
        daily["negative_claims"]=evt.claim.clip(upper=0).groupby(evt.date).sum().reindex(daily.date,fill_value=0).cumsum().to_numpy()
        daily["collateral_equity"]=daily.net_asset-daily.market-daily.claims.clip(lower=0)
        daily["buying_power"]=daily.collateral_equity-daily.required_margin
        for name in ["post_delist_borrow","retired_short_collateral","cumulative_cash_in","cumulative_cash_out"]:
            daily[name]=0.
    else:
        evt=pd.read_parquet(files(path,"EVENTS"))
    evt["payment_kind"]=evt.payment.map(payment_kind)
    evt["path"]=path
    evt["broker_cash_date"]=pd.NaT
    evt["broker_loan_release_date"]=pd.NaT
    evt["age_days"]=(evt.settled_date.fillna(daily.date.iloc[-1])-evt.date).dt.days
    evt["unsettled_claim"]=evt.claim.where(evt.settled_date.isna(),0.)
    return daily,evt


def reconcile(path,daily,events,orders):
    saved=files(path,"RECON")
    if path=="R0":
        existing=pd.read_parquet(saved)
        return existing[["nav_error","cash_error","return_error"]].abs().max().to_dict()
    assert daily.before.iloc[0]==INITIAL or abs(daily.before.iloc[0]-INITIAL)<1e-9
    assert not orders.duplicated(["date","permno"]).any()
    eligible=orders.reason.isin(["complete","PB_margin"])
    assert orders.loc[~eligible,"net_filled"].abs().max()<1e-9
    assert orders.loc[orders.flag.ne(1),"net_filled"].abs().max()<1e-9
    for leg in BUDGET:
        np.testing.assert_allclose(orders[f"{leg}_requested"],orders[f"{leg}_target_shares"]
            -orders[f"{leg}_drifted_shares"],atol=1e-10,rtol=0)
    signed=orders.net_filled*orders.close_mark
    fee_error=float((orders.fee-.001*signed.abs()).abs().max())
    day=pd.DatetimeIndex(daily.date)
    order_cash=signed.groupby(orders.date).sum().reindex(day,fill_value=0)
    order_fees=orders.fee.groupby(orders.date).sum().reindex(day,fill_value=0)
    last=None; prev=pd.Series(dtype=float); sums=[]; unit_errors=[]
    inv_columns=["date","permno","prev_shares","prior_mark","end_shares","split","event","net_fill","mark","fee",
                 "claim","distribution",*[name+"_shares" for name in BUDGET]]
    for batch in pq.ParquetFile(files(path,"INVENTORY")).iter_batches(batch_size=150_000,columns=inv_columns):
        part=batch.to_pandas()
        if last is not None:
            part=pd.concat([pending,part],ignore_index=True)
        other=part.date.iloc[-1]
        pending=part[part.date.eq(other)].copy()
        for date,g in part[part.date.ne(other)].groupby("date",sort=False):
            if not sums:
                initial_stock=np.dot(g.prev_shares,g.prior_mark)
                initial_error=abs(daily.cash_open.iloc[0]+initial_stock-INITIAL)
                assert initial_error<1e-7
            prev,row,error,leg_error=check_day(date,g,prev,BUDGET)
            sums.append(row)
            unit_errors.append((error,leg_error))
        last=other
    prev,row,error,leg_error=check_day(last,pending,prev,BUDGET)
    sums.append(row)
    unit_errors.append((error,leg_error))
    inv=pd.DataFrame(sums).set_index("date")
    assert inv.index.equals(day)
    d=daily.set_index("date")
    cash_set=(events.dropna(subset=["settled_date"]).groupby("settled_date").claim.sum().reindex(day,fill_value=0))
    cash_steps=(inv.distribution-order_cash-order_fees+d.interest-d.financing-d.borrow-d.borrow_penalty
                -d.post_delist_borrow-d.roll+d.future_open*d.hedge_return-d.market_transfer-d.market_fee-d.hedge_fee+cash_set)
    cash=d.cash_open.iloc[0]+cash_steps.cumsum()
    market=pd.Series(index=day,dtype=float)
    prior=0.
    for date,(ret,flow) in d[["market_return","market_transfer"]].iterrows():
        prior=prior*(1+ret)+flow
        market.loc[date]=prior
    claims=(inv.claim-cash_set).cumsum()
    nav=cash+inv.stock+market+claims
    ret=nav/nav.shift(fill_value=INITIAL)-d.net_asset/d.before
    errors=pd.DataFrame(dict(nav_error=nav-d.net_asset,cash_error=cash-d.cash,return_error=ret,
        claim_error=claims-d.claims,stock_fee_error=order_fees-inv.fees,cash_settlement_error=cash_set-d.claim_cash_received))
    money=errors.drop(columns="return_error").abs().max().max()
    assert money<=max(1e-6,d.before.min()*TOL) and fee_error<=1e-8,(path,money,fee_error)
    assert errors.return_error.abs().max()<=TOL and np.max(unit_errors)<=1e-8,(path,np.max(unit_errors))
    errors.reset_index().to_parquet(OUT/f"{path}_V10_ACCOUNT_RECON.parquet",index=False)
    return dict(**errors.abs().max().to_dict(),share_error=np.max(unit_errors),
                order_fee_identity=fee_error,max_nav_error_date=errors.nav_error.abs().idxmax().date(),
                initial_cash=daily.cash_open.iloc[0],initial_stock=initial_stock,initial_nav_error=initial_error)


def analyze(path):
    receipt=OUT/f"stats_{path}_COMPLETE"
    if receipt.exists():
        return
    daily,events=inputs(path)
    assert len(daily)==2724 and daily.month.nunique()==130
    orders=pd.read_parquet(files(path,"ORDERS"))
    a=order_stats(path,orders,daily)
    a.to_parquet(OUT/f"{path}_ORDER_STATS.parquet",index=False)
    recon=reconcile(path,daily,events,orders)
    active=events[events.settled_date.isna()]
    settled=events[events.settled_date.notna()]
    stats=dict(path=path,
      events=len(events),gross_created=events.claim.abs().sum(),pending_positive=active.claim.clip(lower=0).sum(),
      pending_negative=active.claim.clip(upper=0).sum(),pending_count=len(active),
      pending_age_median=active.age_days.median(),pending_age_p95=active.age_days.quantile(.95),
      pending_age_max=active.age_days.max(),
      unknown_valuation_abs=active.loc[active.delret.isna(),"claim"].abs().sum(),
      payment_count=len(settled),paid_positive=settled.claim.clip(lower=0).sum(),
      paid_negative=settled.claim.clip(upper=0).sum(),assumed_loan_count=events.loan_shares.gt(0).sum(),
      terminal_retired_short_basis=daily.retired_short_collateral.iloc[-1],**recon)
    events.to_parquet(OUT/f"{path}_EVENT_STATS.parquet",index=False)
    monthly=daily_to_month(daily)
    factors=csv(BASE/"d02/monthly_factors.csv",index_col=0)
    assert monthly.index.equals(factors.index)
    nav=daily.net_asset.copy()
    nav.attrs["first_return_multiplier"]=nav.iloc[0]/INITIAL
    metrics=measure(monthly,factors[["mktrf","smb","hml","rmw","cma","umd"]],path,"V10_ACCOUNT",nav)
    assert abs(monthly.opening_nav.iloc[0]-INITIAL)<1e-8
    metrics["end_nav"]=nav.iloc[-1]
    for field in ["post_delist_borrow","claim_cash_received"]:
        monthly[field]=daily.groupby("month")[field].sum()
        metrics[field]=daily[field].sum()
    net=a[a.leg.eq("NET")]
    o=net.groupby("month")[["eligible_submitted","external","fill","unfilled"]].sum()
    monthly["demand_coverage"]=o.fill/o.external
    monthly["eligible_fill_ratio"]=o.fill/o.eligible_submitted
    unmatched=net[net.side.ne("all_unique")].groupby("reason").unfilled.sum()
    for reason,val in unmatched.items():
        metrics[f"unfilled_{reason}"]=val
    metrics.update(demand_coverage=o.fill.sum()/o.external.sum(),eligible_fill_ratio=o.fill.sum()/o.eligible_submitted.sum(),
                   worst_month=monthly.demand_coverage.idxmin(),worst_month_coverage=monthly.demand_coverage.min(),
                   parent_orders=net.loc[net.side.eq("all_unique"),"parents"].sum(),**{k:v for k,v in stats.items() if k!="path"})
    monthly.assign(path=path).to_csv(OUT/f"{path}_MONTHLY.csv")
    pd.DataFrame([metrics]).to_csv(OUT/f"{path}_COMPARISON.csv",index=False)

    con=duckdb.connect(config={"threads":2,"memory_limit":"600MB"})
    tiers=borrow_tiers(con,files(path,"INVENTORY"))
    tiers["tier_bp"]=(10000*tiers.borrow_rate).round().astype(int)
    pivot=tiers.pivot(index="date",columns="tier_bp",values="short_basis").reindex(daily.date).fillna(0.)
    for tier in (50,150,350):
        daily[f"short_basis_{tier}bp"]=pivot.reindex(columns=[tier],fill_value=0)[tier].to_numpy()
        daily[f"borrow_{tier}bp"]=daily[f"short_basis_{tier}bp"]*(1 if path=="REFINE02" else .98)*tier/10000/252
    np.testing.assert_allclose(daily.borrow,daily[[f"borrow_{tier}bp" for tier in (50,150,350)]].sum(axis=1),atol=1e-8,rtol=0)
    daily["cash_restricted_model"]=daily.proceeds+daily.short_margin+daily.future_margin+1.15*daily.retired_short_collateral
    daily["gross_exposure"]=(daily.long+daily.short+daily.market+daily.future.abs())/daily.net_asset
    daily["net_exposure"]=(daily.long-daily.short+daily.market+daily.future)/daily.net_asset
    daily["gross_stock_ratio"]=(daily.long+daily.short)/daily.net_asset
    daily["free_cash_ratio"]=daily.free_cash/daily.net_asset
    daily["margin_utilization"]=daily.required_margin/daily.collateral_equity.where(daily.collateral_equity>0)
    daily["incremental_buying_power"]=daily.buying_power.clip(lower=0)/.151
    daily["total_stock_short_borrow"]=daily.borrow+daily.borrow_penalty+daily.post_delist_borrow
    daily["fees_and_financing"]=daily[["trade_fee","market_fee","hedge_fee","financing","roll"]].sum(axis=1)+daily.total_stock_short_borrow
    ordinary_full=sum(daily[f"short_basis_{tier}bp"]*tier/10000/252 for tier in (50,150,350))
    daily["estim_full_fee"]=daily.get("full_tier_borrow",ordinary_full)
    daily["proxy_bridge_delta"]=daily.total_stock_short_borrow-daily.estim_full_fee
    columns=["net_asset","long","short","market","future","gross_exposure","net_exposure","gross_stock_ratio",
        "free_cash","free_cash_ratio","cash","cash_restricted_model","required_margin","margin_utilization",
        "loan","shortfall","buying_power","incremental_buying_power","collateral_equity","proceeds",
        "positive_claims","negative_claims","gross_claims","unknown_claims","retired_short_collateral",
        "stale_value","BA_value","trade_fee","market_fee","hedge_fee","roll","interest","financing","borrow",
        "borrow_penalty","post_delist_borrow","total_stock_short_borrow","fees_and_financing","estim_full_fee",
        "proxy_bridge_delta",*[f"{x}_{t}bp" for x in ("short_basis","borrow") for t in (50,150,350)]]
    long_stats(path,daily,columns).to_parquet(OUT/f"{path}_ACCOUNT_STATS.parquet",index=False)
    bridges=[dict(path=path,type="fixed_inventory_fee_bridge",
                  total_historical=daily.total_stock_short_borrow.sum(),
                  total_full_tier=daily.estim_full_fee.sum(),difference=daily.proxy_bridge_delta.sum())]
    if path!="R0":
        dates=pd.DatetimeIndex(daily.date)
        pending=events.loc[events.loan_shares.gt(0)]
        after=dates.searchsorted(pending.date,side="right")
        for days in [30,90,365,None]:
            until=(dates.searchsorted(pending.date+pd.Timedelta(days=days),side="right")
                   if days is not None else len(dates))
            sessions=until-after
            cashfee=pending.loan_basis*(.98*pending.annual_tier+.0004)/252
            full=pending.loan_basis*pending.annual_tier/252
            bridges.append(dict(path=path,type="post_exit_fixed_events_to_end" if days is None else "post_exit_fixed_events",
                   extension_calendar_days=days,events=len(pending),fee_days=sessions.sum(),
                   total_historical=np.dot(cashfee,sessions),total_full_tier=np.dot(full,sessions)))
        if len(settled):
            delay=dates.searchsorted(settled.settled_date+pd.Timedelta(days=30))
            due=dates.searchsorted(settled.settled_date)
            carry=np.maximum(delay-due,0)
            in_window=delay<len(dates)
            bridges.append(dict(path=path,type="payment_fixed_events_delay_30d",extension_calendar_days=30,
               events=len(settled),event_business_days=carry.sum(),terminal_additional_receivable=settled.claim[~in_window].clip(lower=0).sum(),
               terminal_additional_payable=settled.claim[~in_window].clip(upper=0).sum(),
               additional_signed_dollar_days=np.dot(settled.claim,carry),
               gross_delayed_dollar_days=np.dot(settled.claim.abs(),carry)))
    pd.DataFrame(bridges).to_csv(OUT/f"{path}_BORROW_SENSITIVITY.csv",index=False)
    print(path,metrics["cagr"],metrics["excess_sharpe"],recon,flush=True)
    receipt.touch()


def combine():
    for final,base in [("SETTLEMENT_COMPARISON.csv","COMPARISON.csv"),("ACCOUNT_MONTHLY.csv","MONTHLY.csv"),
                       ("BORROW_SENSITIVITY.csv","BORROW_SENSITIVITY.csv")]:
        frames=[pd.read_csv(OUT/f"{p}_{base}") for p in PATHS if (OUT/f"stats_{p}_COMPLETE").exists()]
        pd.concat(frames,ignore_index=True).to_csv(HERE/final,index=False,encoding="utf-8-sig")
    for final,base in [("SETTLEMENT_EVENTS.parquet","EVENT_STATS.parquet"),
                       ("ACCOUNT_STATISTICS.csv","ACCOUNT_STATS.parquet"),("ORDER_ATTRIBUTION.parquet","ORDER_STATS.parquet")]:
        frames=[pd.read_parquet(OUT/f"{p}_{base}") for p in PATHS if (OUT/f"stats_{p}_COMPLETE").exists()]
        joined=pd.concat(frames,ignore_index=True)
        if final.endswith(".csv"):
            joined.to_csv(HERE/final,index=False,encoding="utf-8-sig")
        else:
            joined.to_parquet(HERE/final,index=False)
    events=pd.read_parquet(HERE/"SETTLEMENT_EVENTS.parquet")
    events.assign(gross=events.claim.abs()).groupby(
        ["path","action","reason","payment","status","payment_kind"],dropna=False).agg(
        events=("permno","count"),gross=("gross","sum"),net=("claim","sum"),
        pending=("unsettled_claim","sum")).to_csv(HERE/"CIZ_EVENT_CLASSIFICATION.csv",encoding="utf-8-sig")
    old=events[events.path.eq("R0")].copy()
    old["cache_value_present"]=old.cached_delret.notna()
    old["frozen_value_present"]=old.delret.notna()
    old.assign(gross=old.claim.abs()).groupby(["raw_return_available","cache_value_present","frozen_value_present"]).agg(
        events=("permno","count"),gross=("gross","sum"),net=("claim","sum")).to_csv(
        HERE/"CIZ_RAW_CACHE_CROSSWALK.csv",encoding="utf-8-sig")
    old.loc[old.cache_value_present.ne(old.raw_return_available)|~old.frozen_value_present].to_csv(
        HERE/"CIZ_RAW_CACHE_EXCEPTIONS.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("paths",nargs="*",default=list(PATHS))
    parser.add_argument("--no-combine",action="store_true")
    args=parser.parse_args()
    for path in args.paths:
        if path=="R0" or (OUT/f"{path}_V10_ACCOUNT_COMPLETE").exists():
            analyze(path)
    if not args.no_combine:
        combine()
