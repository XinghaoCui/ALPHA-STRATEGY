"""Independent acceptance readback from immutable inventory, orders and events."""
import duckdb
import numpy as np
import pandas as pd
from review_events import HERE,FINAL,P2,PATHS,KEY,DOLLAR_TOL

WORKBENCH=HERE.parents[2]
DATA01=HERE.parent/"ALPHA-DATA-01/artifacts"
CAL=WORKBENCH/".local/V10-20261212-01/d02"
LEGS=["core","ibes","wq40Q","neissQ","ipca"]
START=1e6


def event_series(e,date,securities,days):
    return securities.groupby(e[date]).sum().reindex(days,fill_value=0.)


def inventory_aggregate(stem):
    con=duckdb.connect(config={"threads":2,"memory_limit":"600MB"})
    leg_sum=" + ".join(f'"{l}_shares"' for l in LEGS)
    q=f"""
       SELECT date, sum(end_shares * mark) closing_stock, sum(prev_shares * prior_mark) opening_stock,
         sum(greatest(prev_shares*prior_mark,0.0)) opening_long,
         sum(greatest(-prev_shares*prior_mark,0.0)) opening_short,
         sum(greatest(end_shares*mark,0.0)) closing_long,
         sum(greatest(-end_shares*mark,0.0)) closing_short,
         sum(greatest(-prev_shares*prior_mark,0.0)*borrow_rate) borrow_annual_dollars,
         sum(net_fill*mark) signed_trade, sum(fee) trading_fee,
         sum(distribution) operating_distribution, sum(claim) claims_started,
         sum(stock_pnl) stock_pnl,
         sum(CASE WHEN event THEN claim-prev_shares*split*mark ELSE 0.0 END) delisting_pnl,
         max(abs(end_shares-({leg_sum}))) leg_share_error,
         max(abs(end_shares-CASE WHEN event THEN 0.0 ELSE prev_shares*split END-net_fill)) split_fill_error,
         count(*)-count(DISTINCT permno) duplicate_security_rows
       FROM read_parquet(?) GROUP BY date ORDER BY date
    """
    g=con.execute(q,[f"{stem}_INVENTORY.parquet"]).df().set_index("date")
    con.close()
    g.index=pd.DatetimeIndex(g.index).as_unit("ns")
    return g


def orders_and_targets(stem,d,inv):
    out=pd.read_parquet(f"{stem}_ORDERS.parquet")
    assert not out.duplicated(KEY).any()
    cal=d.reset_index()[["date","formation","month"]]
    first=cal.groupby("month").date.first()
    assert sorted(out.date.unique())==sorted(first.tolist())
    executions=out.merge(cal,on=["date","formation"],how="left",validate="m:1")
    assert executions.month.notna().all()
    ineligible=~out.reason.isin(["complete","PB_margin"])
    assert out.loc[ineligible,"net_filled"].abs().max()==0.
    qty=out.net_filled.to_numpy()
    price=out.close_mark.to_numpy()
    fee=np.abs(qty*price)*.001
    np.testing.assert_allclose(out.fee,fee,rtol=0,atol=1e-8)
    byday=(out.net_filled*out.close_mark).groupby(out.date).sum().reindex(d.index,fill_value=0.)
    np.testing.assert_allclose(byday,inv.signed_trade,rtol=0,atol=1e-7)
    for leg in LEGS:
        np.testing.assert_allclose(out[f"{leg}_requested"],out[f"{leg}_target_shares"]-out[f"{leg}_drifted_shares"],
                                   atol=1e-10,rtol=0)
    np.testing.assert_allclose(out[[f"{leg}_internal" for leg in LEGS]].sum(axis=1),0,atol=1e-9,rtol=0)
    np.testing.assert_allclose(out[[f"{leg}_filled" for leg in LEGS]].sum(axis=1),qty,atol=1e-9,rtol=0)

    inst=pd.read_parquet(P2/"artifacts/REFINE02_V10_TARGET_INSTRUCTIONS.parquet")
    deck=pd.read_csv(DATA01/"V10_FROZEN_BUDGET.csv",index_col=0,parse_dates=True,float_precision="round_trip")
    w=pd.read_csv(P2/"artifacts/OWN_RISK_W5.csv",index_col=0,parse_dates=True,float_precision="round_trip")
    decision=d.groupby("formation").before.first()
    assert w.index.equals(deck.index) and w.index.equals(decision.index)
    maximum=0.
    checked=0
    for leg,name in zip(LEGS,["Core","IBES6","Modified_WQ40Q","NEISSQ","K9"]):
        here=inst.loc[inst.leg.eq(name),["date","permno","new"]].rename(columns={"date":"formation"})
        assert not here.duplicated(["formation","permno"]).any(),leg
        paired=out[["formation","permno","ref_price",f"{leg}_target_shares",f"{leg}_drifted_shares"]].merge(
            here,on=["formation","permno"],how="left",validate="m:1")
        rebalance=paired.ref_price.gt(0)
        ratio=(w[leg]/deck[leg])*decision
        expected=paired.new.fillna(0.)*paired.formation.map(ratio)/paired.ref_price.where(rebalance)
        if leg in {"wq40Q","neissQ"}:
            carry=paired.formation.dt.month.mod(3).ne(0) | paired.formation.eq(w.index[0])
            budget_change=(w[leg]/w[leg].shift()).fillna(1.)
            expected.loc[carry]=paired.loc[carry,f"{leg}_drifted_shares"]*paired.loc[carry,"formation"].map(budget_change)
            rebalance |= carry
        delta=abs(expected[rebalance]-paired.loc[rebalance,f"{leg}_target_shares"])
        maximum=max(maximum,float(delta.max()))
        checked+=len(delta)
    assert maximum<1e-8,(stem,maximum)
    gross=abs(out.net_requested*out.ref_price)+out.missing_target_dollars
    fills=abs(out.net_filled*out.ref_price)
    np.testing.assert_allclose((gross-fills).groupby(out.date).sum().reindex(d.index,fill_value=0.),d.unfilled,atol=1e-6,rtol=0)
    return dict(checked_target_field_rows=checked,max_target_shares_error=maximum,
                order_stock_fee_error=float(abs(out.fee-fee).max()),
                unique_net_parents=int(gross.gt(1e-8).sum()))


def report_interest(account,amounts,reference,d):
    ledger=pd.read_csv(FINAL/"INTEREST_RECONCILIATION.csv")
    expected=ledger[ledger.account.eq(account+"_V10_ACCOUNT" if account=="FINAL" else "REFINE02_V10_ACCOUNT")]
    expected=expected.set_index("component").interest_usd.dropna()
    part=pd.read_parquet(FINAL/"artifacts/DAILY_CAPITAL_RECON.parquet")
    part=part[part.report_stem.eq(account+"_V10_ACCOUNT" if account=="FINAL" else "REFINE02_V10_ACCOUNT")].set_index("date")
    names={k:f"interest_{k}" for k in ("free_cash","short_proceeds","stock_margin","futures_margin","other")}
    names.update({x:x for x in ("total_interest","financing","ordinary_borrow","retired_borrow")})
    rows=[]
    for k,v in names.items():
        daily=amounts[k]
        against=reference[k] if k in reference else part[v]
        residual=(daily-against).abs()
        bad=residual[residual.gt(DOLLAR_TOL)]
        rows.append(dict(account=account,component=k,independent_total_usd=daily.sum(),
            comparison_total_usd=expected[k],difference_usd=daily.sum()-expected[k],
            maximum_daily_difference_usd=residual.max(),first_date_over_tolerance=None if bad.empty else str(bad.index[0].date())))
        assert bad.empty,(account,k)
    return rows


def validate_one(name,stem):
    d=pd.read_parquet(f"{stem}_DAILY.parquet").set_index("date")
    e=pd.read_parquet(f"{stem}_EVENTS.parquet")
    inv=inventory_aggregate(stem)
    days=d.index
    assert len(days)==2724 and d.month.nunique()==130 and inv.index.equals(days)
    assert inv.duplicate_security_rows.max()==0 and abs(d.before.iloc[0]-START)<1e-8
    assert inv[["leg_share_error","split_fill_error"]].abs().max().max()<1e-8
    # The opening book uses previous-close share marks, including actual startup inventory.
    np.testing.assert_allclose(inv.closing_stock.to_numpy()[:-1],inv.opening_stock.to_numpy()[1:],atol=1e-7,rtol=0)
    o=orders_and_targets(stem,d,inv)
    y=lambda col,series: event_series(e,col,series,days)
    started=e.claim
    paid=y("settled_date",started)
    expense=(y("date",e.loan_basis*e.annual_tier)-y("release_date",e.loan_basis*e.annual_tier))
    open_stock_loan=(y("date",e.loan_basis)-y("release_date",e.loan_basis)).cumsum().shift(fill_value=0)
    close_stock_loan=(y("date",e.loan_basis)-y("release_date",e.loan_basis)).cumsum()
    retired_fee=expense.cumsum().shift(fill_value=0)/252
    positive=(y("date",started.clip(lower=0))-y("settled_date",started.clip(lower=0))).cumsum()
    negative=(y("date",started.clip(upper=0))-y("settled_date",started.clip(upper=0))).cumsum()
    np.testing.assert_allclose(y("date",started),inv.claims_started,rtol=0,atol=1e-7)

    actual_rf=pd.read_csv(CAL/"calendar.csv",index_col=0,parse_dates=True,float_precision="round_trip").rf
    assert actual_rf.index.equals(days)
    np.testing.assert_array_equal(actual_rf,d.rf)
    basis_proceeds=inv.opening_short+open_stock_loan
    basis_stock_margin=.15*basis_proceeds
    basis_future_margin=.10*d.future_open.abs()
    required=basis_proceeds+basis_stock_margin+basis_future_margin
    financing_balance=np.minimum((required-d.cash_open).clip(lower=0),.85*inv.opening_long)
    shortage=(required-d.cash_open-financing_balance).clip(lower=0)
    free_balance=d.cash_open+financing_balance-required
    pools=pd.DataFrame(dict(free_cash=free_balance,short_proceeds=basis_proceeds,
        stock_margin=basis_stock_margin,futures_margin=basis_future_margin,other=0),index=days)
    assert pools[["short_proceeds","stock_margin","futures_margin"]].min().min()>=-DOLLAR_TOL
    interest=pools.mul(actual_rf,axis=0)
    financing=financing_balance*actual_rf+(financing_balance+shortage)*.005/252
    stock_fee=inv.borrow_annual_dollars/252
    interest["total_interest"]=interest.sum(axis=1)
    interest["financing"]=financing
    interest["ordinary_borrow"]=stock_fee
    interest["retired_borrow"]=retired_fee
    rows=report_interest(name,interest,dict(total_interest=d.interest,financing=d.financing,
                         ordinary_borrow=d.borrow,retired_borrow=d.post_delist_borrow),d)
    interest_cash=interest.total_interest
    roll=.002*d.future_open.abs()/252
    hedgain=d.future_open*d.hedge_return
    cash_steps=interest_cash-financing-stock_fee-retired_fee-roll+hedgain+inv.operating_distribution \
        -inv.signed_trade-inv.trading_fee-d.market_transfer-d.market_fee-d.hedge_fee+paid
    np.testing.assert_allclose(d.market_fee,.0001*d.market_transfer.abs(),atol=1e-9,rtol=0)
    np.testing.assert_allclose(d.hedge_fee,.001*abs(d.future-d.future_open-hedgain),atol=1e-9,rtol=0)
    reconstructed_cash=START-inv.opening_stock.iloc[0]+cash_steps.cumsum()
    compounded_market=(1+d.market_return).cumprod()
    market_value=compounded_market*(d.market_transfer/compounded_market).cumsum()
    net_claim=positive+negative
    nav=reconstructed_cash+inv.closing_stock+net_claim+market_value
    close_buying_power=nav-market_value-positive-.15*(inv.closing_long+inv.closing_short+close_stock_loan)-.10*d.future.abs()
    released=y("release_date",e.loan_basis)
    # Availability after the close's fills but before this session's final cash and loan changes.
    pre_receipt_headroom=(reconstructed_cash-paid+inv.closing_stock+negative+y("settled_date",started.clip(upper=0))
                         -.15*(inv.closing_long+inv.closing_short+close_stock_loan+released)-.10*d.future.abs())
    # Moving a booked claim to cash and releasing collateral can affect headroom but cancel from NAV.
    cash_counterpart=(positive+y("settled_date",started.clip(lower=0)))+(negative+y("settled_date",started.clip(upper=0)))
    nav_without_close_actions=reconstructed_cash-paid+cash_counterpart+inv.closing_stock+market_value
    errors=pd.DataFrame(dict(cash= reconstructed_cash-d.cash,opening_cash=reconstructed_cash.shift(
                    fill_value=START-inv.opening_stock.iloc[0])-d.cash_open,
        stock=inv.closing_stock-(d.long-d.short),claim=net_claim-d.claims,claim_receivable=positive-d.positive_claims,
        claim_payable=negative-d.negative_claims,cash_settlement=paid-d.claim_cash_received,market=market_value-d.market,
        retired_open=open_stock_loan-d.retired_short_collateral_open,retired_close=close_stock_loan-d.retired_short_collateral,
        pool_overlap=pools.sum(axis=1)-(d.cash_open+financing_balance),roll=roll-d.roll,
        release_settlement_nav_neutral=nav_without_close_actions-nav,nav=nav-d.net_asset,
        opening_nav=nav.shift(fill_value=START)-d.before,buying_power=close_buying_power-d.buying_power,
        net_daily_return=nav/nav.shift(fill_value=START)-d.net_asset/d.before))
    if "released_borrow_basis" in d:
        errors["released_basis"]=released-d.released_borrow_basis
        trading=d.requested.gt(1e-10)
        # A shortfall could be valid with forced reduction orders, but none was recorded on this path.
        assert (pre_receipt_headroom[trading]>=-DOLLAR_TOL).all()
        o["minimum_final_pre_receipt_margin_headroom_on_order_days"]=pre_receipt_headroom[trading].min()
    assert errors.drop(columns="net_daily_return").abs().max().max()<=DOLLAR_TOL,errors.abs().max()
    assert errors.net_daily_return.abs().max()<1e-10
    errors["account"]=name
    errors["pre_settlement_headroom_after_fills"]=pre_receipt_headroom
    errors["cash_transfer_ciz"]=paid
    errors["released_loan_basis"]=released
    stats=dict(account=name,max_abs_nav_error=float(errors.nav.abs().max()),
               largest_nav_error_day=str(errors.nav.abs().idxmax().date()),
               max_abs_cash_error=float(errors.cash.abs().max()),
               max_abs_return_error=float(errors.net_daily_return.abs().max()),
               max_abs_neutrality_error=float(errors.release_settlement_nav_neutral.abs().max()),
               first_nav_error_over_tolerance=None,
               max_abs_buying_power_error=float(errors.buying_power.abs().max()),
               max_share_error=float(inv[["leg_share_error","split_fill_error"]].abs().max().max()),
               cash_settlement_order_days=int((d.requested.gt(1e-10)&paid.abs().gt(1e-10)).sum()),
               loan_release_order_days=int((d.requested.gt(1e-10)&released.gt(1e-10)).sum()),**o)
    daily_facts=pd.DataFrame(dict(account=name,nav=nav,
        gross_stock_exposure=(d.long+d.short)/nav,
        net_stock_exposure=(d.long-d.short)/nav,market_exposure=d.market/nav,futures_exposure=d.future/nav,
        total_gross_exposure=(d.long+d.short+d.market+d.future.abs())/nav,
        net_exposure=(d.long-d.short+d.market+d.future)/nav,free_cash=d.free_cash,
        restricted_cash=d.proceeds+d.short_margin+d.future_margin+1.15*close_stock_loan,
        margin_utilization=d.required_margin/d.collateral_equity,capital_loan=d.loan,
        closing_retired_base=close_stock_loan,available_margin_headroom=close_buying_power))
    return errors,rows,stats,daily_facts


if __name__=="__main__":
    all_pass=[validate_one(*item) for item in PATHS]
    pd.concat([item[0] for item in all_pass]).reset_index().to_parquet(HERE/"DAILY_NAV_ACCEPTANCE.parquet",index=False)
    pd.DataFrame([r for item in all_pass for r in item[1]]).to_csv(HERE/"INTEREST_ACCEPTANCE.csv",index=False,encoding="utf8")
    pd.DataFrame([x[2] for x in all_pass]).to_csv(HERE/"ACCOUNT_ACCEPTANCE.csv",index=False,encoding="utf8")
    pd.concat([x[3] for x in all_pass]).groupby("account").agg(["mean","min","max"]).to_csv(
        HERE/"CAPITAL_METRICS_ACCEPTANCE.csv",encoding="utf8")
    print([x[2] for x in all_pass],flush=True)
