"""Rebuild daily capital pools from saved positions, cash and timed events."""
import duckdb
from run_final import HERE,P2,OUT,FINAL,BASELINE
from run_ledger02 import BASE,INITIAL,TOL,csv,np,pd


def evidence_by_day(values,key,days):
    return values.groupby(key).sum().reindex(days,fill_value=0.)


def capital_readback(folder,stem):
    d=pd.read_parquet(folder/f"{stem}_DAILY.parquet").set_index("date")
    ev=pd.read_parquet(folder/f"{stem}_EVENTS.parquet")
    con=duckdb.connect(config={"threads":2,"memory_limit":"800MB"})
    sql="""
      SELECT date,
          SUM(GREATEST(prev_shares * prior_mark, 0.0)) AS long_open,
          SUM(GREATEST(-prev_shares * prior_mark, 0.0)) AS short_open,
          SUM(GREATEST(-prev_shares * prior_mark, 0.0) * borrow_rate) AS short_rate_base,
          SUM(stock_pnl) AS stock_total_pnl,
          SUM(distribution) AS ordinary_distribution,
          SUM(CASE WHEN event THEN claim - prev_shares * split * mark ELSE 0.0 END) AS delisting_economic_pnl
      FROM read_parquet(?) GROUP BY date ORDER BY date
    """
    inv=con.execute(sql,[str(folder/f"{stem}_INVENTORY.parquet")]).df().set_index("date")
    con.close()
    inv.index=pd.DatetimeIndex(inv.index).as_unit("ns")
    assert inv.index.equals(d.index)
    day=d.index
    new=ev.set_index("date").loan_basis
    rel=ev.dropna(subset=["release_date"]).set_index("release_date").loan_basis
    added=evidence_by_day(new,"date",day)
    released=evidence_by_day(rel,"release_date",day)
    close=(added-released).cumsum()
    open_retired=close.shift(fill_value=0.)
    rate_base=ev.loan_basis*ev.annual_tier
    plus=rate_base.groupby(ev.date).sum().reindex(day,fill_value=0.)
    minus=rate_base.groupby(ev.release_date).sum().reindex(day,fill_value=0.)
    retired_fee=(plus-minus).cumsum().shift(fill_value=0.)/252
    ordinary_fee=inv.short_rate_base/252
    proceeds=inv.short_open+open_retired
    stock_margin=.15*proceeds
    fut_margin=.10*d.future_open.abs()
    required=proceeds+stock_margin+fut_margin
    needed=(required-d.cash_open).clip(lower=0.)
    borrowed=np.minimum(.85*inv.long_open,needed)
    shortage=needed-borrowed
    free=d.cash_open+borrowed-required
    rf=csv(BASE/"d02/calendar.csv",index_col=0,parse_dates=True).rf.reindex(day)
    np.testing.assert_array_equal(rf,d.rf)
    pools=pd.DataFrame(dict(free_cash=free,short_proceeds=proceeds,stock_margin=stock_margin,
                            futures_margin=fut_margin,other=0.),index=day)
    interest=pools.mul(rf,axis=0)
    total=interest.sum(axis=1)
    finance_rf=rf*borrowed
    spread=.005/252*(borrowed+shortage)
    report=pd.DataFrame(dict(report_stem=stem,rf=rf,opening_cash=d.cash_open,opening_long=inv.long_open,
        opening_short=inv.short_open,opening_futures=d.future_open,opening_retired_borrow=open_retired,
        closing_retired_borrow=close,retired_basis_added=added,retired_basis_released=released,
        daily_accrual_loan=borrowed,shortage=shortage,pool_identity_error=pools.sum(axis=1)-(d.cash_open+borrowed),
        total_interest=total,ledger_interest=d.interest,interest_error=total-d.interest,
        financing_rf=finance_rf,financing_spread=spread,financing=finance_rf+spread,
        financing_error=finance_rf+spread-d.financing,ordinary_borrow=ordinary_fee,
        ordinary_borrow_error=ordinary_fee-d.borrow,retired_borrow=retired_fee,
        retired_borrow_error=retired_fee-d.post_delist_borrow,ordinary_distribution=inv.ordinary_distribution,
        delisting_economic_pnl=inv.delisting_economic_pnl,
        ordinary_stock_pnl=inv.stock_total_pnl-inv.delisting_economic_pnl,
        cash_settlement=d.claim_cash_received))
    for field in pools:
        report[f"basis_{field}"]=pools[field]
        report[f"interest_{field}"]=interest[field]
    assert abs(d.before.iloc[0]-INITIAL)<1e-8
    for left,right in [(open_retired,d.retired_short_collateral_open),(close,d.retired_short_collateral),
                       (inv.stock_total_pnl,d.stock_gain),(inv.ordinary_distribution,d.distribution)]:
        np.testing.assert_allclose(left,right,rtol=0,atol=1e-7)
    money=report[[col for col in report if col.endswith("_error")]].abs().max()
    assert money.max()<=max(1e-6,d.before.min()*TOL),money
    return d,ev,report


def interest_tables(both):
    summaries=[]
    for _,_,d in both:
        for field in ["free_cash","short_proceeds","stock_margin","futures_margin","other"]:
            base=d[f"basis_{field}"]
            amount=d[f"interest_{field}"]
            summaries.append(dict(account=d.report_stem.iloc[0],component=field,
                sessions=len(amount),interest_usd=amount.sum(),mean_daily_basis_usd=base.mean(),
                max_abs_daily_basis_usd=base.abs().max(),rate_clock="observed daily RF on opening model balance"))
        for field in ["total_interest","ledger_interest","financing_rf","financing_spread","financing",
                      "ordinary_borrow","retired_borrow"]:
            summaries.append(dict(account=d.report_stem.iloc[0],component=field,sessions=len(d),
                                  interest_usd=d[field].sum()))
        for field in [c for c in d if c.endswith("_error")]:
            summaries.append(dict(account=d.report_stem.iloc[0],component=field,sessions=len(d),
                                  max_abs_reconciliation_error_usd=d[field].abs().max()))
    pd.DataFrame(summaries).to_csv(HERE/"INTEREST_RECONCILIATION.csv",index=False,encoding="utf-8-sig")
    pd.concat([x[2] for x in both]).reset_index().to_parquet(OUT/"DAILY_CAPITAL_RECON.parquet",index=False)


if __name__=="__main__":
    old=capital_readback(P2,BASELINE)
    new=capital_readback(OUT,FINAL)
    interest_tables([old,new])
