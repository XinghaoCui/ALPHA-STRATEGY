"""Reconcile daily transaction P&L; P03 capital accrual stays at monthly frequency."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from replay import ROOT, RUNS, load, save


def main(out):
    assert Path.cwd().resolve() == ROOT and out.parent == RUNS
    capital = pd.read_csv(out/"monthly_replayed_capital.csv",index_col=0,parse_dates=True)
    alloc = pd.read_csv(out/"replayed_capital_weights.csv",index_col=0,parse_dates=True)
    scaled = pd.read_csv(out/"core_scaling_and_hedge.csv",index_col=0,parse_dates=True)
    dates = pd.read_parquet(out/"combined_session_orders.parquet", columns=[
        "formation_date","execution_date","clock","modeled_order_cost"])
    f = pd.read_parquet(out/"05_daily_portfolio_ledger.parquet")
    order_cost = dates.groupby("execution_date").modeled_order_cost.sum()
    first = dates[dates.clock.eq("next_close")].groupby("formation_date").execution_date.first()
    ff = pd.read_parquet(load(out/"replay_input.json")["ff"],columns=["date","mktrf"]).set_index("date").mktrf.sort_index()
    h = []
    for t, start in first.items():
        last = f.loc[f.leg.eq("core") & f.book_formation_date.eq(t),"value_date"].max()
        r = ff.loc[(ff.index > start) & (ff.index <= last)]
        growth = (1+r).cumprod()
        prev = growth.shift(fill_value=1.)
        assert abs(float(growth.iloc[-1]-1.)-scaled.loc[t,"market"]) <= 1e-10
        value = r * prev * (-scaled.loc[t,"beta"]*scaled.loc[t,"leverage"]*alloc.loc[t,"core"])
        h.append(pd.DataFrame(dict(book_formation_date=t,value_date=value.index,raw_hedge_pnl=value.to_numpy())))
    h = pd.concat(h,ignore_index=True)

    def normalize(frame, raw, result):
        later = frame.value_date.dt.to_period("M") > frame.book_formation_date.dt.to_period("M")+1
        norm = (1+frame.book_formation_date.map(capital.ls_net)).where(later,1.)
        frame[result] = frame[raw] / norm
        frame["carry_after_end"] = frame[result].where(later,0.)
        return frame

    f = normalize(f,"raw_stock_pnl","stock_pnl")
    h = normalize(h,"raw_hedge_pnl","hedge_pnl")
    by = f.groupby("value_date")[["stock_pnl","carry_after_end"]].sum()
    by["hedge_pnl"] = h.groupby("value_date").hedge_pnl.sum()
    by["hedge_carry"] = h.groupby("value_date").carry_after_end.sum()
    for col in ("hedge_pnl","hedge_carry"):
        # Absent dates in the explicitly constructed hedge window have no hedge P&L.
        by[col] = by[col].fillna(0.)
    by["transaction_cost"] = order_cost.reindex(by.index, fill_value=0.)
    by["net_trading_pnl"] = by.stock_pnl+by.hedge_pnl-by.transaction_cost
    by["capital_nav"] = np.nan
    by["capital_accrual_status"] = "UNAVAILABLE_AT_SESSION_FREQUENCY"
    month = by.net_trading_pnl.groupby(by.index.to_period("M")).sum()
    expected = capital.ls_net.copy()
    expected.index = pd.PeriodIndex(pd.to_datetime(capital.realized_month,format="mixed"), freq="M")
    variance = month.reindex(expected.index)-expected
    by.reset_index().to_parquet(out/"daily_trading_nav_bridge.parquet",index=False)
    pd.concat({"p03_ls_net":expected,"daily_net_trading_total":month,"difference":variance},axis=1).to_csv(
        out/"daily_trading_monthly_reconciliation.csv")
    save(out/"daily_trading_checks.json",dict(days=len(by),months=len(expected),
        months_passed=int(variance.abs().le(1e-10).sum()),max_abs_error=float(variance.abs().max())))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out.resolve())
