"""Independent dollar ledger for close NAV, next-open carry and dated membership.

Run without arguments for synthetic checks. During a real run pass the in-memory
books and allocation to reconcile(books, weights), avoiding a second history build.
"""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from holdings_ledger import Month, combined_net, freq_dates, monthly_book
from overnight_smallcap_leg import decision_pools, frozen_signal_at_decisions


def reconcile(books, weights, cost=.001, observed=None):
    """Independent absolute-dollar accounting against the production normalized ledger."""
    observed = combined_net(books, weights, cost, details=True) if observed is None else observed
    nav, carried = 1., 0.
    inventory = {}
    rows = []
    for t, allocation in weights.dropna().iterrows():
        previous_nav = nav
        nav += carried
        carried = 0.
        targets, ends = {}, {}
        gross_dollars, internal_fees, internal_trades = 0., 0., 0.
        for name, weight in allocation.items():
            if weight == 0:
                continue
            m = books[name][t]
            capital = previous_nav * weight
            gross_dollars += capital * m.gross
            carried += capital * m.overnight_carry
            internal_fees += abs(capital) * m.internal_cost
            internal_trades += abs(capital) * m.internal_turnover
            clock = "open" if name == "small" else "close"
            for source, out in ((m.target, targets), (m.end_value, ends)):
                for ticker, amount in source.items():
                    key = clock, ticker
                    out[key] = out.get(key, 0.) + capital * amount
        traded = sum(abs(targets.get(i, 0.) - inventory.get(i, 0.)) for i in inventory.keys() | targets.keys())
        fees = traded * cost + internal_fees
        nav += gross_dollars - carried - fees
        rows.append((t, nav / previous_nav - 1, fees / previous_nav, (traded / 2 + internal_trades) / previous_nav))
        inventory = ends
    reference = pd.DataFrame(rows, columns=["date", "net", "cost", "turnover"]).set_index("date")
    if reference.empty:
        raise ValueError("No non-empty allocation to reconcile")
    reported = observed.loc[reference.index, reference.columns]
    np.testing.assert_allclose(reported, reference, atol=2e-11, rtol=1e-10)
    return (reported - reference).abs().max()


def synthetic():
    dates = pd.bdate_range("2019-01-01", "2019-04-30")
    me = freq_dates(dates, "M")
    cols = pd.Index(range(60))
    close = pd.DataFrame(100., index=dates, columns=cols)
    cap = close.copy()
    cap.loc[:, :] = np.arange(60)
    cap.loc[dates[dates.get_loc(me[0]) + 2]:, 15] = 100.
    candidates = pd.Series([me[0], dates[dates.get_loc(me[0]) + 2], me[1]])
    data = SimpleNamespace(close=close, mcap=cap)
    with patch("overnight_smallcap_leg.raw_price_panel", return_value=close):
        _, band = decision_pools(data, pd.DatetimeIndex(candidates), lo=10, top=55)
    sig = pd.DataFrame(1., index=me, columns=band.columns)
    elig = frozen_signal_at_decisions(sig, band.index, band)
    assert np.isfinite(elig.iloc[0].loc[15]) and pd.isna(elig.iloc[1].loc[15])
    u = pd.DataFrame(True, index=me, columns=cols)
    close.loc[dates[-1], 59] = 120.
    ret = close.pct_change().fillna(0.)
    opens = pd.DataFrame(100., index=dates, columns=cols)
    data = SimpleNamespace(close=close, ret=ret, univ=u)
    book = monthly_book(data, lambda t, i: np.arange(60), me, open_prices=opens)
    final = book[me[-2]]
    assert final.overnight_carry == 0.
    np.testing.assert_allclose(final.gross, .2/6)
    flat = pd.Series({5: .5})
    cashlike = Month(0., flat, flat)
    b = {"small": dict(zip(me, [Month(.1, flat, flat*1.2, overnight_carry=.08),
                               Month(-.04, flat, flat*.9, overnight_carry=-.03), final, cashlike])),
         "core": dict.fromkeys(me, cashlike)}
    w = pd.DataFrame({"small": [.8, .2, 0., 0.], "core": [.2, .8, .7, 0.]}, index=me)
    reconcile(b, w)
    print("PASS dated eligibility, terminal close, changing weights, cash and signed carry")


def actual_quarter():
    """Small CRSP acceptance fixture, fully fixed from the formation-day cross-section."""
    from data_loader import load_crsp
    from holdings_ledger import book_series

    t, end = pd.Timestamp("2023-12-29"), pd.Timestamp("2024-03-28")
    point = load_crsp(columns=["permno", "prc", "mvel1"], start=t, end=t)
    point = point[point.prc.abs().ge(5) & point.mvel1.notna()]
    ranked = point.sort_values(["mvel1", "permno"], ascending=[False, True])
    panel = ranked.iloc[1000:1060].set_index("permno")
    if len(panel) != 60 or not panel.index.is_unique:
        raise ValueError("Unexpected formation-day cross-section")
    cols = panel.index
    # Ranking is fixed on t; no requirement for each security to survive the quarter.
    raw = load_crsp(columns=["date", "permno", "tot_ret", "adjopen", "adjclose"],
                    permnos=cols.tolist(), start=t, end=end)
    ret = raw.pivot(index="date", columns="permno", values="tot_ret").sort_index().reindex(columns=cols)
    me = freq_dates(ret.index, "M")
    if len(me) != 4 or me[0] != t or me[-1] != end:
        raise ValueError("Incomplete CRSP validation fixture")
    d = SimpleNamespace(close=ret, ret=ret, univ=pd.DataFrame(True, index=me, columns=cols))
    score = panel.mvel1
    monthly = book_series(monthly_book(d, lambda date, i: score.values, [t], cost=.001), cost=.001)
    # Independent broker book in dollars. Six equal names per side, no orders after entry.
    seed = 1_000_000.
    top, bottom = cols[:6], cols[-6:]
    shares_value = pd.Series(0., index=cols)
    shares_value.loc[top] = seed / 6
    shares_value.loc[bottom] = -seed / 6
    cash = seed - 2 * seed * .001
    mtm = (1 + ret.loc[ret.index > t].fillna(0.)).cumprod().mul(shares_value, axis=1).sum(axis=1) + cash
    anchor_values = mtm.loc[me[1:]].values
    production = seed * (1 + monthly.net).cumprod().values
    np.testing.assert_allclose(production, anchor_values, atol=1e-7, rtol=1e-12)
    np.testing.assert_allclose(monthly.turnover, [1., 0., 0.], atol=1e-13)
    print("Actual dates:", [str(x.date()) for x in me])
    print("Long:", list(top), "Short:", list(bottom), "CRSP rows:", len(raw))
    print("Initial USD:", seed, "entry fees:", 2000., "terminal marked NAV:", float(production[-1]))
    print("Three net monthly returns:", monthly.net.tolist(), "max dollar difference:", float(max(abs(production-anchor_values))))

    op = raw.pivot(index="date", columns="permno", values="adjopen").reindex_like(ret)
    cp = raw.pivot(index="date", columns="permno", values="adjclose").reindex_like(ret)
    d.close = cp
    open_book = monthly_book(d, lambda date, i: score.values, me, open_prices=op)
    weights = pd.DataFrame({"small": [.8, .25, .65]}, index=me[:-1])
    reported = combined_net({"small": open_book}, weights)
    marked = seed * (1 + reported).cumprod()
    cash = seed
    market_value = pd.Series(0., index=cols)
    nav = seed
    daily_ends = []
    for i in range(1, len(ret)):
        day, prior_day = ret.index[i], ret.index[i-1]
        total = 1 + ret.loc[day].fillna(0.)
        if prior_day in weights.index:
            opening, closing = op.loc[day], cp.loc[day]
            intraday = (closing / opening).where((closing > 0) & (opening > 0), 1.)
            market_value *= total / intraday
            wanted = pd.Series(0., index=cols)
            capital = nav * weights.at[prior_day, "small"]
            wanted.loc[top], wanted.loc[bottom] = capital / 6, -capital / 6
            wanted = wanted.where(opening.gt(0) & np.isfinite(opening), 0.)
            order = wanted - market_value
            cash -= order.sum() + .001 * order.abs().sum()
            market_value = wanted * intraday
        else:
            market_value *= total
        nav = cash + market_value.sum()
        if day in me:
            daily_ends.append(nav)
    np.testing.assert_allclose(marked.values, daily_ends, atol=1e-7, rtol=1e-12)
    print("Changing-weight next-open stock book: monthly closing NAVs", daily_ends,
          "max dollar difference:", float(np.max(np.abs(marked.values - daily_ends))))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--actual-quarter", action="store_true")
    args = parser.parse_args()
    synthetic()
    if args.actual_quarter:
        actual_quarter()
