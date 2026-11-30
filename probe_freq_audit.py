"""Synthetic tests of production calendars, portfolio returns and actual orders."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from holdings_ledger import Month, book_series, combined_net, freq_dates, monthly_book


def test_monthly_path():
    days = pd.bdate_range("2015-03-02", "2015-06-30")
    ret = pd.DataFrame(0.0, index=days, columns=range(50))
    me = freq_dates(days, "M")
    universe = pd.DataFrame(True, index=me, columns=ret.columns)
    d = SimpleNamespace(close=ret, ret=ret, univ=universe)
    rank = lambda t, i: np.arange(50)
    anchor = book_series(monthly_book(d, rank, me[[0, 3]], 0), 0)
    ret.loc[days[-1], range(45, 50)] = .3
    actual = book_series(monthly_book(d, rank, me[[0, 3]], 0), 0)
    np.testing.assert_allclose(actual.net.iloc[:-1], anchor.net.iloc[:-1])
    np.testing.assert_allclose(actual.net.values, [0, 0, .3])
    # Monthly rebalance after a +50% move in only one held asset.
    ret.iloc[:, :] = 0
    ret.loc[me[1], 49] = .5
    ledger = book_series(monthly_book(d, rank, me, 0), 0)
    assert ledger.turnover.iloc[1] > 0


def main():
    test_monthly_path()
    days = pd.bdate_range("1999-12-01", "2002-02-01")
    for f in ("W", "SM", "M", "Q"):
        dates = freq_dates(days, f)
        assert dates.is_monotonic_increasing and dates.is_unique
    # Missing the entry open keeps that name in cash; no redistribution to winners.
    days2 = pd.bdate_range("2019-01-01", "2019-04-02")
    close = pd.DataFrame(100., index=days2, columns=range(50))
    ret = close.pct_change().fillna(0.)
    me = freq_dates(days2, "M")
    d = SimpleNamespace(close=close, ret=ret, univ=pd.DataFrame(True, index=me, columns=close.columns))
    opens = close.copy()
    opens.loc[days2[days2.get_loc(me[0]) + 1], 49] = np.nan
    books_open = monthly_book(d, lambda t, i: np.arange(50), me, open_prices=opens)
    assert books_open[me[0]].target.loc[49] == 0
    assert books_open[me[0]].target.loc[48] == .2
    dates = pd.date_range("2020-01-31", periods=2, freq="ME")
    shares = pd.Series({11: .5, 22: -.5})
    m = Month(0., shares, shares)
    books = {leg: dict.fromkeys(dates, m) for leg in ["core", "wq40Q", "small"]}
    # Identical close-session sleeves have equal cost when only capital labels change.
    weights = pd.DataFrame([[1., 0.], [0., 1.]], index=dates, columns=["core", "wq40Q"])
    same = combined_net(books, weights)
    different = combined_net(books, weights.rename(columns={"wq40Q": "small"}))
    assert same.iloc[1] > different.iloc[1] + .001
    # At February close the prior small sleeve has a +20% move at the NEXT open.
    # Changing that move cannot change February closing equity or its close order.
    m0 = Month(.2, shares, shares * 1.2, overnight_carry=.2)
    snapshots = {}
    def capture(t, orders):
        snapshots[t] = orders.copy()
        return 0.
    b = {"small": {dates[0]: m0}, "core": {dates[1]: m}}
    w = pd.DataFrame([[1., 0.], [0., 1.]], index=dates, columns=["small", "core"])
    pnl = combined_net(b, w, order_cost=capture)
    np.testing.assert_allclose(pnl, [0, .2], atol=1e-12)
    np.testing.assert_allclose(snapshots[dates[1]].loc["close"].abs().sum(), 1.)
    from execution_capacity import fim_orders
    adv = pd.DataFrame(1e6, index=dates, columns=[11, 22])
    small = pd.DataFrame(False, index=dates, columns=[11, 22])
    orders = pd.Series({("open", 11): .01, ("close", 22): -.01, ("close", "index_future"): .1})
    hand = .01 * (10.25 + 2 + 10.25) * 1e-4 + .1 * .001
    np.testing.assert_allclose(fim_orders(dates[0], orders, 1e6, adv, small), hand)
    print("PASS calendar, future perturbation, name drift and execution-clock costs")


if __name__ == "__main__":
    main()
