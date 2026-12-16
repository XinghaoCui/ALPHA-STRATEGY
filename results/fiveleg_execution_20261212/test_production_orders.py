import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from holdings_ledger import Month
from production_orders import audit_borrow, audit_orders, capacity_orders


def month(target, end, clock="next_close", fee=0):
    return Month(0.0, pd.Series(target, dtype=float), pd.Series(end, dtype=float),
                 internal_cost=fee, execution_clock=clock)


class OrdersTest(unittest.TestCase):
    def test_offset_and_exit_from_drift(self):
        idx = pd.to_datetime(["2020-01-31", "2020-02-28"])
        a, b = idx
        books = {"a": {a: month({1: 1, 2: -1}, {1: 1.1, 2: -1}),
                       b: month({}, {})},
                 "b": {a: month({1: -.5, 3: .5}, {1: -.55, 3: .5}, fee=.01),
                       b: month({1: 1}, {1: 1})}}
        weights = pd.DataFrame({"a": [.5, 0], "b": [.5, 1]}, index=idx)
        stats, order, targets, shorts, prod = audit_orders(books, weights, .001)
        np.testing.assert_allclose(stats.parent_notional.iloc[0], 1)
        np.testing.assert_allclose(stats.canceled_notional.iloc[0], .5)
        np.testing.assert_allclose(stats.production_cost.iloc[0], .006)
        self.assertAlmostEqual(targets[a].loc[1], .25)
        self.assertAlmostEqual(shorts[a].loc[("next_close", 2)], -.5)
        j = order.loc[order.formation_date.eq(b)].set_index("permno")
        self.assertAlmostEqual(j.loc[2, "signed_order"], .5 / (1 + prod.loc[a, "net"]))
        self.assertAlmostEqual(j.loc[1, "signed_order"], 1 - .275 / (1 + prod.loc[a, "net"]))

    def test_different_sessions_do_not_cross(self):
        t = pd.Timestamp("2020-01-31")
        books = {"a": {t: month({1: 1}, {1: 1}, "next_open")},
                 "b": {t: month({1: -1}, {1: -1})}}
        stat, orders, _, _, _ = audit_orders(books, pd.DataFrame({"a": [1], "b": [1]}, index=[t]), .001)
        self.assertEqual(stat.canceled_notional.iloc[0], 0)
        self.assertEqual(set(orders.execution_clock), {"next_open", "next_close"})

    def test_adv_no_lookahead_and_missing(self):
        dates = pd.date_range("2020-01-01", periods=25)
        t = dates[19]
        prices = pd.DataFrame({1: 10., 2: 12., 3: 20.}, index=dates)
        dollars = pd.DataFrame({1: 100., 2: np.nan, 3: 500.}, index=dates)
        dollars.loc[dates[20]:, 1] = 1e8
        d = SimpleNamespace(dollarvol=dollars, close=prices)
        orders = pd.DataFrame(dict(formation_date=t, permno=[1, 2, "index_future"], signed_order=[-.2, .1, 1],
                                   prior_position=[.2, 0, 0], target_position=[0, .1, 1]))
        stats, tail = capacity_orders(orders, d, aum=1000)
        self.assertAlmostEqual(stats.participation_max.iloc[0], 2)
        self.assertAlmostEqual(stats.unfilled_3d.iloc[0], 285)
        self.assertAlmostEqual(stats.missing_notional.iloc[0], 100)
        self.assertEqual(tail.iloc[0]["type"], "exit")

    def test_distinguish_borrow_fallback_types(self):
        t = pd.Timestamp("2020-01-31")
        mcap = pd.DataFrame({1: [1.], 2: [2.], 3: [3.], 4: [np.nan]}, index=[t])
        d = SimpleNamespace(mcap=mcap, univ=mcap.notna())
        idx = pd.MultiIndex.from_tuples([("next_close", 1), ("next_close", 4)], names=["execution_clock", "permno"])
        shorts = {t: pd.Series([-.1, -.02], index=idx)}
        get = audit_borrow(shorts, d, lambda caps: (1.5, 2.5)).iloc[0]
        self.assertFalse(get.tier_cutoff_fallback)
        self.assertTrue(get.fallback_flag)
        self.assertAlmostEqual(get.missing_cap_notional, .02)


if __name__ == "__main__":
    unittest.main()
