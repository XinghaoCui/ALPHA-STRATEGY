# -*- coding: utf-8 -*-
"""X0 指增 next-close 执行回归（合成数据，不加载 CRSP）。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from benchmark import long_only_ledger
from next_day import ledger_lag
from factor_eval import forward_returns, forward_returns_next_close, forward_returns_delayed


def month_ends(days):
    return pd.DatetimeIndex(days.to_series().groupby([days.year, days.month]).max().values)


class TestNextCloseExecution(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2020-01-01", "2020-04-30")
        self.rebal = month_ends(self.days)[:4]  # Jan, Feb, Mar, Apr
        self.cols = [11]

    def test_default_first_earns_t2_not_execution_day(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=self.cols)
        i0 = self.days.get_loc(self.rebal[0])
        ret.iloc[i0 + 1, 0] = 1.00   # decision→execution: unavailable
        ret.iloc[i0 + 2, 0] = 0.10   # first earnable close-to-close
        w = pd.DataFrame(1.0, index=self.rebal, columns=self.cols)
        book = long_only_ledger(w, ret, self.rebal, cost=0.0)  # default lag1
        self.assertAlmostEqual(float(book["gross"].iloc[0]), 0.10, places=12)
        book0 = long_only_ledger(w, ret, self.rebal, cost=0.0, execution_lag=0)
        self.assertAlmostEqual(float(book0["gross"].iloc[0]), 1.20, places=12)

    def test_old_inventory_earns_execution_day_before_switch(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=[11, 22])
        i1 = self.days.get_loc(self.rebal[1])
        ret.iloc[i1 + 1, 0] = 0.10   # old A earns on next execution day
        ret.iloc[i1 + 1, 1] = 0.50   # new B entry-day move unavailable
        w = pd.DataFrame({11: [1.0, 0.0, 0.0, 0.0],
                          22: [0.0, 1.0, 1.0, 1.0]}, index=self.rebal)
        book = long_only_ledger(w, ret, self.rebal, cost=0.0, execution_lag=1)
        self.assertAlmostEqual(float(book["gross"].iloc[1]), 0.10, places=12)

    def test_forward_label_next_close_window(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=self.cols)
        i0 = self.days.get_loc(self.rebal[0])
        i1 = self.days.get_loc(self.rebal[1])
        ret.iloc[i0 + 1, 0] = 1.00
        ret.iloc[i0 + 2, 0] = 0.10
        ret.iloc[i1 + 1, 0] = 0.20   # next execution day: old-inventory carry
        d = SimpleNamespace(rebal=self.rebal, ret=ret)
        f1 = forward_returns_next_close(d, execution_lag=1)
        f0 = forward_returns(d)
        fd = forward_returns_delayed(d, execution_lag=1)
        self.assertAlmostEqual(float(f1.iloc[0, 0]), 0.10, places=12)
        self.assertAlmostEqual(float(f0.iloc[0, 0]), 1.20, places=12)
        self.assertAlmostEqual(float(fd.iloc[0, 0]), 1.10 * 1.20 - 1.0, places=12)
        self.assertTrue(pd.isna(f1.iloc[-1, 0]))

    def test_independent_daily_simulation_constant_weights(self):
        rng = np.random.default_rng(7)
        ret = pd.DataFrame(rng.normal(0.001, 0.01, (len(self.days), 2)),
                           index=self.days, columns=[11, 22])
        target = pd.Series({11: 0.4, 22: 0.6})
        w = pd.DataFrame([target] * len(self.rebal), index=self.rebal)
        book = long_only_ledger(w, ret, self.rebal, cost=0.0, execution_lag=1)
        prev = None
        for k, t in enumerate(self.rebal[:-1]):
            nxt = self.rebal[k + 1]
            i0 = self.days.get_loc(t)
            i1 = self.days.get_loc(nxt)
            if prev is None:
                nav_exec = 1.0
            else:
                drift = prev * (1.0 + ret.iloc[i0 + 1].values)
                nav_exec = float(drift.sum())
            cum = (1.0 + ret.iloc[i0 + 2:i1 + 1].values).prod(axis=0)
            end = target.values * nav_exec * cum
            expected = float(end.sum()) - 1.0
            self.assertAlmostEqual(float(book["gross"].iloc[k]), expected, places=12)
            prev = end / end.sum()

    def test_turnover_uses_drifted_inventory(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=[11, 22])
        i1 = self.days.get_loc(self.rebal[1])
        ret.iloc[i1 + 1, 0] = 0.10
        w = pd.DataFrame({11: [1.0, 1.0, 1.0, 1.0],
                          22: [0.0, 0.0, 0.0, 0.0]}, index=self.rebal)
        book = long_only_ledger(w, ret, self.rebal, cost=0.0, execution_lag=1)
        # Second period old A drifted to 100%; target still 100% A → zero trade.
        self.assertAlmostEqual(float(book["turnover"].iloc[1]), 0.0, places=12)

    def test_next_day_delegates(self):
        rng = np.random.default_rng(11)
        ret = pd.DataFrame(rng.normal(0.0, 0.01, (len(self.days), 2)),
                           index=self.days, columns=[11, 22])
        w = pd.DataFrame({11: [0.5] * 4, 22: [0.5] * 4}, index=self.rebal)
        a = ledger_lag(w, ret, self.rebal, cost=0.001, lag=1)
        b = long_only_ledger(w, ret, self.rebal, cost=0.001, execution_lag=1)
        pd.testing.assert_frame_equal(a, b)

    def test_invalid_lag_rejected(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=self.cols)
        w = pd.DataFrame(1.0, index=self.rebal, columns=self.cols)
        with self.assertRaises(ValueError):
            long_only_ledger(w, ret, self.rebal, execution_lag=-1)
        with self.assertRaises(ValueError):
            long_only_ledger(w, ret, self.rebal, execution_lag=1.5)

    def test_future_perturbation_past_invariant(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=self.cols)
        w = pd.DataFrame(1.0, index=self.rebal, columns=self.cols)
        a = long_only_ledger(w, ret, self.rebal, cost=0.0, execution_lag=1)
        ret2 = ret.copy()
        ret2.iloc[self.days.get_loc(self.rebal[2]) + 1:, 0] = 0.50
        b = long_only_ledger(w, ret2, self.rebal, cost=0.0, execution_lag=1)
        pd.testing.assert_series_equal(a["gross"].iloc[:2], b["gross"].iloc[:2])

    def test_drifted_turnover_cost_hand(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=[11, 22])
        i1 = self.days.get_loc(self.rebal[1])
        ret.iloc[i1 + 1, 0] = 0.10
        w = pd.DataFrame({11: [0.5] * 4, 22: [0.5] * 4}, index=self.rebal)
        book = long_only_ledger(w, ret, self.rebal, cost=0.01, execution_lag=1)
        row = book.iloc[1]
        self.assertAlmostEqual(float(row["gross"]), 0.05, places=12)
        self.assertAlmostEqual(float(row["net"]), 0.0495, places=12)
        self.assertAlmostEqual(float(row["turnover"]), 1.0 / 42.0, places=12)

    def test_label_last_day_included(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=self.cols)
        ret.iloc[self.days.get_loc(self.rebal[1]), 0] = 0.05  # 下月末最后一天
        d = SimpleNamespace(rebal=self.rebal, ret=ret)
        f1 = forward_returns_next_close(d, execution_lag=1)
        self.assertAlmostEqual(float(f1.iloc[0, 0]), 0.05, places=12)

    def test_zero_target_liquidates_to_cash(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=self.cols)
        i1 = self.days.get_loc(self.rebal[1])
        ret.iloc[i1 + 1, 0] = 0.10   # second period old A execution-day carry
        w = pd.DataFrame({11: [1.0, 0.0, 1.0, 1.0]}, index=self.rebal)
        book = long_only_ledger(w, ret, self.rebal, cost=0.0, execution_lag=1)
        self.assertEqual(len(book), 3)
        self.assertAlmostEqual(float(book["gross"].iloc[1]), 0.10, places=12)
        self.assertAlmostEqual(float(book["gross"].iloc[2]), 0.0, places=12)

    def test_all_nan_bridge_and_strict_raise(self):
        ret = pd.DataFrame(np.nan, index=self.days, columns=self.cols)
        w = pd.DataFrame(1.0, index=self.rebal, columns=self.cols)
        with self.assertRaises(ValueError):
            long_only_ledger(w, ret, self.rebal, cost=0.0, execution_lag=1,
                             missing_policy="raise")
        book = long_only_ledger(w, ret, self.rebal, cost=0.0, execution_lag=1,
                                missing_policy="bridge")
        self.assertAlmostEqual(float(book["gross"].iloc[0]), 0.0, places=12)
        self.assertGreaterEqual(int(book["n_bridge"].sum()), 1)

    def test_delisting_return_then_nan_bridges_to_cash(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=self.cols)
        # January holding period: valid delisting total return -50%, then no rows.
        jan_exec = self.days.get_loc(self.rebal[0]) + 1
        ret.iloc[jan_exec + 1, 0] = -0.50
        ret.iloc[jan_exec + 2:, 0] = np.nan
        # February target is zero: old position must bridge to cash, not raise.
        w = pd.DataFrame({11: [1.0, 0.0, 0.0, 0.0]}, index=self.rebal)
        book = long_only_ledger(w, ret, self.rebal, cost=0.0, execution_lag=1,
                                missing_policy="bridge")
        self.assertEqual(len(book), 3)
        self.assertAlmostEqual(float(book["gross"].iloc[0]), -0.50, places=12)
        self.assertGreaterEqual(int(book["n_bridge"].sum()), 1)
        self.assertAlmostEqual(float(book["gross"].iloc[1]), 0.0, places=12)

    def test_first_month_cost(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=self.cols)
        w = pd.DataFrame(1.0, index=self.rebal, columns=self.cols)
        book = long_only_ledger(w, ret, self.rebal, cost=0.01, execution_lag=1)
        self.assertAlmostEqual(float(book["gross"].iloc[0]), 0.0, places=12)
        self.assertAlmostEqual(float(book["net"].iloc[0]), -0.01, places=12)
        self.assertAlmostEqual(float(book["turnover"].iloc[0]), 0.5, places=12)

    def test_details_reconcile(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=[11, 22])
        i1 = self.days.get_loc(self.rebal[1])
        ret.iloc[i1 + 1, 0] = 0.10
        w = pd.DataFrame({11: [0.5] * 4, 22: [0.5] * 4}, index=self.rebal)
        book, det = long_only_ledger(w, ret, self.rebal, cost=0.01, execution_lag=1,
                                     return_details=True)
        summed = det.groupby("date")["total"].sum().reindex(book.index, fill_value=0.0)
        np.testing.assert_allclose(summed.values, book["net"].values, atol=1e-12)
        self.assertIn("old_carry", det.columns)
        self.assertIn("new_holding", det.columns)
        self.assertIn("cost", det.columns)

    def test_ledger_lag_default_is_one(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=self.cols)
        w = pd.DataFrame(1.0, index=self.rebal, columns=self.cols)
        a = ledger_lag(w, ret, self.rebal, cost=0.0)
        b = long_only_ledger(w, ret, self.rebal, cost=0.0, execution_lag=1)
        pd.testing.assert_frame_equal(a, b)

    def test_invalid_cost_and_duplicate_index(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=self.cols)
        w = pd.DataFrame(1.0, index=self.rebal, columns=self.cols)
        with self.assertRaises(ValueError):
            long_only_ledger(w, ret, self.rebal, cost=-0.01)
        with self.assertRaises(ValueError):
            long_only_ledger(w, ret, self.rebal, cost=1.0)
        dup = pd.concat([ret, ret.iloc[:1]]).sort_index()
        with self.assertRaises(ValueError):
            long_only_ledger(w, dup, self.rebal, cost=0.0)

    def test_execution_day_reaches_next_formation(self):
        days = pd.bdate_range("2020-01-01", periods=6)
        rebal = days[[0, 1, 3]]
        ret = pd.DataFrame(0.0, index=days, columns=self.cols)
        w = pd.DataFrame(1.0, index=rebal, columns=self.cols)
        with self.assertRaises(ValueError):
            long_only_ledger(w, ret, rebal, cost=0.0, execution_lag=1)

    def test_cache_version_guard(self):
        import hashlib
        import json
        import tempfile
        import research_panel as rp
        with tempfile.TemporaryDirectory() as td:
            old_cache, old_meta = rp.CACHE, rp.META
            try:
                rp.CACHE = Path(td) / "panel.pkl"
                rp.META = Path(td) / "panel.json"
                payload = b"abc"
                rp.CACHE.write_bytes(payload)
                rp.META.write_text(json.dumps({"version": "old", "label_clock": "lag0"}), encoding="utf-8")
                self.assertFalse(rp._cache_valid())
                good = {"version": rp.CACHE_VERSION, "label_clock": rp.LABEL_CLOCK,
                        "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
                rp.META.write_text(json.dumps(good), encoding="utf-8")
                self.assertTrue(rp._cache_valid())
                rp.CACHE.write_bytes(b"abd")
                self.assertFalse(rp._cache_valid())
            finally:
                rp.CACHE, rp.META = old_cache, old_meta

    def test_factor_screen_uses_exact_ledger(self):
        src = (HERE / "factor_screen.py").read_text(encoding="utf-8")
        self.assertNotIn("fast_net", src)
        self.assertIn("long_only_ledger", src)

    def test_factor_exact_top_build_signals_smoke(self):
        from unittest.mock import patch
        import factor_exact_top as ft
        cols = [11, 22]
        d = SimpleNamespace(
            rebal=self.rebal,
            ret=pd.DataFrame(0.0, index=self.days, columns=cols),
            close=pd.DataFrame(1.0, index=self.days, columns=cols),
            mcap=pd.DataFrame(1.0, index=self.days, columns=cols),
            univ=pd.DataFrame(True, index=self.rebal, columns=cols),
        )
        ind = pd.DataFrame(0, index=self.rebal, columns=cols)
        mom = pd.DataFrame(0.0, index=self.rebal, columns=cols)
        with patch.object(ft, "prepare", return_value=d), \
             patch.object(ft, "load_industry_map", return_value=ind), \
             patch.object(ft, "fundamental_chars", return_value={}), \
             patch.object(ft, "fundamental_chars_ext", return_value={}), \
             patch.object(ft, "all_chars_alpha3", return_value={}), \
             patch.object(ft, "all_chars_alpha4", return_value={}), \
             patch.object(ft, "raw_momentum", return_value=mom), \
             patch.object(ft, "industry_neutralize", side_effect=lambda s, i: s):
            out = ft.build_signals()
        self.assertEqual(len(out), 7)
        self.assertIn("price_mom", out[0])

    def test_negative_weights_inf_and_cost_rejected(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=self.cols)
        w = pd.DataFrame(1.0, index=self.rebal, columns=self.cols)
        bad = w.copy(); bad.iloc[0, 0] = -0.1
        with self.assertRaises(ValueError):
            long_only_ledger(bad, ret, self.rebal, cost=0.0)
        ret_inf = ret.copy(); ret_inf.iloc[self.days.get_loc(self.rebal[0]) + 2, 0] = np.inf
        with self.assertRaises(ValueError):
            long_only_ledger(w, ret_inf, self.rebal, cost=0.0)
        ret2 = pd.DataFrame(0.0, index=self.days, columns=[11, 22])
        w2 = pd.DataFrame({11: [1.0, 0.0, 0.0, 0.0],
                           22: [0.0, 1.0, 1.0, 1.0]}, index=self.rebal)
        with self.assertRaises(ValueError):
            long_only_ledger(w2, ret2, self.rebal, cost=0.6, execution_lag=1)

    def test_total_loss_minus_one_allowed(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=self.cols)
        ret.iloc[self.days.get_loc(self.rebal[0]) + 2, 0] = -1.0
        w = pd.DataFrame(1.0, index=self.rebal, columns=self.cols)
        book = long_only_ledger(w, ret, self.rebal, cost=0.0, execution_lag=1)
        self.assertAlmostEqual(float(book["gross"].iloc[0]), -1.0, places=12)

    def test_label_bridge_and_insufficient_window(self):
        ret = pd.DataFrame(np.nan, index=self.days, columns=self.cols)
        d = SimpleNamespace(rebal=self.rebal, ret=ret)
        self.assertTrue(pd.isna(forward_returns_next_close(d, 1).iloc[0, 0]))
        self.assertEqual(float(forward_returns_next_close(d, 1, missing_policy="bridge").iloc[0, 0]), 0.0)
        with self.assertRaises(ValueError):
            forward_returns_next_close(d, 1, missing_policy="raise")
        days = pd.bdate_range("2020-01-01", periods=6)
        rebal = days[[0, 1, 3]]
        d2 = SimpleNamespace(rebal=rebal, ret=pd.DataFrame(0.0, index=days, columns=self.cols))
        with self.assertRaises(ValueError):
            forward_returns_next_close(d2, 1)

    def test_active_details_reconcile_with_cash_period(self):
        ret = pd.DataFrame(0.0, index=self.days, columns=[11, 22])
        i1 = self.days.get_loc(self.rebal[1])
        ret.iloc[i1 + 1, 0] = 0.10
        b = pd.DataFrame({11: [0.5] * 4, 22: [0.5] * 4}, index=self.rebal)
        w = pd.DataFrame({11: [0.5, 0.0, 0.5, 0.5],
                          22: [0.5, 0.0, 0.5, 0.5]}, index=self.rebal)
        bb, bd = long_only_ledger(b, ret, self.rebal, cost=0.01, execution_lag=1,
                                  return_details=True)
        wb, wd = long_only_ledger(w, ret, self.rebal, cost=0.01, execution_lag=1,
                                  return_details=True)
        bd = bd.set_index(["date", "permno"]); wd = wd.set_index(["date", "permno"])
        idx = bd.index.union(wd.index)
        active = wd.reindex(idx, fill_value=0.0)["total"] - bd.reindex(idx, fill_value=0.0)["total"]
        monthly = active.groupby(level="date").sum().reindex(wb.index, fill_value=0.0)
        np.testing.assert_allclose(monthly.values, (wb["net"] - bb["net"]).values, atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
