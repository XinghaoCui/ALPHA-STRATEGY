# -*- coding: utf-8 -*-
"""F-H03 small 多空拆分/因果 gamma 轻量测试。"""
from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

import f_h03_small_split as h
from holdings_ledger import Month


class TestH03(unittest.TestCase):
    def setUp(self):
        self.dates = pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31"])
        self.long = {t: Month(0.02, pd.Series({"a": 0.5}), pd.Series({"a": 0.51}),
                              0.0, 0.0, 0.0, "open") for t in self.dates}
        self.short = {t: Month(-0.01, pd.Series({"b": -0.5}), pd.Series({"b": -0.495}),
                               0.0, 0.0, 0.0, "open") for t in self.dates}

    def test_combine_identity(self):
        prod = {t: Month(0.01, pd.Series({"a": 0.5, "b": -0.5}),
                         pd.Series({"a": 0.51, "b": -0.495}), 0.0, 0.0, 0.0, "open")
                for t in self.dates}
        rep = h.combine_small_books(self.long, self.short, 1.0)
        self.assertAlmostEqual(h.assert_book_identity(rep, prod), 0.0, places=12)

    def test_half_short_long_unchanged(self):
        rep = h.combine_small_books(self.long, self.short, 0.5)
        t = self.dates[0]
        self.assertAlmostEqual(float(rep[t].target["a"]), 0.5)
        self.assertAlmostEqual(float(rep[t].target["b"]), -0.25)
        self.assertFalse(rep[t].target.isna().any())

    def test_gamma_causal(self):
        idx = pd.period_range("2015-01", periods=30, freq="M").to_timestamp(how="end")
        s = pd.Series(np.r_[np.linspace(0.01, 0.02, 18), np.linspace(-0.01, -0.03, 12)], index=idx)
        g = h.causal_gamma(s)
        s2 = s.copy(); s2.iloc[-5:] = 100.0
        g2 = h.causal_gamma(s2)
        pd.testing.assert_series_equal(g.iloc[:-5], g2.iloc[:-5])

    def test_gamma_shrinks_on_deterioration(self):
        idx = pd.period_range("2015-01", periods=36, freq="M").to_timestamp(how="end")
        s = pd.Series(np.r_[np.full(24, 0.02), np.full(12, -0.02)], index=idx)
        g = h.causal_gamma(s)
        self.assertLess(float(g.iloc[-1]), 1.0)
        self.assertGreaterEqual(float(g.min()), 0.5)
        self.assertLessEqual(float(g.max()), 1.0)

    def test_gamma_warmup_is_one(self):
        idx = pd.period_range("2015-01", periods=20, freq="M").to_timestamp(how="end")
        s = pd.Series(0.01, index=idx)
        g = h.causal_gamma(s)
        self.assertTrue((g.iloc[:14] == 1.0).all())

    def test_identity_allows_index_order(self):
        prod = h.combine_small_books(self.long, self.short, 1.0)
        rep = h.combine_small_books(self.long, self.short, 1.0)
        t = self.dates[0]
        rep[t].target = rep[t].target.sort_index(ascending=False)
        rep[t].end_value = rep[t].end_value.sort_index(ascending=False)
        self.assertAlmostEqual(h.assert_book_identity(rep, prod), 0.0, places=12)

    def test_identity_allows_zero_extra_index(self):
        prod = h.combine_small_books(self.long, self.short, 1.0)
        rep = h.combine_small_books(self.long, self.short, 1.0)
        t = self.dates[0]
        rep[t].target.loc["zero_extra"] = 0.0
        rep[t].end_value.loc["zero_extra"] = 0.0
        self.assertAlmostEqual(h.assert_book_identity(rep, prod), 0.0, places=12)

    def test_identity_rejects_nan_mask(self):
        prod = h.combine_small_books(self.long, self.short, 1.0)
        rep = h.combine_small_books(self.long, self.short, 1.0)
        t = self.dates[0]
        rep[t].target.loc["a"] = np.nan
        with self.assertRaises(RuntimeError):
            h.assert_book_identity(rep, prod)

    def test_identity_rejects_end_value_index(self):
        prod = h.combine_small_books(self.long, self.short, 1.0)
        rep = h.combine_small_books(self.long, self.short, 1.0)
        t = self.dates[0]
        rep[t].end_value.loc["extra"] = 0.10
        with self.assertRaises(RuntimeError):
            h.assert_book_identity(rep, prod)

    def test_identity_rejects_clock(self):
        prod = h.combine_small_books(self.long, self.short, 1.0)
        rep = h.combine_small_books(self.long, self.short, 1.0)
        rep[self.dates[0]].execution_clock = "close"
        with self.assertRaises(RuntimeError):
            h.assert_book_identity(rep, prod)

    def test_gamma_missing_recent_falls_back_one(self):
        idx = pd.period_range("2015-01", periods=40, freq="M").to_timestamp(how="end")
        s = pd.Series(0.01, index=idx)
        s.iloc[21] = np.nan
        g = h.causal_gamma(s)
        self.assertTrue(np.isfinite(g.values).all())
        self.assertTrue(((g >= 0.5) & (g <= 1.0)).all())

    def test_gamma_inf_and_near_zero_baseline(self):
        idx = pd.period_range("2015-01", periods=40, freq="M").to_timestamp(how="end")
        s = pd.Series(0.0, index=idx)
        self.assertTrue((h.causal_gamma(s) == 1.0).all())
        s2 = s.copy(); s2.iloc[20] = np.inf
        self.assertTrue(np.isfinite(h.causal_gamma(s2).values).all())

    def test_gamma_exact_shift_boundary(self):
        idx = pd.period_range("2015-01", periods=30, freq="M").to_timestamp(how="end")
        s = pd.Series(np.linspace(0.01, 0.03, 30), index=idx)
        g = h.causal_gamma(s)
        k = 20
        s2 = s.copy(); s2.iloc[k] = -0.50
        g2 = h.causal_gamma(s2)
        pd.testing.assert_series_equal(g.iloc[:k + 2], g2.iloc[:k + 2])
        self.assertNotEqual(float(g.iloc[k + 2]), float(g2.iloc[k + 2]))

    def test_combine_rejects_nonfinite_gamma(self):
        with self.assertRaises(RuntimeError):
            h.combine_small_books(self.long, self.short, np.nan)
        g = pd.Series(1.0, index=self.dates)
        g.iloc[0] = np.inf
        with self.assertRaises(RuntimeError):
            h.combine_small_books(self.long, self.short, g)


if __name__ == "__main__":
    unittest.main(verbosity=2)
