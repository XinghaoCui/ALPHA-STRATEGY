# -*- coding: utf-8 -*-
"""F-H10 推断统计脚本单测：指标手算 / 配对 bootstrap / BH 独立参照 / 子期与滚动符号。

全部合成，不读全量产物、不载 CRSP。BH 用 statsmodels multipletests 独立对照。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

import f_h10_analysis as a


class TestMetrics(unittest.TestCase):
    def test_sharpe_hand(self):
        e = np.array([0.01, 0.02, -0.005, 0.015, 0.0, 0.008])
        exp = np.sqrt(12) * e.mean() / e.std(ddof=1)
        self.assertAlmostEqual(a.sharpe(e), exp, places=12)

    def test_sharpe_zero_variance_nan(self):
        self.assertTrue(np.isnan(a.sharpe(np.ones(12) * 0.01)))

    def test_sharpe_short_sample_nan(self):
        self.assertTrue(np.isnan(a.sharpe([0.01, 0.02])))

    def test_cagr_hand(self):
        r = np.full(24, 0.01)
        self.assertAlmostEqual(a.cagr(r), (1.01 ** 12) - 1, places=12)

    def test_mdd_hand(self):
        r = np.array([0.10, -0.20, 0.05, -0.10, 0.30])
        nav = np.cumprod(1 + r)
        exp = (nav / np.maximum.accumulate(nav) - 1).min()
        self.assertAlmostEqual(a.mdd(r), exp, places=12)

    def test_mdd_monotone_positive_zero(self):
        self.assertAlmostEqual(a.mdd(np.full(12, 0.01)), 0.0, places=12)


class TestBootstrap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.n = 131
        self.b_ex = rng.normal(0.003, 0.009, self.n)
        self.b_net = self.b_ex + 0.0002

    def test_identical_series_zero_delta(self):
        r = a.block_bootstrap(self.b_ex, self.b_ex, self.b_net, self.b_net, nboot=300)
        self.assertAlmostEqual(r["d_sharpe"], 0.0, places=12)
        self.assertAlmostEqual(r["sharpe_ci_lo"], 0.0, places=12)
        self.assertAlmostEqual(r["sharpe_ci_hi"], 0.0, places=12)
        self.assertFalse(r["ci_excludes_zero"])

    def test_constant_shift_positive_delta(self):
        v_ex = self.b_ex + 0.004
        r = a.block_bootstrap(v_ex, self.b_ex, v_ex, self.b_net, nboot=400)
        self.assertGreater(r["d_sharpe"], 0)
        self.assertGreater(r["sharpe_ci_lo"], 0)
        self.assertTrue(r["ci_excludes_zero"])

    def test_pairing_uses_same_indices(self):
        """配对性：变体=基线的单调重排不应产生系统性 Δ（同索引重采样）。"""
        r1 = a.block_bootstrap(self.b_ex, self.b_ex, self.b_net, self.b_net,
                               nboot=200, seed=11)
        r2 = a.block_bootstrap(self.b_ex, self.b_ex, self.b_net, self.b_net,
                               nboot=200, seed=11)
        self.assertEqual(r1["sharpe_ci_lo"], r2["sharpe_ci_lo"])
        self.assertEqual(r1["d_sharpe"], r2["d_sharpe"])

    def test_seed_reproducible_and_different_seed_differs(self):
        v = self.b_ex + 0.002
        r1 = a.block_bootstrap(v, self.b_ex, v, self.b_net, nboot=200, seed=7)
        r2 = a.block_bootstrap(v, self.b_ex, v, self.b_net, nboot=200, seed=7)
        r3 = a.block_bootstrap(v, self.b_ex, v, self.b_net, nboot=200, seed=8)
        self.assertEqual(r1["sharpe_ci_lo"], r2["sharpe_ci_lo"])
        self.assertNotEqual(r1["sharpe_ci_lo"], r3["sharpe_ci_lo"])

    def test_misaligned_raises(self):
        with self.assertRaises(ValueError):
            a.block_bootstrap(self.b_ex[:-1], self.b_ex, self.b_net, self.b_net, nboot=50)

    def test_short_sample_raises(self):
        with self.assertRaises(ValueError):
            a.block_bootstrap(self.b_ex[:10], self.b_ex[:10],
                              self.b_net[:10], self.b_net[:10], nboot=50)

    def test_p_value_bounds(self):
        r = a.block_bootstrap(self.b_ex + 0.05, self.b_ex, self.b_net, self.b_net, nboot=200)
        self.assertGreaterEqual(r["sharpe_p_boot"], 0.0)
        self.assertLessEqual(r["sharpe_p_boot"], 1.0)

    def test_identical_series_has_unit_p_value(self):
        r = a.block_bootstrap(self.b_ex, self.b_ex, self.b_net, self.b_net, nboot=200)
        self.assertEqual(r["sharpe_p_boot"], 1.0)


class TestBH(unittest.TestCase):
    def test_matches_statsmodels(self):
        from statsmodels.stats.multitest import multipletests
        p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.99]
        got = np.array(a.bh_fdr(p))
        exp = multipletests(p, method="fdr_bh")[1]
        np.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-14)

    def test_all_nan(self):
        out = a.bh_fdr([np.nan, np.nan])
        self.assertTrue(all(np.isnan(x) for x in out))

    def test_monotone_and_bounded(self):
        p = [0.01, 0.02, 0.03, 0.5]
        out = np.array(a.bh_fdr(p))
        self.assertTrue((out >= np.array(p) - 1e-15).all())
        self.assertTrue((out <= 1.0).all())

    def test_partial_nan(self):
        from statsmodels.stats.multitest import multipletests
        p = [0.001, np.nan, 0.04, 0.3]
        got = a.bh_fdr(p)
        self.assertTrue(np.isnan(got[1]))
        idx = [0, 2, 3]
        exp = multipletests([p[i] for i in idx], method="fdr_bh")[1]
        np.testing.assert_allclose([got[i] for i in idx], exp, rtol=1e-12)


class TestSubperiod(unittest.TestCase):
    def setUp(self):
        self.months = pd.date_range("2015-02-28", periods=131, freq="ME")
        rng = np.random.default_rng(2)
        self.b_ex = rng.normal(0.003, 0.009, 131)
        self.b_net = self.b_ex + 0.0002

    def test_early_late_same_sign_true(self):
        v = self.b_ex + 0.004
        out = a.subperiod_stats(v, self.b_ex, v, self.b_net, self.months)
        self.assertTrue(out["early_late_same_sign"])
        self.assertGreater(out["early_d_sharpe"], 0)
        self.assertGreater(out["late_d_sharpe"], 0)

    def test_early_late_sign_flip_detected(self):
        v = self.b_ex.copy()
        v[:65] += 0.006
        v[65:] -= 0.006
        out = a.subperiod_stats(v, self.b_ex, v, self.b_net, self.months)
        self.assertFalse(out["early_late_same_sign"])
        self.assertGreater(out["early_d_sharpe"], 0)
        self.assertLess(out["late_d_sharpe"], 0)

    def test_year_counts(self):
        out = a.subperiod_stats(self.b_ex + 0.003, self.b_ex, self.b_net, self.b_net, self.months)
        self.assertEqual(out["n_years"], 11)
        self.assertEqual(out["n_years_positive"] + out["n_years_negative"], 11)

    def test_early_late_samples_do_not_overlap(self):
        out = a.subperiod_stats(self.b_ex + 0.003, self.b_ex,
                                self.b_net + 0.003, self.b_net, self.months)
        self.assertEqual(out["early_n"], 65)
        self.assertEqual(out["late_n"], 66)
        self.assertEqual(out["early_n"] + out["late_n"], len(self.months))

    def test_rolling_all_positive(self):
        v = self.b_ex + 0.005
        out = a.rolling_sign(v, self.b_ex, win=36)
        self.assertEqual(out["roll36_n"], 131 - 36 + 1)
        self.assertTrue(out["roll36_all_same_sign"])
        self.assertEqual(out["roll36_neg"], 0)

    def test_rolling_too_short(self):
        out = a.rolling_sign(self.b_ex[:20], self.b_ex[:20], win=36)
        self.assertEqual(out["roll36_n"], 0)
        self.assertFalse(out["roll36_all_same_sign"])


class TestWindow(unittest.TestCase):
    def test_period_closed_includes_last_month(self):
        idx = pd.date_range("2015-01-31", periods=133, freq="ME") + pd.Timedelta(0)
        idx = pd.DatetimeIndex([t + pd.Timedelta(hours=23, minutes=59, seconds=59,
                                                 microseconds=999999) for t in idx])
        df = pd.DataFrame({"realized_month": idx, "excess": np.arange(133) * 1e-4})
        out = a.window(df)
        self.assertEqual(len(out), 131)
        self.assertEqual(out["realized_month"].iloc[-1].to_period("M"), pd.Period("2025-12", "M"))

    def test_duplicate_rejected(self):
        idx = pd.DatetimeIndex(["2015-02-28", "2015-02-28", "2015-03-31"])
        df = pd.DataFrame({"realized_month": idx, "excess": [0.01, 0.02, 0.0]})
        with self.assertRaises(ValueError):
            a.window(df)


class TestAdoptionGate(unittest.TestCase):
    def test_significantly_worse_variant_is_not_adoptable(self):
        frame = pd.DataFrame([{
            "variant": "worse", "d_sharpe": -0.25, "ci_excludes_zero": True,
            "early_d_sharpe": -0.2, "late_d_sharpe": -0.3, "sig_bh_0.05": True,
        }])
        self.assertFalse(bool(a.adoption_mask(frame).iloc[0]))

    def test_positive_non_placebo_can_pass(self):
        frame = pd.DataFrame([{
            "variant": "better", "d_sharpe": 0.25, "ci_excludes_zero": True,
            "early_d_sharpe": 0.2, "late_d_sharpe": 0.3, "sig_bh_0.05": True,
        }])
        self.assertTrue(bool(a.adoption_mask(frame).iloc[0]))

    def test_opposite_subperiod_direction_cannot_pass(self):
        frame = pd.DataFrame([{
            "variant": "unstable", "d_sharpe": 0.25, "ci_excludes_zero": True,
            "early_d_sharpe": -0.1, "late_d_sharpe": 0.4, "sig_bh_0.05": True,
        }])
        self.assertFalse(bool(a.adoption_mask(frame).iloc[0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
