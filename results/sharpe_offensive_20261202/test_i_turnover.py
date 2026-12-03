# -*- coding: utf-8 -*-
"""I-H10 基础换手率水平因子轻量测试。"""
from __future__ import annotations

import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd

import i_turnover_factor as h


class TestTurnover(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2020-01-01", periods=90)
        self.rebal = pd.DatetimeIndex(self.days.to_series().groupby([self.days.year, self.days.month]).max().values)
        self.cols = ["a", "b", "c", "d"]
        self.to = pd.DataFrame(0.0, index=self.days, columns=self.cols)
        self.to["a"] = 0.01; self.to["b"] = 0.02; self.to["c"] = 0.05; self.to["d"] = 0.10
        self.d = SimpleNamespace(close=pd.DataFrame(1.0, index=self.days, columns=self.cols),
                                 rebal=self.rebal,
                                 univ=pd.DataFrame(True, index=self.rebal, columns=self.cols))

    def test_sum_mean_and_direction(self):
        s20, s60, m20 = h.turnover_panels(self.d, self.to)
        self.assertAlmostEqual(float(s20.iloc[-1]["a"]), 0.20, places=12)
        self.assertAlmostEqual(float(m20.iloc[-1]["a"]), 0.01, places=12)
        score = -np.log1p(s20)
        self.assertGreater(float(score.iloc[-1]["a"]), float(score.iloc[-1]["d"]))

    def test_future_invariance(self):
        a, _, _ = h.turnover_panels(self.d, self.to)
        to2 = self.to.copy()
        k = len(self.rebal) - 2
        cutoff = self.days.get_loc(self.rebal[k])
        to2.iloc[cutoff + 1:] = 100.0
        b, _, _ = h.turnover_panels(self.d, to2)
        pd.testing.assert_frame_equal(a.iloc[:k + 1], b.iloc[:k + 1])

    def test_min_count(self):
        to = self.to.copy(); to.iloc[-10:, 0] = np.nan
        s20, _, _ = h.turnover_panels(self.d, to)
        # 最后形成日20日内只有10个有效 → NaN
        self.assertTrue(pd.isna(s20.iloc[-1]["a"]))

    def test_group_z_tilt_nonnegative(self):
        from index_enhance import within_group_z, tilt_weights
        cols = [f"s{i}" for i in range(40)]
        idx = self.rebal
        sig = pd.DataFrame(np.tile(np.linspace(1.0, 0.0, 40), (len(idx), 1)),
                           index=idx, columns=cols)
        ind = pd.DataFrame(0, index=idx, columns=cols)
        mc = pd.DataFrame(1.0, index=idx, columns=cols)
        univ = pd.DataFrame(True, index=idx, columns=cols)
        z = within_group_z(sig, ind, mc, univ)
        b = mc.div(mc.sum(axis=1), axis=0)
        w = tilt_weights(b, z, 1.0)
        self.assertTrue((w.values >= 0).all())
        self.assertTrue(np.allclose(w.sum(axis=1), 1.0))
        self.assertGreater(float(w.iloc[-1]["s0"]), float(w.iloc[-1]["s39"]))

    def test_metrics_known(self):
        idx = pd.period_range("2015-02", periods=36, freq="M").to_timestamp(how="end")
        mkt = pd.Series(0.01, index=idx, name="mkt")
        rf = pd.Series(0.0, index=idx, name="rf")
        net = pd.Series(0.012, index=idx, name="s")
        r = h.metrics(net, mkt, rf)
        expected = (1.012 ** 12 - 1.0) - (1.01 ** 12 - 1.0)
        self.assertAlmostEqual(r["cagr_diff_vs_ff_mkt"], expected, places=10)

    def test_metrics_varying_active_ir(self):
        idx = pd.period_range("2015-02", periods=36, freq="M").to_timestamp(how="end")
        mkt = pd.Series(0.01, index=idx, name="mkt")
        rf = pd.Series(0.0, index=idx, name="rf")
        net = pd.Series(np.linspace(0.010, 0.014, 36), index=idx, name="s")
        r = h.metrics(net, mkt, rf)
        self.assertTrue(np.isfinite(r["market_ir"]))

    def test_clean_turnover(self):
        to = pd.DataFrame({"a": [0.0, 0.1, -0.1, np.inf]})
        with self.assertRaises(ValueError):
            h.clean_turnover(to)
        clean, nzero = h.clean_turnover(pd.DataFrame({"a": [0.0, 0.1, 0.2]}))
        self.assertEqual(nzero, 1)
        self.assertTrue(pd.isna(clean.iloc[0, 0]))

    def test_capacity_proxy_dimensions(self):
        w = pd.DataFrame({"a": [0.5, 0.6], "b": [0.5, 0.4]})
        adv = pd.DataFrame({"a": [1e6, 1e6], "b": [1e6, 1e6]})
        r = h.capacity_proxy(w, adv, (1e6, 1e7))
        self.assertAlmostEqual(r["p90_particip_K10m"], 10.0 * r["p90_particip_K1m"])
        self.assertAlmostEqual(r["max_particip_K10m"], 10.0 * r["max_particip_K1m"])

    def test_residual_production_labels_all_groups(self):
        days = pd.bdate_range("2020-01-01", periods=90)
        rebal = pd.DatetimeIndex(days.to_series().groupby([days.year, days.month]).max().values)
        cols = [f"100{i:02d}" for i in range(90)]
        rng = np.random.default_rng(5)
        ret = pd.DataFrame(rng.normal(0, 0.01, (len(days), len(cols))), index=days, columns=cols)
        dv = pd.DataFrame(rng.uniform(1e5, 1e7, (len(days), len(cols))), index=days, columns=cols)
        mc = pd.DataFrame(np.tile(np.linspace(10, 100, 90), (len(rebal), 1)), index=rebal, columns=cols)
        ind = pd.DataFrame(np.repeat([0, 1, 2], 30)[None, :].repeat(len(rebal), axis=0), index=rebal, columns=cols)
        univ = pd.DataFrame(True, index=rebal, columns=cols)
        sig = pd.DataFrame(0.0, index=rebal, columns=cols)
        resid = h.residual_score(sig, ind, mc, univ, dv, ret)
        self.assertTrue(resid.notna().all().all())
        self.assertTrue(np.allclose(resid.values, 0.0, atol=1e-10))

    def test_benchmark_identity(self):
        from benchmark import long_only_ledger
        from index_enhance import tilt_weights
        days = pd.bdate_range("2020-01-01", periods=90)
        rebal = pd.DatetimeIndex(days.to_series().groupby([days.year, days.month]).max().values)
        ret = pd.DataFrame(0.001, index=days, columns=["a", "b"])
        b = pd.DataFrame(0.5, index=rebal, columns=["a", "b"])
        z0 = pd.DataFrame(0.0, index=rebal, columns=["a", "b"])
        w0 = tilt_weights(b, z0, 1.0)
        pd.testing.assert_frame_equal(b, w0)
        pd.testing.assert_frame_equal(long_only_ledger(b, ret, rebal, cost=0.001, execution_lag=1),
                                      long_only_ledger(w0, ret, rebal, cost=0.001, execution_lag=1))

    def test_bootstrap_window(self):
        idx = pd.period_range("2010-01", periods=192, freq="M").to_timestamp(how="end")
        rng = np.random.default_rng(8)
        rf = pd.Series(0.001, index=idx)
        a = pd.Series(rng.normal(0.01, 0.02, len(idx)), index=idx)
        b = pd.Series(rng.normal(0.008, 0.02, len(idx)), index=idx)
        r1 = h.paired_bootstrap_total(a, b, rf, reps=100)
        a2, b2 = a.copy(), b.copy()
        a2[idx < pd.Timestamp("2015-01-01")] = 100.0
        b2[idx < pd.Timestamp("2015-01-01")] = -50.0
        r2 = h.paired_bootstrap_total(a2, b2, rf, reps=100)
        self.assertEqual(r1["d_sharpe"], r2["d_sharpe"])
        self.assertEqual(r1["d_cagr"], r2["d_cagr"])

    def test_registry_parse(self):
        reg = pd.read_csv(h.HERE / "trial_registry.csv")
        self.assertIn("I-H10", set(reg["trial_id"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
