# -*- coding: utf-8 -*-
"""A1 组合级目标波动 合成单元测试（不加载 CRSP，不启动全量回测）。

运行：py -3.14 -B results/fiveleg_improvement_20261201/test_a1.py
覆盖（预注册§6最低闸门 + 任务书）：
  1. 手算 sigma（交替±a封闭形式）与 leverage=target/realized（帽binding/warmup）；
  2. PIT：未来日收益扰动不变过去 sigma/杠杆（全部5估计器）；未来函数变异必抓；
  3. 缓冲区手算序列（小变化不调/大变化调/band 0/0.2/相对语义）；
  4. 缩放敞口 L'/S'/F'=k*L/S/F 精确线性；首月 net 精确线性；只缩多头变异必抓；
  5. 融资费/借券费随杠杆（手算资本账本 k=1 vs 2.5 全分项）；Reg T 诊断；
  6. 融资盈亏平衡封闭形式/几何二分/在 be 利差处超额=0/无借款 NaN/负超额；
  7. rf 超额标准夏普 ddof=1 手算；rf 实现月(+1)匹配；CAGR/MDD 手算；
  8. 压力窗选择（2008 OUT_OF_SAMPLE；2020 窗逐月）；
  9. 估计器性质（EWMA/max短长/stress_max/shrink/min_obs）；
 10. 日频代理手算（单名=日收益；index_future=mktrf）；配置校验；稀疏网格定义。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import a1_target_vol as a1  # noqa: E402
import p03_capital_ledger as p03  # noqa: E402
import p01_baseline as p01  # noqa: E402
from holdings_ledger import Month, combined_net  # noqa: E402


def _alt_daily(a: float, start: str, end: str) -> pd.Series:
    days = pd.bdate_range(start, end)
    return pd.Series(np.where(np.arange(len(days)) % 2 == 0, a, -a), index=days)


class TestTargetVolHand(unittest.TestCase):
    def test_sigma_closed_form_alternating(self):
        """交替±a：tail(126) 样本std=a*sqrt(126/125) → 年化=a*sqrt(126/125)*sqrt252。"""
        a = 0.001
        daily = _alt_daily(a, "2014-01-01", "2015-03-31")
        dec = pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31"])
        cfg = a1.TargetVolConfig(window=126)
        sig = a1.realized_vol_daily(daily, dec, cfg)
        hand = a * np.sqrt(126.0 / 125.0) * np.sqrt(252.0)
        np.testing.assert_allclose(sig.values, hand, atol=1e-14, rtol=0)
        # 独立第三重核对：直接 numpy 切片（不经 pandas tail）。
        v = daily.values[daily.index <= dec[0]][-126:]
        np.testing.assert_allclose(sig.iloc[0], np.std(v, ddof=1) * np.sqrt(252),
                                   atol=1e-14, rtol=0)

    def test_leverage_target_over_realized(self):
        sig = pd.Series([0.03, 0.05, 0.10],
                        index=pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31"]))
        cfg = a1.TargetVolConfig(target_vol=0.075, cap=2.5, band=0.0)
        k = a1.leverage_schedule(sig, cfg)["k"]
        np.testing.assert_allclose(k.values, [2.5, 1.5, 0.75], atol=1e-12, rtol=0)

    def test_cap_binding(self):
        sig = pd.Series([0.03], index=pd.to_datetime(["2015-01-31"]))
        cfg = a1.TargetVolConfig(target_vol=0.10, cap=1.5, band=0.0)
        self.assertAlmostEqual(float(a1.leverage_schedule(sig, cfg)["k"].iloc[0]), 1.5,
                               places=12)

    def test_warmup_nan_sigma_leverage_one(self):
        sig = pd.Series([np.nan, np.nan, 0.05],
                        index=pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31"]))
        cfg = a1.TargetVolConfig(target_vol=0.075, cap=2.0, band=0.10)
        sched = a1.leverage_schedule(sig, cfg)
        np.testing.assert_allclose(sched["k"].values, [1.0, 1.0, 1.5], atol=1e-12, rtol=0)
        self.assertFalse(bool(sched["valid"].iloc[0]))

    def test_window_tail_only(self):
        """旧高波动+新低波动：短窗只反映近期（手算 numpy tail）。"""
        days = pd.bdate_range("2014-01-01", "2015-03-31")
        vals = np.where(days < pd.Timestamp("2015-01-01"), 0.004, 0.001)
        vals = vals * np.where(np.arange(len(days)) % 2 == 0, 1.0, -1.0)
        daily = pd.Series(vals, index=days)
        dec = pd.to_datetime(["2015-03-31"])
        s60 = a1.realized_vol_daily(daily, dec, a1.TargetVolConfig(window=60)).iloc[0]
        s252 = a1.realized_vol_daily(daily, dec, a1.TargetVolConfig(window=252)).iloc[0]
        v = daily.values[-60:]
        np.testing.assert_allclose(s60, np.std(v, ddof=1) * np.sqrt(252), atol=1e-14, rtol=0)
        self.assertGreater(s252, s60)


class TestPIT(unittest.TestCase):
    def setUp(self):
        self.daily = _alt_daily(0.001, "2014-01-01", "2015-06-30")
        self.dec = pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31"])
        self.pert = self.daily.copy()
        self.pert.loc[self.pert.index > pd.Timestamp("2015-02-28")] *= 7.0

    def test_future_perturbation_all_estimators(self):
        for est in a1.ESTIMATORS:
            cfg = a1.TargetVolConfig(estimator=est, window=126)
            s0 = a1.realized_vol_daily(self.daily, self.dec, cfg)
            s1 = a1.realized_vol_daily(self.pert, self.dec, cfg)
            np.testing.assert_allclose(s1.values[:2], s0.values[:2], atol=0, rtol=0,
                                       err_msg=f"estimator={est} past sigma changed")
            k0 = a1.leverage_schedule(s0, cfg)["k"]
            k1 = a1.leverage_schedule(s1, cfg)["k"]
            np.testing.assert_allclose(k1.values[:2], k0.values[:2], atol=0, rtol=0)

    def test_sigma_equals_independent_numpy_slice(self):
        cfg = a1.TargetVolConfig(window=126)
        sig = a1.realized_vol_daily(self.daily, self.dec, cfg)
        for i, t in enumerate(self.dec):
            v = self.daily.values[self.daily.index <= t][-126:]
            np.testing.assert_allclose(sig.iloc[i], np.std(v, ddof=1) * np.sqrt(252),
                                       atol=1e-14, rtol=0)

    def test_mutation_future_vol_detected(self):
        """变异：用未来窗 [t, t+126] 估波动 → 与 PIT 结果必须不同（测试有判别力）。"""
        cfg = a1.TargetVolConfig(window=126)
        good = a1.realized_vol_daily(self.daily, self.dec, cfg)
        bad = {}
        for t in self.dec:
            fut = self.daily.loc[t:].iloc[1:127]     # 故意未来函数
            bad[t] = float(fut.std(ddof=1) * np.sqrt(252))
        bad = pd.Series(bad)
        self.assertGreater(float((bad - good).abs().max()), 1e-6)

    def test_future_monthly_perturbation_ledger(self):
        exp = a1.toy_ledger_exposures(2.5)
        rf = a1.toy_rf_monthly()
        cfg = a1.toy_cap_config()
        base, _ = p03.build_ledger(exp, rf, cfg)
        exp2 = exp.copy()
        exp2.iloc[-1, exp2.columns.get_loc("ls_net")] = 0.99
        pert, _ = p03.build_ledger(exp2, rf, cfg)
        cols = [c for c in base.columns if c not in ("nav_total", "nav_ls")]
        pd.testing.assert_frame_equal(base[cols].iloc[:-1], pert[cols].iloc[:-1])


class TestBuffer(unittest.TestCase):
    def test_buffer_hand_sequence(self):
        sig = pd.Series([0.05, 0.052, 0.08, 0.075],
                        index=pd.to_datetime(["2015-01-31", "2015-02-28",
                                              "2015-03-31", "2015-04-30"]))
        cfg = a1.TargetVolConfig(target_vol=0.075, cap=2.0, band=0.10)
        sched = a1.leverage_schedule(sig, cfg)
        # desired=[1.5,1.4423,0.9375,1.0]；3.8%<10%持有；37.5%>10%调；6.7%<10%持有。
        np.testing.assert_allclose(sched["k"].values, [1.5, 1.5, 0.9375, 0.9375],
                                   atol=1e-12, rtol=0)
        self.assertEqual(list(sched["adjusted"]), [True, False, True, False])

    def test_band_zero_always_adjusts(self):
        sig = pd.Series([0.05, 0.052, 0.08],
                        index=pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31"]))
        cfg = a1.TargetVolConfig(target_vol=0.075, cap=2.0, band=0.0)
        sched = a1.leverage_schedule(sig, cfg)
        np.testing.assert_allclose(sched["k"].values, sched["desired"].values,
                                   atol=1e-12, rtol=0)

    def test_band_020_holds_13pct_change(self):
        sig = pd.Series([0.05, 0.058],
                        index=pd.to_datetime(["2015-01-31", "2015-02-28"]))
        # desired 1.5 → 1.2931：13.8% 变化。band .2 持有；band .1 调整。
        k20 = a1.leverage_schedule(sig, a1.TargetVolConfig(target_vol=0.075, cap=2.0,
                                                           band=0.20))["k"]
        k10 = a1.leverage_schedule(sig, a1.TargetVolConfig(target_vol=0.075, cap=2.0,
                                                           band=0.10))["k"]
        np.testing.assert_allclose(k20.values, [1.5, 1.5], atol=1e-12, rtol=0)
        np.testing.assert_allclose(k10.values, [1.5, 0.075 / 0.058], atol=1e-12, rtol=0)

    def test_buffer_relative_semantics(self):
        sig = pd.Series([0.0375, 0.039473684210526315, 0.04411764705882353],
                        index=pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31"]))
        # desired = [2.0, 1.9, 1.7]：5% 持有；15% 调整（band .1，相对 k_prev）。
        cfg = a1.TargetVolConfig(target_vol=0.075, cap=2.5, band=0.10)
        k = a1.leverage_schedule(sig, cfg)["k"]
        np.testing.assert_allclose(k.values, [2.0, 2.0, 1.7], atol=1e-9, rtol=0)


class TestExposureScaling(unittest.TestCase):
    def setUp(self):
        self.books, self.W = a1.toy_books(), a1.toy_weights()
        self.exp_base = p03.exposure_from_books(self.books, self.W, cost=a1.COST)

    def test_exposure_linearity_multiple_k(self):
        np.testing.assert_allclose(self.exp_base["long_notional"].values, 0.55,
                                   atol=1e-12, rtol=0)
        np.testing.assert_allclose(self.exp_base["short_notional"].values, 0.45,
                                   atol=1e-12, rtol=0)
        for k in (0.5, 1.0, 1.5, 2.5):
            exp_k = p03.exposure_from_books(self.books, self.W.mul(k, axis=0), cost=a1.COST)
            for c in ("long_notional", "short_notional", "futures_notional"):
                np.testing.assert_allclose(exp_k[c].values, k * self.exp_base[c].values,
                                           atol=1e-12, rtol=0, err_msg=f"k={k} {c}")

    def test_first_month_net_exact_linearity(self):
        det_b = combined_net(self.books, self.W, cost=a1.COST, details=True)
        for k in (1.5, 2.5):
            det_k = combined_net(self.books, self.W.mul(k, axis=0), cost=a1.COST,
                                 details=True)
            np.testing.assert_allclose(det_k["net"].iloc[0], k * det_b["net"].iloc[0],
                                       atol=1e-12, rtol=0)

    def test_later_months_net_gap_small_informational(self):
        """后续月 carry/(1+net) 归一分母随缩放 → 非精确 k 倍，但差异小额（信息项）。"""
        det_b = combined_net(self.books, self.W, cost=a1.COST, details=True)
        det_k = combined_net(self.books, self.W.mul(2.5, axis=0), cost=a1.COST,
                             details=True)
        gap = (det_k["net"].iloc[1:] - 2.5 * det_b["net"].iloc[1:]).abs().max()
        self.assertLess(float(gap), 1e-3)

    def test_mutation_scale_long_only_detected(self):
        """变异：只缩多头不缩空头 → 线性校验必抓。"""
        exp_k = p03.exposure_from_books(self.books, self.W.mul(2.5, axis=0), cost=a1.COST)
        bad = exp_k.copy()
        bad["short_notional"] = self.exp_base["short_notional"].values
        diff = (bad["short_notional"] - 2.5 * self.exp_base["short_notional"]).abs().max()
        self.assertGreater(float(diff), 1e-6)


class TestFinancingLedger(unittest.TestCase):
    def test_hand_ledger_k25_all_components(self):
        hand = a1.toy_hand_ledger(2.5)
        exp = a1.toy_ledger_exposures(2.5)
        cfg = a1.toy_cap_config()
        keys = ["borrowing", "free_cash", "cash_interest", "proceeds_interest",
                "short_margin_interest", "financing_cost", "borrow_fee", "total_net"]
        for i, t in enumerate(exp.index):
            row = exp.loc[t]
            got = p03.ledger_month(row["ls_net"], row["long_notional"],
                                   row["short_notional"], row["futures_notional"],
                                   hand[i]["rf"], cfg,
                                   short_mix={"large": 1.0, "mid": 0.0, "small": 0.0},
                                   unborrowable_frac=0.0)
            for key in keys:
                self.assertAlmostEqual(got[key], hand[i][key], places=12,
                                       msg=f"m{i+1}.{key}")

    def test_hand_closed_constants(self):
        h = a1.toy_hand_ledger(2.5)
        self.assertAlmostEqual(h[0]["borrowing"], 0.54375, places=12)
        self.assertAlmostEqual(h[0]["total_net"], 0.02539375, places=12)
        self.assertAlmostEqual(h[1]["total_net"], -0.01135625, places=12)
        self.assertAlmostEqual(h[2]["total_net"], 0.02189375, places=12)
        h1 = a1.toy_hand_ledger(1.0)
        self.assertAlmostEqual(h1[0]["borrowing"], 0.0, places=12)
        self.assertAlmostEqual(h1[0]["free_cash"], 0.3825, places=12)
        self.assertAlmostEqual(h1[0]["total_net"], 0.011575, places=12)

    def test_financing_increases_with_leverage(self):
        cfg = a1.toy_cap_config()
        Bs = []
        for k in (1.0, 1.5, 2.0, 2.5):
            r = p03.ledger_month(0.0, 0.55 * k, 0.45 * k, 0.0, 0.002, cfg,
                                 short_mix={"large": 1.0, "mid": 0.0, "small": 0.0},
                                 unborrowable_frac=0.0)
            Bs.append(r["borrowing"])
            self.assertAlmostEqual(r["financing_cost"], (0.002 + 0.001) * r["borrowing"],
                                   places=12)
        self.assertEqual(Bs[0], 0.0)
        self.assertEqual(Bs[1], 0.0)
        self.assertAlmostEqual(Bs[2], 0.235, places=12)
        self.assertAlmostEqual(Bs[3], 0.54375, places=12)
        self.assertTrue(all(Bs[i] <= Bs[i + 1] for i in range(3)))

    def test_borrow_fee_scales_linearly(self):
        cfg = a1.toy_cap_config()
        f1 = p03.ledger_month(0.0, 0.55, 0.45, 0.0, 0.002, cfg,
                              short_mix={"large": 1.0, "mid": 0.0, "small": 0.0},
                              unborrowable_frac=0.0)["borrow_fee"]
        for k in (1.5, 2.5):
            fk = p03.ledger_month(0.0, 0.55 * k, 0.45 * k, 0.0, 0.002, cfg,
                                  short_mix={"large": 1.0, "mid": 0.0, "small": 0.0},
                                  unborrowable_frac=0.0)["borrow_fee"]
            self.assertAlmostEqual(fk, k * f1, places=12)

    def test_regT_diagnostic(self):
        self.assertEqual(a1.regT_violation_months(a1.toy_ledger_exposures(1.0)), 0)
        self.assertEqual(a1.regT_violation_months(a1.toy_ledger_exposures(2.5)), 3)


class TestBreakeven(unittest.TestCase):
    def setUp(self):
        self.hand = a1.toy_hand_ledger(2.5)
        self.win = pd.DataFrame({"borrowing": [h["borrowing"] for h in self.hand],
                                 "rf": [h["rf"] for h in self.hand],
                                 "total_net": [h["total_net"] for h in self.hand]})

    def test_closed_form_arithmetic(self):
        be = a1.financing_breakeven(self.win, 120.0)
        e0 = np.array([h["total_net"] - h["rf"] for h in self.hand])
        closed = 120.0 + 120000.0 * e0.mean() / 0.54375
        self.assertAlmostEqual(be["breakeven_spread_bp_arith"], closed, places=8)

    def test_zero_mean_excess_at_breakeven_spread(self):
        be = a1.financing_breakeven(self.win, 120.0)
        cfg = a1.toy_cap_config()
        cfg.financing_spread_bp = be["breakeven_spread_bp_arith"]
        m, _ = p03.build_ledger(a1.toy_ledger_exposures(2.5), a1.toy_rf_monthly(), cfg)
        self.assertAlmostEqual(float((m["total_net"] - m["rf"]).mean()), 0.0, places=12)

    def test_geo_breakeven_root_and_order(self):
        be = a1.financing_breakeven(self.win, 120.0)
        geo_bp = be["breakeven_spread_bp_geo"]
        self.assertTrue(np.isfinite(geo_bp))
        cfg = a1.toy_cap_config()
        cfg.financing_spread_bp = geo_bp
        m, _ = p03.build_ledger(a1.toy_ledger_exposures(2.5), a1.toy_rf_monthly(), cfg)
        geo = float(((1 + m["total_net"]).prod() / (1 + m["rf"]).prod()) ** (12.0 / 3) - 1)
        self.assertAlmostEqual(geo, 0.0, places=9)
        # 几何口径含波动拖累 → 盈亏平衡利差低于算术口径。
        self.assertLess(geo_bp, be["breakeven_spread_bp_arith"])

    def test_no_borrowing_breakeven_nan(self):
        win = self.win.copy()
        win["borrowing"] = 0.0
        be = a1.financing_breakeven(win, 120.0)
        self.assertTrue(np.isnan(be["breakeven_spread_bp_arith"]))
        self.assertEqual(be["breakeven_note"], "no_borrowing_financing_irrelevant")

    def test_negative_excess_breakeven_below_spread0(self):
        win = pd.DataFrame({"borrowing": [0.5, 0.5, 0.5],
                            "rf": [0.002, 0.003, 0.004],
                            "total_net": [0.001, 0.002, 0.003]})
        be = a1.financing_breakeven(win, 120.0)
        # mean excess = -0.001 → be = 120 - 240 = -120bp。
        self.assertAlmostEqual(be["breakeven_spread_bp_arith"], -120.0, places=9)


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.cells = [("BASE", "baseline", None),
                      ("TOY", "grid", a1.TargetVolConfig(target_vol=0.075, cap=2.5,
                                                         window=126, band=0.10))]
        self.grid, self.monthly, self.stress, self.surface = a1.run_grid(
            self.cells, a1.toy_books(), a1.toy_weights(), a1.toy_daily_sigma003(),
            a1.toy_rf_monthly(), a1.toy_cap_config(), expected_n=3,
            window_label="toy-3mo")

    def test_sharpe_ddof1_hand(self):
        mon = self.monthly[self.monthly["cell_id"] == "TOY"]
        e = (mon["total_net"] - mon["rf"]).values
        mean = sum(e) / len(e)
        var = sum((x - mean) ** 2 for x in e) / (len(e) - 1)
        hand = np.sqrt(12) * mean / np.sqrt(var)
        got = float(self.grid.loc[self.grid["cell_id"] == "TOY", "sharpe_total"].iloc[0])
        self.assertAlmostEqual(got, hand, places=10)
        # 禁止净收益 mean/std 冒充：deprecated 口径必须不同。
        dep = float(np.sqrt(12) * mon["total_net"].mean() / mon["total_net"].std(ddof=1))
        self.assertGreater(abs(got - dep), 1e-6)

    def test_rf_realized_month_matching(self):
        mon = self.monthly[self.monthly["cell_id"] == "TOY"]
        np.testing.assert_allclose(mon["rf"].values, [0.002, 0.003, 0.004], atol=0, rtol=0)
        real = pd.to_datetime(mon["realized_month"]).dt.to_period("M")
        self.assertEqual(list(real.astype(str)), ["2015-02", "2015-03", "2015-04"])

    def test_cagr_mdd_hand(self):
        mon = self.monthly[self.monthly["cell_id"] == "TOY"]
        r = mon["total_net"].values
        hand_cagr = float(np.prod(1 + r) ** (12.0 / 3) - 1)
        got = float(self.grid.loc[self.grid["cell_id"] == "TOY", "cagr_total"].iloc[0])
        self.assertAlmostEqual(got, hand_cagr, places=12)
        nav = np.concatenate([[1.0], np.cumprod(1 + r)])
        hand_mdd = float((nav / np.maximum.accumulate(nav) - 1).min())
        self.assertAlmostEqual(float(self.grid.loc[self.grid["cell_id"] == "TOY",
                                                   "mdd_total"].iloc[0]), hand_mdd,
                               places=12)

    def test_baseline_equals_p03_ledger(self):
        exp_base = p03.exposure_from_books(a1.toy_books(), a1.toy_weights(), cost=a1.COST)
        m, _ = p03.build_ledger(exp_base, a1.toy_rf_monthly(), a1.toy_cap_config())
        mon = self.monthly[self.monthly["cell_id"] == "BASE"]
        np.testing.assert_allclose(mon["total_net"].values, m["total_net"].values,
                                   atol=1e-12, rtol=0)
        np.testing.assert_allclose(mon["leverage"].values, 1.0, atol=0, rtol=0)

    def test_wrong_expected_n_raises(self):
        with self.assertRaises(ValueError):
            a1.run_grid([("BASE", "baseline", None)], a1.toy_books(), a1.toy_weights(),
                        a1.toy_daily_sigma003(), a1.toy_rf_monthly(), a1.toy_cap_config(),
                        expected_n=131, window_label="toy")

    def test_monthly_exposures_scaled_and_sigma(self):
        mon = self.monthly[self.monthly["cell_id"] == "TOY"]
        np.testing.assert_allclose(mon["long_notional"].values, 2.5 * 0.55,
                                   atol=1e-12, rtol=0)
        np.testing.assert_allclose(mon["short_notional"].values, 2.5 * 0.45,
                                   atol=1e-12, rtol=0)
        np.testing.assert_allclose(mon["sigma_hat"].values, 0.03, atol=1e-12, rtol=0)
        np.testing.assert_allclose(mon["leverage"].values, 2.5, atol=1e-12, rtol=0)
        self.assertEqual(list(mon["adjusted"]), [True, False, False])


class TestStress(unittest.TestCase):
    def test_2008_out_of_sample(self):
        win = pd.DataFrame({"realized_month": pd.period_range("2015-02", periods=3,
                                                              freq="M").to_timestamp(how="end"),
                            "total_net": [0.01, 0.01, 0.01], "rf": [0.002] * 3,
                            "borrowing": [0.5] * 3, "financing_cost": [0.001] * 3,
                            "borrow_fee": [0.0005] * 3},
                           index=a1.toy_formations())
        rows = a1.stress_rows("X", win, pd.Series(2.0, index=win.index), 120.0)
        r08 = [r for r in rows if r["window"].startswith("2008")][0]
        self.assertEqual(r08["n_months"], 0)
        self.assertIn("OUT_OF_SAMPLE", r08["status"])

    def test_2020_window_selection(self):
        form = pd.period_range("2019-12", periods=12, freq="M").to_timestamp(how="end")
        real = pd.period_range("2020-01", periods=12, freq="M").to_timestamp(how="end")
        win = pd.DataFrame({"realized_month": real,
                            "total_net": [0.01] * 12, "rf": [0.002] * 12,
                            "borrowing": [0.5] * 12,
                            "financing_cost": [0.001] * 12,
                            "borrow_fee": [0.0005] * 12}, index=form)
        k = pd.Series(np.linspace(1.0, 2.0, 12), index=form)
        rows = a1.stress_rows("X", win, k, 120.0)
        r20 = [r for r in rows if r["window"] == "2020-02_2020-06"][0]
        self.assertEqual(r20["n_months"], 5)          # 实现月 2020-02..06
        self.assertEqual(r20["status"], "ok")
        # 形成月 2020-01..05 → k = linspace 的第 2..6 个（index 1..5）。
        self.assertAlmostEqual(r20["mean_leverage"], float(np.linspace(1.0, 2.0, 12)[1:6].mean()),
                               places=12)
        self.assertAlmostEqual(r20["financing_cost_sum"], 0.005, places=12)

    def test_stress_mdd_window_local(self):
        form = pd.period_range("2021-12", periods=3, freq="M").to_timestamp(how="end")
        real = pd.period_range("2022-01", periods=3, freq="M").to_timestamp(how="end")
        win = pd.DataFrame({"realized_month": real,
                            "total_net": [0.02, -0.05, 0.01], "rf": [0.002] * 3,
                            "borrowing": [0.5] * 3, "financing_cost": [0.001] * 3,
                            "borrow_fee": [0.0005] * 3}, index=form)
        rows = a1.stress_rows("X", win, pd.Series(2.0, index=form), 120.0)
        r22 = [r for r in rows if r["window"] == "2022-01_2022-12"][0]
        nav = np.array([1.0, 1.02, 1.02 * 0.95, 1.02 * 0.95 * 1.01])
        hand = float((nav / np.maximum.accumulate(nav) - 1).min())
        self.assertAlmostEqual(r22["mdd_window"], hand, places=12)


class TestEstimators(unittest.TestCase):
    def setUp(self):
        self.daily = _alt_daily(0.001, "2014-01-01", "2015-06-30")
        self.dec = pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31"])

    def test_ewma_positive_and_pit(self):
        cfg = a1.TargetVolConfig(estimator="ewma", ewma_halflife=63)
        s = a1.realized_vol_daily(self.daily, self.dec, cfg)
        self.assertTrue((s > 0).all())
        pert = self.daily.copy()
        pert.loc[pert.index > pd.Timestamp("2015-02-28")] *= 5.0
        s2 = a1.realized_vol_daily(pert, self.dec, cfg)
        np.testing.assert_allclose(s2.values[:2], s.values[:2], atol=0, rtol=0)

    def test_max_short_long_ge_each(self):
        cfg = a1.TargetVolConfig(estimator="max_short_long", short_window=60,
                                 long_window=252)
        s = a1.realized_vol_daily(self.daily, self.dec, cfg)
        s60 = a1.realized_vol_daily(self.daily, self.dec, a1.TargetVolConfig(window=60))
        s252 = a1.realized_vol_daily(self.daily, self.dec, a1.TargetVolConfig(window=252))
        self.assertTrue((s >= s60 - 1e-14).all())
        self.assertTrue((s >= s252 - 1e-14).all())

    def test_stress_max_expanding_hand(self):
        base = a1.realized_vol_daily(self.daily, self.dec, a1.TargetVolConfig(window=126))
        sm = a1.realized_vol_daily(self.daily, self.dec,
                                   a1.TargetVolConfig(estimator="stress_max", window=126))
        hand = base.expanding(min_periods=1).max()
        np.testing.assert_allclose(sm.values, hand.values, atol=0, rtol=0)
        self.assertTrue((sm >= base - 1e-14).all())

    def test_shrink_between_base_and_longrun(self):
        base = a1.realized_vol_daily(self.daily, self.dec, a1.TargetVolConfig(window=126))
        sh = a1.realized_vol_daily(self.daily, self.dec,
                                   a1.TargetVolConfig(estimator="shrink", window=126,
                                                      shrink_lambda=0.5))
        lr = base.expanding(min_periods=1).mean()
        np.testing.assert_allclose(sh.values, (0.5 * base + 0.5 * lr).values,
                                   atol=1e-14, rtol=0)

    def test_min_obs_warmup(self):
        short = _alt_daily(0.001, "2015-01-01", "2015-02-15")   # ~30 观测 < 60
        s = a1.realized_vol_daily(short, pd.to_datetime(["2015-02-15"]),
                                  a1.TargetVolConfig(window=126))
        self.assertTrue(np.isnan(s.iloc[0]))
        k = a1.leverage_schedule(s, a1.TargetVolConfig())["k"]
        self.assertEqual(float(k.iloc[0]), 1.0)

    def test_estimators_varying_vol_regime(self):
        """高波动→低波动切换：stress_max 记住历史最差；shrink 向长期均值收缩；
        max_short_long 取长窗；EWMA 随近期衰减。性质必须有判别力（非常数序列）。"""
        days = pd.bdate_range("2014-01-01", "2015-06-30")
        amp = np.where(days < pd.Timestamp("2015-03-01"), 0.004, 0.001)
        vals = amp * np.where(np.arange(len(days)) % 2 == 0, 1.0, -1.0)
        daily = pd.Series(vals, index=days)
        dec = pd.to_datetime(["2015-01-31", "2015-03-31", "2015-06-30"])
        base = a1.realized_vol_daily(daily, dec, a1.TargetVolConfig(window=126))
        self.assertGreater(base.iloc[0], base.iloc[2])          # 波动确实下降
        sm = a1.realized_vol_daily(daily, dec,
                                   a1.TargetVolConfig(estimator="stress_max", window=126))
        self.assertAlmostEqual(float(sm.iloc[2]), float(base.iloc[0]), places=12)
        self.assertGreater(float(sm.iloc[2]), float(base.iloc[2]))
        sh = a1.realized_vol_daily(daily, dec,
                                   a1.TargetVolConfig(estimator="shrink", window=126))
        self.assertGreater(float(sh.iloc[2]), float(base.iloc[2]))
        self.assertLess(float(sh.iloc[2]), float(sm.iloc[2]))
        msl = a1.realized_vol_daily(daily, dec,
                                    a1.TargetVolConfig(estimator="max_short_long"))
        s60 = a1.realized_vol_daily(daily, dec, a1.TargetVolConfig(window=60))
        s252 = a1.realized_vol_daily(daily, dec, a1.TargetVolConfig(window=252))
        # max(短窗,长窗)：零均值交替序列样本std=a*sqrt(N/(N-1))，短窗ddof修正更大，
        # 故首决策点短窗胜出——逐点取 max 才是正确性质（不能假设恒等于长窗）。
        np.testing.assert_allclose(msl.values, np.maximum(s60.values, s252.values),
                                   atol=1e-14, rtol=0)
        self.assertTrue((msl.values >= s60.values - 1e-14).all())
        self.assertTrue((msl.values >= s252.values - 1e-14).all())
        ew = a1.realized_vol_daily(daily, dec, a1.TargetVolConfig(estimator="ewma"))
        self.assertGreater(float(ew.iloc[0]), float(ew.iloc[2]))


class TestProxy(unittest.TestCase):
    def test_combined_start_targets_netting(self):
        targets = a1.combined_start_targets(a1.toy_books(), a1.toy_weights())
        t = a1.toy_formations()[0]
        s = targets[t]
        self.assertAlmostEqual(float(s["x"]), 0.3, places=12)
        self.assertAlmostEqual(float(s["z"]), -0.2, places=12)
        self.assertAlmostEqual(float(s["y"]), 0.25, places=12)
        self.assertAlmostEqual(float(s["w"]), -0.25, places=12)

    def test_daily_proxy_single_name_hand(self):
        """单名权重1：代理日收益=该名字日收益（nav 归一相消），执行 lag1 → f+2 起。"""
        days = pd.bdate_range("2015-01-01", "2015-01-12")
        f = days[0]
        rets = pd.DataFrame({"x": [0.0, 0.0, 0.01, 0.02, -0.01, 0.005, 0.0, 0.0]},
                            index=days[:8])
        targets = {f: pd.Series({"x": 1.0})}
        proxy = a1.build_daily_proxy(targets, rets, pd.Series(dtype=float),
                                     pd.DatetimeIndex([f]))
        # 执行日 days[1] 收盘建仓 → 首个收益日 days[2]。
        self.assertEqual(proxy.index[0], days[2])
        np.testing.assert_allclose(proxy.values, [0.01, 0.02, -0.01, 0.005, 0.0, 0.0],
                                   atol=1e-12, rtol=0)

    def test_proxy_index_future_uses_mktrf(self):
        days = pd.bdate_range("2015-01-01", "2015-01-12")
        f = days[0]
        rets = pd.DataFrame({"x": [0.0] * 8}, index=days[:8])
        mk = pd.Series([0.01] * 8, index=days[:8])
        targets = {f: pd.Series({"x": 0.8, "index_future": -0.2})}
        proxy = a1.build_daily_proxy(targets, rets, mk, pd.DatetimeIndex([f]))
        # 首日：0.8*0 + (-0.2)*0.01 = -0.002（nav=1）。
        self.assertAlmostEqual(float(proxy.iloc[0]), -0.002, places=12)


class TestConfigAndGrid(unittest.TestCase):
    def test_validate_rejects_bad(self):
        for kw in ({"target_vol": 0.0}, {"cap": 0.0}, {"band": 1.0}, {"band": -0.1},
                   {"estimator": "magic"}, {"window": 5}, {"shrink_lambda": 1.5},
                   {"min_obs": 5}, {"short_window": 300}):
            with self.assertRaises(ValueError, msg=str(kw)):
                a1.TargetVolConfig(**kw).validate()

    def test_default_cells_sparse_definition(self):
        cells = a1.default_cells()
        self.assertEqual(len(cells), 34)
        grid = [c for c in cells if c[1] == "grid"]
        self.assertEqual(len(grid), 27)
        ids = [c[0] for c in cells]
        self.assertEqual(len(ids), len(set(ids)))
        combos = {(c[2].target_vol, c[2].cap, c[2].window) for c in grid}
        expect = {(t, cp, w) for t in a1.TARGETS for cp in a1.CAPS for w in a1.WINDOWS}
        self.assertEqual(combos, expect)
        self.assertEqual(sum(1 for c in cells if c[1] == "baseline"), 1)
        self.assertEqual(sum(1 for c in cells if c[1] == "variant"), 4)
        self.assertEqual(sum(1 for c in cells if c[1] == "band"), 2)

    def test_surface_covers_grid(self):
        grid, monthly, stress, surface = a1.run_grid(
            [("BASE", "baseline", None),
             ("TV5_C1.5_W60", "grid", a1.TargetVolConfig(target_vol=0.05, cap=1.5,
                                                         window=60))],
            a1.toy_books(), a1.toy_weights(), a1.toy_daily_sigma003(),
            a1.toy_rf_monthly(), a1.toy_cap_config(), expected_n=3,
            window_label="toy")
        self.assertEqual(len(surface), len(a1.SURFACE_METRICS))
        self.assertTrue((surface["window"] == 60).all())
        self.assertIn("sharpe_total_minus_base", grid.columns)


if __name__ == "__main__":
    unittest.main(verbosity=2)