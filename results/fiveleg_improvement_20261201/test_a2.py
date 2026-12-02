# -*- coding: utf-8 -*-
"""A2 受约束最小方差复验 合成单元测试（不加载 CRSP，不启动全量回测）。

运行：py -3.14 -B results/fiveleg_improvement_20261201/test_a2.py
覆盖（预注册§6最低闸门 + 任务书）：
  1. 手算约束最小方差（2资产解析：binding/interior/宽约束封闭形式）；
     随机 PD 协方差 vs scipy SLSQP 交叉核对；缩放不变性；
  2. 收缩协方差公式 (1-d)S+d*diag(S)；两级（对角+长期）混合手算；
  3. 权重约束 (1-m)prior..(1+m)prior 满足；权重和=1；long-only；目标不劣于先验；
  4. PIT：改未来腿收益不变过去权重/协方差/先验；未来函数变异必抓；
  5. rf 超额选参只用 val：test 扰动不变选中配置与 val 夏普；平手裁决；仅 grid family；
  6. 阈值交易：缓冲持有/采纳手算；desired 不变不交易；meta.max_dw；
  7. rf 实现月(+1)匹配；标准夏普 ddof=1 手算；CAGR/MDD 手算；deprecated 口径不同；
  8. 资本账本：long-only 玩具 L=1 → B=0,C=0 → total=ls；独立库存循环重构 combined_net；
  9. CI：同序列差=0；分位有序；短窗 NaN；
 10. 配置校验拒坏值；稀疏网格定义；曲面覆盖；expected_n/val-test 划分硬校验；
 11. 协方差样本不足回退先验；iv 本地复刻独立手算。
"""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import a2_minvar as a2  # noqa: E402
import p03_capital_ledger as p03  # noqa: E402
import p01_baseline as p01  # noqa: E402
from holdings_ledger import combined_net  # noqa: E402

HAS_SCIPY = importlib.util.find_spec("scipy") is not None


def _random_pd(rng, n):
    A = rng.normal(size=(n, n))
    return A @ A.T + np.diag(rng.uniform(0.5, 2.0, n))


def _hand_net_longonly(legs: pd.DataFrame, W: pd.DataFrame,
                       cost: float = 0.001) -> np.ndarray:
    """独立库存循环重构 long-only 玩具组合 net（carry=0，互异名无净额化）。"""
    prev: dict = {}
    out = []
    for t, row in W.iterrows():
        if row.isna().any():
            continue
        gross = sum(float(row[c]) * float(legs.loc[t, c]) for c in W.columns)
        vol = sum(abs(float(row[c]) - prev.get(c, 0.0)) for c in W.columns)
        net = gross - cost * vol
        out.append(net)
        prev = {c: float(row[c]) * (1.0 + float(legs.loc[t, c])) / (1.0 + net)
                for c in W.columns}
    return np.array(out)


class TestMinVarHand(unittest.TestCase):
    def test_binding_two_asset(self):
        """cov=diag(.04,.01)：w1_unc=.2 < lo1=.25 → binding (.25,.75)。"""
        cov = np.diag([0.04, 0.01])
        prior = np.array([1 / 3, 2 / 3])
        w = a2.minvar_weights(cov, prior, 0.25)
        np.testing.assert_allclose(w, [0.25, 0.75], atol=1e-10, rtol=0)

    def test_interior_two_asset(self):
        cov = np.array([[0.04, 0.02], [0.02, 0.04]])
        w = a2.minvar_weights(cov, np.array([0.5, 0.5]), 0.25)
        np.testing.assert_allclose(w, [0.5, 0.5], atol=1e-10, rtol=0)

    def test_wide_bounds_closed_form(self):
        """宽约束不 binding → 无约束解析 w1=(b-c)/(a+b-2c)。"""
        cov = np.array([[0.09, 0.01], [0.01, 0.04]])
        w = a2.minvar_weights(cov, np.array([0.5, 0.5]), 0.99)
        hand = (0.04 - 0.01) / (0.09 + 0.04 - 2 * 0.01)
        np.testing.assert_allclose(w, [hand, 1 - hand], atol=1e-9, rtol=0)

    def test_upper_bound_binding(self):
        """cov=diag(.01,.04)：w1_unc=.8 > hi1=.75·? prior=(.5,.5),m=.25→hi1=.625 → binding。"""
        cov = np.diag([0.01, 0.04])
        w = a2.minvar_weights(cov, np.array([0.5, 0.5]), 0.25)
        np.testing.assert_allclose(w, [0.625, 0.375], atol=1e-10, rtol=0)

    def test_scale_invariance(self):
        cov = np.array([[0.04, 0.01], [0.01, 0.09]])
        prior = np.array([0.4, 0.6])
        w1 = a2.minvar_weights(cov, prior, 0.25)
        w7 = a2.minvar_weights(cov * 7.0, prior, 0.25)
        np.testing.assert_allclose(w1, w7, atol=1e-12, rtol=0)

    def test_random_constraints_sum_bounds_objective(self):
        rng = np.random.default_rng(7)
        for n in (2, 3, 5):
            for _ in range(8):
                cov = _random_pd(rng, n)
                prior = rng.uniform(0.05, 1.0, n)
                prior /= prior.sum()
                for m in (0.10, 0.25, 0.50):
                    w = a2.minvar_weights(cov, prior, m)
                    self.assertAlmostEqual(float(w.sum()), 1.0, places=9)
                    self.assertTrue((w >= (1 - m) * prior - 1e-9).all())
                    self.assertTrue((w <= (1 + m) * prior + 1e-9).all())
                    self.assertTrue((w >= -1e-12).all())          # long-only
                    self.assertLessEqual(float(w @ cov @ w),
                                         float(prior @ cov @ prior) + 1e-12)

    @unittest.skipUnless(HAS_SCIPY, "scipy not installed")
    def test_vs_scipy_slsqp(self):
        from scipy.optimize import minimize
        rng = np.random.default_rng(11)
        for n in (2, 3, 5):
            for _ in range(4):
                cov = _random_pd(rng, n)
                prior = rng.uniform(0.05, 1.0, n)
                prior /= prior.sum()
                m = 0.25
                lo, hi = (1 - m) * prior, (1 + m) * prior
                res = minimize(lambda x: x @ cov @ x, prior,
                               jac=lambda x: 2 * cov @ x, method="SLSQP",
                               bounds=list(zip(lo, hi)),
                               constraints=[dict(type="eq", fun=lambda x: x.sum() - 1,
                                                 jac=lambda x: np.ones_like(x))],
                               options=dict(ftol=1e-14, maxiter=500))
                self.assertTrue(res.success)
                w = a2.minvar_weights(cov, prior, m)
                np.testing.assert_allclose(w, res.x, atol=1e-6, rtol=0)
                self.assertLessEqual(float(w @ cov @ w), float(res.x @ cov @ res.x) + 1e-9)

    def test_bad_inputs_raise(self):
        cov = np.diag([0.04, 0.01])
        with self.assertRaises(ValueError):
            a2.minvar_weights(cov, np.array([0.5, 0.6]), 0.25)   # sum != 1
        with self.assertRaises(ValueError):
            a2.minvar_weights(cov, np.array([-0.1, 1.1]), 0.25)  # 负先验
        with self.assertRaises(ValueError):
            a2.minvar_weights(cov, np.array([0.5, 0.5]), 0.0)    # m=0
        with self.assertRaises(ValueError):
            a2.minvar_weights(np.diag([0.0, 0.01]), np.array([0.5, 0.5]), 0.25)


class TestShrinkage(unittest.TestCase):
    def test_formula_hand(self):
        S = np.array([[4.0, 2.0], [2.0, 1.0]]) * 1e-4
        np.testing.assert_allclose(a2.shrink_cov(S, 0.5),
                                   np.array([[4.0, 1.0], [1.0, 1.0]]) * 1e-4,
                                   atol=1e-18, rtol=0)
        np.testing.assert_allclose(a2.shrink_cov(S, 0.25),
                                   0.75 * S + 0.25 * np.diag(np.diag(S)),
                                   atol=1e-18, rtol=0)
        np.testing.assert_allclose(a2.shrink_cov(S, 1.0), np.diag(np.diag(S)),
                                   atol=0, rtol=0)
        np.testing.assert_allclose(a2.shrink_cov(S, 0.0), S, atol=0, rtol=0)

    def test_shrink_preserves_diagonal(self):
        rng = np.random.default_rng(3)
        S = _random_pd(rng, 5)
        for d in (0.0, 0.3, 1.0):
            np.testing.assert_allclose(np.diag(a2.shrink_cov(S, d)), np.diag(S),
                                       atol=1e-14, rtol=0)

    def test_alternating_closed_form(self):
        """交替±a 偶数窗：var=a^2*N/(N-1)；delta=1 → 纯对角（手算）。"""
        legs = a2.toy_legs_exact(24)
        cfg = a2.toy_cfg(delta=1.0, gamma_long=0.0)
        got = a2.estimate_cov(legs.iloc[:12], cfg)
        varA = 0.02 ** 2 * 12 / 11
        varB = 0.01 ** 2 * 12 / 11
        sc = (varA + varB) / 2
        np.testing.assert_allclose(got, np.diag([varA / sc, varB / sc]),
                                   atol=1e-12, rtol=0)

    def test_two_stage_longrun_blend_hand(self):
        legs = a2.toy_legs_sel(24)
        cfg = a2.toy_cfg(delta=0.5, gamma_long=0.5)
        hist = legs.iloc[:24]
        got = a2.estimate_cov(hist, cfg)
        S = np.cov(hist.tail(12).values, rowvar=False, ddof=1)
        L = np.cov(hist.values, rowvar=False, ddof=1)
        S1 = 0.5 * S + 0.5 * np.diag(np.diag(S))
        L1 = 0.5 * L + 0.5 * np.diag(np.diag(L))
        mix = 0.5 * S1 + 0.5 * L1
        np.testing.assert_allclose(got, mix / np.mean(np.diag(mix)), atol=1e-12, rtol=0)

    def test_gamma_zero_equals_single_stage(self):
        legs = a2.toy_legs_sel(30)
        hist = legs.iloc[:24]
        c0 = a2.toy_cfg(delta=0.5, gamma_long=0.0)
        S = np.cov(hist.tail(12).values, rowvar=False, ddof=1)
        S1 = a2.shrink_cov(S, 0.5)
        np.testing.assert_allclose(a2.estimate_cov(hist, c0),
                                   S1 / np.mean(np.diag(S1)), atol=1e-12, rtol=0)

    def test_insufficient_obs_returns_none(self):
        legs = a2.toy_legs_exact(24)
        cfg = a2.toy_cfg(min_cov_obs=24)
        self.assertIsNone(a2.estimate_cov(legs.iloc[:12], cfg))

    def test_bad_delta_raises(self):
        with self.assertRaises(ValueError):
            a2.shrink_cov(np.eye(2), 1.5)
        with self.assertRaises(ValueError):
            a2.shrink_cov(np.array([[1.0, np.nan], [np.nan, 1.0]]), 0.5)


class TestPIT(unittest.TestCase):
    def setUp(self):
        self.legs = a2.toy_legs_sel(48)
        self.cfg = a2.toy_cfg(delta=0.5, gamma_long=0.5, buffer=0.0)
        self.pert = self.legs.copy()
        self.pert.iloc[30:] = self.pert.iloc[30:] * 4.0 - 0.02

    def test_future_perturbation_past_weights_unchanged(self):
        W0, _ = a2.rolling_minvar(self.legs, self.cfg)
        W1, _ = a2.rolling_minvar(self.pert, self.cfg)
        np.testing.assert_allclose(W1.iloc[:30].values, W0.iloc[:30].values,
                                   atol=0, rtol=0)
        self.assertGreater(float(np.abs(W1.iloc[30:].values
                                        - W0.iloc[30:].values).max()), 1e-9)

    def test_cov_and_prior_use_only_past(self):
        k = 24
        hist = self.legs.iloc[:k]
        hist_p = self.pert.iloc[:k]
        np.testing.assert_allclose(a2.estimate_cov(hist, self.cfg),
                                   a2.estimate_cov(hist_p, self.cfg), atol=0, rtol=0)
        np.testing.assert_allclose(a2.prior_weights(hist, self.cfg),
                                   a2.prior_weights(hist_p, self.cfg), atol=0, rtol=0)

    def test_mutation_future_cov_detected(self):
        """变异：用未来窗 [k, k+12] 估协方差 → 权重必须与 PIT 不同（判别力）。

        注：m=0.25 强约束下若 n-1 个权重钉在边界，自由权重由 sum=1 决定、与 cov
        无关（真实性质）→ 变异测试用宽约束 m=0.9 保证内点解，cov 差异必然传导。
        """
        cfg = a2.toy_cfg(delta=0.5, gamma_long=0.0, range_mult=0.9, buffer=0.0)
        W0, _ = a2.rolling_minvar(self.legs, cfg)
        k = 24
        prior = a2.prior_weights(self.legs.iloc[:k], cfg)
        fut = self.legs.iloc[k:k + 12]          # 故意未来函数（跨 regime 切换点30）
        cov_f = a2.estimate_cov(fut, cfg)
        w_bad = a2.minvar_weights(cov_f, prior, cfg.range_mult)
        self.assertGreater(float(np.abs(w_bad - W0.iloc[k].values).max()), 1e-9)

    def test_warmup_nan(self):
        W, _ = a2.rolling_minvar(self.legs, self.cfg)
        self.assertTrue(np.isnan(W.iloc[:12].values).all())
        self.assertTrue(np.isfinite(W.iloc[12:].values).all())


class TestBuffer(unittest.TestCase):
    def test_hold_small_change(self):
        cur = np.array([0.25, 0.75])
        desired = np.array([0.255, 0.745])
        w, adj = a2.apply_buffer(desired, cur, 0.01)
        np.testing.assert_allclose(w, cur, atol=0, rtol=0)
        self.assertFalse(adj)

    def test_adjust_large_change(self):
        cur = np.array([0.25, 0.75])
        desired = np.array([0.30, 0.70])
        w, adj = a2.apply_buffer(desired, cur, 0.01)
        np.testing.assert_allclose(w, desired, atol=0, rtol=0)
        self.assertTrue(adj)

    def test_boundary_equality_holds(self):
        cur = np.array([0.25, 0.75])
        desired = np.array([0.265625, 0.734375])   # max|dw|=2^-6 == buffer（二进制精确）
        w, adj = a2.apply_buffer(desired, cur, 0.015625)
        np.testing.assert_allclose(w, cur, atol=0, rtol=0)
        self.assertFalse(adj)

    def test_first_month_adopts(self):
        desired = np.array([0.4, 0.6])
        w, adj = a2.apply_buffer(desired, None, 0.01)
        np.testing.assert_allclose(w, desired, atol=0, rtol=0)
        self.assertTrue(adj)

    def test_constant_desired_no_trade(self):
        """交替序列 delta=1 → desired 恒定 → 首次采纳后全部持有（不交易）。"""
        legs = a2.toy_legs_exact(24)
        cfg = a2.toy_cfg(delta=1.0, gamma_long=0.0, buffer=0.01)
        W, meta = a2.rolling_minvar(legs, cfg)
        re = meta[meta["reest"]]
        self.assertEqual(list(re["adjusted"]), [True, False])
        np.testing.assert_allclose(W.iloc[12:].values,
                                   np.tile([0.25, 0.75], (12, 1)), atol=1e-10, rtol=0)

    def test_meta_max_dw(self):
        legs = a2.toy_legs_sel(48)
        cfg = a2.toy_cfg(buffer=0.0)
        _, meta = a2.rolling_minvar(legs, cfg)
        re = meta[meta["reest"]]
        self.assertTrue((re["max_dw"].iloc[1:] >= 0).all())
        self.assertTrue(np.isnan(re["max_dw"].iloc[0]))   # 首月无 prev


class TestSelection(unittest.TestCase):
    def setUp(self):
        self.legs = a2.toy_legs_sel(48)
        self.books = a2.toy_books_from_legs(self.legs)
        self.rf = p01.rf_monthly(a2.toy_rf_daily())
        self.cap = a2.pb_capital_config(50.0)
        self.grid, self.monthly, self.surface, self.weights, self.sel = a2.run_grid(
            a2.toy_cells(), self.books, self.legs, self.rf, self.cap,
            a2.TOY_WINDOW, a2.TOY_VAL, a2.TOY_TEST, a2.TOY_N, "toy", boot_B=50)

    def test_selection_uses_only_val(self):
        """扰动 test 段腿收益 → 选中配置与全部 val 夏普不变；test 夏普变。"""
        pert = self.legs.copy()
        pert.iloc[24:] = pert.iloc[24:] * 3.0 + 0.01
        grid_p, _, _, _, sel_p = a2.run_grid(
            a2.toy_cells(), a2.toy_books_from_legs(pert), pert, self.rf, self.cap,
            a2.TOY_WINDOW, a2.TOY_VAL, a2.TOY_TEST, a2.TOY_N, "toy-pert", boot_B=20)
        self.assertEqual(sel_p["selected_cell"], self.sel["selected_cell"])
        np.testing.assert_allclose(grid_p["sharpe_val"].values,
                                   self.grid["sharpe_val"].values, atol=1e-12, rtol=0)
        self.assertGreater(float(np.abs(grid_p["sharpe_test"].values
                                        - self.grid["sharpe_test"].values).max()), 1e-6)

    def test_val_sharpe_hand_ddof1(self):
        cid = self.sel["selected_cell"]
        mon = self.monthly[self.monthly["cell_id"] == cid]
        real = pd.to_datetime(mon["realized_month"]).dt.to_period("M")
        vm = (real >= pd.Period(a2.TOY_VAL[0], "M")) & (real <= pd.Period(a2.TOY_VAL[1], "M"))
        e = (mon.loc[vm, "total_net"] - mon.loc[vm, "rf"]).values
        mean = sum(e) / len(e)
        var = sum((x - mean) ** 2 for x in e) / (len(e) - 1)
        hand = np.sqrt(12) * mean / np.sqrt(var)
        self.assertAlmostEqual(self.sel["sharpe_val"], float(hand), places=10)

    def test_tiebreak_stronger_shrink_tighter_range(self):
        grid = pd.DataFrame([
            {"cell_id": "A", "family": "grid", "sharpe_val": 1.0, "delta": 0.5,
             "range_mult": 0.25},
            {"cell_id": "B", "family": "grid", "sharpe_val": 1.0, "delta": 0.75,
             "range_mult": 0.25},
            {"cell_id": "C", "family": "grid", "sharpe_val": 1.0, "delta": 0.75,
             "range_mult": 0.10},
            {"cell_id": "V", "family": "variant", "sharpe_val": 9.0, "delta": 1.0,
             "range_mult": 0.10},
        ])
        self.assertEqual(a2.select_params(grid)["cell_id"], "C")

    def test_selection_only_grid_family(self):
        self.assertTrue(self.sel["selected_cell"].startswith("MV_"))
        g = self.grid[self.grid["family"] == "grid"]
        best = g.loc[g["sharpe_val"].astype(float).idxmax()]
        self.assertEqual(self.sel["selected_cell"], best["cell_id"])

    def test_selected_flag_unique(self):
        self.assertEqual(int(self.grid["selected"].sum()), 1)
        self.assertEqual(self.grid.loc[self.grid["selected"], "cell_id"].iloc[0],
                         self.sel["selected_cell"])


class TestLedgerAndMetrics(unittest.TestCase):
    def setUp(self):
        self.legs = a2.toy_legs_sel(48)
        self.books = a2.toy_books_from_legs(self.legs)
        self.rf = p01.rf_monthly(a2.toy_rf_daily())
        self.cap = a2.pb_capital_config(50.0)
        self.grid, self.monthly, self.surface, self.weights, self.sel = a2.run_grid(
            a2.toy_cells(), self.books, self.legs, self.rf, self.cap,
            a2.TOY_WINDOW, a2.TOY_VAL, a2.TOY_TEST, a2.TOY_N, "toy", boot_B=50)

    def test_longonly_toy_total_equals_ls(self):
        """L=1,S=0,F=0 → PB need=0 → B=0,C=0 → total_net=ls_net（rf 不重复入账）。"""
        for cid in self.monthly["cell_id"].unique():
            mon = self.monthly[self.monthly["cell_id"] == cid]
            np.testing.assert_allclose(mon["total_net"].values, mon["ls_net"].values,
                                       atol=1e-12, rtol=0)
            np.testing.assert_allclose(mon["borrowing"].values, 0.0, atol=1e-12, rtol=0)
            np.testing.assert_allclose(mon["free_cash"].values, 0.0, atol=1e-12, rtol=0)
            np.testing.assert_allclose(mon["long_notional"].values, 1.0, atol=1e-10, rtol=0)

    def test_combined_net_independent_inventory_loop(self):
        W, _ = a2.weights_for_cell(self.legs, a2.toy_cfg(delta=0.5))
        got = combined_net(self.books, W, cost=a2.COST).dropna().values
        hand = _hand_net_longonly(self.legs, W, cost=a2.COST)
        np.testing.assert_allclose(got, hand, atol=1e-12, rtol=0)

    def test_rf_realized_month_matching(self):
        mon = self.monthly[self.monthly["cell_id"] == "IV_ROLL"]
        real = pd.to_datetime(mon["realized_month"]).dt.to_period("M")
        lab = pd.to_datetime(mon["formation_date"]).dt.to_period("M")
        self.assertTrue((real == lab + 1).all())
        expect = self.rf.reindex(real).values
        np.testing.assert_allclose(mon["rf"].values, expect, atol=0, rtol=0)

    def test_sharpe_full_hand_ddof1_and_deprecated_differs(self):
        cid = "MV_D0.5_M0.25"
        mon = self.monthly[self.monthly["cell_id"] == cid]
        e = (mon["total_net"] - mon["rf"]).values
        hand = np.sqrt(12) * e.mean() / np.std(e, ddof=1)
        row = self.grid[self.grid["cell_id"] == cid].iloc[0]
        self.assertAlmostEqual(float(row["sharpe_full"]), float(hand), places=10)
        dep = np.sqrt(12) * mon["total_net"].mean() / mon["total_net"].std(ddof=1)
        self.assertGreater(abs(float(row["sharpe_full"]) - float(dep)), 1e-6)

    def test_cagr_mdd_hand(self):
        cid = "MV_D1_M0.25"
        mon = self.monthly[self.monthly["cell_id"] == cid]
        r = mon["total_net"].values
        hand_cagr = float(np.prod(1 + r) ** (12.0 / len(r)) - 1)
        nav = np.concatenate([[1.0], np.cumprod(1 + r)])
        hand_mdd = float((nav / np.maximum.accumulate(nav) - 1).min())
        row = self.grid[self.grid["cell_id"] == cid].iloc[0]
        self.assertAlmostEqual(float(row["cagr_total"]), hand_cagr, places=12)
        self.assertAlmostEqual(float(row["mdd_full"]), hand_mdd, places=12)

    def test_n_months_and_partition(self):
        for _, row in self.grid.iterrows():
            self.assertEqual(int(row["n_months"]), a2.TOY_N)
            self.assertEqual(int(row["n_val"]) + int(row["n_test"]), a2.TOY_N)

    def test_wrong_expected_n_raises(self):
        with self.assertRaises(ValueError):
            a2.run_grid(a2.toy_cells()[:1], self.books, self.legs, self.rf, self.cap,
                        a2.TOY_WINDOW, a2.TOY_VAL, a2.TOY_TEST, 999, "toy", boot_B=10)

    def test_val_test_overlap_raises(self):
        W, meta = a2.weights_for_cell(self.legs, a2.toy_cfg())
        with self.assertRaises(ValueError):
            a2.run_cell("X", "grid", {}, self.books, W, meta, self.rf, self.cap,
                        a2.TOY_WINDOW, ("2011-02", "2012-06"), ("2012-02", "2014-01"),
                        None, "toy")

    def test_weights_sum_one_in_ledger_months(self):
        wcols = [c for c in self.monthly.columns if c.startswith("w_")]
        np.testing.assert_allclose(self.monthly[wcols].sum(axis=1).values, 1.0,
                                   atol=1e-9, rtol=0)


class TestCI(unittest.TestCase):
    def setUp(self):
        legs = a2.toy_legs_sel(48)
        books = a2.toy_books_from_legs(legs)
        rf = p01.rf_monthly(a2.toy_rf_daily())
        _, self.monthly, _, _, _ = a2.run_grid(
            a2.toy_cells(), books, legs, rf, a2.pb_capital_config(50.0),
            a2.TOY_WINDOW, a2.TOY_VAL, a2.TOY_TEST, a2.TOY_N, "toy", boot_B=50)
        self.base = self.monthly[self.monthly["cell_id"] == "IV_ROLL"].set_index(
            "formation_date")

    def test_identical_series_zero(self):
        lo, med, hi = a2.boot_sharpe_diff_excess(
            self.base["total_net"], self.base["total_net"], self.base["rf"],
            block=6, B=100, seed=3)
        np.testing.assert_allclose([lo, med, hi], [0.0, 0.0, 0.0], atol=1e-12, rtol=0)

    def test_short_window_nan(self):
        s = self.base["total_net"].iloc[:6]
        rf = self.base["rf"].iloc[:6]
        lo, med, hi = a2.boot_sharpe_diff_excess(s, s * 1.01, rf, block=6, B=50)
        self.assertTrue(np.isnan(lo) and np.isnan(med) and np.isnan(hi))

    def test_ordering_and_seed_reproducible(self):
        other = self.monthly[self.monthly["cell_id"] == "MV_D0.5_M0.25"].set_index(
            "formation_date")
        a = a2.boot_sharpe_diff_excess(other["total_net"], self.base["total_net"],
                                       other["rf"], block=6, B=200, seed=5)
        b = a2.boot_sharpe_diff_excess(other["total_net"], self.base["total_net"],
                                       other["rf"], block=6, B=200, seed=5)
        self.assertEqual(a, b)
        self.assertLessEqual(a[0], a[1])
        self.assertLessEqual(a[1], a[2])

    def test_grid_ci_columns_present(self):
        legs = a2.toy_legs_sel(48)
        grid, _, _, _, _ = a2.run_grid(
            a2.toy_cells(), a2.toy_books_from_legs(legs), legs,
            p01.rf_monthly(a2.toy_rf_daily()), a2.pb_capital_config(50.0),
            a2.TOY_WINDOW, a2.TOY_VAL, a2.TOY_TEST, a2.TOY_N, "toy", boot_B=50)
        for c in ("ci_test_lo", "ci_test_med", "ci_test_hi",
                  "ci_full_lo", "ci_full_med", "ci_full_hi"):
            self.assertIn(c, grid.columns)
        iv = grid[grid["cell_id"] == "IV_ROLL"].iloc[0]
        np.testing.assert_allclose([iv["ci_test_lo"], iv["ci_test_med"], iv["ci_test_hi"]],
                                   [0.0, 0.0, 0.0], atol=1e-12, rtol=0)


class TestControlsAndGrid(unittest.TestCase):
    def test_iv_replica_hand(self):
        """本地 iv 复刻 = 独立 numpy 手算（tail std 倒数归一，每6月重估）。"""
        legs = a2.toy_legs_sel(48)
        W = a2.rolling_iv_local(legs, warmup=12, reest=6, vol_win=12)
        for k in range(12, 48):
            base = (k - 12) // 6 * 6 + 12
            hist = legs.iloc[:base].tail(12)
            sd = np.std(hist.values, axis=0, ddof=1)
            inv = 1.0 / sd
            hand = inv / inv.sum()
            np.testing.assert_allclose(W.iloc[k].values, hand, atol=1e-12, rtol=0)

    def test_fallback_prior_when_cov_insufficient(self):
        legs = a2.toy_legs_exact(24)
        cfg = a2.toy_cfg(min_cov_obs=24)        # tail12 < 24 → 回退先验
        W, _ = a2.rolling_minvar(legs, cfg)
        Wiv = a2.rolling_iv_local(legs, warmup=12, reest=6, vol_win=12)
        np.testing.assert_allclose(W.iloc[12:].values, Wiv.iloc[12:].values,
                                   atol=1e-12, rtol=0)

    def test_equal_prior_weights(self):
        legs = a2.toy_legs_sel(24)
        cfg = a2.toy_cfg(prior="equal")
        np.testing.assert_allclose(a2.prior_weights(legs.iloc[:12], cfg),
                                   np.ones(3) / 3, atol=0, rtol=0)

    def test_config_validate_rejects_bad(self):
        for kw in ({"delta": 1.5}, {"delta": -0.1}, {"gamma_long": 1.2},
                   {"range_mult": 0.0}, {"range_mult": 1.0}, {"prior": "magic"},
                   {"cov_win": 3}, {"vol_win": 3}, {"reest": 0}, {"warmup": 5},
                   {"buffer": -0.01}, {"min_cov_obs": 2}):
            with self.assertRaises(ValueError, msg=str(kw)):
                a2.MinVarConfig(**kw).validate()

    def test_default_cells_sparse_definition(self):
        cells = a2.default_cells()
        self.assertEqual(len(cells), 23)
        grid = [c for c in cells if c[1] == "grid"]
        self.assertEqual(len(grid), 12)
        combos = {(c[2].delta, c[2].range_mult) for c in grid}
        self.assertEqual(combos, {(d, m) for d in a2.DELTAS for m in a2.RANGES})
        ids = [c[0] for c in cells]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(sum(1 for c in cells if c[1] == "control"), 2)
        self.assertEqual(sum(1 for c in cells if c[1] == "anchor_is"), 1)
        self.assertEqual(sum(1 for c in cells if c[1] == "variant"), 8)

    def test_surface_covers_grid_windows_metrics(self):
        legs = a2.toy_legs_sel(48)
        grid, _, surface, _, _ = a2.run_grid(
            a2.toy_cells(), a2.toy_books_from_legs(legs), legs,
            p01.rf_monthly(a2.toy_rf_daily()), a2.pb_capital_config(50.0),
            a2.TOY_WINDOW, a2.TOY_VAL, a2.TOY_TEST, a2.TOY_N, "toy", boot_B=20)
        n_grid = int((grid["family"] == "grid").sum())
        self.assertEqual(len(surface), n_grid * 3 * len(a2.SURFACE_METRICS))
        self.assertEqual(set(surface["window"]), {"val", "test", "full"})
        self.assertEqual(set(surface["metric"]), set(a2.SURFACE_METRICS))

    def test_is_anchor_flagged(self):
        cells = a2.default_cells()
        anchor = [c for c in cells if c[1] == "anchor_is"]
        self.assertEqual(len(anchor), 1)
        self.assertEqual(anchor[0][2]["kind"], "iv_full")


if __name__ == "__main__":
    unittest.main(verbosity=2)