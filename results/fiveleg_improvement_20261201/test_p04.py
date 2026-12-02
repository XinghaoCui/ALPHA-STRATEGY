# -*- coding: utf-8 -*-
"""P0-4 合成玩具单元测试（不加载 CRSP，不启动全量回测）。

运行：py -3.14 -B results/fiveleg_improvement_20261201/test_p04.py
覆盖（预注册§6最低闸门 + 任务指定）：
  1. 手算 leave-one-out（2腿剔1，renorm/freeze 两版，首月封闭形式）；
  2. LOO 权重处理：renorm 和=1 / freeze 原值不变 / 被剔腿=0 / 热身期 NaN 保持；
  3. add-one：单腿权重1 / 步数 / Δ=step_k-step_{k-1} / 全腿 renorm==原 W；
  4. 多空拆分和=总（long+short+hedge=total，逐腿+PORT）+ 手算 t1 + 空头符号 + hedge 单列；
  5. 逐股贡献和=stock_contrib；行业/市值分组贡献和=总逐股贡献；
  6. 风格回归 β 手算（无噪声精确复）+ 截距 alpha + R² + 样本不足 guard + 共线 pinv 不崩；
  7. 相关矩阵对称/对角1 / 同源腿标记 / 聚类 / 手算 Pearson；
  8. 未来扰动不变过去逐月归因（多空/逐股）；
  9. 最差月识别 + 逐股逐腿层级；
 10. 实现月窗掩码含末 December（纳秒末边界回归）。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import p04_attribution as p04  # noqa: E402
from holdings_ledger import Month, combined_net  # noqa: E402


def _toy():
    books = p04.toy_books_attr()
    W = p04.toy_weights_attr()
    rf_m = p04.toy_rf_m_attr()
    return books, W, rf_m


class TestLeaveOneOut(unittest.TestCase):
    def test_hand_computed_first_month(self):
        """手算 t1（首月无 carry/无 prior）full + 2腿×2版 net vs combined_net。"""
        books, W, _ = _toy()
        hand = p04.toy_hand_loo_t1()
        t1 = W.index[0]
        full = combined_net(books, W, cost=p04.COST)
        self.assertAlmostEqual(full.loc[t1], hand["full"], places=12)
        cases = [("B", "renorm", "dropB_renorm"), ("B", "freeze", "dropB_freeze"),
                 ("A", "renorm", "dropA_renorm"), ("A", "freeze", "dropA_freeze")]
        for drop, mode, key in cases:
            Wl = p04.loo_weights(W, drop, mode)
            net = combined_net(books, Wl, cost=p04.COST)
            self.assertAlmostEqual(net.loc[t1], hand[key], places=12, msg=key)

    def test_renorm_weights_sum_one(self):
        books, W, _ = _toy()
        for drop in ("A", "B"):
            Wl = p04.loo_weights(W, drop, "renorm")
            np.testing.assert_allclose(Wl.sum(axis=1).values, 1.0, atol=1e-12)
            self.assertTrue((Wl[drop] == 0.0).all())

    def test_freeze_keeps_original_iv(self):
        books, W, _ = _toy()
        for drop in ("A", "B"):
            Wl = p04.loo_weights(W, drop, "freeze")
            keep = [c for c in W.columns if c != drop]
            pd.testing.assert_series_equal(Wl[keep[0]], W[keep[0]])
            self.assertTrue((Wl[drop] == 0.0).all())
            # freeze 总敞口 < 1（隐式现金未投资）
            self.assertTrue((Wl.sum(axis=1) < 1.0).all())

    def test_renorm_differs_from_freeze(self):
        """变异防护：renorm 必须放大其余腿（!= freeze），否则两版无区分。"""
        books, W, _ = _toy()
        Wr = p04.loo_weights(W, "B", "renorm")
        Wf = p04.loo_weights(W, "B", "freeze")
        self.assertGreater(Wr["A"].iloc[0], Wf["A"].iloc[0])
        self.assertAlmostEqual(Wr["A"].iloc[0], 1.0, places=12)
        self.assertAlmostEqual(Wf["A"].iloc[0], 0.5, places=12)

    def test_warmup_nan_preserved(self):
        """热身期 NaN 行：renorm/freeze 后仍 NaN（不得变成可交易权重）。"""
        books, W, _ = _toy()
        W2 = W.copy()
        W2.iloc[0] = np.nan
        for mode in ("renorm", "freeze"):
            Wl = p04.loo_weights(W2, "A", mode)
            self.assertTrue(Wl.iloc[0].isna().all(), mode)

    def test_delta_sign_and_full_row(self):
        books, W, rf_m = _toy()
        loo = p04.leave_one_out(books, W, ["A", "B"], rf_m, window=(None, None))
        full = loo[loo["weight_mode"] == "full"].iloc[0]
        self.assertEqual(full["delta_sharpe"], 0.0)
        self.assertEqual(len(loo), 1 + 2 * 2)
        for _, r in loo[loo["weight_mode"] != "full"].iterrows():
            self.assertAlmostEqual(
                r["delta_sharpe"],
                full["sharpe_rf_excess_STANDARD"] - r["sharpe_rf_excess_STANDARD"],
                places=10)

    def test_unknown_mode_raises(self):
        books, W, _ = _toy()
        with self.assertRaises(ValueError):
            p04.loo_weights(W, "A", "bogus")


class TestAddOne(unittest.TestCase):
    def test_single_leg_weight_one(self):
        books, W, _ = _toy()
        Wa = p04.add_one_weights(W, ["A"])
        np.testing.assert_allclose(Wa["A"].values, 1.0, atol=1e-12)
        self.assertTrue((Wa["B"] == 0.0).all())

    def test_full_included_renorm_equals_original(self):
        books, W, _ = _toy()
        Wa = p04.add_one_weights(W, ["A", "B"])
        pd.testing.assert_frame_equal(Wa, W)   # W 已和=1 → renorm 不变

    def test_steps_and_marginal_delta(self):
        books, W, rf_m = _toy()
        add = p04.add_one(books, W, ["A", "B"], rf_m, window=(None, None))
        self.assertEqual(len(add), 2)
        self.assertEqual(add.iloc[0]["n_legs"], 1)
        self.assertTrue(np.isnan(add.iloc[0]["delta_sharpe"]))
        self.assertAlmostEqual(
            add.iloc[1]["delta_sharpe"],
            add.iloc[1]["sharpe_rf_excess_STANDARD"] - add.iloc[0]["sharpe_rf_excess_STANDARD"],
            places=10)

    def test_order_override(self):
        books, W, rf_m = _toy()
        add = p04.add_one(books, W, ["A", "B"], rf_m, window=(None, None), order=["B", "A"])
        self.assertEqual(add.iloc[0]["added_leg"], "B")
        self.assertEqual(add.iloc[1]["added_leg"], "A")


class TestLongShort(unittest.TestCase):
    def test_hand_computed_t1(self):
        books, W, _ = _toy()
        hs = p04.toy_long_short_t1()
        t1 = W.index[0]
        lsA = p04.month_long_short(books["A"][t1])
        lsB = p04.month_long_short(books["B"][t1])
        self.assertAlmostEqual(lsA["long_contrib"], hs["A_long"], places=12)
        self.assertAlmostEqual(lsA["short_contrib"], hs["A_short"], places=12)
        self.assertAlmostEqual(lsB["long_contrib"], hs["B_long"], places=12)
        self.assertAlmostEqual(lsB["short_contrib"], 0.0, places=12)

    def test_identity_long_short_hedge_equals_total(self):
        books, W, _ = _toy()
        lsa = p04.long_short_attribution(books, W, ["A", "B"])
        resid = (lsa["long_contrib"] + lsa["short_contrib"] + lsa["hedge_contrib"]
                 - lsa["total_contrib"]).abs().max()
        self.assertLess(resid, 1e-12)
        # stock_contrib = long + short
        resid2 = (lsa["long_contrib"] + lsa["short_contrib"] - lsa["stock_contrib"]).abs().max()
        self.assertLess(resid2, 1e-12)

    def test_portfolio_weighted_aggregation(self):
        books, W, _ = _toy()
        hs = p04.toy_long_short_t1()
        lsa = p04.long_short_attribution(books, W, ["A", "B"])
        t1 = W.index[0]
        port = lsa[(lsa["level"] == "PORT") & (lsa["date"] == t1)].iloc[0]
        self.assertAlmostEqual(port["long_contrib"], hs["PORT_long"], places=12)
        self.assertAlmostEqual(port["short_contrib"], hs["PORT_short"], places=12)
        self.assertAlmostEqual(port["total_contrib"], hs["PORT_total"], places=12)
        # PORT = Σ w*leg
        legs = lsa[(lsa["level"] == "leg") & (lsa["date"] == t1)]
        self.assertAlmostEqual(port["long_contrib"], legs["long_contrib"].sum(), places=12)

    def test_short_sign_convention(self):
        """空头：target<0，股票上涨(end/target-1>0) → 贡献为负（空头亏损）。"""
        t = pd.Timestamp("2015-01-31")
        m = Month(-0.02, pd.Series({"s": -1.0}), pd.Series({"s": -1.02}),
                  0.0, 0.0, 0.0, "close")
        ls = p04.month_long_short(m)
        self.assertAlmostEqual(ls["short_contrib"], -0.02, places=12)
        self.assertAlmostEqual(ls["long_contrib"], 0.0, places=12)
        # 股票下跌 → 空头盈利
        m2 = Month(0.02, pd.Series({"s": -1.0}), pd.Series({"s": -0.98}),
                   0.0, 0.0, 0.0, "close")
        self.assertAlmostEqual(p04.month_long_short(m2)["short_contrib"], 0.02, places=12)

    def test_hedge_separated(self):
        """index_future 单列 hedge，不计入 long/short。"""
        t = pd.Timestamp("2015-01-31")
        m = Month(0.01, pd.Series({"x": 0.5, "index_future": -0.3}),
                  pd.Series({"x": 0.52, "index_future": -0.31}),
                  0.0, 0.0, 0.0, "close")
        ls = p04.month_long_short(m)
        self.assertAlmostEqual(ls["long_contrib"], 0.02, places=12)
        self.assertAlmostEqual(ls["hedge_contrib"], -0.01, places=12)
        self.assertAlmostEqual(ls["short_contrib"], 0.0, places=12)
        self.assertAlmostEqual(ls["total_contrib"], 0.01, places=12)
        # per_stock_contrib 默认排除 hedge
        books = {"L": {t: m}}
        W = pd.DataFrame({"L": 1.0}, index=[t])
        c = p04.per_stock_contrib(books, W, t)
        self.assertNotIn("index_future", c.index)
        self.assertAlmostEqual(c["x"], 0.02, places=12)
        ch = p04.per_stock_contrib(books, W, t, include_hedge=True)
        self.assertIn("index_future", ch.index)

    def test_per_stock_sum_equals_stock_contrib(self):
        books, W, _ = _toy()
        lsa = p04.long_short_attribution(books, W, ["A", "B"])
        for t in W.index:
            c = p04.per_stock_contrib(books, W, t)
            port = lsa[(lsa["level"] == "PORT") & (lsa["date"] == t)].iloc[0]
            self.assertAlmostEqual(c.sum(), port["stock_contrib"], places=12)

    def test_recon_gap_is_informational(self):
        """PORT total_contrib(gross) - combined_net = 费用/净额化/carry 差（首月=边界费）。"""
        books, W, _ = _toy()
        lsa = p04.long_short_attribution(books, W, ["A", "B"])
        t1 = W.index[0]
        port = lsa[(lsa["level"] == "PORT") & (lsa["date"] == t1)].iloc[0]
        # 首月 gross .02 - net .019 = .001 边界费
        self.assertAlmostEqual(port["recon_gap_informational"], 0.001, places=12)


class TestStyleRegression(unittest.TestCase):
    def test_beta_hand_recovery(self):
        y, X = p04.toy_style_data()
        st = p04.style_regression(y, X)
        self.assertAlmostEqual(st["beta_mktrf"], 1.5, places=9)
        self.assertAlmostEqual(st["beta_smb"], -0.8, places=9)
        self.assertAlmostEqual(st["alpha_monthly"], 0.005, places=9)
        self.assertAlmostEqual(st["alpha_annual_arith"], 0.06, places=9)
        self.assertAlmostEqual(st["style_r2"], 1.0, places=9)

    def test_pure_intercept(self):
        idx = pd.period_range("2015-02", periods=8, freq="M").to_timestamp(how="end")
        X = pd.DataFrame({"mktrf": np.random.default_rng(1).normal(0, 0.02, 8)}, index=idx)
        y = pd.Series(0.004, index=idx)   # 常数 → alpha=.004, beta=0
        st = p04.style_regression(y, X)
        self.assertAlmostEqual(st["alpha_monthly"], 0.004, places=9)
        self.assertAlmostEqual(st["beta_mktrf"], 0.0, places=9)

    def test_insufficient_n_guard(self):
        idx = pd.period_range("2015-02", periods=3, freq="M").to_timestamp(how="end")
        X = pd.DataFrame({"a": [0.01, 0.02, 0.03], "b": [0.0, 0.01, 0.0]}, index=idx)
        y = pd.Series([0.01, 0.02, 0.03], index=idx)
        st = p04.style_regression(y, X)   # n=3 < k+2=4 → NaN
        self.assertTrue(np.isnan(st["beta_a"]))
        self.assertEqual(st["n_style"], 3)

    def test_collinear_pinv_no_crash(self):
        """完全共线（umd==mom）：pinv 不崩，条件数极大提示。"""
        idx = pd.period_range("2015-02", periods=10, freq="M").to_timestamp(how="end")
        rng = np.random.default_rng(2)
        f = rng.normal(0.01, 0.03, 10)
        X = pd.DataFrame({"mktrf": f, "umd": f, "mom": f}, index=idx)
        y = pd.Series(0.005 + 1.2 * f, index=idx)
        st = p04.style_regression(y, X)   # 不得抛 LinAlgError
        self.assertGreater(st["cond_number"], 1e6)
        self.assertTrue(np.isfinite(st["style_r2"]))

    def test_newey_west_t_finite(self):
        y, X = p04.toy_style_data()
        st = p04.style_regression(y, X)
        self.assertTrue(np.isfinite(st["t_nw_alpha"]))
        self.assertTrue(np.isfinite(st["t_ols_mktrf"]))


class TestCorrelation(unittest.TestCase):
    def test_symmetric_diagonal_one(self):
        books, W, _ = _toy()
        leg_nets = p04.leg_natural_frame(books, ["A", "B"])
        corr, pairs, groups = p04.leg_correlation(leg_nets)
        np.testing.assert_allclose(corr.values, corr.values.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(corr.values), 1.0, atol=1e-12)
        self.assertEqual(len(pairs), 1)

    def test_hand_pearson(self):
        """手算 Pearson：A=[1,2,3,4], B=[2,4,6,8] → ρ=1（完全正相关）。"""
        idx = pd.date_range("2015-01-31", periods=4, freq="ME")
        leg_nets = pd.DataFrame({"A": [1.0, 2, 3, 4], "B": [2.0, 4, 6, 8]}, index=idx)
        corr, pairs, groups = p04.leg_correlation(leg_nets)
        self.assertAlmostEqual(corr.loc["A", "B"], 1.0, places=12)
        self.assertTrue(pairs[0]["flagged_duplicate_risk"])
        self.assertIn(["A", "B"], groups)

    def test_independent_not_flagged(self):
        idx = pd.date_range("2015-01-31", periods=60, freq="ME")
        rng = np.random.default_rng(9)
        leg_nets = pd.DataFrame({"A": rng.normal(0, 0.02, 60),
                                 "B": rng.normal(0, 0.02, 60)}, index=idx)
        corr, pairs, groups = p04.leg_correlation(leg_nets)
        self.assertLess(abs(pairs[0]["corr"]), p04.CORR_FLAG)
        self.assertFalse(pairs[0]["flagged_duplicate_risk"])
        self.assertEqual(groups, [])

    def test_too_few_months_raises(self):
        idx = pd.date_range("2015-01-31", periods=2, freq="ME")
        leg_nets = pd.DataFrame({"A": [0.01, 0.02], "B": [0.0, 0.01]}, index=idx)
        with self.assertRaises(ValueError):
            p04.leg_correlation(leg_nets)


class TestFuturePerturbation(unittest.TestCase):
    def test_past_long_short_invariant(self):
        """扰动末月 A 账本 → 过去逐月多空归因逐位不变（无未来函数）。"""
        books, W, _ = _toy()
        base = p04.long_short_attribution(books, W, ["A", "B"])
        books2 = p04.toy_books_attr()
        tlast = W.index[-1]
        m = books2["A"][tlast]
        books2["A"][tlast] = Month(m.gross + 0.5, m.target * 2, m.end_value * 3,
                                   m.internal_cost, m.internal_turnover,
                                   m.overnight_carry, m.execution_clock)
        pert = p04.long_short_attribution(books2, W, ["A", "B"])
        pd.testing.assert_frame_equal(base[base["date"] < tlast].reset_index(drop=True),
                                      pert[pert["date"] < tlast].reset_index(drop=True))

    def test_past_per_stock_invariant(self):
        books, W, _ = _toy()
        tlast = W.index[-1]
        past = [p04.per_stock_contrib(books, W, t) for t in W.index[:-1]]
        books2 = p04.toy_books_attr()
        m = books2["B"][tlast]
        books2["B"][tlast] = Month(m.gross + 0.9, m.target * 5, m.end_value * 7,
                                   m.internal_cost, m.internal_turnover,
                                   m.overnight_carry, m.execution_clock)
        past2 = [p04.per_stock_contrib(books2, W, t) for t in W.index[:-1]]
        for a, b in zip(past, past2):
            pd.testing.assert_series_equal(a, b)

    def test_weights_rowwise_pit(self):
        """loo/add_one 权重逐行独立：扰动末月 W 不改过去权重行。"""
        books, W, _ = _toy()
        W2 = W.copy()
        W2.iloc[-1] = [0.9, 0.1]
        for fn in (lambda w: p04.loo_weights(w, "A", "renorm"),
                   lambda w: p04.add_one_weights(w, ["A"])):
            a, b = fn(W), fn(W2)
            pd.testing.assert_frame_equal(a.iloc[:-1], b.iloc[:-1])


class TestGroupAttribution(unittest.TestCase):
    def test_industry_group_sum_equals_total(self):
        books, W, _ = _toy()
        cols = pd.Index(["x", "y", "z"])
        ind = p04.toy_ind_map(cols, W.index)
        for t in W.index:
            c = p04.per_stock_contrib(books, W, t)
            sic = ind.loc[t].reindex(c.index)
            gsum = c.groupby(sic.values).sum().sum()
            self.assertAlmostEqual(gsum, c.sum(), places=12)

    def test_cap_bucket_terciles(self):
        """市值三分位：60 只 → small/mid/large 各 ~20（仅用当月滞后市值）。"""
        idx = pd.DatetimeIndex(["2015-01-31"])
        cols = pd.Index(np.arange(60))
        mcap = pd.DataFrame([np.arange(1, 61, dtype=float)], index=idx, columns=cols)
        univ = pd.DataFrame(True, index=idx, columns=cols)
        lab = p04.cap_bucket(mcap.loc[idx[0]], univ.loc[idx[0]])
        counts = lab.value_counts()
        self.assertEqual(counts.get("small", 0), 20)
        self.assertEqual(counts.get("mid", 0), 20)
        self.assertEqual(counts.get("large", 0), 20)

    def test_unknown_industry_grouped(self):
        books, W, _ = _toy()
        cols = pd.Index(["x", "y", "z"])
        ind = p04.toy_ind_map(cols, W.index)
        ind["z"] = np.nan   # z 无行业 → UNKNOWN
        t = W.index[0]
        c = p04.per_stock_contrib(books, W, t)
        sic = ind.loc[t].reindex(c.index)
        grp = c.groupby(sic.fillna("UNKNOWN").values).sum()
        self.assertIn("UNKNOWN", grp.index)
        self.assertAlmostEqual(grp.sum(), c.sum(), places=12)


class TestWorstMonths(unittest.TestCase):
    def test_worst_identification_and_levels(self):
        books, W, rf_m = _toy()
        cols = pd.Index(["x", "y", "z"])
        rebal = W.index
        mcap = pd.DataFrame({"x": [100.0] * 4, "y": [50.0] * 4, "z": [200.0] * 4}, index=rebal)
        univ = pd.DataFrame(True, index=rebal, columns=cols)
        d = SimpleNamespace(rebal=rebal, mcap=mcap, univ=univ,
                            close=pd.DataFrame(index=rebal, columns=cols))
        ind = p04.toy_ind_map(cols, rebal)
        wm = p04.worst_months(books, W, ["A", "B"], rf_m, d=d, ind=ind, n=2, window=(None, None))
        # P1-1：最差月按资本化 total_net 排序（非纯多空 port_net）。
        led, _ = p04.capital_ledger_frame(books, W, rf_m, p04.load_capital_config())
        worst_t = pd.Timestamp(led.sort_values("total_net").iloc[0]["formation_date"])
        port_rows = wm[wm["level"] == "PORT"]
        self.assertEqual(pd.Timestamp(port_rows.iloc[0]["formation_date"]), worst_t)
        self.assertTrue((port_rows["caliber"] == "total_capital").all())
        self.assertTrue((wm[wm["level"] != "PORT"]["caliber"] == "pure_pnl_contrib").all())
        self.assertEqual(len(port_rows), 2)
        self.assertTrue((wm["level"] == "leg").any())
        self.assertTrue((wm["level"] == "stock").any())
        # rank1 = 最差月
        self.assertEqual(port_rows.iloc[0]["rank"], 1)
        self.assertLessEqual(port_rows.iloc[0]["contrib"], port_rows.iloc[1]["contrib"])


class TestWindowMask(unittest.TestCase):
    def test_includes_last_december(self):
        """实现月纳秒末(to_timestamp how=end)不得剔末实现月 2025-12（p01 回归）。"""
        periods = pd.period_range("2015-02", "2025-12", freq="M")
        monthly = pd.DataFrame({"realized_month": periods.to_timestamp(how="end")})
        mask = p04.window_mask(monthly)
        self.assertEqual(int(mask.sum()), 131)
        self.assertTrue(mask.iloc[-1])

    def test_evaluate_uses_realized_rf(self):
        """evaluate_portfolio（P1-1资本化）rf 为实现月(label+1)：toy 形成 2015-01 → rf 2015-02。"""
        books, W, rf_m = _toy()
        metrics, port, led = p04.evaluate_portfolio(books, W, rf_m, window=(None, None))
        first = led.iloc[0]
        self.assertEqual(str(first["realized_month"].to_period("M")), "2015-02")
        self.assertAlmostEqual(first["rf"], float(rf_m.loc[pd.Period("2015-02", "M")]), places=12)
        self.assertAlmostEqual(first["excess_total"], first["total_net"] - first["rf"], places=12)
        # 资本化 total_net 必须 != 纯多空 port_net（现金/借券等分项已入账）。
        self.assertNotAlmostEqual(first["total_net"], float(port.iloc[0]), places=8)
        self.assertEqual(metrics["caliber"], "total_capital")


class TestCapitalCaliber(unittest.TestCase):
    """P1-1：LOO/add-one/基准接 P03；dollar-neutral 机械多减 rf 反例必抓。"""

    def test_hand_capital_total_t1(self):
        """t1 封闭形式手算（独立于 ledger_month）：L=.75 S=.25 F=0，PB配置。"""
        books, W, rf_m = _toy()
        cfg = p04.load_capital_config()
        m_S = cfg.margin_short
        L1, S1, rf1 = 0.75, 0.25, 0.002
        C1 = 1.0 - L1 - m_S * S1                    # need<0 → B=0
        interest = rf1 * (C1 + S1 + (m_S * S1 if cfg.short_margin_earns_rf else 0.0))
        fee = sum(cfg.monthly_bp(cfg.borrow_tiers_bp[t])
                  * S1 * (1.0 - cfg.unborrowable_frac) * cfg.short_mix[t]
                  for t in cfg.short_mix)
        unb = (cfg.monthly_bp(cfg.unborrowable_penalty_bp) * S1 * cfg.unborrowable_frac
               if cfg.unborrowable_policy == "penalty" else 0.0)
        hand_total = 0.019 + interest - fee - unb   # 0.019 = toy_hand_loo_t1 full
        _, _, led = p04.evaluate_portfolio(books, W, rf_m, window=(None, None), cap_cfg=cfg)
        t1 = W.index[0]
        got = float(led.loc[led["formation_date"] == t1, "total_net"].iloc[0])
        self.assertAlmostEqual(got, hand_total, places=12)
        # 经济语义反例：机械"纯P&L−rf"与资本化 excess 必不同。
        got_ex = float(led.loc[led["formation_date"] == t1, "excess_total"].iloc[0])
        self.assertGreater(abs(got_ex - (0.019 - rf1)), 1e-9)

    def test_dollar_neutral_rf_once_counterexample(self):
        """dollar-neutral L=S=1：资本化 excess = ls − spread·B − 借券/不可借费，
        rf 恰好入账一次（净rf基数=E−N=1）；机械再减一次 rf 必抓。"""
        t = pd.Timestamp("2015-01-31")
        m = Month(0.01, pd.Series({"x": 1.0, "y": -1.0}),
                  pd.Series({"x": 1.01, "y": -1.01}), 0.0, 0.0, 0.0, "close")
        books = {"DN": {t: m}}
        W = pd.DataFrame({"DN": 1.0}, index=[t])
        rf_m = pd.Series([0.001, 0.003], index=pd.period_range("2015-01", periods=2, freq="M"))
        cfg = p04.load_capital_config()
        rf = 0.003
        spread_m = cfg.monthly_bp(cfg.financing_spread_bp)
        B = 1.0 + cfg.margin_short * 1.0 - 1.0      # = m_S
        fee = sum(cfg.monthly_bp(cfg.borrow_tiers_bp[k]) * (1 - cfg.unborrowable_frac)
                  * cfg.short_mix[k] for k in cfg.short_mix)
        unb = (cfg.monthly_bp(cfg.unborrowable_penalty_bp) * cfg.unborrowable_frac
               if cfg.unborrowable_policy == "penalty" else 0.0)
        # 净 rf 基数 = E − N = 1 → excess = ls_net − spread·B − fee − unb（rf 抵消）。
        # ls_net = gross − 10bp×2（$2 gross 边界费）= 0.008。
        ls_net = 0.01 - p04.COST * 2.0
        hand_excess = ls_net - spread_m * B - fee - unb
        led, _ = p04.capital_ledger_frame(books, W, rf_m, cfg)
        got = float(led["excess_total"].iloc[0])
        self.assertAlmostEqual(got, hand_excess, places=12)
        wrong = ls_net - rf                          # 机械多减一次 rf
        self.assertGreater(abs(got - wrong), 1e-6)

    def test_freeze_released_cash_earns_rf(self):
        """freeze 释放现金必须计息（P1-1：旧口径忽略现金利息）。"""
        books, W, rf_m = _toy()
        cfg = p04.load_capital_config()
        Wr = p04.loo_weights(W, "B", "renorm")
        Wf = p04.loo_weights(W, "B", "freeze")
        _, _, led_r = p04.evaluate_portfolio(books, Wr, rf_m, window=(None, None), cap_cfg=cfg)
        _, _, led_f = p04.evaluate_portfolio(books, Wf, rf_m, window=(None, None), cap_cfg=cfg)
        # freeze 敞口更小 → 自由现金更多 → 现金利息更高。
        self.assertTrue((led_f["free_cash"] > led_r["free_cash"]).all())
        self.assertTrue((led_f["cash_interest"] > led_r["cash_interest"]).all())

    def test_loo_delta_consistent_capital(self):
        books, W, rf_m = _toy()
        loo = p04.leave_one_out(books, W, ["A", "B"], rf_m, window=(None, None))
        self.assertTrue((loo["caliber"] == "total_capital").all())
        full = loo[loo["weight_mode"] == "full"].iloc[0]
        for _, r in loo[loo["weight_mode"] != "full"].iterrows():
            self.assertAlmostEqual(
                r["delta_sharpe"],
                full["sharpe_rf_excess_STANDARD"] - r["sharpe_rf_excess_STANDARD"],
                places=10)


if __name__ == "__main__":
    unittest.main(verbosity=2)