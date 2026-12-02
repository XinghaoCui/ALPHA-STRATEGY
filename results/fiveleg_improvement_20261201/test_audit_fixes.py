# -*- coding: utf-8 -*-
"""审计修复（2026-12-02）入口级闸门 + 经济语义反例 + 小型端到端集成测试。

运行：py -3.14 -B results/fiveleg_improvement_20261201/test_audit_fixes.py
不加载 CRSP，不启动全量回测；全部用可注入小面板/玩具账本。

覆盖（对应审计报告 P1/P2 修复）：
  1. P1-2/P2-1 入口闸门：b4/rp2 crosscheck_replica 与 p02 assert_cross_panel_consistent
     —— 热身NaN正常通过（旧 max(skipna=False) 必然阻断的反例）、NaN位置错位/
     索引不等/空共同样本/超差 必抓；
  2. P1-1 经济语义：dollar-neutral P&L 被机械多减一次 rf 必抓（p02/p03/p04/b4/rp2
     五模块统一口径交叉核对）；
  3. P1-3 warn 缺口完整融资利率（rf+spread）反例（与 test_p03 互补的账本级核对）；
  4. P2-7 小型 run_full 关键路径集成：rp2/b4 信号→筛/质量→生产base两端复用→
     next_close账本→风险缩放→combined_net→P03资本账本→正式/诊断口径分离；
     p02 玩具目标→账本→settled过滤→资本化summary；p04 玩具LOO资本化。
"""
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

import b4_quality_core as b4  # noqa: E402
import rp2_max_screen as rp2  # noqa: E402
import p02_ipca_reconnect as p02  # noqa: E402
import p03_capital_ledger as p03  # noqa: E402
import p04_attribution as p04  # noqa: E402
import p01_baseline as p01  # noqa: E402
from holdings_ledger import Month, combined_net, scaled_core, target_book  # noqa: E402
from fiveleg_variant_utils import decile_target as prod_decile_target  # noqa: E402


class TestEntryGates(unittest.TestCase):
    """run_full 关键闸门函数化后的入口级反例（P1-2/P2-1/P2-7）。"""

    def setUp(self):
        self.idx = pd.date_range("2015-01-31", periods=5, freq="ME")

    def test_warmup_nan_passes_both_modules(self):
        """热身NaN两侧同位置 → 闸门通过（P1-2 旧写法在此必然 RuntimeError）。"""
        a = pd.Series([np.nan, np.nan, 0.10, 0.12, 0.11], index=self.idx)
        for mod in (b4, rp2):
            diff = mod.crosscheck_replica(a, a.copy(), 1e-12, "warmup")
            self.assertEqual(diff, 0.0)
        # 旧危险模式实证：max(skipna=False) 对含NaN差返回NaN。
        self.assertTrue(np.isnan((a - a.copy()).abs().max(skipna=False)))

    def test_nan_position_mismatch_raises(self):
        a = pd.Series([np.nan, 0.1, 0.1, 0.1, 0.1], index=self.idx)
        b = pd.Series([0.1, np.nan, 0.1, 0.1, 0.1], index=self.idx)
        for mod in (b4, rp2):
            with self.assertRaises(RuntimeError):
                mod.crosscheck_replica(a, b, 1e-12, "nan pos")
        with self.assertRaises(RuntimeError):
            p02.assert_cross_panel_consistent(a, b, 1e-10, "nan pos")

    def test_index_mismatch_raises(self):
        a = pd.Series([0.1] * 5, index=self.idx)
        b = pd.Series([0.1] * 4, index=self.idx[:-1])
        for mod in (b4, rp2):
            with self.assertRaises(RuntimeError):
                mod.crosscheck_replica(a, b, 1e-12, "index")
        with self.assertRaises(RuntimeError):
            p02.assert_cross_panel_consistent(a, b, 1e-10, "index")

    def test_all_nan_raises(self):
        a = pd.Series([np.nan] * 5, index=self.idx)
        for mod in (b4, rp2):
            with self.assertRaises(RuntimeError):
                mod.crosscheck_replica(a, a.copy(), 1e-12, "all nan")
        with self.assertRaises(RuntimeError):
            p02.assert_cross_panel_consistent(a, a.copy(), 1e-10, "all nan")

    def test_value_diff_raises(self):
        a = pd.Series([0.1] * 5, index=self.idx)
        b = a + 1e-6
        for mod in (b4, rp2):
            with self.assertRaises(RuntimeError):
                mod.crosscheck_replica(a, b, 1e-12, "diff")
        with self.assertRaises(RuntimeError):
            p02.assert_cross_panel_consistent(a, b, 1e-10, "diff")

    def test_p02_disjoint_intersection_raises(self):
        """旧交集写法空真通过的反例：完全不相交索引必须报错。"""
        a = pd.Series([0.1], index=pd.to_datetime(["2015-01-31"]))
        b = pd.Series([0.1], index=pd.to_datetime(["2016-01-31"]))
        with self.assertRaises(RuntimeError):
            p02.assert_cross_panel_consistent(a, b, 1e-10, "disjoint")


class TestEconomicSemantics(unittest.TestCase):
    """P1-1 统一口径：dollar-neutral 资本化后 rf 恰好入账一次；机械多减必抓。"""

    def test_p03_dollar_neutral_excess_hand(self):
        cfg = p03.toy_config()      # 全利息开关，spread 120bp→.001，借券大60bp
        rf, ls = 0.003, 0.01
        r = p03.ledger_month(ls, 1.0, 1.0, 0.0, rf, cfg,
                             short_mix={"large": 1.0, "mid": 0.0, "small": 0.0},
                             unborrowable_frac=0.0)
        # B=.5=cap, C=0；净rf基数=E−N=1 → excess = ls − spread·B − fee。
        hand_excess = ls - 0.001 * 0.5 - 0.0005 * 1.0
        self.assertAlmostEqual(r["total_net"] - rf, hand_excess, places=12)
        wrong = ls - rf                       # 机械多减一次 rf
        self.assertGreater(abs((r["total_net"] - rf) - wrong), 1e-6)

    def test_p02_capital_vs_mechanical_k_score(self):
        months = pd.date_range("2015-01-31", periods=4, freq="ME")
        net = pd.Series([0.01, 0.02, -0.01, 0.03], index=months)
        rf_m = pd.Series([0.001, 0.002, 0.0015, 0.002, 0.001],
                         index=pd.period_range("2015-01", periods=5, freq="M"))
        tgt = pd.Series([0.5 / 30] * 30 + [-0.5 / 30] * 30, index=np.arange(60))
        targets = {t: tgt.copy() for t in months}
        cfg = p03.toy_config()
        cap = p02.capital_excess_sharpe(net, targets, rf_m, cfg)
        fee = 0.000375
        e = net.values - fee
        hand = np.sqrt(12) * e.mean() / np.std(e, ddof=1)
        self.assertAlmostEqual(cap, hand, places=10)
        mech = p02.rf_excess_sharpe(net, rf_m)
        self.assertGreater(abs(cap - mech), 1e-6)

    def test_b4_rp2_formal_vs_diagnostic_labels(self):
        """正式STANDARD只出现在资本化行；诊断行只有纯P&L Sharpe（不减rf）。"""
        for mod, books_fn, other_fn in ((b4, b4.toy_core_books, b4.toy_other_book),
                                        (rp2, rp2.toy_core_books, rp2.toy_other_book)):
            books = books_fn()
            W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=mod.TOY_DATES)
            hold = {"core": books["base"], "B": other_fn()}
            port = combined_net(hold, W, cost=mod.COST)
            met, monthly = mod.series_metrics(port, mod.toy_rf_m(), window=(None, None))
            self.assertNotIn("sharpe_rf_excess_STANDARD", met)
            self.assertIn("sharpe_pure_pnl_DIAGNOSTIC", met)
            exp = p03.exposure_from_books(hold, W, cost=mod.COST)
            led, _ = p03.build_ledger(exp, mod.toy_rf_m(),
                                      p03.CapitalConfig(margin_violation_policy="warn"))
            met_cap, _ = mod.capital_metrics(led, window=(None, None))
            self.assertIn("sharpe_rf_excess_STANDARD", met_cap)
            e_cap = (led["total_net"] - led["rf"]).values
            e_wrong = monthly["port_net"].values - monthly["rf"].values
            hand_cap = np.sqrt(12) * e_cap.mean() / np.std(e_cap, ddof=1)
            wrong = np.sqrt(12) * e_wrong.mean() / np.std(e_wrong, ddof=1)
            self.assertAlmostEqual(met_cap["sharpe_rf_excess_STANDARD"], hand_cap,
                                   places=10)
            self.assertGreater(abs(hand_cap - wrong), 1e-9)


class TestWarnGapLedgerLevel(unittest.TestCase):
    """P1-3 账本级反例：违规月缺口完整融资利率（与 test_p03 单月手算互补）。"""

    def test_build_ledger_gap_cost_present(self):
        cfg = p03.toy_config()
        cfg.margin_violation_policy = "warn"
        exp = pd.DataFrame({
            "ls_net": [0.0, 0.0], "long_notional": [1.2, 0.5],
            "short_notional": [0.8, 0.5], "futures_notional": [0.2, 0.0],
        }, index=pd.to_datetime(["2015-01-31", "2015-02-28"]))
        rf_m = pd.Series([0.001, 0.002, 0.003],
                         index=pd.period_range("2015-01", periods=3, freq="M"))
        led, recon = p03.build_ledger(exp, rf_m, cfg)
        self.assertEqual(recon["n_margin_violations"], 1)
        v = led.iloc[0]
        gap = -v["free_cash"]
        self.assertAlmostEqual(gap, 0.02, places=12)
        # 缺口完整成本 = (rf+spread)·gap；rf 经负 cash_interest，利差经新分项。
        full = -v["cash_interest"] + v["violation_spread_cost"]
        self.assertAlmostEqual(full, (v["rf"] + 0.001) * gap, places=12)
        self.assertAlmostEqual(led.iloc[1]["violation_spread_cost"], 0.0, places=12)


class TestMiniPipelineRP2(unittest.TestCase):
    """P2-7 入口级集成（rp2 关键路径，可注入小面板，不加载 CRSP）。"""

    def test_signal_to_capital_pipeline(self):
        # 1) 信号：玩具日面板 → MAX1（PIT）。
        daily = rp2.toy_daily_returns()
        mx = rp2.max_ret_signal(daily, [daily.index[-1]])
        self.assertAlmostEqual(float(mx.iloc[0]["h"]), rp2.TOY_MAX1["h"], places=12)
        # 2) 生产 base 两端（60股含并列）→ 筛变体复用名单。
        cols = pd.Index([f"s{i}" for i in range(60)])
        sig = pd.Series(list(np.arange(52, dtype=float)) + [99.0] * 8, index=cols)
        elig = pd.Series(True, index=cols)
        prod = prod_decile_target(sig, elig, cols, weighting="equal")
        t = rp2.TOY_DATES[0]
        d = SimpleNamespace(rebal=pd.DatetimeIndex([t]),
                            univ=pd.DataFrame(True, index=[t], columns=cols),
                            close=pd.DataFrame(index=[t], columns=cols))
        composite = pd.DataFrame([sig.values], index=[t], columns=cols)
        sigs = {a: pd.DataFrame(0.5, index=[t], columns=cols)
                for a in ("max", "ivol", "max5")}
        targets, info = rp2.build_variant_targets(d, composite, sigs, "max_q90",
                                                  {t: prod})
        tgt = targets[t]
        pd.testing.assert_series_equal(tgt[tgt > 0].sort_index(),
                                       prod[prod > 0].sort_index(), check_names=False)
        # 3) next_close 账本（8股玩具目标与玩具月收益同名单）→ 自然月 net。
        rets = rp2.toy_name_returns()
        tgt8 = rp2.toy_variant_targets()["max_q90"]
        book = {}
        r = rets.loc[t].reindex(tgt8.index).fillna(0.0)
        book[t] = Month(float(tgt8 @ r), tgt8.copy(), tgt8 * (1.0 + r),
                        0.0, 0.0, 0.0, "close")
        nat = rp2.leg_natural(book, cost=0.0)["net"]
        self.assertAlmostEqual(float(nat.loc[t]), rp2.toy_hand_core_gross_t1()["max_q90"],
                               places=12)
        # 4) 风险缩放热身NaN → 闸门通过（P1-2 反例路径）。
        sigma = pd.Series([np.nan, 0.12], index=rp2.TOY_DATES[:2])
        diff = rp2.crosscheck_replica(sigma, sigma.copy(), 1e-12, "sigma warmup")
        self.assertEqual(diff, 0.0)
        lev = rp2.leverage_from_sigma(sigma)
        self.assertAlmostEqual(float(lev.iloc[0]), 1.0, places=12)
        # 5) 五腿玩具 → P03 资本账本 → 正式口径。
        books = rp2.toy_core_books()
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=rp2.TOY_DATES)
        hold = {"core": books["base"], "B": rp2.toy_other_book()}
        exp = p03.exposure_from_books(hold, W, cost=rp2.COST)
        led, recon = p03.build_ledger(exp, rp2.toy_rf_m(),
                                      p03.CapitalConfig(margin_violation_policy="warn"))
        met_cap, _ = rp2.capital_metrics(led, window=(None, None))
        self.assertLess(recon["max_resid_identity"], 1e-10)
        self.assertTrue(np.isfinite(met_cap["sharpe_rf_excess_STANDARD"]))


class TestMiniPipelineB4(unittest.TestCase):
    """P2-7 入口级集成（b4 关键路径：质量过滤→生产两端复用→账本→资本口径）。"""

    def test_quality_to_capital_pipeline(self):
        panel = b4.toy_quality_panel()
        t = b4.TOY_DATES[0]
        elig = pd.Series(True, index=b4.TOY_NAMES)
        q, Q = b4.quality_percentiles(panel["cfo_at"].loc[t], panel["gp"].loc[t],
                                      panel["accr_bs"].loc[t], elig)
        # 玩具 base 两端（无并列）与生产 decile 同名单（8股 <50 生产返回空，
        # 此处用 n=2/2 显式名数，名单手算见 toy_hand_targets）。
        hand = b4.toy_hand_targets()
        tgt, _ = b4.quality_variant_target(panel["composite"].loc[t], elig,
                                           b4.TOY_NAMES, "short_filter", 2, 2,
                                           q_pct=q, Q=Q, h52=panel["h52"].loc[t])
        expect = pd.Series({**hand["short_filter"][0], **hand["short_filter"][1]})
        pd.testing.assert_series_equal(tgt.sort_index(), expect.sort_index(),
                                       check_names=False, atol=1e-12)
        # 账本 → 风险缩放 → 资本账本（玩具五腿）。
        books = b4.toy_core_books()
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=b4.TOY_DATES)
        hold = {"core": books["short_filter"], "B": b4.toy_other_book()}
        port = combined_net(hold, W, cost=b4.COST)
        met, mon = b4.series_metrics(port, b4.toy_rf_m(), window=(None, None))
        self.assertNotIn("sharpe_rf_excess_STANDARD", met)
        exp = p03.exposure_from_books(hold, W, cost=b4.COST)
        led, recon = p03.build_ledger(exp, b4.toy_rf_m(),
                                      p03.CapitalConfig(margin_violation_policy="warn"))
        met_cap, _ = b4.capital_metrics(led, window=(None, None))
        self.assertLess(recon["max_resid_identity"], 1e-10)
        self.assertTrue(np.isfinite(met_cap["sharpe_rf_excess_STANDARD"]))


class TestMiniPipelineP02(unittest.TestCase):
    """P2-7 入口级集成（p02：玩具目标→next_close账本→settled→资本化summary）。"""

    def test_targets_to_capital_summary(self):
        d, me = p02.toy_d()
        z = p02.toy_z(me)
        targets, names, gamma, covf, d_master, mpos, b_ols = p02.toy_model_targets(z, me)
        book = p02.ipca_leg_book(d, targets)
        nat = p02.leg_natural(book)
        # 末完整期过滤：末形成月未结算 → 剔除（2月）；summary 用全结算3月窗。
        realized = pd.Series([me[1], me[2], pd.NaT], index=me[:3])
        net2 = p02.settled_only(nat["net"].loc[sorted(targets)], realized)
        self.assertEqual(len(net2), 2)
        realized_full = pd.Series([me[1], me[2], me[3]], index=me[:3])
        net = p02.settled_only(nat["net"].loc[sorted(targets)], realized_full)
        self.assertEqual(len(net), 3)
        rf_m = p02.toy_rf_m()
        pure = p01.align_realized(net, rf_m)
        # 资本化（单腿独立$1权益，玩具费率）。
        W = pd.DataFrame({"ipca": 1.0}, index=net.index)
        led, recon = p02.capital_composite_frame({"ipca": book}, W,
                                                 nat, rf_m, realized_full,
                                                 p03.toy_config())
        self.assertEqual(len(led), 3)
        self.assertLess(recon["max_resid_identity"], 1e-10)
        row_cap = p02.summary_row("toy", led, (None, None), caliber="total_capital")
        row_pure = p02.summary_row("toy", pure, (None, None), caliber="pure_pnl")
        self.assertIn("sharpe_rf_excess_STANDARD", row_cap)
        self.assertNotIn("sharpe_rf_excess_STANDARD", row_pure)
        self.assertIn("sharpe_pure_pnl_DIAGNOSTIC", row_pure)


class TestMiniPipelineP04(unittest.TestCase):
    """P2-7 入口级集成（p04：玩具LOO/add-one资本化 + freeze现金计息）。"""

    def test_loo_addone_capital_pipeline(self):
        books = p04.toy_books_attr()
        W = p04.toy_weights_attr()
        rf_m = p04.toy_rf_m_attr()
        cfg = p04.load_capital_config()
        loo = p04.leave_one_out(books, W, ["A", "B"], rf_m, window=(None, None),
                                cap_cfg=cfg)
        add = p04.add_one(books, W, ["A", "B"], rf_m, window=(None, None), cap_cfg=cfg)
        self.assertTrue((loo["caliber"] == "total_capital").all())
        self.assertTrue((add["caliber"] == "total_capital").all())
        self.assertEqual(len(loo), 5)
        self.assertEqual(len(add), 2)
        # freeze 释放现金计息（P1-1 修复点）。
        Wf = p04.loo_weights(W, "B", "freeze")
        Wr = p04.loo_weights(W, "B", "renorm")
        led_f, _ = p04.capital_ledger_frame(books, Wf, rf_m, cfg)
        led_r, _ = p04.capital_ledger_frame(books, Wr, rf_m, cfg)
        self.assertTrue((led_f["cash_interest"] > led_r["cash_interest"]).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)