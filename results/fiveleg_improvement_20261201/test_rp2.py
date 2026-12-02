# -*- coding: utf-8 -*-
"""RP-2 MAX/IVOL 空头侧筛 合成玩具单元测试（不加载 CRSP，不启动全量回测）。

运行：py -3.14 -B results/fiveleg_improvement_20261201/test_rp2.py
覆盖（预注册§6最低闸门 + 任务指定）：
  1. 手算 MAX（过去21日最大日收益，尖峰封闭形式）/窗边界（t-20含/t-21剔）/
     min_obs（<15非NaN→NaN）/非法参数报错；
  2. 手算筛名单/归一：max/ivol/joint(OR)/max5 全变体；单股存活权重-1.0；
     零存活回退 base 端（flag）；合法 no-op（坏股不在空头）；多头恒等不动；
  3. base 变体与生产 fiveleg_variant_utils.decile_target 逐位一致（60/63股合成，
     含非整除十分位名数）；
  4. PIT：改未来日收益不变过去 MAX；改未来信号/composite 不变过去目标；
     MAX as-of（形成日尖峰计入、次日尖峰不计入）；玩具账本改末月收益不变过去 net；
  5. 总风险可比：每侧名义$1（含少名数）；σ̂ 封闭形式/min_obs/past-only；
     lev=min(0.12/σ̂,1.5)/NaN→1；scaled_core 杠杆+期货对冲手算；
  6. 成交时点：形成收盘信号 → 次一交易日收盘成交（首收益形成日+2，同日成交必抓）；
  7. rf 超额口径：实现月(label+1)匹配/标准夏普 ddof=1 手算/CVaR 手算/December 边界；
  8. 崩溃窗：2009 反弹窗最差月/CVaR95；无覆盖窗 → NaN；
  9. 五腿玩具：combined_net 手算 + p03 敞口 L/S/F + 总资本账本恒等式/rf 实现月；
 10. 变异防护：筛必须改变 base（no-op 必抓）；筛方向（剔高MAX非低MAX）必抓；
     归一（-1.0 非 -0.5）必抓；缺失信号=保留；未知变体/缺分位输入/非法阈值报错。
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

import rp2_max_screen as rp2  # noqa: E402
from holdings_ledger import (  # noqa: E402
    Month, combined_net, freq_dates, scaled_core, target_book,
)
from fiveleg_variant_utils import decile_target as prod_decile_target  # noqa: E402
import p01_baseline as p01  # noqa: E402
import p03_capital_ledger as p03  # noqa: E402


def _t1_targets(panel=None):
    panel = rp2.toy_signal_panel() if panel is None else panel
    t1 = rp2.TOY_DATES[0]
    elig = pd.Series(True, index=rp2.TOY_NAMES)
    q = rp2.screen_percentiles({a: panel[a].loc[t1] for a in ("max", "ivol", "max5")},
                               elig)
    out = {}
    for v in rp2.VARIANTS:
        tgt, info = rp2.screen_variant_target(panel["composite"].loc[t1], elig,
                                              rp2.TOY_NAMES, v, 2, 2, q_pct=q)
        out[v] = (tgt, info)
    return out


class TestMaxSignal(unittest.TestCase):
    def test_hand_max_spike(self):
        """21日窗：非尖峰日全0，尖峰=设计MAX → max_ret_signal=尖峰值（手算）。"""
        daily = rp2.toy_daily_returns()
        got = rp2.max_ret_signal(daily, [daily.index[-1]])
        np.testing.assert_allclose(got.loc[daily.index[-1]].values,
                                   [rp2.TOY_MAX1[k] for k in rp2.TOY_NAMES],
                                   atol=1e-12, rtol=0)

    def test_window_boundary_inclusive_t_minus_20(self):
        days = pd.bdate_range(end="2015-01-30", periods=25)
        b = pd.DataFrame(0.0, index=days, columns=["x"])
        b.iloc[len(days) - 21, 0] = 0.5      # t-20 → 21日窗内首日
        self.assertEqual(float(rp2.max_ret_signal(b, [days[-1]]).iloc[0, 0]), 0.5)

    def test_window_boundary_exclusive_t_minus_21(self):
        days = pd.bdate_range(end="2015-01-30", periods=25)
        b = pd.DataFrame(0.0, index=days, columns=["x"])
        b.iloc[len(days) - 22, 0] = 0.5      # t-21 → 窗外
        self.assertEqual(float(rp2.max_ret_signal(b, [days[-1]]).iloc[0, 0]), 0.0)

    def test_formation_day_spike_included(self):
        """MAX as-of：形成日 t 当日尖峰计入（信号形成日收盘可得）。"""
        daily = rp2.toy_daily_returns()
        daily.iloc[-1, daily.columns.get_loc("a")] = 0.99
        got = rp2.max_ret_signal(daily, [daily.index[-1]])
        self.assertAlmostEqual(float(got.iloc[0]["a"]), 0.99, places=12)

    def test_next_day_spike_excluded(self):
        """MAX as-of：t+1 尖峰不计入 t 的 MAX（次日信息不可得）。"""
        daily = rp2.toy_daily_returns()
        t = daily.index[-1]
        fut = pd.DataFrame(0.0, index=pd.bdate_range(t + pd.Timedelta(days=1), periods=1),
                           columns=rp2.TOY_NAMES)
        fut.iloc[0, fut.columns.get_loc("a")] = 9.9
        ext = pd.concat([daily, fut])
        got = rp2.max_ret_signal(ext, [t])
        self.assertAlmostEqual(float(got.loc[t, "a"]), rp2.TOY_MAX1["a"], places=12)

    def test_min_obs_nan(self):
        days = pd.bdate_range(end="2015-01-30", periods=21)
        b = pd.DataFrame(np.nan, index=days, columns=["x"])
        b.iloc[:14, 0] = 0.01                 # 仅14个非NaN < 15
        self.assertTrue(np.isnan(float(rp2.max_ret_signal(b, [days[-1]]).iloc[0, 0])))
        b.iloc[14, 0] = 0.01                  # 15个 → 可得
        self.assertAlmostEqual(float(rp2.max_ret_signal(b, [days[-1]]).iloc[0, 0]),
                               0.01, places=12)

    def test_future_perturbation_past_max_invariant(self):
        """PIT：追加未来极端日不改过去 MAX。"""
        daily = rp2.toy_daily_returns()
        t = daily.index[-1]
        before = rp2.max_ret_signal(daily, [t])
        fut = pd.DataFrame(9.9, index=pd.bdate_range(t + pd.Timedelta(days=1), periods=3),
                           columns=rp2.TOY_NAMES)
        after = rp2.max_ret_signal(pd.concat([daily, fut]), [t])
        pd.testing.assert_frame_equal(before, after)

    def test_invalid_params_raise(self):
        daily = rp2.toy_daily_returns()
        with self.assertRaises(ValueError):
            rp2.max_ret_signal(daily, [daily.index[-1]], window=0)
        with self.assertRaises(ValueError):
            rp2.max_ret_signal(daily, [daily.index[-1]], window=21, min_obs=22)


class TestPercentiles(unittest.TestCase):
    def test_hand_percentiles(self):
        q = rp2.toy_q_pct()
        # MAX 升序 a,c,e,g,b,d,f,h → rank/8
        self.assertAlmostEqual(q["max"]["a"], 1 / 8)
        self.assertAlmostEqual(q["max"]["g"], 0.5)
        self.assertAlmostEqual(q["max"]["h"], 1.0)
        # IVOL 升序 h,e,c,a,d,b,g,f
        self.assertAlmostEqual(q["ivol"]["h"], 1 / 8)
        self.assertAlmostEqual(q["ivol"]["g"], 7 / 8)
        self.assertAlmostEqual(q["ivol"]["f"], 1.0)
        # MAX5=MAX1/5 单调 → 同分位
        self.assertAlmostEqual(q["max5"]["h"], 1.0)
        self.assertAlmostEqual(q["max5"]["g"], 0.5)

    def test_universe_mask_and_missing(self):
        panel = rp2.toy_signal_panel()
        t1 = rp2.TOY_DATES[0]
        elig = pd.Series(True, index=rp2.TOY_NAMES)
        elig["h"] = False
        mx = panel["max"].loc[t1].copy()
        mx["a"] = np.nan
        q = rp2.screen_percentiles({"max": mx}, elig)
        self.assertTrue(np.isnan(q["max"]["h"]))   # 不在 universe
        self.assertTrue(np.isnan(q["max"]["a"]))   # 缺失不插补
        # 剩余6股 c,e,g,b,d,f 内 f 最大 → 1.0
        self.assertAlmostEqual(q["max"]["f"], 1.0)


class TestVariantTargetsHand(unittest.TestCase):
    def test_all_variants_hand_computed(self):
        hand = rp2.toy_hand_targets()
        got = _t1_targets()
        for v in rp2.VARIANTS:
            hl, hs = hand[v]
            expect = pd.Series({**hl, **hs}).sort_index()
            pd.testing.assert_series_equal(got[v][0].sort_index(), expect,
                                           check_names=False, atol=1e-12)

    def test_max_screen_removes_high_max_keeps_low(self):
        """手算：h(q_MAX=1.0) 剔除；g(q=.5) 保留 → 空{g}，单股权重-1.0。"""
        for v in ("max_q70", "max_q80", "max_q90"):
            tgt, info = _t1_targets()[v]
            self.assertEqual(set(tgt[tgt < 0].index), {"g"}, v)
            self.assertAlmostEqual(tgt["g"], -1.0, places=12, msg=v)
            self.assertEqual(info["n_dropped"], 1, v)
            self.assertFalse(info["short_fallback"], v)

    def test_ivol_screen(self):
        """ivol_q70/80：g(q_IVOL=.875) 剔除 → 空{h}(-1.0)；
        ivol_q90：坏={f}不在空头 → 合法 no-op = base。"""
        for v in ("ivol_q70", "ivol_q80"):
            tgt, _ = _t1_targets()[v]
            self.assertEqual(set(tgt[tgt < 0].index), {"h"}, v)
            self.assertAlmostEqual(tgt["h"], -1.0, places=12, msg=v)
        tgt, info = _t1_targets()["ivol_q90"]
        base = _t1_targets()["base"][0]
        pd.testing.assert_series_equal(tgt.sort_index(), base.sort_index(),
                                       check_names=False)
        self.assertEqual(info["n_dropped"], 0)

    def test_joint_or_rule(self):
        """joint_q90：坏={h}(MAX)∪{f}(IVOL) → 空{g}；
        joint_q70/80：h,g 均坏 → 零存活回退 base（flag）。"""
        tgt, info = _t1_targets()["joint_q90"]
        self.assertEqual(set(tgt[tgt < 0].index), {"g"})
        self.assertFalse(info["short_fallback"])
        for v in ("joint_q70", "joint_q80"):
            tgt, info = _t1_targets()[v]
            self.assertTrue(info["short_fallback"], v)
            self.assertEqual(set(tgt[tgt < 0].index), {"g", "h"}, v)
            self.assertAlmostEqual(tgt["g"], -0.5, places=12, msg=v)
            self.assertEqual(info["n_dropped"], 2, v)

    def test_max5_definition_diagnostic(self):
        tgt, _ = _t1_targets()["max5_q80"]
        self.assertEqual(set(tgt[tgt < 0].index), {"g"})
        self.assertAlmostEqual(tgt["g"], -1.0, places=12)

    def test_long_side_never_changes(self):
        got = _t1_targets()
        base_long = got["base"][0][got["base"][0] > 0].sort_index()
        for v in rp2.VARIANTS:
            tgt = got[v][0]
            pd.testing.assert_series_equal(tgt[tgt > 0].sort_index(), base_long,
                                           check_names=False)

    def test_side_notionals_one_dollar(self):
        """总风险可比第一层：各变体每侧名义恒$1（含单股存活/回退）。"""
        for v, (tgt, _) in _t1_targets().items():
            self.assertAlmostEqual(tgt[tgt > 0].sum(), 1.0, places=12, msg=v)
            self.assertAlmostEqual(tgt[tgt < 0].sum(), -1.0, places=12, msg=v)
            self.assertAlmostEqual(tgt.abs().sum(), 2.0, places=12, msg=v)

    def test_mutation_screen_not_noop(self):
        """变异防护：max_q90/joint_q90/ivol_q70 必须 != base（no-op bug 必抓）。"""
        got = _t1_targets()
        base = got["base"][0].sort_index()
        for v in ("max_q70", "max_q80", "max_q90", "ivol_q70", "ivol_q80",
                  "joint_q90", "max5_q80"):
            self.assertFalse(base.equals(got[v][0].sort_index()), v)

    def test_mutation_screen_direction(self):
        """变异防护：筛方向=剔高MAX。若误剔低MAX，h(1.0)会留在空头 → 必抓。"""
        tgt, _ = _t1_targets()["max_q90"]
        self.assertNotIn("h", set(tgt[tgt < 0].index))
        self.assertIn("g", set(tgt[tgt < 0].index))

    def test_mutation_renormalization(self):
        """变异防护：剔除后必须重新归一（单股=-1.0，若沿用-0.5必抓）。"""
        tgt, _ = _t1_targets()["max_q90"]
        self.assertAlmostEqual(float(tgt[tgt < 0].sum()), -1.0, places=12)
        self.assertAlmostEqual(float(tgt["g"]), -1.0, places=12)

    def test_base_matches_production_decile_60(self):
        rng = np.random.default_rng(7)
        cols = pd.Index([f"s{i}" for i in range(60)])
        sig = pd.Series(rng.normal(size=60), index=cols)
        elig = pd.Series(True, index=cols)
        prod = prod_decile_target(sig, elig, cols, weighting="equal")
        n_long = int((prod > 0).sum())
        n_short = int((prod < 0).sum())
        mine, _ = rp2.screen_variant_target(sig, elig, cols, "base", n_long, n_short)
        pd.testing.assert_series_equal(mine.sort_index(), prod.sort_index(),
                                       check_names=False)

    def test_base_matches_production_decile_63_nondivisible(self):
        """非整除十分位（63股）：qcut 顶/底箱 = rank 全序头/尾 n 名（contiguous）。"""
        rng = np.random.default_rng(11)
        cols = pd.Index([f"s{i}" for i in range(63)])
        sig = pd.Series(rng.normal(size=63), index=cols)
        elig = pd.Series(True, index=cols)
        prod = prod_decile_target(sig, elig, cols, weighting="equal")
        n_long = int((prod > 0).sum())
        n_short = int((prod < 0).sum())
        mine, _ = rp2.screen_variant_target(sig, elig, cols, "base", n_long, n_short)
        pd.testing.assert_series_equal(mine.sort_index(), prod.sort_index(),
                                       check_names=False)

    def test_missing_signal_kept(self):
        """h 的 MAX 缺失 → max_q90 不剔除 h（缺失=保留，防覆盖偏差）。"""
        panel = rp2.toy_signal_panel()
        t1 = rp2.TOY_DATES[0]
        panel["max"].loc[t1, "h"] = np.nan
        got = _t1_targets(panel)
        tgt, info = got["max_q90"]
        self.assertIn("h", set(tgt[tgt < 0].index))
        self.assertEqual(info["n_dropped"], 0)

    def test_unknown_variant_raises(self):
        elig = pd.Series(True, index=rp2.TOY_NAMES)
        sig = rp2.toy_signal_panel()["composite"].loc[rp2.TOY_DATES[0]]
        for bad in ("bogus", "max_q", "max_q100", "max_q0", "foo_q80"):
            with self.assertRaises(ValueError, msg=bad):
                rp2.screen_variant_target(sig, elig, rp2.TOY_NAMES, bad, 2, 2)

    def test_missing_percentile_input_raises(self):
        elig = pd.Series(True, index=rp2.TOY_NAMES)
        sig = rp2.toy_signal_panel()["composite"].loc[rp2.TOY_DATES[0]]
        with self.assertRaises(ValueError):
            rp2.screen_variant_target(sig, elig, rp2.TOY_NAMES, "max_q80", 2, 2)
        with self.assertRaises(ValueError):
            rp2.screen_variant_target(sig, elig, rp2.TOY_NAMES, "joint_q80", 2, 2,
                                      q_pct={"max": pd.Series(dtype=float)})

    def test_insufficient_names_empty(self):
        elig = pd.Series(True, index=rp2.TOY_NAMES[:3])
        sig = rp2.toy_signal_panel()["composite"].loc[rp2.TOY_DATES[0]]
        tgt, info = rp2.screen_variant_target(sig, elig, rp2.TOY_NAMES, "base", 2, 2)
        self.assertTrue(tgt.empty)
        self.assertEqual(info["n_long"], 0)

    def test_variant_spec(self):
        self.assertEqual(rp2.variant_spec("base"), ((), None))
        self.assertEqual(rp2.variant_spec("max_q70"), (("max",), 0.70))
        self.assertEqual(rp2.variant_spec("joint_q90"), (("max", "ivol"), 0.90))
        self.assertEqual(rp2.variant_spec("max5_q80"), (("max5",), 0.80))


class TestPIT(unittest.TestCase):
    def test_future_signal_perturbation_past_invariant(self):
        panel = rp2.toy_signal_panel()
        t1, t2 = rp2.TOY_DATES[0], rp2.TOY_DATES[1]
        before = _t1_targets(panel)
        for nm in ("max", "ivol", "max5"):
            panel[nm].loc[t2] = -panel[nm].loc[t2]
        panel["composite"].loc[t2] = panel["composite"].loc[t2].iloc[::-1].values
        after = _t1_targets(panel)
        for v in rp2.VARIANTS:
            pd.testing.assert_series_equal(before[v][0], after[v][0])

    def test_future_return_perturbation_past_book_invariant(self):
        """玩具账本：改末月收益不变过去逐月 net（carry 归下月，过去行封闭）。"""
        books = rp2.toy_core_books()
        nat_before = rp2.leg_natural(books["base"], cost=0.0)["net"]
        t3 = rp2.TOY_DATES[-1]
        m = books["base"][t3]
        books["base"][t3] = Month(m.gross + 0.5, m.target, m.end_value * 2,
                                  m.internal_cost, m.internal_turnover,
                                  m.overnight_carry, m.execution_clock)
        nat_after = rp2.leg_natural(books["base"], cost=0.0)["net"]
        pd.testing.assert_series_equal(nat_before.iloc[:-1], nat_after.iloc[:-1])


class TestRiskControl(unittest.TestCase):
    def test_realized_vol_closed_form(self):
        daily, sigma_hand = rp2.toy_daily_vol()
        sigma = rp2.realized_vol_past(daily, [daily.index[-1]], window=126)
        self.assertAlmostEqual(float(sigma.iloc[0]), sigma_hand, places=12)

    def test_realized_vol_min_obs(self):
        daily, _ = rp2.toy_daily_vol()
        short = daily.iloc[:59]
        sigma = rp2.realized_vol_past(short, [short.index[-1]], window=126)
        self.assertTrue(np.isnan(sigma.iloc[0]))

    def test_realized_vol_past_only(self):
        daily, _ = rp2.toy_daily_vol()
        t = daily.index[100]
        s1 = rp2.realized_vol_past(daily, [t], window=126)
        extended = pd.concat([daily, pd.Series(
            [5.0, -5.0], index=pd.bdate_range(daily.index[-1] + pd.Timedelta(days=1),
                                              periods=2))])
        s2 = rp2.realized_vol_past(extended, [t], window=126)
        self.assertAlmostEqual(float(s1.iloc[0]), float(s2.iloc[0]), places=12)

    def test_leverage_formula_cap_and_nan(self):
        sigma = pd.Series([0.10, 0.001, np.nan])
        lev = rp2.leverage_from_sigma(sigma)
        self.assertAlmostEqual(lev.iloc[0], 1.2)          # 0.12/0.10
        self.assertAlmostEqual(lev.iloc[1], rp2.VOL_CAP)  # cap 1.5
        self.assertAlmostEqual(lev.iloc[2], 1.0)          # 热身 NaN → 1

    def test_scaled_core_hand(self):
        sc = rp2.toy_scaled_core_hand()
        scaled = scaled_core(sc["book"], sc["lev"], sc["beta"], sc["market"], sc["carry"])
        m = scaled[sc["t"]]
        self.assertAlmostEqual(m.gross, 0.0192, places=12)
        self.assertAlmostEqual(m.overnight_carry, 0.00024, places=12)
        self.assertAlmostEqual(float(m.target["a"]), 0.6, places=12)
        self.assertAlmostEqual(float(m.target["b"]), -0.6, places=12)
        self.assertAlmostEqual(float(m.target[rp2.FUTURE_KEY]), -0.48, places=12)
        self.assertAlmostEqual(float(m.target.drop(rp2.FUTURE_KEY).sum()), 0.0, places=12)

    def test_variant_notional_matches_base(self):
        got = _t1_targets()
        for v in rp2.VARIANTS:
            tgt = got[v][0]
            self.assertAlmostEqual(tgt[tgt > 0].sum(), 1.0, places=12, msg=v)
            self.assertAlmostEqual(-tgt[tgt < 0].sum(), 1.0, places=12, msg=v)


class TestExecutionTiming(unittest.TestCase):
    def test_next_close_first_earn_t_plus_2(self):
        days = pd.bdate_range("2015-01-01", "2015-03-31")
        cols = pd.Index(rp2.TOY_NAMES)
        close = pd.DataFrame(100.0, index=days, columns=cols)
        ret = pd.DataFrame(0.0, index=days, columns=cols)
        me = freq_dates(days, "M")
        t_form = me[0]
        i0 = days.get_loc(t_form)
        ret.iloc[i0 + 2, ret.columns.get_loc("a")] = 0.01
        d = SimpleNamespace(close=close, ret=ret)
        tgt = rp2.toy_variant_targets()["base"]
        empty = pd.Series(dtype=float)
        book = target_book(d, lambda t, i: tgt if t == t_form else empty, me, 0.0,
                           execution_prices=close, execution_clock="next_close")
        self.assertAlmostEqual(book[t_form].gross, 0.5 * 0.01, places=12)

    def test_same_day_execution_mutation_caught(self):
        """故意把收益放在形成日+1（同日成交口径）→ next_close 账本必须赚不到。"""
        days = pd.bdate_range("2015-01-01", "2015-03-31")
        cols = pd.Index(rp2.TOY_NAMES)
        close = pd.DataFrame(100.0, index=days, columns=cols)
        ret = pd.DataFrame(0.0, index=days, columns=cols)
        me = freq_dates(days, "M")
        t_form = me[0]
        i0 = days.get_loc(t_form)
        ret.iloc[i0 + 1, ret.columns.get_loc("a")] = 0.01   # 错误时点
        d = SimpleNamespace(close=close, ret=ret)
        tgt = rp2.toy_variant_targets()["base"]
        empty = pd.Series(dtype=float)
        book = target_book(d, lambda t, i: tgt if t == t_form else empty, me, 0.0,
                           execution_prices=close, execution_clock="next_close")
        self.assertAlmostEqual(book[t_form].gross, 0.0, places=12)


class TestRfCaliber(unittest.TestCase):
    def test_realized_month_matching(self):
        books = rp2.toy_core_books()
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=rp2.TOY_DATES)
        hold = {"core": books["base"], "B": rp2.toy_other_book()}
        port = combined_net(hold, W, cost=rp2.COST)
        monthly = p01.align_realized(port, rp2.toy_rf_m())
        np.testing.assert_allclose(monthly["rf"].values, [0.002, 0.003, 0.004],
                                   atol=0, rtol=0)
        self.assertEqual(list(monthly["realized_month"].dt.strftime("%Y-%m")),
                         ["2015-02", "2015-03", "2015-04"])
        np.testing.assert_allclose(monthly["excess"].values,
                                   monthly["port_net"].values - monthly["rf"].values,
                                   atol=1e-12)

    def test_standard_sharpe_ddof1_hand(self):
        """P1-1：纯P&L行只报诊断Sharpe（不减rf）；正式STANDARD仅资本化行。"""
        books = rp2.toy_core_books()
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=rp2.TOY_DATES)
        hold = {"core": books["base"], "B": rp2.toy_other_book()}
        port = combined_net(hold, W, cost=rp2.COST)
        met, monthly = rp2.series_metrics(port, rp2.toy_rf_m(), window=(None, None))
        # 诊断口径：√12·mean(net)/std(net,ddof=1)，不减rf；禁止STANDARD标签。
        self.assertNotIn("sharpe_rf_excess_STANDARD", met)
        self.assertNotIn("rf_cagr", met)
        hand_pure = float(np.sqrt(12) * monthly["port_net"].mean()
                          / monthly["port_net"].std(ddof=1))
        self.assertAlmostEqual(met["sharpe_pure_pnl_DIAGNOSTIC"], hand_pure, places=12)
        # 正式口径：P03资本化 total_net−rf 手算，且与机械减rf的错误口径必不同。
        exp = p03.exposure_from_books(hold, W, cost=rp2.COST)
        led, _ = p03.build_ledger(exp, rp2.toy_rf_m(),
                                  p03.CapitalConfig(margin_violation_policy="warn"))
        met_cap, _ = rp2.capital_metrics(led, window=(None, None))
        e_cap = (led["total_net"] - led["rf"]).values
        hand_cap = float(np.sqrt(12) * e_cap.mean() / np.std(e_cap, ddof=1))
        self.assertAlmostEqual(met_cap["sharpe_rf_excess_STANDARD"], hand_cap, places=12)
        e_wrong = monthly["port_net"].values - monthly["rf"].values
        wrong = float(np.sqrt(12) * e_wrong.mean() / np.std(e_wrong, ddof=1))
        self.assertGreater(abs(hand_cap - wrong), 1e-9)

    def test_cvar_hand(self):
        r = pd.Series([-0.08, -0.05, -0.02, 0.01, 0.02, 0.01, 0.03, 0.02, 0.01, 0.0])
        self.assertAlmostEqual(p01.cvar(r, 0.05), -0.08, places=12)
        self.assertAlmostEqual(p01.cvar(r, 0.01), -0.08, places=12)

    def test_window_mask_december_boundary(self):
        idx = pd.period_range("2025-11", periods=2, freq="M").to_timestamp(how="end")
        monthly = pd.DataFrame({"realized_month": idx, "port_net": [0.01, 0.02]})
        m = rp2.window_mask(monthly, "2015-02-01", "2025-12-31")
        self.assertTrue(bool(m.all()))


class TestCrashWindows(unittest.TestCase):
    def test_rebound_2009_worst_and_cvar(self):
        cm = rp2.toy_crash_monthly()
        cs = rp2.crash_window_stats(cm)
        self.assertEqual(cs["worst_2009"], -0.08)
        self.assertEqual(cs["cvar95_2009"], -0.08)
        self.assertEqual(cs["n_2009"], 5)   # 实现 2009-03..07
        self.assertAlmostEqual(cs["mean_2009"], (-0.08 - 0.05 + 0.01 + 0.02 + 0.01) / 5)

    def test_uncovered_window_nan(self):
        cm = rp2.toy_crash_monthly()
        cs = rp2.crash_window_stats(cm)
        self.assertEqual(cs["n_2020"], 0)
        self.assertTrue(np.isnan(cs["worst_2020"]))
        self.assertTrue(np.isnan(cs["cvar95_2020"]))

    def test_rebound_month_mechanism_direction(self):
        """玩具反弹月 t2：剔除高MAX h 后空头反弹损失减轻（-.045 > -.055）。
        机制方向 sanity（合成数据，非采纳依据）。"""
        books = rp2.toy_core_books()
        t2 = rp2.TOY_DATES[1]
        self.assertAlmostEqual(books["base"][t2].gross, -0.055, places=12)
        self.assertAlmostEqual(books["max_q90"][t2].gross, -0.045, places=12)
        self.assertGreater(books["max_q90"][t2].gross, books["base"][t2].gross)


class TestFivelegToy(unittest.TestCase):
    def test_combined_net_hand_t1(self):
        books = rp2.toy_core_books()
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=rp2.TOY_DATES)
        hold = {"core": books["base"], "B": rp2.toy_other_book()}
        port = combined_net(hold, W, cost=rp2.COST)
        # gross=.5·.07+.5·.01=.04；vol=.5·2+.5·1=1.5；net=.04-.0015=.0385
        self.assertAlmostEqual(float(port.loc[rp2.TOY_DATES[0]]), 0.0385, places=12)

    def test_core_gross_hand_all_variants(self):
        books = rp2.toy_core_books()
        hand = rp2.toy_hand_core_gross_t1()
        for v in rp2.VARIANTS:
            self.assertAlmostEqual(books[v][rp2.TOY_DATES[0]].gross, hand[v],
                                   places=12, msg=v)

    def test_exposure_extraction_LSF(self):
        books = rp2.toy_core_books()
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=rp2.TOY_DATES)
        hold = {"core": books["base"], "B": rp2.toy_other_book()}
        exp = p03.exposure_from_books(hold, W, cost=rp2.COST)
        t1 = rp2.TOY_DATES[0]
        self.assertAlmostEqual(float(exp.loc[t1, "long_notional"]), 1.0, places=12)
        self.assertAlmostEqual(float(exp.loc[t1, "short_notional"]), 0.5, places=12)
        self.assertAlmostEqual(float(exp.loc[t1, "futures_notional"]), 0.0, places=12)
        port = combined_net(hold, W, cost=rp2.COST)
        self.assertAlmostEqual(float(exp.loc[t1, "ls_net"]),
                               float(port.loc[t1]), places=12)

    def test_exposure_short_notional_invariant_under_screen(self):
        """筛后空头名义仍$1：max_q90 单股空头 w=.5 → short_notional=.5 不变。"""
        books = rp2.toy_core_books()
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=rp2.TOY_DATES)
        hold = {"core": books["max_q90"], "B": rp2.toy_other_book()}
        exp = p03.exposure_from_books(hold, W, cost=rp2.COST)
        t1 = rp2.TOY_DATES[0]
        self.assertAlmostEqual(float(exp.loc[t1, "short_notional"]), 0.5, places=12)
        self.assertAlmostEqual(float(exp.loc[t1, "long_notional"]), 1.0, places=12)

    def test_exposure_futures_from_scaled_core(self):
        sc = rp2.toy_scaled_core_hand()
        scaled = scaled_core(sc["book"], sc["lev"], sc["beta"], sc["market"], sc["carry"])
        W = pd.DataFrame({"core": 1.0}, index=[sc["t"]])
        exp = p03.exposure_from_books({"core": scaled}, W, cost=rp2.COST)
        self.assertAlmostEqual(float(exp.loc[sc["t"], "long_notional"]), 0.6, places=12)
        self.assertAlmostEqual(float(exp.loc[sc["t"], "short_notional"]), 0.6, places=12)
        self.assertAlmostEqual(float(exp.loc[sc["t"], "futures_notional"]), 0.48, places=12)

    def test_capital_ledger_identity_and_rf(self):
        books = rp2.toy_core_books()
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=rp2.TOY_DATES)
        hold = {"core": books["base"], "B": rp2.toy_other_book()}
        exp = p03.exposure_from_books(hold, W, cost=rp2.COST)
        cfg = p03.CapitalConfig(margin_violation_policy="warn")
        led, recon = p03.build_ledger(exp, rp2.toy_rf_m(), cfg)
        t1 = rp2.TOY_DATES[0]
        self.assertAlmostEqual(float(led.loc[t1, "rf"]), 0.002, places=12)
        comps = (led.loc[t1, "cash_interest"] + led.loc[t1, "proceeds_interest"]
                 + led.loc[t1, "short_margin_interest"]
                 + led.loc[t1, "futures_margin_interest"]
                 - led.loc[t1, "financing_cost"] - led.loc[t1, "borrow_fee"]
                 - led.loc[t1, "unborrowable_cost"]
                 - led.loc[t1, "futures_basis_roll_cost"])
        self.assertAlmostEqual(float(led.loc[t1, "total_net"]),
                               float(led.loc[t1, "ls_net"]) + comps, places=12)
        self.assertLess(recon["max_resid_identity"], 1e-10)
        self.assertLess(recon["max_resid_equity"], 1e-10)

    def test_freeze_weights_differ_from_reestimate(self):
        books = rp2.toy_core_books()
        hold = {"core": books["max_q90"], "B": rp2.toy_other_book()}
        W1 = pd.DataFrame({"core": 0.5, "B": 0.5}, index=rp2.TOY_DATES)
        W2 = pd.DataFrame({"core": 0.7, "B": 0.3}, index=rp2.TOY_DATES)
        p1 = combined_net(hold, W1, cost=rp2.COST)
        p2 = combined_net(hold, W2, cost=rp2.COST)
        self.assertFalse(np.allclose(p1.values, p2.values))


class TestTieBreakProductionReuse(unittest.TestCase):
    """P2-3 反例：并列边界跨十分位时，descending rank(method=first) 与生产
    ascending-rank+qcut 选到不同股票。RP2 必须绝对保证"只改空头、多头不变"。"""

    def _tied_panel(self):
        cols = pd.Index([f"s{i}" for i in range(60)])
        # s52..s59 并列最高（8股 tied 跨顶十分位边界6名）；s0..s51 唯一。
        sig = pd.Series(list(np.arange(52, dtype=float)) + [99.0] * 8, index=cols)
        elig = pd.Series(True, index=cols)
        prod = prod_decile_target(sig, elig, cols, weighting="equal")
        return cols, sig, elig, prod

    def test_counterexample_is_real(self):
        """确认反例有效：旧 descending 序确实与生产 qcut 多头名单不同。"""
        cols, sig, elig, prod = self._tied_panel()
        desc = list(sig.rank(method="first", ascending=False).sort_values().index)
        prod_long = set(prod[prod > 0].index)
        self.assertNotEqual(set(desc[:6]), prod_long)   # 旧bug会选 s52..s57

    def test_base_matches_production_with_ties(self):
        cols, sig, elig, prod = self._tied_panel()
        n_long = int((prod > 0).sum())
        n_short = int((prod < 0).sum())
        mine, _ = rp2.screen_variant_target(sig, elig, cols, "base", n_long, n_short)
        pd.testing.assert_series_equal(mine.sort_index(), prod.sort_index(),
                                       check_names=False)

    def test_long_side_never_changes_with_ties(self):
        """所有筛变体多头 == 生产多头（含并列边界）；空头只在生产空头名单内筛。"""
        cols, sig, elig, prod = self._tied_panel()
        prod_long = prod[prod > 0].sort_index()
        prod_short_names = set(prod[prod < 0].index)
        q_keep = {"max": pd.Series(0.5, index=cols), "ivol": pd.Series(0.5, index=cols),
                  "max5": pd.Series(0.5, index=cols)}
        q_drop = {"max": pd.Series(0.5, index=cols).mask(cols == "s59", 1.0),
                  "ivol": pd.Series(0.5, index=cols), "max5": pd.Series(0.5, index=cols)}
        for q in (q_keep, q_drop):
            for v in rp2.VARIANTS:
                tgt, _ = rp2.screen_variant_target(sig, elig, cols, v, 6, 6, q_pct=q)
                pd.testing.assert_series_equal(tgt[tgt > 0].sort_index(), prod_long,
                                               check_names=False)
                self.assertTrue(set(tgt[tgt < 0].index) <= prod_short_names, v)

    def test_base_names_direct_reuse(self):
        cols, sig, elig, prod = self._tied_panel()
        base_names = (list(prod[prod > 0].index), list(prod[prod < 0].index))
        q = {"max": pd.Series(0.5, index=cols)}
        tgt, info = rp2.screen_variant_target(sig, elig, cols, "max_q90", 6, 6,
                                              q_pct=q, base_names=base_names)
        pd.testing.assert_series_equal(tgt.sort_index(), prod.sort_index(),
                                       check_names=False)
        self.assertEqual(info["n_dropped"], 0)

    def test_build_variant_targets_reuses_production_ends(self):
        cols, sig, elig, prod = self._tied_panel()
        t = pd.Timestamp("2015-01-31")
        d = SimpleNamespace(rebal=pd.DatetimeIndex([t]),
                            univ=pd.DataFrame(True, index=[t], columns=cols),
                            close=pd.DataFrame(index=[t], columns=cols))
        composite = pd.DataFrame([sig.values], index=[t], columns=cols)
        sigs = {a: pd.DataFrame(0.5, index=[t], columns=cols)
                for a in ("max", "ivol", "max5")}
        for v in rp2.VARIANTS:
            targets, _ = rp2.build_variant_targets(d, composite, sigs, v, {t: prod})
            tgt = targets[t]
            pd.testing.assert_series_equal(tgt[tgt > 0].sort_index(),
                                           prod[prod > 0].sort_index(),
                                           check_names=False)

    def test_base_names_count_mismatch_raises(self):
        cols, sig, elig, prod = self._tied_panel()
        with self.assertRaises(ValueError):
            rp2.screen_variant_target(sig, elig, cols, "base", 6, 6,
                                      base_names=(["s54"], list(prod[prod < 0].index)))


if __name__ == "__main__":
    unittest.main(verbosity=2)