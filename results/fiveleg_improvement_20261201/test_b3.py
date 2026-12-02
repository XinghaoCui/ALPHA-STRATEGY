# -*- coding: utf-8 -*-
"""B3 动量崩溃与空头反弹连续控制 合成玩具单元测试（不加载 CRSP，不启动全量回测）。

运行：py -3.14 -B results/fiveleg_improvement_20261201/test_b3.py
覆盖（预注册§6最低闸门 + 任务指定）：
  1. 手算波动缩放/收缩/clip：crash_scale 公式 s=clip(1−SENS·SHRINK·dev,LO,HI)、
     dev=0→1（向固定先验收缩）、NaN→1、温和界[0.5,1.5]、单边/对称 dev；
  2. deviation 手算（vol对称/trend单边/crowd单边）+ NaN 传播；
  3. 市场状态 PIT：vol21/63/trend21/vol_spike closed-form（numpy独立重算）、
     仅≤t（直接值断言杀全样本/未来窗突变）、未来扰动不变过去、min_obs/窗/ddof；
  4. short_leg_beta 手算 + PIT；market_breadth 手算 + PIT（可选横截面）；
  5. whole-core 叠加手算 + ==scaled_core(lev·s) 恒等 + s=1恒等 + 美元/β中性保持；
  6. 空腿缩放目标手算：多头不动/空腿×s/净多=1−s/s=1恒等（只缩空腿，误缩多头必抓）；
  7. 玩具 core gross 手算 + 崩溃月降空腿缓解（worst 改善）；
  8. 风险控制：σ̂ 封闭形式/min_obs/lev公式；成交时点 next_close（同日成交必抓）；
  9. rf 超额资本化口径：实现月(label+1)匹配/纯P&L诊断无STANDARD标签/
     资本化Sharpe(total_net−rf)手算 ddof=1 且 ≠ 纯P&L机械减rf（错误口径必抓）；
 10. 崩溃窗：2009 worst/CVaR95/99；无覆盖→NaN；窗前月不入窗；
 11. 五腿玩具：combined_net手算 + p03敞口L/S/F + 总资本恒等式 + freeze vs 重估权重必不同；
 12. 变异防护：缩放no-op/去clip/忽略shrink/PIT未来函数/误缩多头/全样本窗/机械减rf 必抓。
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

import b3_crash_control as b3  # noqa: E402
from holdings_ledger import (  # noqa: E402
    Month, combined_net, freq_dates, scaled_core, target_book,
)
import p01_baseline as p01  # noqa: E402
import p03_capital_ledger as p03  # noqa: E402


def _mk_rebal(mk):
    s = mk.index.to_series()
    return pd.DatetimeIndex(s.groupby(mk.index.to_period("M")).max().values)


class TestCrashScale(unittest.TestCase):
    def test_hand_formula_shrink_clip(self):
        """s=clip(1+SHRINK·((1−SENS·dev)−1),LO,HI)=clip(1−0.25·dev,0.5,1.5)。"""
        hand = b3.toy_hand_scales()
        got = b3.crash_scale(pd.Series(list(hand.keys())))
        np.testing.assert_allclose(got.values, list(hand.values()), atol=1e-12, rtol=0)

    def test_dev_zero_shrinks_to_prior_one(self):
        self.assertAlmostEqual(float(b3.crash_scale(pd.Series([0.0])).iloc[0]), 1.0, places=12)

    def test_nan_dev_neutral(self):
        s = b3.crash_scale(pd.Series([np.nan, 0.0, np.nan]))
        self.assertAlmostEqual(float(s.iloc[0]), 1.0, places=12)
        self.assertAlmostEqual(float(s.iloc[2]), 1.0, places=12)

    def test_mild_bounds(self):
        """温和界：任意 dev 的 s ∈ [LO,HI]，不二元清仓（最低0.5，非0）。"""
        s = b3.crash_scale(pd.Series(np.linspace(-50, 50, 1001)))
        self.assertGreaterEqual(float(s.min()), b3.SCALE_LO - 1e-12)
        self.assertLessEqual(float(s.max()), b3.SCALE_HI + 1e-12)
        self.assertGreater(float(s.min()), 0.0)   # 非二元清仓

    def test_effective_sensitivity(self):
        """有效敏感度=SENS·SHRINK=0.25：dev=1→0.75（非0.5=忽略shrink）。"""
        s = float(b3.crash_scale(pd.Series([1.0])).iloc[0])
        self.assertAlmostEqual(s, 1.0 - b3.SENS * b3.SHRINK * 1.0, places=12)
        self.assertAlmostEqual(s, 0.75, places=12)

    def test_mutation_noop_caught(self):
        """变异防护：若 crash_scale 恒返回1（no-op），dev=1 必≠1。"""
        s = float(b3.crash_scale(pd.Series([1.0])).iloc[0])
        self.assertNotAlmostEqual(s, 1.0, places=6)

    def test_mutation_clip_removed_caught(self):
        """变异防护：去clip后 dev=4 会跌破0.5（=0），温和界测试必抓。"""
        s = float(b3.crash_scale(pd.Series([4.0])).iloc[0])
        self.assertGreaterEqual(s, b3.SCALE_LO)
        # 无clip的原始值 1−0.25·4=0 < LO，证明clip生效。
        self.assertLess(1.0 - b3.SENS * b3.SHRINK * 4.0, b3.SCALE_LO)

    def test_mutation_shrink_ignored_caught(self):
        """变异防护：忽略shrink（s=s_raw=1−0.5·dev）dev=1→0.5≠正确0.75。"""
        correct = float(b3.crash_scale(pd.Series([1.0])).iloc[0])
        wrong_no_shrink = 1.0 - b3.SENS * 1.0
        self.assertNotAlmostEqual(correct, wrong_no_shrink, places=6)

    def test_bad_bounds_raise(self):
        with self.assertRaises(ValueError):
            b3.crash_scale(pd.Series([0.0]), lo=1.2, hi=1.5)   # lo>1
        with self.assertRaises(ValueError):
            b3.crash_scale(pd.Series([0.0]), lo=0.5, hi=0.8)   # hi<1
        with self.assertRaises(ValueError):
            b3.crash_scale(pd.Series([0.0]), shrink=1.5)

    def test_monotone_decreasing_in_dev(self):
        s = b3.crash_scale(pd.Series([-2.0, -1.0, 0.0, 1.0, 2.0]))
        self.assertTrue((np.diff(s.values) <= 1e-12).all())


class TestDeviations(unittest.TestCase):
    def test_hand_deviations(self):
        sig = b3.toy_signals_frame()
        hd = b3.toy_hand_deviations()
        for k, f in b3.DEV_FUNCS.items():
            np.testing.assert_allclose(f(sig).values, hd[k], atol=1e-12, rtol=0)

    def test_vol_symmetric(self):
        """vol dev 对称：低波动→负dev→s>1（温和加杠杆）；高波动→正dev→s<1。"""
        sig = b3.toy_signals_frame()
        dv = b3.dev_vol(sig)
        self.assertLess(float(dv.iloc[2]), 0.0)    # t3 vol63=.08<.16
        self.assertGreater(float(dv.iloc[1]), 0.0)  # t2 vol63=.32>.16
        s = b3.crash_scale(dv)
        self.assertGreater(float(s.iloc[2]), 1.0)
        self.assertLess(float(s.iloc[1]), 1.0)

    def test_trend_one_sided(self):
        """trend dev 单边≥0：trend≥0→dev=0→s=1（只降空腿，不加空腿）。"""
        sig = b3.toy_signals_frame()
        dt = b3.dev_trend(sig)
        self.assertTrue((dt.values >= -1e-12).all())
        self.assertAlmostEqual(float(dt.iloc[0]), 0.0, places=12)   # t1 trend+.02
        self.assertAlmostEqual(float(dt.iloc[2]), 0.0, places=12)   # t3 trend+.05
        self.assertGreater(float(dt.iloc[1]), 0.0)                  # t2 trend−.10
        s = b3.crash_scale(dt)
        self.assertTrue((s.values <= 1.0 + 1e-12).all())

    def test_crowd_one_sided(self):
        sig = b3.toy_signals_frame()
        dc = b3.dev_crowd(sig)
        self.assertTrue((dc.values >= -1e-12).all())
        self.assertAlmostEqual(float(dc.iloc[0]), 0.0, places=12)
        self.assertAlmostEqual(float(dc.iloc[2]), 0.0, places=12)   # beta.8<1, spike.8<1
        self.assertGreater(float(dc.iloc[1]), 0.0)

    def test_nan_propagation_neutral(self):
        sig = b3.toy_signals_frame()
        sig.loc[b3.TOY_DATES[0], "vol63"] = np.nan
        s = b3.crash_scale(b3.dev_vol(sig))
        self.assertAlmostEqual(float(s.iloc[0]), 1.0, places=12)   # NaN→中性

    def test_variant_mechanism_mapping(self):
        self.assertEqual(b3.VARIANT_MECH["base"], (None, None))
        self.assertEqual(b3.VARIANT_MECH["vol_whole"], (None, "vol"))
        self.assertEqual(b3.VARIANT_MECH["trend_short"], ("trend", None))
        self.assertEqual(b3.VARIANT_MECH["crowd_short"], ("crowd", None))
        self.assertEqual(b3.VARIANT_MECH["combo"], ("trend", "vol"))
        vs = b3.variant_scales(b3.toy_signals_frame())
        self.assertIsNone(vs["base"][0])
        self.assertIsNone(vs["base"][1])
        self.assertIsNone(vs["vol_whole"][0])
        self.assertIsNotNone(vs["vol_whole"][1])
        self.assertIsNotNone(vs["combo"][0])
        self.assertIsNotNone(vs["combo"][1])


class TestMarketSignals(unittest.TestCase):
    def test_closed_form_numpy_independent(self):
        """numpy 直接对设计数组切片重算（独立于 market_signals 实现）。"""
        mk = b3.toy_market_daily()
        vals = mk.values
        exp21 = float(np.std(vals[-21:], ddof=1) * np.sqrt(252))
        exp63 = float(np.std(vals[-63:], ddof=1) * np.sqrt(252))
        exptrend = float(np.prod(1.0 + vals[-21:]) - 1.0)
        s = b3.market_signals(mk, [mk.index[-1]])
        self.assertAlmostEqual(float(s["vol21"].iloc[0]), exp21, places=10)
        self.assertAlmostEqual(float(s["vol63"].iloc[0]), exp63, places=10)
        self.assertAlmostEqual(float(s["trend21"].iloc[0]), exptrend, places=12)
        self.assertAlmostEqual(float(s["vol_spike"].iloc[0]), exp21 / exp63, places=10)
        self.assertGreater(exp21, exp63)   # 末21高波动→spike>1

    def test_past_only_direct_value(self):
        """直接值断言：vol63[t]==std(mk≤t.tail63)（杀全样本/未来窗突变）。"""
        mk = b3.toy_market_daily()
        rebal = _mk_rebal(mk)
        sig = b3.market_signals(mk, rebal)
        t = rebal[-1]
        hist = mk.loc[:t].tail(63)
        self.assertAlmostEqual(float(sig.loc[t, "vol63"]),
                               float(hist.std(ddof=1) * np.sqrt(252)), places=10)
        self.assertAlmostEqual(float(sig.loc[t, "vol21"]),
                               float(mk.loc[:t].tail(21).std(ddof=1) * np.sqrt(252)), places=10)
        self.assertAlmostEqual(float(sig.loc[t, "trend21"]),
                               float((1.0 + mk.loc[:t].tail(21)).prod() - 1.0), places=12)

    def test_future_perturbation_past_invariant(self):
        mk = b3.toy_market_daily()
        rebal = _mk_rebal(mk)
        cutoff = rebal[3]
        mk2 = mk.copy()
        mk2.loc[mk2.index > cutoff] += 0.50
        a = b3.market_signals(mk, rebal)
        b = b3.market_signals(mk2, rebal)
        pre = rebal <= cutoff
        pd.testing.assert_frame_equal(a.loc[pre], b.loc[pre], check_exact=False,
                                      rtol=1e-12, atol=1e-12)

    def test_append_future_extreme_past_invariant(self):
        mk = b3.toy_market_daily()
        t = mk.index[100]
        s1 = b3.market_signals(mk, [t])
        ext = pd.concat([mk, pd.Series([5.0, -5.0], index=pd.bdate_range(
            mk.index[-1] + pd.Timedelta(days=1), periods=2))])
        s2 = b3.market_signals(ext, [t])
        pd.testing.assert_frame_equal(s1, s2, check_exact=False, rtol=1e-12, atol=1e-12)

    def test_min_obs_warmup_nan(self):
        mk = b3.toy_market_daily()
        early = mk.index[10]   # 仅11天 < 21/63
        s = b3.market_signals(mk, [early])
        self.assertTrue(np.isnan(s["vol21"].iloc[0]))
        self.assertTrue(np.isnan(s["vol63"].iloc[0]))
        self.assertTrue(np.isnan(s["trend21"].iloc[0]))

    def test_mutation_full_sample_window_caught(self):
        """变异防护：若用全样本std（含未来），未来扰动必改变过去→PIT测试抓。
        此处直接验证 vol63[t] != std(全样本)（末21高波动使两者不同）。"""
        mk = b3.toy_market_daily()
        t = mk.index[-1]
        sig = b3.market_signals(mk, [t])
        full_sample = float(mk.std(ddof=1) * np.sqrt(252))
        # 全样本126天 vs 末63天（含末21高波动）不同。
        self.assertNotAlmostEqual(float(sig["vol63"].iloc[0]), full_sample, places=4)

    def test_ddof1_not_ddof0(self):
        mk = b3.toy_market_daily()
        t = mk.index[-1]
        sig = b3.market_signals(mk, [t])
        hist = mk.loc[:t].tail(63).values
        ddof1 = float(np.std(hist, ddof=1) * np.sqrt(252))
        ddof0 = float(np.std(hist, ddof=0) * np.sqrt(252))
        self.assertAlmostEqual(float(sig["vol63"].iloc[0]), ddof1, places=10)
        self.assertNotAlmostEqual(float(sig["vol63"].iloc[0]), ddof0, places=6)


class TestShortBeta(unittest.TestCase):
    def test_hand_beta_toy(self):
        rets = b3.toy_name_returns()
        tgt = {t: b3.toy_base_target() for t in b3.TOY_DATES}
        mk_m = pd.Series([0.01, -0.02, 0.01], index=b3.TOY_DATES)
        sb = b3.short_leg_beta(tgt, rets, mk_m, b3.TOY_DATES, window=3, min_obs=2)
        sl = pd.Series([(-0.03 + -0.05) / 2, (0.04 + 0.06) / 2, (-0.03 + -0.05) / 2],
                       index=b3.TOY_DATES)
        sl_c = sl - sl.mean()
        mk_c = mk_m - mk_m.mean()
        hand = float((sl_c * mk_c).sum() / (mk_c * mk_c).sum())
        self.assertAlmostEqual(float(sb.loc[b3.TOY_DATES[-1]]), hand, places=12)
        self.assertAlmostEqual(hand, -3.0, places=12)

    def test_pit_daily_panel(self):
        """90日×4股日频面板：改 cutoff 后收益不变 cutoff 处 short_beta。"""
        days = pd.bdate_range("2014-01-01", periods=90)
        rng = np.random.default_rng(7)
        cols = list("abcd")
        ret = pd.DataFrame(rng.normal(0, 0.02, (90, 4)), index=days, columns=cols)
        mk = pd.Series(rng.normal(0, 0.01, 90), index=days)
        rebal = _mk_rebal(mk)
        tgt = {t: pd.Series({"a": 0.5, "b": 0.5, "c": -0.5, "d": -0.5}) for t in rebal}
        cutoff = rebal[1]
        b1 = b3.short_leg_beta(tgt, ret, mk, rebal, window=63, min_obs=20)
        ret2 = ret.copy()
        ret2.loc[ret2.index > cutoff] += 0.30
        b2 = b3.short_leg_beta(tgt, ret2, mk, rebal, window=63, min_obs=20)
        pre = rebal <= cutoff
        pd.testing.assert_series_equal(b1.loc[pre], b2.loc[pre], check_names=False,
                                       rtol=1e-12, atol=1e-12)
        self.assertTrue(b1.loc[pre].notna().any())   # 非空（min_obs满足）

    def test_no_short_names_nan(self):
        rets = b3.toy_name_returns()
        tgt = {t: pd.Series({"a": 0.5, "b": 0.5}) for t in b3.TOY_DATES}   # 无空腿
        mk_m = pd.Series([0.01, -0.02, 0.01], index=b3.TOY_DATES)
        sb = b3.short_leg_beta(tgt, rets, mk_m, b3.TOY_DATES, window=3, min_obs=2)
        self.assertTrue(sb.isna().all())


class TestBreadth(unittest.TestCase):
    def test_hand_breadth(self):
        days = pd.bdate_range("2015-01-01", periods=5)
        cols = list("abcd")
        # 末3日累计：a,b>0；c,d<0 → breadth=0.5
        ret = pd.DataFrame(0.0, index=days, columns=cols)
        ret.iloc[-3:, ret.columns.get_loc("a")] = 0.01
        ret.iloc[-3:, ret.columns.get_loc("b")] = 0.02
        ret.iloc[-3:, ret.columns.get_loc("c")] = -0.01
        ret.iloc[-3:, ret.columns.get_loc("d")] = -0.02
        univ = pd.DataFrame(True, index=[days[-1]], columns=cols)
        br = b3.market_breadth(ret, univ, [days[-1]], window=3)
        self.assertAlmostEqual(float(br.iloc[0]), 0.5, places=12)

    def test_pit(self):
        days = pd.bdate_range("2015-01-01", periods=10)
        cols = list("abcd")
        rng = np.random.default_rng(3)
        ret = pd.DataFrame(rng.normal(0, 0.01, (10, 4)), index=days, columns=cols)
        univ = pd.DataFrame(True, index=[days[4], days[-1]], columns=cols)
        rebal = pd.DatetimeIndex([days[4], days[-1]])
        b1 = b3.market_breadth(ret, univ, rebal, window=3)
        ret2 = ret.copy()
        ret2.iloc[5:] += 0.5
        b2 = b3.market_breadth(ret2, univ, rebal, window=3)
        self.assertAlmostEqual(float(b1.iloc[0]), float(b2.iloc[0]), places=12)

    def test_warmup_nan(self):
        days = pd.bdate_range("2015-01-01", periods=5)
        ret = pd.DataFrame(0.01, index=days, columns=list("abcd"))
        univ = pd.DataFrame(True, index=[days[-1]], columns=list("abcd"))
        br = b3.market_breadth(ret, univ, [days[1]], window=3)   # 仅2天<3
        self.assertTrue(np.isnan(br.iloc[0]))


class TestWholeOverlay(unittest.TestCase):
    def test_hand_overlay(self):
        wo = b3.toy_whole_overlay_hand(s=0.75)
        sc = b3.toy_scaled_core_hand()
        base = scaled_core(sc["book"], sc["lev"], sc["beta"], sc["market"], sc["carry"])
        out = b3.scale_book_whole(base, pd.Series([0.75], index=[sc["t"]]))
        m = out[sc["t"]]
        self.assertAlmostEqual(m.gross, wo["hand"]["gross"], places=12)
        self.assertAlmostEqual(m.overnight_carry, wo["hand"]["carry"], places=12)
        for k, v in wo["hand"]["start"].items():
            self.assertAlmostEqual(float(m.target.loc[k]), v, places=12)

    def test_equals_scaled_core_lev_times_s(self):
        """恒等：scale_book_whole(scaled_core(lev))==scaled_core(lev·s)（整体杠杆再缩放）。"""
        sc = b3.toy_scaled_core_hand()
        s = 0.75
        base = scaled_core(sc["book"], sc["lev"], sc["beta"], sc["market"], sc["carry"])
        overlay = b3.scale_book_whole(base, pd.Series([s], index=[sc["t"]]))[sc["t"]]
        equiv = scaled_core(sc["book"], sc["lev"] * s, sc["beta"], sc["market"],
                            sc["carry"])[sc["t"]]
        self.assertAlmostEqual(overlay.gross, equiv.gross, places=12)
        self.assertAlmostEqual(overlay.overnight_carry, equiv.overnight_carry, places=12)
        pd.testing.assert_series_equal(overlay.target.sort_index(), equiv.target.sort_index(),
                                       atol=1e-12)
        pd.testing.assert_series_equal(overlay.end_value.sort_index(),
                                       equiv.end_value.sort_index(), atol=1e-12)

    def test_s1_identity(self):
        sc = b3.toy_scaled_core_hand()
        base = scaled_core(sc["book"], sc["lev"], sc["beta"], sc["market"], sc["carry"])
        ident = b3.scale_book_whole(base, pd.Series([1.0], index=[sc["t"]]))[sc["t"]]
        self.assertAlmostEqual(ident.gross, base[sc["t"]].gross, places=12)
        pd.testing.assert_series_equal(ident.target, base[sc["t"]].target)

    def test_preserves_dollar_beta_neutral(self):
        """whole-core 同比例缩放多/空/期货 → 美元中性(Σ股票=0)保持，期货同比例。"""
        sc = b3.toy_scaled_core_hand()
        base = scaled_core(sc["book"], sc["lev"], sc["beta"], sc["market"], sc["carry"])
        out = b3.scale_book_whole(base, pd.Series([0.6], index=[sc["t"]]))[sc["t"]]
        stock = out.target.drop(b3.FUTURE_KEY)
        self.assertAlmostEqual(float(stock.sum()), 0.0, places=12)   # 美元中性
        b0 = base[sc["t"]]
        self.assertAlmostEqual(float(out.target[b3.FUTURE_KEY]),
                               0.6 * float(b0.target[b3.FUTURE_KEY]), places=12)

    def test_mutation_noop_caught(self):
        sc = b3.toy_scaled_core_hand()
        base = scaled_core(sc["book"], sc["lev"], sc["beta"], sc["market"], sc["carry"])
        out = b3.scale_book_whole(base, pd.Series([0.6], index=[sc["t"]]))[sc["t"]]
        self.assertNotAlmostEqual(out.gross, base[sc["t"]].gross, places=6)

    def test_nan_scale_neutral(self):
        sc = b3.toy_scaled_core_hand()
        base = scaled_core(sc["book"], sc["lev"], sc["beta"], sc["market"], sc["carry"])
        out = b3.scale_book_whole(base, pd.Series([np.nan], index=[sc["t"]]))[sc["t"]]
        self.assertAlmostEqual(out.gross, base[sc["t"]].gross, places=12)


class TestShortTargets(unittest.TestCase):
    def test_hand_short_scaled(self):
        st = b3.scale_short_targets({t: b3.toy_base_target() for t in b3.TOY_DATES},
                                    pd.Series([0.6] * 3, index=b3.TOY_DATES))
        pd.testing.assert_series_equal(st[b3.TOY_DATES[0]].sort_index(),
                                       b3.toy_short_scaled_target(0.6).sort_index(),
                                       check_names=False, atol=1e-12)

    def test_long_unchanged_short_scaled(self):
        base = b3.toy_base_target()
        st = b3.scale_short_targets({b3.TOY_DATES[0]: base},
                                    pd.Series([0.6], index=[b3.TOY_DATES[0]]))[b3.TOY_DATES[0]]
        pd.testing.assert_series_equal(st[st > 0].sort_index(), base[base > 0].sort_index(),
                                       check_names=False)   # 多头不动
        np.testing.assert_allclose(st[st < 0].values, base[base < 0].values * 0.6,
                                   atol=1e-12)

    def test_net_exposure_one_minus_s(self):
        base = b3.toy_base_target()
        for s in (0.5, 0.6, 1.0, 1.5):
            st = b3.scale_short_targets({b3.TOY_DATES[0]: base},
                                        pd.Series([s], index=[b3.TOY_DATES[0]]))[b3.TOY_DATES[0]]
            self.assertAlmostEqual(float(st.sum()), 1.0 - s, places=12)   # 净多=1−s
            self.assertAlmostEqual(float(st[st > 0].sum()), 1.0, places=12)

    def test_s1_identity(self):
        base = b3.toy_base_target()
        st = b3.scale_short_targets({b3.TOY_DATES[0]: base},
                                    pd.Series([1.0], index=[b3.TOY_DATES[0]]))[b3.TOY_DATES[0]]
        pd.testing.assert_series_equal(st.sort_index(), base.sort_index(), check_names=False)

    def test_mutation_wrong_side_caught(self):
        """变异防护：若误缩多头（而非空腿），多头不动断言必抓。"""
        base = b3.toy_base_target()
        st = b3.scale_short_targets({b3.TOY_DATES[0]: base},
                                    pd.Series([0.6], index=[b3.TOY_DATES[0]]))[b3.TOY_DATES[0]]
        # 多头必须保持原值（误缩多头会使其=0.3）。
        self.assertAlmostEqual(float(st["a"]), 0.5, places=12)
        self.assertAlmostEqual(float(st["g"]), -0.3, places=12)

    def test_mutation_noop_caught(self):
        base = b3.toy_base_target()
        st = b3.scale_short_targets({b3.TOY_DATES[0]: base},
                                    pd.Series([0.6], index=[b3.TOY_DATES[0]]))[b3.TOY_DATES[0]]
        self.assertFalse(st.sort_index().equals(base.sort_index()))


class TestCoreGrossToy(unittest.TestCase):
    def test_hand_gross_base_and_short(self):
        hg = b3.toy_hand_core_gross()
        base = b3.toy_raw_core_book()
        short = b3.toy_short_core_book(0.6)
        t1, t2 = b3.TOY_DATES[0], b3.TOY_DATES[1]
        self.assertAlmostEqual(base[t1].gross, hg["base_t1"], places=12)
        self.assertAlmostEqual(base[t2].gross, hg["base_t2"], places=12)
        self.assertAlmostEqual(short[t1].gross, hg["short06_t1"], places=12)
        self.assertAlmostEqual(short[t2].gross, hg["short06_t2"], places=12)

    def test_crash_month_mitigation(self):
        """崩溃反弹月 t2：降空腿后损失更小（连续控制缓解，非二元清仓）。"""
        base = b3.toy_raw_core_book()
        short = b3.toy_short_core_book(0.6)
        t2 = b3.TOY_DATES[1]
        self.assertGreater(short[t2].gross, base[t2].gross)
        self.assertLess(short[t2].gross, 0.0)   # 仍亏损（温和减仓，非清仓翻转）

    def test_book_from_targets_per_month(self):
        """逐月缩放：t1中性(s=1)=base，t2崩溃(s=0.5)缓解。"""
        sig = b3.toy_signals_frame()
        s_trend = b3.crash_scale(b3.dev_trend(sig))
        tgts = b3.scale_short_targets({t: b3.toy_base_target() for t in b3.TOY_DATES}, s_trend)
        bk = b3.toy_core_book_from_targets(tgts)
        base = b3.toy_raw_core_book()
        self.assertAlmostEqual(bk[b3.TOY_DATES[0]].gross, base[b3.TOY_DATES[0]].gross, places=12)
        self.assertGreater(bk[b3.TOY_DATES[1]].gross, base[b3.TOY_DATES[1]].gross)


class TestRiskControl(unittest.TestCase):
    def test_realized_vol_closed_form(self):
        daily, sigma_hand = b3.toy_daily_vol()
        sigma = b3.realized_vol_past(daily, [daily.index[-1]], window=126)
        self.assertAlmostEqual(float(sigma.iloc[0]), sigma_hand, places=12)

    def test_realized_vol_min_obs(self):
        daily, _ = b3.toy_daily_vol()
        short = daily.iloc[:59]
        sigma = b3.realized_vol_past(short, [short.index[-1]], window=126)
        self.assertTrue(np.isnan(sigma.iloc[0]))

    def test_realized_vol_past_only(self):
        daily, _ = b3.toy_daily_vol()
        t = daily.index[100]
        s1 = b3.realized_vol_past(daily, [t], window=126)
        ext = pd.concat([daily, pd.Series([5.0, -5.0], index=pd.bdate_range(
            daily.index[-1] + pd.Timedelta(days=1), periods=2))])
        s2 = b3.realized_vol_past(ext, [t], window=126)
        self.assertAlmostEqual(float(s1.iloc[0]), float(s2.iloc[0]), places=12)

    def test_leverage_formula_cap_nan(self):
        sigma = pd.Series([0.10, 0.001, np.nan])
        lev = b3.leverage_from_sigma(sigma)
        self.assertAlmostEqual(float(lev.iloc[0]), 1.2, places=12)
        self.assertAlmostEqual(float(lev.iloc[1]), b3.VOL_CAP, places=12)
        self.assertAlmostEqual(float(lev.iloc[2]), 1.0, places=12)

    def test_scaled_core_hand(self):
        sc = b3.toy_scaled_core_hand()
        scaled = scaled_core(sc["book"], sc["lev"], sc["beta"], sc["market"], sc["carry"])
        m = scaled[sc["t"]]
        self.assertAlmostEqual(m.gross, 0.0192, places=12)
        self.assertAlmostEqual(m.overnight_carry, 0.00024, places=12)
        self.assertAlmostEqual(float(m.target[b3.FUTURE_KEY]), -0.48, places=12)


class TestExecutionTiming(unittest.TestCase):
    def test_next_close_first_earn_t_plus_2(self):
        days = pd.bdate_range("2015-01-01", "2015-03-31")
        cols = pd.Index(b3.TOY_NAMES)
        close = pd.DataFrame(100.0, index=days, columns=cols)
        ret = pd.DataFrame(0.0, index=days, columns=cols)
        me = freq_dates(days, "M")
        t_form = me[0]
        i0 = days.get_loc(t_form)
        ret.iloc[i0 + 2, ret.columns.get_loc("a")] = 0.01
        d = SimpleNamespace(close=close, ret=ret)
        tgt = b3.toy_base_target()
        empty = pd.Series(dtype=float)
        book = target_book(d, lambda t, i: tgt if t == t_form else empty, me, 0.0,
                           execution_prices=close, execution_clock="next_close")
        self.assertAlmostEqual(book[t_form].gross, 0.5 * 0.01, places=12)

    def test_same_day_execution_mutation_caught(self):
        days = pd.bdate_range("2015-01-01", "2015-03-31")
        cols = pd.Index(b3.TOY_NAMES)
        close = pd.DataFrame(100.0, index=days, columns=cols)
        ret = pd.DataFrame(0.0, index=days, columns=cols)
        me = freq_dates(days, "M")
        t_form = me[0]
        i0 = days.get_loc(t_form)
        ret.iloc[i0 + 1, ret.columns.get_loc("a")] = 0.01   # 错误时点（同日成交）
        d = SimpleNamespace(close=close, ret=ret)
        tgt = b3.toy_base_target()
        empty = pd.Series(dtype=float)
        book = target_book(d, lambda t, i: tgt if t == t_form else empty, me, 0.0,
                           execution_prices=close, execution_clock="next_close")
        self.assertAlmostEqual(book[t_form].gross, 0.0, places=12)


class TestRfCaliber(unittest.TestCase):
    def _hold(self):
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=b3.TOY_DATES)
        hold = {"core": b3.toy_raw_core_book(), "B": b3.toy_other_book()}
        return hold, W

    def test_realized_month_matching(self):
        hold, W = self._hold()
        port = combined_net(hold, W, cost=b3.COST)
        monthly = p01.align_realized(port, b3.toy_rf_m())
        np.testing.assert_allclose(monthly["rf"].values, [0.002, 0.003, 0.004], atol=0, rtol=0)
        self.assertEqual(list(monthly["realized_month"].dt.strftime("%Y-%m")),
                         ["2015-02", "2015-03", "2015-04"])

    def test_pure_pnl_diagnostic_no_standard_label(self):
        hold, W = self._hold()
        port = combined_net(hold, W, cost=b3.COST)
        met, monthly = b3.series_metrics(port, b3.toy_rf_m(), window=(None, None))
        self.assertNotIn("sharpe_rf_excess_STANDARD", met)
        self.assertNotIn("rf_cagr", met)
        hand_pure = float(np.sqrt(12) * monthly["port_net"].mean()
                          / monthly["port_net"].std(ddof=1))
        self.assertAlmostEqual(met["sharpe_pure_pnl_DIAGNOSTIC"], hand_pure, places=12)

    def test_capitalization_not_mechanical_rf_subtraction(self):
        """正式资本化Sharpe(total_net−rf)手算 ddof=1，且 ≠ 纯P&L机械减rf（错误口径必抓）。"""
        hold, W = self._hold()
        port = combined_net(hold, W, cost=b3.COST)
        _, monthly = b3.series_metrics(port, b3.toy_rf_m(), window=(None, None))
        exp = p03.exposure_from_books(hold, W, cost=b3.COST)
        led, _ = p03.build_ledger(exp, b3.toy_rf_m(),
                                  p03.CapitalConfig(margin_violation_policy="warn"))
        met_cap, _ = b3.capital_metrics(led, window=(None, None))
        e_cap = (led["total_net"] - led["rf"]).values
        hand_cap = float(np.sqrt(12) * e_cap.mean() / np.std(e_cap, ddof=1))
        self.assertAlmostEqual(met_cap["sharpe_rf_excess_STANDARD"], hand_cap, places=12)
        e_wrong = monthly["port_net"].values - monthly["rf"].values
        wrong = float(np.sqrt(12) * e_wrong.mean() / np.std(e_wrong, ddof=1))
        self.assertGreater(abs(hand_cap - wrong), 1e-9)   # 资本化 ≠ 机械减rf

    def test_cvar_hand(self):
        r = pd.Series([-0.08, -0.05, -0.02, 0.01, 0.02, 0.01, 0.03, 0.02, 0.01, 0.0])
        self.assertAlmostEqual(p01.cvar(r, 0.05), -0.08, places=12)
        self.assertAlmostEqual(p01.cvar(r, 0.01), -0.08, places=12)

    def test_window_mask_december_boundary(self):
        idx = pd.period_range("2025-11", periods=2, freq="M").to_timestamp(how="end")
        monthly = pd.DataFrame({"realized_month": idx, "port_net": [0.01, 0.02]})
        m = b3.window_mask(monthly, "2015-02-01", "2025-12-31")
        self.assertTrue(bool(m.all()))


class TestCrashWindows(unittest.TestCase):
    def test_rebound_2009_worst_cvar(self):
        cm = b3.toy_crash_monthly()
        cs = b3.crash_window_stats(cm)
        self.assertEqual(cs["worst_2009"], -0.08)
        self.assertEqual(cs["cvar95_2009"], -0.08)
        self.assertEqual(cs["cvar99_2009"], -0.08)
        self.assertEqual(cs["n_2009"], 5)   # 实现 2009-03..07
        self.assertAlmostEqual(cs["mean_2009"], (-0.08 - 0.05 + 0.01 + 0.02 + 0.01) / 5)

    def test_uncovered_window_nan(self):
        cm = b3.toy_crash_monthly()
        cs = b3.crash_window_stats(cm)
        self.assertEqual(cs["n_2020"], 0)
        self.assertTrue(np.isnan(cs["worst_2020"]))
        self.assertTrue(np.isnan(cs["cvar95_2020"]))
        self.assertTrue(np.isnan(cs["cvar99_2020"]))

    def test_window_excludes_pre_rebound(self):
        cm = b3.toy_crash_monthly()
        sub = cm.loc[b3.window_mask(cm, *b3.CRASH_WINDOWS["rebound_2009"])]
        self.assertNotIn(pd.Timestamp("2009-02-28"), set(sub["realized_month"].dt.normalize()))


class TestFivelegToy(unittest.TestCase):
    def test_combined_net_hand_t1(self):
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=b3.TOY_DATES)
        hold = {"core": b3.toy_raw_core_book(), "B": b3.toy_other_book()}
        port = combined_net(hold, W, cost=b3.COST)
        # gross=.5·.07+.5·.01=.04；vol=.5·2+.5·1=1.5；net=.04−.0015=.0385
        self.assertAlmostEqual(float(port.loc[b3.TOY_DATES[0]]), 0.0385, places=12)

    def test_exposure_extraction_LSF(self):
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=b3.TOY_DATES)
        hold = {"core": b3.toy_raw_core_book(), "B": b3.toy_other_book()}
        exp = p03.exposure_from_books(hold, W, cost=b3.COST)
        t1 = b3.TOY_DATES[0]
        self.assertAlmostEqual(float(exp.loc[t1, "long_notional"]), 1.0, places=12)
        self.assertAlmostEqual(float(exp.loc[t1, "short_notional"]), 0.5, places=12)
        self.assertAlmostEqual(float(exp.loc[t1, "futures_notional"]), 0.0, places=12)

    def test_exposure_futures_from_scaled_core(self):
        sc = b3.toy_scaled_core_hand()
        scaled = scaled_core(sc["book"], sc["lev"], sc["beta"], sc["market"], sc["carry"])
        W = pd.DataFrame({"core": 1.0}, index=[sc["t"]])
        exp = p03.exposure_from_books({"core": scaled}, W, cost=b3.COST)
        self.assertAlmostEqual(float(exp.loc[sc["t"], "long_notional"]), 0.6, places=12)
        self.assertAlmostEqual(float(exp.loc[sc["t"], "short_notional"]), 0.6, places=12)
        self.assertAlmostEqual(float(exp.loc[sc["t"], "futures_notional"]), 0.48, places=12)

    def test_whole_overlay_scales_exposure(self):
        """whole-core 叠加后敞口 L/S/F 同比例缩放（p03 资本账本反映缩放名义）。"""
        sc = b3.toy_scaled_core_hand()
        base = scaled_core(sc["book"], sc["lev"], sc["beta"], sc["market"], sc["carry"])
        out = b3.scale_book_whole(base, pd.Series([0.5], index=[sc["t"]]))
        W = pd.DataFrame({"core": 1.0}, index=[sc["t"]])
        exp = p03.exposure_from_books({"core": out}, W, cost=b3.COST)
        self.assertAlmostEqual(float(exp.loc[sc["t"], "long_notional"]), 0.3, places=12)
        self.assertAlmostEqual(float(exp.loc[sc["t"], "short_notional"]), 0.3, places=12)
        self.assertAlmostEqual(float(exp.loc[sc["t"], "futures_notional"]), 0.24, places=12)

    def test_short_scale_reduces_short_notional(self):
        """空腿缩放后 p03 敞口：空头名义降，多头不变（净多上升）。"""
        W = pd.DataFrame({"core": 1.0}, index=b3.TOY_DATES)
        base_exp = p03.exposure_from_books({"core": b3.toy_raw_core_book()}, W, cost=b3.COST)
        short_exp = p03.exposure_from_books({"core": b3.toy_short_core_book(0.6)}, W, cost=b3.COST)
        t1 = b3.TOY_DATES[0]
        self.assertAlmostEqual(float(base_exp.loc[t1, "short_notional"]), 1.0, places=12)
        self.assertAlmostEqual(float(short_exp.loc[t1, "short_notional"]), 0.6, places=12)
        self.assertAlmostEqual(float(short_exp.loc[t1, "long_notional"]), 1.0, places=12)
        net = float(short_exp.loc[t1, "long_notional"]) - float(short_exp.loc[t1, "short_notional"])
        self.assertAlmostEqual(net, 0.4, places=12)   # 净多=1−s

    def test_capital_ledger_identity_and_rf(self):
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=b3.TOY_DATES)
        hold = {"core": b3.toy_raw_core_book(), "B": b3.toy_other_book()}
        exp = p03.exposure_from_books(hold, W, cost=b3.COST)
        cfg = p03.CapitalConfig(margin_violation_policy="warn")
        led, recon = p03.build_ledger(exp, b3.toy_rf_m(), cfg)
        t1 = b3.TOY_DATES[0]
        self.assertAlmostEqual(float(led.loc[t1, "rf"]), 0.002, places=12)
        comps = (led.loc[t1, "cash_interest"] + led.loc[t1, "proceeds_interest"]
                 + led.loc[t1, "short_margin_interest"] + led.loc[t1, "futures_margin_interest"]
                 - led.loc[t1, "financing_cost"] - led.loc[t1, "violation_spread_cost"]
                 - led.loc[t1, "borrow_fee"] - led.loc[t1, "unborrowable_cost"]
                 - led.loc[t1, "futures_basis_roll_cost"])
        self.assertAlmostEqual(float(led.loc[t1, "total_net"]),
                               float(led.loc[t1, "ls_net"]) + comps, places=12)
        self.assertLess(recon["max_resid_identity"], 1e-10)
        self.assertLess(recon["max_resid_equity"], 1e-10)

    def test_freeze_weights_differ_from_reestimate(self):
        hold = {"core": b3.toy_short_core_book(0.6), "B": b3.toy_other_book()}
        W1 = pd.DataFrame({"core": 0.5, "B": 0.5}, index=b3.TOY_DATES)
        W2 = pd.DataFrame({"core": 0.7, "B": 0.3}, index=b3.TOY_DATES)
        p1 = combined_net(hold, W1, cost=b3.COST)
        p2 = combined_net(hold, W2, cost=b3.COST)
        self.assertFalse(np.allclose(p1.values, p2.values))


class TestSafeLedger(unittest.TestCase):
    """PB raise 违规月 → 该变体判无效（graceful），不中止整个实验；非保证金错误照常 raise。"""

    def test_valid_ok(self):
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=b3.TOY_DATES)
        hold = {"core": b3.toy_raw_core_book(), "B": b3.toy_other_book()}
        exp = p03.exposure_from_books(hold, W, cost=b3.COST)
        cfg = p03.CapitalConfig(margin_long=0.15, margin_short=0.15,
                                margin_violation_policy="raise")
        led, recon, ok = b3.safe_build_ledger(exp, b3.toy_rf_m(), cfg)
        self.assertTrue(ok)
        self.assertIsNotNone(led)
        self.assertLess(recon["max_resid_identity"], 1e-10)

    def test_pb_violation_graceful_invalid(self):
        """L=S=5 → PB(0.15/0.15) need 4.75 > cap 4.25 → 违规；ok=False 不 raise。"""
        exp = pd.DataFrame({"ls_net": [0.01], "long_notional": [5.0],
                            "short_notional": [5.0], "futures_notional": [0.0]},
                           index=pd.to_datetime(["2015-01-31"]))
        cfg = p03.CapitalConfig(margin_long=0.15, margin_short=0.15,
                                margin_violation_policy="raise")
        led, recon, ok = b3.safe_build_ledger(exp, b3.toy_rf_m(), cfg)
        self.assertFalse(ok)
        self.assertIsNone(led)
        self.assertIsNone(recon)

    def test_non_margin_error_reraises(self):
        """rf 覆盖缺失（非保证金错误）必须照常 raise，不得静默吞掉正确性问题。"""
        exp = pd.DataFrame({"ls_net": [0.01], "long_notional": [0.5],
                            "short_notional": [0.5], "futures_notional": [0.0]},
                           index=pd.to_datetime(["2015-01-31"]))
        rf_missing = pd.Series([0.001], index=pd.period_range("2015-01", periods=1, freq="M"))
        cfg = p03.CapitalConfig(margin_violation_policy="warn")
        with self.assertRaises(ValueError):
            b3.safe_build_ledger(exp, rf_missing, cfg)

    def test_invalid_capital_rows_structure(self):
        vrow, crow, nan_met = b3.invalid_capital_rows("vol_whole", "PB")
        self.assertEqual(vrow["caliber"], "total_capital_INVALID_margin")
        self.assertEqual(vrow["n_margin_violations"], -1)
        self.assertTrue(np.isnan(vrow["sharpe_rf_excess_STANDARD"]))
        self.assertEqual(crow["n_2009"], 0)
        self.assertTrue(np.isnan(crow["worst_2009"]))
        self.assertTrue(all(np.isnan(nan_met[k]) for k in b3.METRIC_KEYS))


class TestCrosscheckReplica(unittest.TestCase):
    def test_index_mismatch_raises(self):
        a = pd.Series([1.0], index=pd.to_datetime(["2015-01-31"]))
        b = pd.Series([1.0], index=pd.to_datetime(["2015-02-28"]))
        with self.assertRaises(RuntimeError):
            b3.crosscheck_replica(a, b, 1e-10, "x")

    def test_nan_position_mismatch_raises(self):
        idx = pd.to_datetime(["2015-01-31", "2015-02-28"])
        a = pd.Series([1.0, np.nan], index=idx)
        b = pd.Series([np.nan, 1.0], index=idx)
        with self.assertRaises(RuntimeError):
            b3.crosscheck_replica(a, b, 1e-10, "x")

    def test_all_nan_raises(self):
        idx = pd.to_datetime(["2015-01-31"])
        a = pd.Series([np.nan], index=idx)
        with self.assertRaises(RuntimeError):
            b3.crosscheck_replica(a, a, 1e-10, "x")

    def test_value_diff_raises(self):
        idx = pd.to_datetime(["2015-01-31"])
        a = pd.Series([1.0], index=idx)
        b = pd.Series([1.0 + 1e-6], index=idx)
        with self.assertRaises(RuntimeError):
            b3.crosscheck_replica(a, b, 1e-10, "x")

    def test_pass(self):
        idx = pd.to_datetime(["2015-01-31", "2015-02-28"])
        a = pd.Series([1.0, np.nan], index=idx)
        b = pd.Series([1.0, np.nan], index=idx)
        self.assertLess(b3.crosscheck_replica(a, b, 1e-10, "x"), 1e-10)


if __name__ == "__main__":
    unittest.main(verbosity=2)