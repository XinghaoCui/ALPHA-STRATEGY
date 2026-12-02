# -*- coding: utf-8 -*-
"""B4 盈利质量×动量核心增强 合成玩具单元测试（不加载 CRSP，不启动全量回测）。

运行：py -3.14 -B results/fiveleg_improvement_20261201/test_b4.py
覆盖（预注册§6最低闸门 + 任务指定）：
  1. 手算质量过滤空头（short_filter）/质量增强多头（long_boost）/
     cfo_at×动量二维排序（cfo_double_sort）/不对称（asymmetric，含少名数与零存活回退）；
  2. base 变体与生产 fiveleg_variant_utils.decile_target 逐位一致（60股合成）；
  3. PIT：改未来质量/composite 不变过去目标；质量 as-of（生产 merge_comp_crsp，
     合成 link：avail 边界当日可见/前一日不可见/stale>549日 NaN/年报+6mo）；
  4. 总风险可比：每侧名义$1（含少名数）；σ̂ 封闭形式/min_obs；lev=min(0.12/σ̂,1.5)/
     NaN→1；scaled_core 杠杆+期货对冲手算（gross/carry/target）；
  5. 成交时点：形成收盘信号 → 次一交易日收盘成交（首收益形成日+2，同日成交必抓）；
  6. rf 超额口径：实现月(label+1)匹配/标准夏普 ddof=1 手算/CVaR 手算/窗掩码 December 边界；
  7. 崩溃窗：2009 反弹窗最差月/CVaR95；无覆盖窗 → NaN；
  8. 五腿玩具：combined_net 手算 + p03 敞口 L/S/F 提取 + 总资本账本恒等式/rf 实现月；
  9. 变异防护：过滤必须改变 base（no-op 必抓）；缺失质量=保留（过滤）/排最后（二维）/
     不满足掩码（不对称）；未知变体/缺质量输入报错。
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
from holdings_ledger import (  # noqa: E402
    Month, combined_net, freq_dates, scaled_core, target_book,
)
from fiveleg_variant_utils import decile_target as prod_decile_target  # noqa: E402
import p01_baseline as p01  # noqa: E402
import p03_capital_ledger as p03  # noqa: E402


def _panel():
    return b4.toy_quality_panel()


def _t1_targets(panel=None):
    panel = _panel() if panel is None else panel
    t1 = b4.TOY_DATES[0]
    elig = pd.Series(True, index=b4.TOY_NAMES)
    q, Q = b4.quality_percentiles(panel["cfo_at"].loc[t1], panel["gp"].loc[t1],
                                  panel["accr_bs"].loc[t1], elig)
    out = {}
    for v in b4.VARIANTS:
        tgt, info = b4.quality_variant_target(panel["composite"].loc[t1], elig,
                                              b4.TOY_NAMES, v, 2, 2,
                                              q_pct=q, Q=Q, h52=panel["h52"].loc[t1])
        out[v] = (tgt, info)
    return out


class TestQualityPercentiles(unittest.TestCase):
    def test_hand_percentiles(self):
        panel = _panel()
        t1 = b4.TOY_DATES[0]
        elig = pd.Series(True, index=b4.TOY_NAMES)
        q, Q = b4.quality_percentiles(panel["cfo_at"].loc[t1], panel["gp"].loc[t1],
                                      panel["accr_bs"].loc[t1], elig)
        # cfo 升序 f,b,h,d,e,g,c,a → rank/8
        self.assertAlmostEqual(q["cfo"]["f"], 1 / 8)
        self.assertAlmostEqual(q["cfo"]["a"], 1.0)
        self.assertAlmostEqual(q["accr"]["h"], 1.0)
        self.assertAlmostEqual(q["gp"]["g"], 1 / 8)
        # Q 手算：a=(1+1+.75)/3, h=(.375+.5+0)/3
        self.assertAlmostEqual(Q["a"], 2.75 / 3)
        self.assertAlmostEqual(Q["h"], 0.875 / 3)
        self.assertAlmostEqual(Q["b"], 0.5)

    def test_Q_requires_all_three(self):
        panel = _panel()
        t1 = b4.TOY_DATES[0]
        cfo = panel["cfo_at"].loc[t1].copy()
        cfo["a"] = np.nan
        elig = pd.Series(True, index=b4.TOY_NAMES)
        q, Q = b4.quality_percentiles(cfo, panel["gp"].loc[t1],
                                      panel["accr_bs"].loc[t1], elig)
        self.assertTrue(np.isnan(Q["a"]))
        self.assertTrue(np.isnan(q["cfo"]["a"]))
        # 缺失剔除后分位在剩余 7 股内重排：b 的 q_cfo=2/7（原 2/8），
        # Q_b=(2/7 + 7/8 + (1-5/8))/3（截面 rank 只数可得股，正确行为）。
        self.assertAlmostEqual(Q["b"], (2 / 7 + 7 / 8 + 3 / 8) / 3)

    def test_universe_mask(self):
        panel = _panel()
        t1 = b4.TOY_DATES[0]
        elig = pd.Series(True, index=b4.TOY_NAMES)
        elig["h"] = False
        q, Q = b4.quality_percentiles(panel["cfo_at"].loc[t1], panel["gp"].loc[t1],
                                      panel["accr_bs"].loc[t1], elig)
        self.assertTrue(np.isnan(q["cfo"]["h"]))
        self.assertTrue(np.isnan(Q["h"]))
        # 7 股内 a 仍是 cfo 最大 → 1.0
        self.assertAlmostEqual(q["cfo"]["a"], 1.0)


class TestVariantTargetsHand(unittest.TestCase):
    def test_all_variants_hand_computed(self):
        hand = b4.toy_hand_targets()
        got = _t1_targets()
        for v in b4.VARIANTS:
            hl, hs = hand[v]
            expect = pd.Series({**hl, **hs}).sort_index()
            pd.testing.assert_series_equal(got[v][0].sort_index(), expect,
                                           check_names=False, atol=1e-12)

    def test_short_filter_removes_junk(self):
        """手算：坏空头={f,h,b}；空从最差 h(坏)→g→f(坏)→e ⇒ {g,e}。"""
        tgt, _ = _t1_targets()["short_filter"]
        self.assertEqual(set(tgt[tgt < 0].index), {"g", "e"})
        self.assertEqual(set(tgt[tgt > 0].index), {"a", "b"})   # 多头不动

    def test_long_boost_only_long_side(self):
        tgt, _ = _t1_targets()["long_boost"]
        self.assertEqual(set(tgt[tgt > 0].index), {"a", "c"})
        self.assertEqual(set(tgt[tgt < 0].index), {"g", "h"})   # 空头不动

    def test_double_sort_pool_and_order(self):
        """多池{a,b,c,d}按cfo降序取{a,c}；空池{h,g,f,e}按cfo升序取{f,h}。"""
        tgt, _ = _t1_targets()["cfo_double_sort"]
        self.assertEqual(set(tgt[tgt > 0].index), {"a", "c"})
        self.assertEqual(set(tgt[tgt < 0].index), {"f", "h"})

    def test_asymmetric_fewer_names_and_weights(self):
        """多仅 a 存活 → 1 股权重 1.0；空{h,f} 各 -0.5。"""
        tgt, info = _t1_targets()["asymmetric"]
        self.assertEqual(set(tgt[tgt > 0].index), {"a"})
        self.assertAlmostEqual(tgt["a"], 1.0)
        self.assertEqual(set(tgt[tgt < 0].index), {"h", "f"})
        self.assertEqual(info["n_long"], 1)
        self.assertFalse(info["long_fallback"])

    def test_asymmetric_zero_survivor_fallback(self):
        """把 h52 全压到 0.1 → 多头零存活 → 回退 base 端并计数。"""
        panel = _panel()
        panel["h52"] = panel["h52"] * 0.0 + 0.1
        got = _t1_targets(panel)
        tgt, info = got["asymmetric"]
        self.assertTrue(info["long_fallback"])
        self.assertEqual(set(tgt[tgt > 0].index), {"a", "b"})
        # 空头掩码 Q<=.3 & h52<=.5 仍命中 h,f
        self.assertEqual(set(tgt[tgt < 0].index), {"h", "f"})

    def test_side_notionals_one_dollar(self):
        for v, (tgt, _) in _t1_targets().items():
            self.assertAlmostEqual(tgt[tgt > 0].sum(), 1.0, places=12, msg=v)
            self.assertAlmostEqual(tgt[tgt < 0].sum(), -1.0, places=12, msg=v)

    def test_mutation_filter_not_noop(self):
        """变异防护：short_filter/long_boost 必须 != base（no-op bug 必抓）。"""
        got = _t1_targets()
        base = got["base"][0].sort_index()
        for v in ("short_filter", "long_boost", "cfo_double_sort", "asymmetric"):
            self.assertFalse(base.equals(got[v][0].sort_index()), v)

    def test_base_matches_production_decile(self):
        """60 股合成：base 变体（n=6/6）与生产 decile_target 逐位一致。"""
        rng = np.random.default_rng(7)
        cols = pd.Index([f"s{i}" for i in range(60)])
        sig = pd.Series(rng.normal(size=60), index=cols)
        elig = pd.Series(True, index=cols)
        prod = prod_decile_target(sig, elig, cols, weighting="equal")
        n_long = int((prod > 0).sum())
        n_short = int((prod < 0).sum())
        mine, _ = b4.quality_variant_target(sig, elig, cols, "base", n_long, n_short)
        pd.testing.assert_series_equal(mine.sort_index(), prod.sort_index(),
                                       check_names=False)

    def test_missing_quality_kept_in_filters(self):
        """h 的 cfo/accr 全缺失 → short_filter 不剔除 h（缺失=保留）。"""
        panel = _panel()
        t1 = b4.TOY_DATES[0]
        panel["cfo_at"].loc[t1, "h"] = np.nan
        panel["accr_bs"].loc[t1, "h"] = np.nan
        elig = pd.Series(True, index=b4.TOY_NAMES)
        q, Q = b4.quality_percentiles(panel["cfo_at"].loc[t1], panel["gp"].loc[t1],
                                      panel["accr_bs"].loc[t1], elig)
        tgt, _ = b4.quality_variant_target(panel["composite"].loc[t1], elig,
                                           b4.TOY_NAMES, "short_filter", 2, 2,
                                           q_pct=q, Q=Q, h52=panel["h52"].loc[t1])
        self.assertIn("h", set(tgt[tgt < 0].index))

    def test_double_sort_missing_cfo_ranked_last(self):
        """a 的 cfo 缺失 → 多池内 a 排最后，取 {c,d}（确定性顺延）。"""
        panel = _panel()
        t1 = b4.TOY_DATES[0]
        panel["cfo_at"].loc[t1, "a"] = np.nan
        elig = pd.Series(True, index=b4.TOY_NAMES)
        q, Q = b4.quality_percentiles(panel["cfo_at"].loc[t1], panel["gp"].loc[t1],
                                      panel["accr_bs"].loc[t1], elig)
        tgt, _ = b4.quality_variant_target(panel["composite"].loc[t1], elig,
                                           b4.TOY_NAMES, "cfo_double_sort", 2, 2,
                                           q_pct=q, Q=Q, h52=panel["h52"].loc[t1])
        self.assertEqual(set(tgt[tgt > 0].index), {"c", "d"})

    def test_unknown_variant_raises(self):
        elig = pd.Series(True, index=b4.TOY_NAMES)
        sig = _panel()["composite"].loc[b4.TOY_DATES[0]]
        with self.assertRaises(ValueError):
            b4.quality_variant_target(sig, elig, b4.TOY_NAMES, "bogus", 2, 2)

    def test_missing_quality_input_raises(self):
        elig = pd.Series(True, index=b4.TOY_NAMES)
        sig = _panel()["composite"].loc[b4.TOY_DATES[0]]
        with self.assertRaises(ValueError):
            b4.quality_variant_target(sig, elig, b4.TOY_NAMES, "short_filter", 2, 2)
        with self.assertRaises(ValueError):
            b4.quality_variant_target(sig, elig, b4.TOY_NAMES, "asymmetric", 2, 2,
                                      q_pct={"cfo": pd.Series(dtype=float)})

    def test_insufficient_names_empty(self):
        elig = pd.Series(True, index=b4.TOY_NAMES[:3])
        sig = _panel()["composite"].loc[b4.TOY_DATES[0]]
        tgt, info = b4.quality_variant_target(sig, elig, b4.TOY_NAMES, "base", 2, 2)
        self.assertTrue(tgt.empty)
        self.assertEqual(info["n_long"], 0)


class TestPIT(unittest.TestCase):
    def test_future_quality_perturbation_past_invariant(self):
        panel = _panel()
        t1, t2 = b4.TOY_DATES[0], b4.TOY_DATES[1]
        before = _t1_targets(panel)
        panel["cfo_at"].loc[t2] = -panel["cfo_at"].loc[t2]
        panel["gp"].loc[t2] = 0.0
        panel["accr_bs"].loc[t2] = 99.0
        panel["composite"].loc[t2] = panel["composite"].loc[t2].iloc[::-1].values
        after = _t1_targets(panel)
        for v in b4.VARIANTS:
            pd.testing.assert_series_equal(before[v][0], after[v][0])

    def test_quality_asof_boundary(self):
        """生产 merge_comp_crsp（合成 link）：avail=datadate+6mo，当日可见/前日不可见。"""
        from data_loader import merge_comp_crsp
        comp = pd.DataFrame({"gvkey": ["001001"],
                             "datadate": pd.to_datetime(["2014-12-31"]),
                             "oancf": [100.0], "at": [1000.0]})
        link = pd.DataFrame({"gvkey": ["001001"], "permno": [10001],
                             "linkdt": pd.to_datetime(["2010-01-01"]),
                             "linkenddt": pd.to_datetime(["2020-12-31"])})
        me = pd.DataFrame({"permno": [10001] * 3,
                           "date": pd.to_datetime(["2015-06-29", "2015-06-30",
                                                   "2015-07-31"]),
                           "ME": [500.0] * 3})
        m = merge_comp_crsp(comp, me, freq="a", link=link).set_index("date")["oancf"]
        self.assertTrue(np.isnan(m.loc[pd.Timestamp("2015-06-29")]))
        self.assertEqual(m.loc[pd.Timestamp("2015-06-30")], 100.0)
        self.assertEqual(m.loc[pd.Timestamp("2015-07-31")], 100.0)

    def test_quality_stale_nan(self):
        from data_loader import merge_comp_crsp
        comp = pd.DataFrame({"gvkey": ["001002"],
                             "datadate": pd.to_datetime(["2013-06-30"]),
                             "oancf": [50.0], "at": [500.0]})
        link = pd.DataFrame({"gvkey": ["001002"], "permno": [10002],
                             "linkdt": pd.to_datetime(["2010-01-01"]),
                             "linkenddt": pd.to_datetime(["2020-12-31"])})
        me = pd.DataFrame({"permno": [10002],
                           "date": pd.to_datetime(["2015-07-31"]), "ME": [500.0]})
        m = merge_comp_crsp(comp, me, freq="a", link=link)
        self.assertTrue(np.isnan(m["oancf"].iloc[0]))   # age>549日 → stale NaN

    def test_add_avail_annual_lag(self):
        from data_loader import add_avail
        comp = pd.DataFrame({"gvkey": ["001001"],
                             "datadate": pd.to_datetime(["2014-12-31"])})
        av = add_avail(comp, "a")
        self.assertEqual(av["avail"].iloc[0], pd.Timestamp("2015-06-30"))

    def test_future_return_perturbation_past_book_invariant(self):
        """玩具账本：改末月收益不变过去逐月 net（carry 归下月，过去行封闭）。"""
        books = b4.toy_core_books()
        W = pd.DataFrame({"core": 1.0}, index=b4.TOY_DATES)
        nat_before = b4.leg_natural(books["base"], cost=0.0)["net"]
        t3 = b4.TOY_DATES[-1]
        m = books["base"][t3]
        books["base"][t3] = Month(m.gross + 0.5, m.target, m.end_value * 2,
                                  m.internal_cost, m.internal_turnover,
                                  m.overnight_carry, m.execution_clock)
        nat_after = b4.leg_natural(books["base"], cost=0.0)["net"]
        pd.testing.assert_series_equal(nat_before.iloc[:-1], nat_after.iloc[:-1])


class TestRiskControl(unittest.TestCase):
    def test_realized_vol_closed_form(self):
        daily, sigma_hand = b4.toy_daily_vol()
        sigma = b4.realized_vol_past(daily, [daily.index[-1]], window=126)
        self.assertAlmostEqual(float(sigma.iloc[0]), sigma_hand, places=12)

    def test_realized_vol_min_obs(self):
        daily, _ = b4.toy_daily_vol()
        short = daily.iloc[:59]
        sigma = b4.realized_vol_past(short, [short.index[-1]], window=126)
        self.assertTrue(np.isnan(sigma.iloc[0]))

    def test_realized_vol_past_only(self):
        """σ̂ 只用 ≤t：追加未来极端日不改过去 σ̂。"""
        daily, _ = b4.toy_daily_vol()
        t = daily.index[100]
        s1 = b4.realized_vol_past(daily, [t], window=126)
        extended = pd.concat([daily, pd.Series([5.0, -5.0],
                                               index=pd.bdate_range(daily.index[-1] + pd.Timedelta(days=1), periods=2))])
        s2 = b4.realized_vol_past(extended, [t], window=126)
        self.assertAlmostEqual(float(s1.iloc[0]), float(s2.iloc[0]), places=12)

    def test_leverage_formula_cap_and_nan(self):
        sigma = pd.Series([0.10, 0.001, np.nan])
        lev = b4.leverage_from_sigma(sigma)
        self.assertAlmostEqual(lev.iloc[0], 1.2)          # 0.12/0.10
        self.assertAlmostEqual(lev.iloc[1], b4.VOL_CAP)   # cap 1.5
        self.assertAlmostEqual(lev.iloc[2], 1.0)          # 热身 NaN → 1

    def test_scaled_core_hand(self):
        sc = b4.toy_scaled_core_hand()
        scaled = scaled_core(sc["book"], sc["lev"], sc["beta"], sc["market"], sc["carry"])
        m = scaled[sc["t"]]
        self.assertAlmostEqual(m.gross, 0.0192, places=12)
        self.assertAlmostEqual(m.overnight_carry, 0.00024, places=12)
        self.assertAlmostEqual(float(m.target["a"]), 0.6, places=12)
        self.assertAlmostEqual(float(m.target["b"]), -0.6, places=12)
        self.assertAlmostEqual(float(m.target[b4.FUTURE_KEY]), -0.48, places=12)
        # 对冲后 β 敞口：股票端 lev·(多-空)=0（美元中性），期货 -lev·β。
        self.assertAlmostEqual(float(m.target.drop(b4.FUTURE_KEY).sum()), 0.0, places=12)

    def test_variant_notional_matches_base(self):
        """总风险可比第一层：各变体每侧名义与 base 相同（$1），只换名。"""
        got = _t1_targets()
        for v in b4.VARIANTS:
            tgt = got[v][0]
            self.assertAlmostEqual(tgt[tgt > 0].sum(), 1.0, places=12)
            self.assertAlmostEqual(-tgt[tgt < 0].sum(), 1.0, places=12)
            self.assertAlmostEqual(tgt.abs().sum(), 2.0, places=12)


class TestExecutionTiming(unittest.TestCase):
    def test_next_close_first_earn_t_plus_2(self):
        """形成收盘信号 → 次一交易日收盘成交：首收益在形成日+2（同日成交必抓）。"""
        days = pd.bdate_range("2015-01-01", "2015-03-31")
        cols = pd.Index(b4.TOY_NAMES)
        close = pd.DataFrame(100.0, index=days, columns=cols)
        ret = pd.DataFrame(0.0, index=days, columns=cols)
        me = freq_dates(days, "M")
        t_form = me[0]
        i0 = days.get_loc(t_form)
        ret.iloc[i0 + 2, ret.columns.get_loc("a")] = 0.01
        d = SimpleNamespace(close=close, ret=ret)
        tgt = b4.toy_variant_targets()["base"]
        empty = pd.Series(dtype=float)
        book = target_book(d, lambda t, i: tgt if t == t_form else empty, me, 0.0,
                           execution_prices=close, execution_clock="next_close")
        self.assertAlmostEqual(book[t_form].gross, 0.5 * 0.01, places=12)

    def test_same_day_execution_mutation_caught(self):
        """故意把收益放在形成日+1（同日成交口径）→ next_close 账本必须赚不到。"""
        days = pd.bdate_range("2015-01-01", "2015-03-31")
        cols = pd.Index(b4.TOY_NAMES)
        close = pd.DataFrame(100.0, index=days, columns=cols)
        ret = pd.DataFrame(0.0, index=days, columns=cols)
        me = freq_dates(days, "M")
        t_form = me[0]
        i0 = days.get_loc(t_form)
        ret.iloc[i0 + 1, ret.columns.get_loc("a")] = 0.01   # 错误时点
        d = SimpleNamespace(close=close, ret=ret)
        tgt = b4.toy_variant_targets()["base"]
        empty = pd.Series(dtype=float)
        book = target_book(d, lambda t, i: tgt if t == t_form else empty, me, 0.0,
                           execution_prices=close, execution_clock="next_close")
        self.assertAlmostEqual(book[t_form].gross, 0.0, places=12)


class TestRfCaliber(unittest.TestCase):
    def test_realized_month_matching(self):
        books = b4.toy_core_books()
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=b4.TOY_DATES)
        hold = {"core": books["base"], "B": b4.toy_other_book()}
        port = combined_net(hold, W, cost=b4.COST)
        monthly = p01.align_realized(port, b4.toy_rf_m())
        # 形成 2015-01/02/03 → 实现 2015-02/03/04，rf=.002/.003/.004
        np.testing.assert_allclose(monthly["rf"].values, [0.002, 0.003, 0.004],
                                   atol=0, rtol=0)
        self.assertEqual(list(monthly["realized_month"].dt.strftime("%Y-%m")),
                         ["2015-02", "2015-03", "2015-04"])
        np.testing.assert_allclose(monthly["excess"].values,
                                   monthly["port_net"].values - monthly["rf"].values,
                                   atol=1e-12)

    def test_standard_sharpe_ddof1_hand(self):
        """P1-1：纯P&L行只报诊断Sharpe（不减rf）；正式STANDARD仅资本化行。"""
        books = b4.toy_core_books()
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=b4.TOY_DATES)
        hold = {"core": books["base"], "B": b4.toy_other_book()}
        port = combined_net(hold, W, cost=b4.COST)
        met, monthly = b4.series_metrics(port, b4.toy_rf_m(), window=(None, None))
        # 诊断口径：√12·mean(net)/std(net,ddof=1)，不减rf；禁止STANDARD标签。
        self.assertNotIn("sharpe_rf_excess_STANDARD", met)
        self.assertNotIn("rf_cagr", met)
        hand_pure = float(np.sqrt(12) * monthly["port_net"].mean()
                          / monthly["port_net"].std(ddof=1))
        self.assertAlmostEqual(met["sharpe_pure_pnl_DIAGNOSTIC"], hand_pure, places=12)
        # 正式口径：P03资本化 total_net−rf 手算，且与机械减rf的错误口径必不同。
        exp = p03.exposure_from_books(hold, W, cost=b4.COST)
        led, _ = p03.build_ledger(exp, b4.toy_rf_m(),
                                  p03.CapitalConfig(margin_violation_policy="warn"))
        met_cap, _ = b4.capital_metrics(led, window=(None, None))
        e_cap = (led["total_net"] - led["rf"]).values
        hand_cap = float(np.sqrt(12) * e_cap.mean() / np.std(e_cap, ddof=1))
        self.assertAlmostEqual(met_cap["sharpe_rf_excess_STANDARD"], hand_cap, places=12)
        e_wrong = monthly["port_net"].values - monthly["rf"].values
        wrong = float(np.sqrt(12) * e_wrong.mean() / np.std(e_wrong, ddof=1))
        self.assertGreater(abs(hand_cap - wrong), 1e-9)

    def test_cvar_hand(self):
        r = pd.Series([-0.08, -0.05, -0.02, 0.01, 0.02, 0.01, 0.03, 0.02, 0.01, 0.0])
        # 5% 分位阈值 ≈ -0.0665 → 尾部 {-0.08}；1% 同。
        self.assertAlmostEqual(p01.cvar(r, 0.05), -0.08, places=12)
        self.assertAlmostEqual(p01.cvar(r, 0.01), -0.08, places=12)

    def test_window_mask_december_boundary(self):
        idx = pd.period_range("2025-11", periods=2, freq="M").to_timestamp(how="end")
        monthly = pd.DataFrame({"realized_month": idx, "port_net": [0.01, 0.02]})
        m = b4.window_mask(monthly, "2015-02-01", "2025-12-31")
        self.assertTrue(bool(m.all()))   # 纳秒末 December 不被剔


class TestCrashWindows(unittest.TestCase):
    def test_rebound_2009_worst_and_cvar(self):
        cm = b4.toy_crash_monthly()
        cs = b4.crash_window_stats(cm)
        self.assertEqual(cs["worst_2009"], -0.08)
        self.assertEqual(cs["cvar95_2009"], -0.08)
        self.assertEqual(cs["n_2009"], 5)   # 实现 2009-03..07
        self.assertAlmostEqual(cs["mean_2009"], (-0.08 - 0.05 + 0.01 + 0.02 + 0.01) / 5)

    def test_uncovered_window_nan(self):
        cm = b4.toy_crash_monthly()
        cs = b4.crash_window_stats(cm)
        self.assertEqual(cs["n_2020"], 0)
        self.assertTrue(np.isnan(cs["worst_2020"]))
        self.assertTrue(np.isnan(cs["cvar95_2020"]))

    def test_window_excludes_pre_rebound(self):
        """2009-02 实现月（-0.02）不在反弹窗（03 起）内。"""
        cm = b4.toy_crash_monthly()
        sub = cm.loc[b4.window_mask(cm, *b4.CRASH_WINDOWS["rebound_2009"])]
        self.assertNotIn(pd.Timestamp("2009-02-28"),
                         set(sub["realized_month"].dt.normalize()))


class TestFivelegToy(unittest.TestCase):
    def test_combined_net_hand_t1(self):
        books = b4.toy_core_books()
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=b4.TOY_DATES)
        hold = {"core": books["base"], "B": b4.toy_other_book()}
        port = combined_net(hold, W, cost=b4.COST)
        # gross=.5·.07+.5·.01=.04；vol=.5·2+.5·1=1.5；net=.04-.0015=.0385
        self.assertAlmostEqual(float(port.loc[b4.TOY_DATES[0]]), 0.0385, places=12)

    def test_core_gross_hand_all_variants(self):
        books = b4.toy_core_books()
        hand = b4.toy_hand_core_gross_t1()
        for v in b4.VARIANTS:
            self.assertAlmostEqual(books[v][b4.TOY_DATES[0]].gross, hand[v],
                                   places=12, msg=v)

    def test_exposure_extraction_LSF(self):
        books = b4.toy_core_books()
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=b4.TOY_DATES)
        hold = {"core": books["base"], "B": b4.toy_other_book()}
        exp = p03.exposure_from_books(hold, W, cost=b4.COST)
        t1 = b4.TOY_DATES[0]
        self.assertAlmostEqual(float(exp.loc[t1, "long_notional"]), 1.0, places=12)
        self.assertAlmostEqual(float(exp.loc[t1, "short_notional"]), 0.5, places=12)
        self.assertAlmostEqual(float(exp.loc[t1, "futures_notional"]), 0.0, places=12)
        port = combined_net(hold, W, cost=b4.COST)
        self.assertAlmostEqual(float(exp.loc[t1, "ls_net"]),
                               float(port.loc[t1]), places=12)

    def test_exposure_futures_from_scaled_core(self):
        sc = b4.toy_scaled_core_hand()
        scaled = scaled_core(sc["book"], sc["lev"], sc["beta"], sc["market"], sc["carry"])
        W = pd.DataFrame({"core": 1.0}, index=[sc["t"]])
        exp = p03.exposure_from_books({"core": scaled}, W, cost=b4.COST)
        self.assertAlmostEqual(float(exp.loc[sc["t"], "long_notional"]), 0.6, places=12)
        self.assertAlmostEqual(float(exp.loc[sc["t"], "short_notional"]), 0.6, places=12)
        self.assertAlmostEqual(float(exp.loc[sc["t"], "futures_notional"]), 0.48, places=12)

    def test_capital_ledger_identity_and_rf(self):
        books = b4.toy_core_books()
        W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=b4.TOY_DATES)
        hold = {"core": books["base"], "B": b4.toy_other_book()}
        exp = p03.exposure_from_books(hold, W, cost=b4.COST)
        cfg = p03.CapitalConfig(margin_violation_policy="warn")
        led, recon = p03.build_ledger(exp, b4.toy_rf_m(), cfg)
        t1 = b4.TOY_DATES[0]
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
        """配比反馈隔离：不同 W 路径组合 net 必不同（freeze 诊断有意义）。"""
        books = b4.toy_core_books()
        hold = {"core": books["short_filter"], "B": b4.toy_other_book()}
        W1 = pd.DataFrame({"core": 0.5, "B": 0.5}, index=b4.TOY_DATES)
        W2 = pd.DataFrame({"core": 0.7, "B": 0.3}, index=b4.TOY_DATES)
        p1 = combined_net(hold, W1, cost=b4.COST)
        p2 = combined_net(hold, W2, cost=b4.COST)
        self.assertFalse(np.allclose(p1.values, p2.values))


class TestTieBreakProductionReuse(unittest.TestCase):
    """P2-3 反例：并列边界跨十分位时，descending rank(method=first) 与生产
    ascending-rank+qcut 选到不同股票。base 两端必须直接复用生产名单。"""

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
        mine, _ = b4.quality_variant_target(sig, elig, cols, "base", n_long, n_short)
        pd.testing.assert_series_equal(mine.sort_index(), prod.sort_index(),
                                       check_names=False)

    def test_long_boost_keeps_production_long_with_ties(self):
        cols, sig, elig, prod = self._tied_panel()
        good = pd.Series(1.0, index=cols)     # 全高质量 → 无剔除
        q = {"cfo": good, "gp": good, "accr": pd.Series(0.0, index=cols)}
        Q = pd.Series(1.0, index=cols)
        tgt, _ = b4.quality_variant_target(sig, elig, cols, "long_boost", 6, 6,
                                           q_pct=q, Q=Q, h52=good)
        pd.testing.assert_series_equal(tgt[tgt > 0].sort_index(),
                                       prod[prod > 0].sort_index(), check_names=False)
        pd.testing.assert_series_equal(tgt[tgt < 0].sort_index(),
                                       prod[prod < 0].sort_index(), check_names=False)

    def test_base_names_direct_reuse(self):
        """显式传入生产两端名单（build_variant_targets 路径）→ 逐位复用。"""
        cols, sig, elig, prod = self._tied_panel()
        base_names = (list(prod[prod > 0].index), list(prod[prod < 0].index))
        good = pd.Series(1.0, index=cols)
        q = {"cfo": good, "gp": good, "accr": pd.Series(0.0, index=cols)}
        tgt, _ = b4.quality_variant_target(sig, elig, cols, "short_filter", 6, 6,
                                           q_pct=q, Q=good, h52=good,
                                           base_names=base_names)
        pd.testing.assert_series_equal(tgt.sort_index(), prod.sort_index(),
                                       check_names=False)

    def test_build_variant_targets_reuses_production_ends(self):
        cols, sig, elig, prod = self._tied_panel()
        t = pd.Timestamp("2015-01-31")
        d = SimpleNamespace(rebal=pd.DatetimeIndex([t]),
                            univ=pd.DataFrame(True, index=[t], columns=cols),
                            close=pd.DataFrame(index=[t], columns=cols))
        composite = pd.DataFrame([sig.values], index=[t], columns=cols)
        good = pd.DataFrame(1.0, index=[t], columns=cols)
        qual = {"cfo_at": good, "gp": good, "accr_bs": good * 0.0}
        for v in ("short_filter", "long_boost"):
            targets, _ = b4.build_variant_targets(d, composite, qual, good, v,
                                                  {t: prod})
            tgt = targets[t]
            if v == "short_filter":
                pd.testing.assert_series_equal(tgt[tgt > 0].sort_index(),
                                               prod[prod > 0].sort_index(),
                                               check_names=False)
            else:
                pd.testing.assert_series_equal(tgt[tgt < 0].sort_index(),
                                               prod[prod < 0].sort_index(),
                                               check_names=False)

    def test_base_names_count_mismatch_raises(self):
        cols, sig, elig, prod = self._tied_panel()
        with self.assertRaises(ValueError):
            b4.quality_variant_target(sig, elig, cols, "base", 6, 6,
                                      base_names=(["s54"], list(prod[prod < 0].index)))


if __name__ == "__main__":
    unittest.main(verbosity=2)