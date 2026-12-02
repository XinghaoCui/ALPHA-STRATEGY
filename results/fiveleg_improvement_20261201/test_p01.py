# -*- coding: utf-8 -*-
"""P0-1 合成玩具单元测试（不加载 CRSP，不启动全量回测）。

运行：py -3.14 -B results/fiveleg_improvement_20261201/test_p01.py
覆盖（预注册§6最低闸门）：
  1. 手算2腿组合net（含carry边界+internal费用+跨session订单）vs combined_net；
  2. 跨腿同session订单净额化（naive加权和 != combined_net 的机制验证）；
  3. rf超额夏普公式手算（ddof=1），且 != 旧mean/std口径；
  4. 实现月对齐：形成月t收益匹配t+1月rf（故意错配必抓）；
  5. rf日复利到月（跨月边界不串月）；
  6. MDD含起始净值1（[-20%,0,+1%] → -20% 而非 0）；
  7. 未来扰动：改未来rf/收益不改变过去excess；
  8. 对账硬校验（逐腿natural/book_series桥接/组合重构 < 1e-10）；
  9. rf覆盖缺失必须报错（禁止静默错配）；
 10. 最长恢复期含起始1与右删失标记。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import p01_baseline as p01  # noqa: E402
from holdings_ledger import Month, combined_net  # noqa: E402


class TestToyCombinedNet(unittest.TestCase):
    def test_hand_computed_three_months(self):
        """手算封闭形式 vs combined_net（carry归一+internal+边界订单费）。"""
        books = p01.toy_books()
        idx = pd.DatetimeIndex(sorted(books["A"]))
        W = pd.DataFrame({"A": 0.5, "B": 0.5}, index=idx)
        got = combined_net(books, W, cost=0.001)
        np.testing.assert_allclose(got.values, p01.toy_hand_net(), atol=1e-12, rtol=0)

    def test_carry_boundary_shift(self):
        """t1的carry必须出现在t2的net里，且按(1+net1)归一；t1自身不含carry。"""
        books = p01.toy_books()
        idx = pd.DatetimeIndex(sorted(books["A"]))
        W = pd.DataFrame({"A": 0.5, "B": 0.5}, index=idx)
        det = combined_net(books, W, cost=0.001, details=True)
        hand = p01.toy_hand_net()
        # t1: 主段 .5*.010+.5*.016=.013，费 .001*1 → .012；无carry_in。
        self.assertAlmostEqual(det["net"].iloc[0], 0.012, places=12)
        rc2 = 0.003 / (1 + hand[0])
        # 用details反推t2的carry_in：net2 - (主段-internal-charge) == rc2
        gross2_main = 0.5 * 0.005 + 0.5 * (-0.008)
        charge2 = det["cost"].iloc[1] - 0.5 * 0.0005  # internal=.00025
        self.assertAlmostEqual(det["net"].iloc[1] - gross2_main + charge2, rc2, places=12)

    def test_cross_leg_order_netting(self):
        """同session反向订单净额化：组合费 < 逐腿费之和（naive加权差来源之一）。"""
        t = pd.Timestamp("2015-01-31")
        # 两腿同close时钟、同一股票反向 → 组合净订单为0，边界费应为0。
        books = {
            "A": {t: Month(0.01, pd.Series({"x": 1.0}), pd.Series({"x": 1.01}),
                           0.0, 0.0, 0.0, "close")},
            "B": {t: Month(-0.01, pd.Series({"x": -1.0}), pd.Series({"x": -1.01}),
                           0.0, 0.0, 0.0, "close")},
        }
        W = pd.DataFrame({"A": 0.5, "B": 0.5}, index=[t])
        det = combined_net(books, W, cost=0.001, details=True)
        self.assertAlmostEqual(det["cost"].iloc[0], 0.0, places=12)
        self.assertAlmostEqual(det["net"].iloc[0], 0.0, places=12)
        # 逐腿单独则各付 .001*1 → naive加权和差 = +.001（组合省费）。
        na = combined_net({"A": books["A"]}, pd.DataFrame({"A": 1.0}, index=[t]), cost=0.001)
        nb = combined_net({"B": books["B"]}, pd.DataFrame({"B": 1.0}, index=[t]), cost=0.001)
        naive = 0.5 * na.iloc[0] + 0.5 * nb.iloc[0]
        self.assertAlmostEqual(det["net"].iloc[0] - naive, 0.001, places=12)


class TestSharpe(unittest.TestCase):
    def test_formula_hand_ddof1(self):
        port = pd.Series([0.01, 0.02, -0.01, 0.03])
        rf = pd.Series([0.002, 0.001, 0.003, 0.002])
        e = (port - rf).values
        mean = sum(e) / len(e)
        var = sum((x - mean) ** 2 for x in e) / (len(e) - 1)   # ddof=1 手算
        expect = np.sqrt(12) * mean / np.sqrt(var)
        self.assertAlmostEqual(p01.sharpe_excess(port, rf), expect, places=12)
        # 必须不同于旧 mean/std 口径（禁止冒充）。
        self.assertNotAlmostEqual(p01.sharpe_excess(port, rf),
                                  p01.sharpe_mean_std_deprecated(port), places=6)

    def test_ddof_not_zero(self):
        """若误用ddof=0，n=4时夏普被放大 sqrt(4/3) 倍，本测试必抓。"""
        port = pd.Series([0.01, 0.02, -0.01, 0.03])
        rf = pd.Series([0.002, 0.001, 0.003, 0.002])
        e = (port - rf).values
        wrong = np.sqrt(12) * e.mean() / np.std(e, ddof=0)
        self.assertGreater(abs(p01.sharpe_excess(port, rf) - wrong), 1e-6)


class TestRealizedAlignment(unittest.TestCase):
    def test_label_plus_one(self):
        """形成月t的收益必须匹配t+1月rf（各月rf不同，错配必抓）。"""
        port = pd.Series([0.01, 0.02, -0.005],
                         index=pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31"]))
        rf_m = pd.Series([0.001, 0.002, 0.003, 0.004],
                         index=pd.period_range("2015-01", periods=4, freq="M"))
        out = p01.align_realized(port, rf_m)
        np.testing.assert_allclose(out["rf"].values, [0.002, 0.003, 0.004], atol=0, rtol=0)
        np.testing.assert_allclose(out["excess"].values,
                                   [0.01 - 0.002, 0.02 - 0.003, -0.005 - 0.004],
                                   atol=1e-12, rtol=0)
        self.assertEqual(list(out["realized_month"].dt.strftime("%Y-%m")),
                         ["2015-02", "2015-03", "2015-04"])
        # 变异：若实现月误用标签月，rf应为[.001,.002,.003]，与上面断言矛盾 → 必抓。

    def test_missing_rf_coverage_raises(self):
        port = pd.Series([0.01], index=pd.to_datetime(["2025-12-31"]))
        rf_m = pd.Series([0.001], index=pd.period_range("2025-12", periods=1, freq="M"))
        with self.assertRaises(ValueError):
            p01.align_realized(port, rf_m)   # 实现月2026-01无rf → 必须报错

    def test_rf_daily_compounding(self):
        days = pd.to_datetime(["2015-01-30", "2015-01-31", "2015-02-02"])
        daily = pd.Series([0.001, 0.002, 0.004], index=days)
        m = p01.rf_monthly(daily)
        self.assertAlmostEqual(m.loc[pd.Period("2015-01", "M")],
                               1.001 * 1.002 - 1, places=12)
        self.assertAlmostEqual(m.loc[pd.Period("2015-02", "M")], 0.004, places=12)


class TestRiskMetrics(unittest.TestCase):
    def test_mdd_includes_initial_nav(self):
        r = pd.Series([-0.20, 0.0, 0.01])
        self.assertAlmostEqual(p01.max_drawdown(r), -0.20, places=12)

    def test_mdd_later_peak(self):
        r = pd.Series([0.10, -0.05, -0.05, 0.20])
        # nav: 1.1, 1.045, 0.99275, 1.1913 → dd = .99275/1.1-1
        self.assertAlmostEqual(p01.max_drawdown(r), 0.99275 / 1.1 - 1, places=12)

    def test_longest_recovery(self):
        r = pd.Series([-0.20, 0.25])          # 1 → .8 → 1.0：水下1月后恢复
        length, censored = p01.longest_recovery(r)
        self.assertEqual(length, 1)
        self.assertFalse(censored)
        r2 = pd.Series([-0.20, 0.10])         # nav 1→.8→.88：水下2月，期末仍水下→右删失
        length2, censored2 = p01.longest_recovery(r2)
        self.assertEqual(length2, 2)
        self.assertTrue(censored2)

    def test_cvar_tail(self):
        r = pd.Series([-0.10, -0.02, 0.01, 0.02, 0.03])
        # 5%分位(线性插值)=-0.084 → 尾部仅-0.10
        self.assertAlmostEqual(p01.cvar(r, 0.05), -0.10, places=12)


class TestFuturePerturbation(unittest.TestCase):
    def test_future_rf_and_returns_do_not_change_past(self):
        idx = pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31", "2015-04-30"])
        port = pd.Series([0.01, 0.02, -0.005, 0.004], index=idx)
        rf_m = pd.Series([0.001, 0.002, 0.003, 0.004, 0.005],
                         index=pd.period_range("2015-01", periods=5, freq="M"))
        base = p01.align_realized(port, rf_m)
        # 扰动未来：最后一个月收益与最后一个rf期（仅影响最后一行）。
        port2 = port.copy(); port2.iloc[-1] = 0.99
        rf2 = rf_m.copy(); rf2.iloc[-1] = 0.9
        pert = p01.align_realized(port2, rf2)
        pd.testing.assert_frame_equal(base.iloc[:-1], pert.iloc[:-1])

    def test_future_daily_rf_does_not_change_past_months(self):
        daily = p01.toy_rf_daily()
        base = p01.rf_monthly(daily)
        extra = pd.Series([0.9], index=pd.to_datetime(["2015-06-01"]))
        pert = p01.rf_monthly(pd.concat([daily, extra]))
        pd.testing.assert_series_equal(base, pert.reindex(base.index), check_names=False)


class TestReconciliation(unittest.TestCase):
    def test_toy_reconcile_hard_checks(self):
        books = p01.toy_books()
        idx = pd.DatetimeIndex(sorted(books["A"]))
        W = pd.DataFrame({"A": 0.5, "B": 0.5}, index=idx)
        recon, checks = p01.reconcile(books, W)
        for key in ("max_leg_recon_diff", "max_leg_book_series_bridge_diff",
                    "max_combined_net_diff", "max_combined_cost_diff",
                    "max_combined_turnover_diff"):
            self.assertLess(checks[key], 1e-10, key)
        self.assertEqual(checks["n_combined_months"], 3)
        self.assertIn("leg", set(recon["level"]))
        self.assertIn("combined", set(recon["level"]))

    def test_reconcile_detects_planted_error(self):
        """故意植入错误carry（未来标签式变异）：对账必须抓出 >=1e-10。"""
        books = p01.toy_books()
        t2 = pd.Timestamp("2015-02-28")
        m = books["A"][t2]
        books["A"][t2] = Month(m.gross, m.target, m.end_value, m.internal_cost,
                               m.internal_turnover, m.overnight_carry + 0.01,
                               m.execution_clock)
        idx = pd.DatetimeIndex(sorted(books["A"]))
        W = pd.DataFrame({"A": 0.5, "B": 0.5}, index=idx)
        # legs参照用未扰动账本生成 → 扰动后重构与参照不一致，必须失败。
        clean = p01.toy_books()
        legs = pd.DataFrame({name: combined_net({name: clean[name]},
                                                pd.DataFrame({name: 1.0}, index=idx),
                                                cost=0.001)
                             for name in ("A", "B")})
        with self.assertRaises(RuntimeError):
            p01.reconcile(books, W, legs=legs)


    def test_window_mask_includes_last_december(self):
        """P1回归：realized_month纳秒末(to_timestamp how=end)不得剔末实现月2025-12。"""
        periods = pd.period_range("2015-02", "2025-12", freq="M")
        realized = periods.to_timestamp(how="end")   # 纳秒末
        monthly = pd.DataFrame({"realized_month": realized,
                                "port_net": 0.01, "rf": 0.001})
        real_period = monthly["realized_month"].dt.to_period("M")
        mask = ((real_period >= pd.Period(p01.WIN_START[:7], "M"))
                & (real_period <= pd.Period(p01.WIN_END[:7], "M")))
        self.assertEqual(int(mask.sum()), 131)
        self.assertTrue(mask.iloc[-1])   # 末月2025-12必须在窗内
        self.assertEqual(str(real_period[mask].iloc[-1]), "2025-12")


if __name__ == "__main__":
    unittest.main(verbosity=2)