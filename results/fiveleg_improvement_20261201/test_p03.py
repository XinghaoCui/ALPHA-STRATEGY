# -*- coding: utf-8 -*-
"""P0-3 合成玩具单元测试（不加载 CRSP，不启动全量回测）。

运行：py -3.14 -B results/fiveleg_improvement_20261201/test_p03.py
覆盖（预注册§6最低闸门 + 任务书）：
  1. 手算3月资本账本全分项 vs ledger_month/build_ledger；
  2. 现金 rf 入账一次不重复（dollar-neutral 净 rf 基数=E−N；重复扣 rf 变异必抓）；
  3. 保证金占用正确（margin_actual / 自由现金=权益−占用 / Reg T 贷款上限）；
  4. 借券费=可借名义×市值档费率×mix；不可借三策略；
  5. 融资费=(rf+利差)×借款；
  6. 总净值=分项和恒等式（硬对账）+ 资产负债表恒等式；
  7. 纯多空→总资本映射恒等式 total−ls = 利息和−成本和；
  8. 未来扰动不变过去；
  9. rf 实现月(+1)匹配，缺失报错；
 10. 期货基差/展期成本 + 保证金利息；F=0 零分项；
 11. 保守开关 short_margin_earns_rf=False 减少 rf 基数（手算）；
 12. exposure_from_books 提取 L/S/F（index_future 分离 + 跨腿净额化）；
 13. Reg T 保证金超限 raise；
 14. 总资本标准夏普 ddof=1 手算。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import p03_capital_ledger as p03  # noqa: E402
from holdings_ledger import Month  # noqa: E402


def _cfg_all_interest() -> p03.CapitalConfig:
    return p03.toy_config()


class TestHandLedger(unittest.TestCase):
    def test_three_months_all_components(self):
        cfg = p03.toy_config()
        exp = p03.toy_exposures()
        hand = p03.toy_hand_ledger()
        keys = ["borrowing", "free_cash", "margin_actual", "cash_interest",
                "proceeds_interest", "short_margin_interest",
                "futures_margin_interest", "financing_cost", "borrow_fee",
                "unborrowable_cost", "futures_basis_roll_cost", "total_net"]
        for i, t in enumerate(exp.index):
            row = exp.loc[t]
            mix = {"large": row["mix_large"], "mid": row["mix_mid"],
                   "small": row["mix_small"]}
            got = p03.ledger_month(row["ls_net"], row["long_notional"],
                                   row["short_notional"], row["futures_notional"],
                                   hand[i]["rf"], cfg, short_mix=mix,
                                   unborrowable_frac=row["unborrowable_frac"])
            for k in keys:
                self.assertAlmostEqual(got[k], hand[i][k], places=12,
                                       msg=f"m{i+1}.{k}")

    def test_build_ledger_matches_hand_and_rf_realized(self):
        monthly, recon = p03.build_ledger(p03.toy_exposures(),
                                          p03.toy_rf_monthly(), p03.toy_config())
        hand = p03.toy_hand_ledger()
        np.testing.assert_allclose(monthly["total_net"].values,
                                   [h["total_net"] for h in hand], atol=1e-12, rtol=0)
        # 实现月 rf：形成 2015-01/02/03 → .002/.003/.004（标签月错配必抓）。
        np.testing.assert_allclose(monthly["rf"].values, [0.002, 0.003, 0.004],
                                   atol=0, rtol=0)
        self.assertEqual(recon["n_months"], 3)
        self.assertLess(recon["max_resid_identity"], 1e-10)

    def test_hand_total_numbers(self):
        """封闭形式常数（独立于 toy_hand_ledger 的第三重核对）。"""
        hand = p03.toy_hand_ledger()
        # m1: .010 + .00048 + .001 + .0005 + .00002 - .0003375 - .0001 - .00002
        self.assertAlmostEqual(hand[0]["total_net"], 0.0115425, places=12)
        # m2: -.005 + .003 + .0015 - .002 - .002
        self.assertAlmostEqual(hand[1]["total_net"], -0.0045, places=12)
        # m3: .008 + .0032 + .0016 - .003 - .0004
        self.assertAlmostEqual(hand[2]["total_net"], 0.0094, places=12)


class TestRfOnce(unittest.TestCase):
    def test_dollar_neutral_net_rf_base_equals_equity(self):
        """全利息开关、无期货：净 rf 基数 = E − N。dollar-neutral N=0 → 恰好 rf×E。"""
        cfg = _cfg_all_interest()
        for L, S in [(1.0, 1.0), (0.5, 0.5), (1.2, 0.8)]:
            rf = 0.003
            r = p03.ledger_month(0.0, L, S, 0.0, rf, cfg,
                                 short_mix={"large": 1.0, "mid": 0.0, "small": 0.0},
                                 unborrowable_frac=0.0)
            net_rf = (r["cash_interest"] + r["proceeds_interest"]
                      + r["short_margin_interest"] + r["futures_margin_interest"]
                      - rf * r["borrowing"])
            self.assertAlmostEqual(net_rf, rf * (1.0 - (L - S)), places=12)

    def test_double_rf_mutation_detected(self):
        """变异：若对 ls_net 再扣一次 rf（重复入账），映射恒等式必抓。"""
        cfg = _cfg_all_interest()
        exp = p03.toy_exposures()
        monthly, _ = p03.build_ledger(exp, p03.toy_rf_monthly(), cfg)
        # 正确映射：total − ls = 利息和 − 成本和（不含额外 rf）。
        interest = (monthly["cash_interest"] + monthly["proceeds_interest"]
                    + monthly["short_margin_interest"]
                    + monthly["futures_margin_interest"])
        costs = (monthly["financing_cost"] + monthly["borrow_fee"]
                 + monthly["unborrowable_cost"] + monthly["futures_basis_roll_cost"])
        np.testing.assert_allclose((monthly["total_net"] - monthly["ls_net"]).values,
                                   (interest - costs).values, atol=1e-12, rtol=0)
        # 植入重复扣 rf 的错误 total，恒等式残差必须 >= 1e-10。
        bad_total = monthly["total_net"] - monthly["rf"]
        resid = (bad_total - monthly["ls_net"]) - (interest - costs)
        self.assertGreater(float(resid.abs().min()), 1e-10)

    def test_ls_not_excess_no_rf_subtracted_inside(self):
        """ls_net 是绝对收益：总资本映射不得在 ls 内部再减 rf。"""
        cfg = _cfg_all_interest()
        r = p03.ledger_month(0.01, 1.0, 1.0, 0.0, 0.003, cfg,
                             short_mix={"large": 1.0, "mid": 0.0, "small": 0.0},
                             unborrowable_frac=0.0)
        # 若 ls 被当超额再扣 rf，total 会少 .003；此处 total 应含完整 .01。
        self.assertGreater(r["total_net"], 0.01 - 0.002 - 0.0005 - 0.0001)


class TestMargin(unittest.TestCase):
    def test_free_cash_equals_equity_minus_actual_margin(self):
        cfg = p03.toy_config()
        exp = p03.toy_exposures()
        for _, row in exp.iterrows():
            r = p03.ledger_month(row["ls_net"], row["long_notional"],
                                 row["short_notional"], row["futures_notional"],
                                 0.003, cfg)
            self.assertAlmostEqual(r["free_cash"], 1.0 - r["margin_actual"], places=12)
            self.assertAlmostEqual(r["resid_equity"], 0.0, places=12)

    def test_regT_loan_cap_binding(self):
        """m2 dollar-neutral 1/1：借款=.5=(1−m_L)·L，自由现金=0。"""
        cfg = p03.toy_config()
        r = p03.ledger_month(-0.005, 1.0, 1.0, 0.0, 0.003, cfg,
                             short_mix={"large": 0.0, "mid": 0.0, "small": 1.0},
                             unborrowable_frac=0.0)
        self.assertAlmostEqual(r["borrowing"], 0.5, places=12)
        self.assertAlmostEqual(r["free_cash"], 0.0, places=12)
        self.assertAlmostEqual(r["margin_actual"], r["margin_required"], places=12)

    def test_margin_violation_raises(self):
        """L=1.2 S=.8 F=.2 → 需借 .62 > cap .6 → raise。"""
        cfg = p03.toy_config()
        with self.assertRaises(ValueError):
            p03.ledger_month(0.0, 1.2, 0.8, 0.2, 0.003, cfg)

    def test_margin_violation_warn_truncates(self):
        cfg = p03.toy_config()
        cfg.margin_violation_policy = "warn"
        r = p03.ledger_month(0.0, 1.2, 0.8, 0.2, 0.003, cfg)
        self.assertTrue(r["margin_violation"])
        self.assertAlmostEqual(r["borrowing"], 0.6, places=12)


class TestBorrowFee(unittest.TestCase):
    def test_tier_fee_on_borrowable_notional(self):
        """m1: 可借=.5×.9=.45，大/中各半 → .0005×.225+.001×.225=.0003375。"""
        cfg = p03.toy_config()
        r = p03.ledger_month(0.01, 0.5, 0.5, 0.1, 0.002, cfg,
                             short_mix={"large": 0.5, "mid": 0.5, "small": 0.0},
                             unborrowable_frac=0.1)
        self.assertAlmostEqual(r["borrow_fee"], 0.0003375, places=12)
        self.assertAlmostEqual(r["unborrowable_cost"], 0.002 * 0.5 * 0.1, places=12)

    def test_default_tiers_50_150_350(self):
        cfg = p03.CapitalConfig()
        r = p03.ledger_month(0.0, 1.0, 1.0, 0.0, 0.003, cfg,
                             short_mix={"large": 1.0, "mid": 0.0, "small": 0.0},
                             unborrowable_frac=0.0)
        self.assertAlmostEqual(r["borrow_fee"], (50.0 / 10000 / 12) * 1.0, places=14)

    def test_unborrowable_policy_raise(self):
        cfg = p03.toy_config()
        cfg.unborrowable_policy = "raise"
        with self.assertRaises(ValueError):
            p03.ledger_month(0.0, 1.0, 1.0, 0.0, 0.003, cfg, unborrowable_frac=0.1)

    def test_unborrowable_policy_ignore_zero_cost(self):
        cfg = p03.toy_config()
        cfg.unborrowable_policy = "ignore"
        r = p03.ledger_month(0.0, 1.0, 1.0, 0.0, 0.003, cfg, unborrowable_frac=0.1)
        self.assertAlmostEqual(r["unborrowable_cost"], 0.0, places=12)
        # ignore 仍对可借部分收借券费。
        self.assertGreater(r["borrow_fee"], 0.0)


class TestFinancing(unittest.TestCase):
    def test_financing_cost_rf_plus_spread(self):
        cfg = p03.toy_config()  # spread 120bp → .001/月
        r = p03.ledger_month(0.008, 1.2, 0.8, 0.0, 0.004, cfg,
                             short_mix={"large": 1.0, "mid": 0.0, "small": 0.0},
                             unborrowable_frac=0.0)
        self.assertAlmostEqual(r["borrowing"], 0.6, places=12)
        self.assertAlmostEqual(r["financing_cost"], (0.004 + 0.001) * 0.6, places=12)

    def test_no_borrowing_no_financing(self):
        cfg = p03.toy_config()
        r = p03.ledger_month(0.01, 0.5, 0.5, 0.1, 0.002, cfg, unborrowable_frac=0.0)
        self.assertAlmostEqual(r["borrowing"], 0.0, places=12)
        self.assertAlmostEqual(r["financing_cost"], 0.0, places=12)


class TestIdentityAndRecon(unittest.TestCase):
    def test_total_equals_sum_components(self):
        monthly, recon = p03.build_ledger(p03.toy_exposures(),
                                          p03.toy_rf_monthly(), p03.toy_config())
        comps = (monthly["ls_net"] + monthly["cash_interest"]
                 + monthly["proceeds_interest"] + monthly["short_margin_interest"]
                 + monthly["futures_margin_interest"] - monthly["financing_cost"]
                 - monthly["borrow_fee"] - monthly["unborrowable_cost"]
                 - monthly["futures_basis_roll_cost"])
        np.testing.assert_allclose(monthly["total_net"].values, comps.values,
                                   atol=1e-12, rtol=0)
        self.assertLess(recon["max_resid_identity"], 1e-10)
        self.assertLess(recon["max_resid_cash"], 1e-10)
        self.assertLess(recon["max_resid_equity"], 1e-10)

    def test_mapping_identity_total_minus_ls(self):
        monthly, _ = p03.build_ledger(p03.toy_exposures(),
                                      p03.toy_rf_monthly(), p03.toy_config())
        interest = (monthly["cash_interest"] + monthly["proceeds_interest"]
                    + monthly["short_margin_interest"]
                    + monthly["futures_margin_interest"])
        costs = (monthly["financing_cost"] + monthly["borrow_fee"]
                 + monthly["unborrowable_cost"] + monthly["futures_basis_roll_cost"])
        np.testing.assert_allclose((monthly["total_net"] - monthly["ls_net"]).values,
                                   (interest - costs).values, atol=1e-12, rtol=0)

    def test_nav_cumprod(self):
        monthly, _ = p03.build_ledger(p03.toy_exposures(),
                                      p03.toy_rf_monthly(), p03.toy_config())
        hand = [h["total_net"] for h in p03.toy_hand_ledger()]
        expect = np.cumprod(1.0 + np.array(hand))
        np.testing.assert_allclose(monthly["nav_total"].values, expect,
                                   atol=1e-12, rtol=0)


class TestFuturePerturbation(unittest.TestCase):
    def test_future_month_does_not_change_past(self):
        exp = p03.toy_exposures()
        rf = p03.toy_rf_monthly()
        base, _ = p03.build_ledger(exp, rf, p03.toy_config())
        exp2 = exp.copy()
        exp2.iloc[-1, exp2.columns.get_loc("ls_net")] = 0.99
        exp2.iloc[-1, exp2.columns.get_loc("long_notional")] = 0.1
        rf2 = rf.copy()
        rf2.iloc[-1] = 0.9
        pert, _ = p03.build_ledger(exp2, rf2, p03.toy_config())
        cols = [c for c in base.columns if c not in ("nav_total", "nav_ls")]
        pd.testing.assert_frame_equal(base[cols].iloc[:-1], pert[cols].iloc[:-1])
        # 过去 NAV 也不变（仅末月 NAV 受扰动）。
        np.testing.assert_allclose(base["nav_total"].values[:-1],
                                   pert["nav_total"].values[:-1], atol=0, rtol=0)

    def test_missing_rf_raises(self):
        exp = p03.toy_exposures()
        rf = pd.Series([0.001, 0.002, 0.003],
                       index=pd.period_range("2015-01", periods=3, freq="M"))
        with self.assertRaises(ValueError):
            p03.build_ledger(exp, rf, p03.toy_config())  # 实现月2015-04缺rf


class TestFutures(unittest.TestCase):
    def test_basis_roll_and_margin_interest(self):
        cfg = p03.toy_config()  # basis 24bp → .0002/月, m_F=.10
        r = p03.ledger_month(0.0, 0.5, 0.5, 0.2, 0.002, cfg, unborrowable_frac=0.0)
        self.assertAlmostEqual(r["futures_basis_roll_cost"], 0.0002 * 0.2, places=12)
        self.assertAlmostEqual(r["futures_margin_interest"], 0.002 * 0.10 * 0.2,
                               places=12)

    def test_zero_futures_zero_lines(self):
        cfg = p03.toy_config()
        r = p03.ledger_month(0.0, 1.0, 1.0, 0.0, 0.003, cfg, unborrowable_frac=0.0)
        self.assertAlmostEqual(r["futures_basis_roll_cost"], 0.0, places=12)
        self.assertAlmostEqual(r["futures_margin_interest"], 0.0, places=12)

    def test_negative_roll_yield_is_income(self):
        cfg = p03.toy_config()
        cfg.futures_basis_roll_bp = -24.0  # roll 收益
        r = p03.ledger_month(0.0, 0.5, 0.5, 0.2, 0.002, cfg, unborrowable_frac=0.0)
        self.assertAlmostEqual(r["futures_basis_roll_cost"], -0.0002 * 0.2, places=12)


class TestConservativeSwitch(unittest.TestCase):
    def test_short_margin_no_interest_reduces_rf_base(self):
        """默认 short_margin_earns_rf=False：dollar-neutral 净 rf 基数 = E−m_S·S。"""
        cfg = p03.CapitalConfig()  # 默认保守
        cfg.short_mix = {"large": 1.0, "mid": 0.0, "small": 0.0}
        rf = 0.003
        r = p03.ledger_month(0.0, 1.0, 1.0, 0.0, rf, cfg, unborrowable_frac=0.0)
        self.assertAlmostEqual(r["short_margin_interest"], 0.0, places=12)
        net_rf = (r["cash_interest"] + r["proceeds_interest"]
                  + r["short_margin_interest"] - rf * r["borrowing"])
        # E−N=1，但空头保证金 m_S·S=.5 不计息 → 净 rf 基数 = 1 − .5 = .5。
        self.assertAlmostEqual(net_rf, rf * (1.0 - cfg.margin_short * 1.0), places=12)


class TestExposureFromBooks(unittest.TestCase):
    def test_extract_L_S_F_and_future_separation(self):
        t = pd.Timestamp("2015-01-31")
        # core: 多 .6 空 .4 + 期货对冲 −.2；small: 多 .5 空 .5。
        core = {t: Month(0.01,
                         pd.Series({"a": 0.6, "b": -0.4, "index_future": -0.2}),
                         pd.Series({"a": 0.61, "b": -0.41, "index_future": -0.21}),
                         0.0, 0.0, 0.0, "close")}
        small = {t: Month(0.02, pd.Series({"c": 0.5, "d": -0.5}),
                          pd.Series({"c": 0.52, "d": -0.52}),
                          0.0, 0.0, 0.0, "open")}
        W = pd.DataFrame({"core": 0.5, "small": 0.5}, index=[t])
        exp = p03.exposure_from_books({"core": core, "small": small}, W)
        row = exp.loc[t]
        # core×.5: a=.3 b=−.2 fut=−.1；small×.5: c=.25 d=−.25。
        self.assertAlmostEqual(row["long_notional"], 0.3 + 0.25, places=12)
        self.assertAlmostEqual(row["short_notional"], 0.2 + 0.25, places=12)
        self.assertAlmostEqual(row["futures_notional"], 0.1, places=12)

    def test_cross_leg_netting_same_session(self):
        t = pd.Timestamp("2015-01-31")
        # 两腿同 close 时钟同一股票反向 → 净持仓 0，L=S=0。
        A = {t: Month(0.01, pd.Series({"x": 1.0}), pd.Series({"x": 1.01}),
                      0.0, 0.0, 0.0, "close")}
        B = {t: Month(-0.01, pd.Series({"x": -1.0}), pd.Series({"x": -1.01}),
                      0.0, 0.0, 0.0, "close")}
        W = pd.DataFrame({"A": 0.5, "B": 0.5}, index=[t])
        exp = p03.exposure_from_books({"A": A, "B": B}, W)
        self.assertAlmostEqual(exp.loc[t, "long_notional"], 0.0, places=12)
        self.assertAlmostEqual(exp.loc[t, "short_notional"], 0.0, places=12)

    def test_ls_net_matches_combined_net(self):
        from holdings_ledger import combined_net
        t = pd.Timestamp("2015-01-31")
        A = {t: Month(0.012, pd.Series({"x": 1.0}), pd.Series({"x": 1.012}),
                      0.0, 0.0, 0.002, "close")}
        W = pd.DataFrame({"A": 1.0}, index=[t])
        books = {"A": A}
        exp, details = p03.exposure_from_books(
            books, W, cost=0.001, return_details=True)
        cn = combined_net(books, W, cost=0.001, details=True)
        pd.testing.assert_frame_equal(details, cn, check_exact=True)
        self.assertAlmostEqual(exp.loc[t, "ls_net"], float(cn.loc[t, "net"]), places=12)
        legacy = p03.exposure_from_books(books, W, cost=0.001)
        pd.testing.assert_frame_equal(exp, legacy, check_exact=True)


class TestSharpe(unittest.TestCase):
    def test_total_capital_sharpe_ddof1(self):
        monthly, _ = p03.build_ledger(p03.toy_exposures(),
                                      p03.toy_rf_monthly(), p03.toy_config())
        e = (monthly["total_net"] - monthly["rf"]).values
        mean = sum(e) / len(e)
        var = sum((x - mean) ** 2 for x in e) / (len(e) - 1)
        expect = np.sqrt(12) * mean / np.sqrt(var)
        stats = p03.compare_calibers(monthly, "toy")
        got = float(stats.loc[stats["metric"] == "sharpe_rf_excess_STANDARD",
                              "total_capital"].iloc[0])
        self.assertAlmostEqual(got, expect, places=10)


class TestWarnGapFinancing(unittest.TestCase):
    """P1-3 反例：L=1.2/S=0.8/F=0.2 违规月资金缺口必须按 rf+spread 完整融资利率计息。"""

    def _violating(self, policy="warn"):
        cfg = p03.toy_config()          # spread 120bp → .001/月
        cfg.margin_violation_policy = policy
        # need = 1.2 + .5·.8 + .1·.2 − 1 = .62 > cap = .5·1.2 = .6 → 违规
        return p03.ledger_month(0.0, 1.2, 0.8, 0.2, 0.003, cfg,
                                short_mix={"large": 1.0, "mid": 0.0, "small": 0.0},
                                unborrowable_frac=0.0)

    def test_gap_truncation_and_negative_cash(self):
        r = self._violating()
        self.assertTrue(r["margin_violation"])
        self.assertAlmostEqual(r["borrowing"], 0.6, places=12)
        self.assertAlmostEqual(r["free_cash"], -0.02, places=12)

    def test_gap_charged_full_rf_plus_spread(self):
        """缺口 .02 的完整融资成本 = (rf+spread)·gap = .004·.02 = .00008。
        rf 部分经负 cash_interest（−.00006），利差经 violation_spread_cost（.00002）。"""
        r = self._violating()
        gap = 0.02
        rf, spread_m = 0.003, 0.001
        self.assertAlmostEqual(r["cash_interest"], -rf * gap, places=12)
        self.assertAlmostEqual(r["violation_spread_cost"], spread_m * gap, places=12)
        total_gap_cost = -r["cash_interest"] + r["violation_spread_cost"]
        self.assertAlmostEqual(total_gap_cost, (rf + spread_m) * gap, places=12)

    def test_mutation_rf_only_gap_caught(self):
        """变异防护：旧行为（缺口只收rf不收利差）会高估 total_net 恰好 spread·gap。"""
        r = self._violating()
        old_total = r["total_net"] + r["violation_spread_cost"]   # 植入旧错误
        self.assertAlmostEqual(old_total - r["total_net"], 0.001 * 0.02, places=12)
        self.assertGreater(old_total, r["total_net"])
        # 恒等式（含新分项）必须闭合；旧 total 代入残差必 >= 1e-10。
        comps = (r["ls_net"] + r["cash_interest"] + r["proceeds_interest"]
                 + r["short_margin_interest"] + r["futures_margin_interest"]
                 - r["financing_cost"] - r["violation_spread_cost"]
                 - r["borrow_fee"] - r["unborrowable_cost"]
                 - r["futures_basis_roll_cost"])
        self.assertAlmostEqual(r["total_net"], comps, places=12)
        self.assertGreater(abs(old_total - comps), 1e-10)

    def test_hand_total_violating_month(self):
        """封闭形式手算：ls=0 → total = .00074（独立第三重核对）。"""
        r = self._violating()
        # 利息池：cash −.00006 + proceeds .0024 + short_margin .0012 + fut_margin .00006
        # 成本：financing .004·.6=.0024 + gap利差 .00002 + fee .0005·.8=.0004
        #       + basis .0002·.2=.00004
        hand = 0.0 + (-0.00006 + 0.0024 + 0.0012 + 0.00006) \
            - (0.0024 + 0.00002 + 0.0004 + 0.00004)
        self.assertAlmostEqual(r["total_net"], hand, places=12)
        self.assertAlmostEqual(hand, 0.00074, places=12)

    def test_no_violation_zero_gap_cost(self):
        cfg = p03.toy_config()
        exp = p03.toy_exposures()
        for _, row in exp.iterrows():
            r = p03.ledger_month(row["ls_net"], row["long_notional"],
                                 row["short_notional"], row["futures_notional"],
                                 0.003, cfg)
            self.assertFalse(r["margin_violation"])
            self.assertAlmostEqual(r["violation_spread_cost"], 0.0, places=12)

    def test_build_ledger_warn_flags_violation_month(self):
        cfg = p03.toy_config()
        cfg.margin_violation_policy = "warn"
        exp = pd.DataFrame({
            "ls_net": [0.0], "long_notional": [1.2], "short_notional": [0.8],
            "futures_notional": [0.2],
            "mix_large": [1.0], "mix_mid": [0.0], "mix_small": [0.0],
            "unborrowable_frac": [0.0],
        }, index=pd.to_datetime(["2015-01-31"]))
        led, recon = p03.build_ledger(exp, p03.toy_rf_monthly(), cfg)
        self.assertEqual(recon["n_margin_violations"], 1)
        self.assertTrue(bool(led["margin_violation"].iloc[0]))
        self.assertGreater(float(led["violation_spread_cost"].iloc[0]), 0.0)

    def test_invalidate_policy_rejects_variant(self):
        """invalidate：违规变体判无效，build_ledger 必须 RuntimeError（不得评分）。"""
        cfg = p03.toy_config()
        cfg.margin_violation_policy = "invalidate"
        exp = pd.DataFrame({
            "ls_net": [0.0], "long_notional": [1.2], "short_notional": [0.8],
            "futures_notional": [0.2],
        }, index=pd.to_datetime(["2015-01-31"]))
        with self.assertRaises(RuntimeError):
            p03.build_ledger(exp, p03.toy_rf_monthly(), cfg)

    def test_bad_policy_raises(self):
        cfg = p03.toy_config()
        cfg.margin_violation_policy = "bogus"
        with self.assertRaises(ValueError):
            cfg.validate()


class TestNaNGuards(unittest.TestCase):
    """P2-2：mix_*/输入含 NaN 必须逐项报错（旧校验空真 → NaN 穿透硬对账）。"""

    def test_mix_nan_raises(self):
        cfg = p03.toy_config()
        with self.assertRaises(ValueError):
            p03.ledger_month(0.0, 1.0, 1.0, 0.0, 0.003, cfg,
                             short_mix={"large": np.nan, "mid": 0.5, "small": 0.5})

    def test_mix_sum_wrong_raises(self):
        cfg = p03.toy_config()
        with self.assertRaises(ValueError):
            p03.ledger_month(0.0, 1.0, 1.0, 0.0, 0.003, cfg,
                             short_mix={"large": 0.9, "mid": 0.5, "small": 0.5})

    def test_nonfinite_inputs_raise(self):
        cfg = p03.toy_config()
        for kwargs in ({"ls_net": np.nan}, {"rf": np.nan},
                       {"long_notional": np.nan}, {"short_notional": np.inf},
                       {"futures_notional": np.nan}):
            args = dict(ls_net=0.0, long_notional=1.0, short_notional=1.0,
                        futures_notional=0.0, rf=0.003)
            args.update(kwargs)
            with self.assertRaises(ValueError, msg=str(kwargs)):
                p03.ledger_month(cfg=cfg, **args)

    def test_unborrowable_nan_raises(self):
        cfg = p03.toy_config()
        with self.assertRaises(ValueError):
            p03.ledger_month(0.0, 1.0, 1.0, 0.0, 0.003, cfg,
                             unborrowable_frac=np.nan)

    def test_recon_finite_guard_catches_nan_total(self):
        """变异防护：若 total_net 被植入 NaN，硬对账必须报错（旧 max skipna 空真）。"""
        from unittest import mock
        real = p03.ledger_month

        def corrupt(*a, **k):
            r = real(*a, **k)
            r["total_net"] = np.nan
            r["resid_identity"] = np.nan
            return r

        with mock.patch.object(p03, "ledger_month", corrupt):
            with self.assertRaises(RuntimeError):
                p03.build_ledger(p03.toy_exposures(), p03.toy_rf_monthly(),
                                 p03.toy_config())


if __name__ == "__main__":
    unittest.main(verbosity=2)