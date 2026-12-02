# -*- coding: utf-8 -*-
"""C1 反例/变异/入口测试（轻量，不加载 CRSP）。

覆盖：实测 mix 手算、净空头净额口径、市值档断点退化、attach 硬闸门反例、
实测借券费>=统一（小盘集中）、自助可复现/显著性/配对结构、子集重配、
未来扰动不变（mix 只用形成日 t 及以前）、变异闸门（故意植入错误必抓）。
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

import c1_capital_efficient as c1
import p03_capital_ledger as p03
from holdings_ledger import Month, combined_net


class TestMeasuredMix(unittest.TestCase):
    def setUp(self):
        self.books = c1.toy_books_two_leg()
        self.W = c1.toy_weights()
        self.mcap = c1.toy_mcap()
        self.univ = c1.toy_univ()
        self.hand = c1.toy_hand_mix()

    def test_hand_mix(self):
        mix = c1.measured_short_mix(self.books, self.W, self.mcap, self.univ)
        r = mix.iloc[0]
        self.assertAlmostEqual(r["mix_small"], self.hand["mix_small"], places=9)
        self.assertAlmostEqual(r["mix_mid"], self.hand["mix_mid"], places=9)
        self.assertAlmostEqual(r["mix_large"], self.hand["mix_large"], places=9)
        self.assertAlmostEqual(r["short_notional"], self.hand["S"], places=9)

    def test_mix_sums_to_one(self):
        mix = c1.measured_short_mix(self.books, self.W, self.mcap, self.univ)
        s = mix[["mix_large", "mix_mid", "mix_small"]].sum(axis=1)
        self.assertTrue((s - 1.0).abs().max() < 1e-9)

    def test_universe_filter_changes_tiers(self):
        """P1-1 修复反例：宇宙外微盘不参与三分位断点。

        加 3 个微盘股 g/h/i（mcap=1/2/3）但 univ=False（不在 top3000）。
        若错误用全截面，断点会被微盘拉低 → a(100)/b(200) 可能升档。
        正确：宇宙内仍 a..f，断点不变，mix_small 仍=2/3。
        """
        mcap2 = self.mcap.copy()
        for nm, v in (("g", 1.0), ("h", 2.0), ("i", 3.0)):
            mcap2[nm] = v
        univ2 = self.univ.copy()
        for nm in ("g", "h", "i"):
            univ2[nm] = False
        mix = c1.measured_short_mix(self.books, self.W, mcap2, univ2)
        self.assertAlmostEqual(float(mix["mix_small"].iloc[0]),
                               self.hand["mix_small"], places=9)
        # 反证：若 univ 全 True（错误纳入微盘），断点改变 → mix_small 不同。
        univ_bad = univ2.copy()
        for nm in ("g", "h", "i"):
            univ_bad[nm] = True
        mix_bad = c1.measured_short_mix(self.books, self.W, mcap2, univ_bad)
        self.assertNotAlmostEqual(float(mix_bad["mix_small"].iloc[0]),
                                  self.hand["mix_small"], places=6)

    def test_net_short_netting(self):
        """跨腿同 permno 多空相消后取净空头（与 exposure_from_books 同口径）。"""
        # core 空 x=-0.6，另一腿多 x=+0.4 → 净空 x=-0.2（非毛空 0.6）。
        t = c1.TOY_DATES[0]
        b1 = {t: Month(0.0, pd.Series({"x": -0.6}), pd.Series({"x": -0.6}),
                       0.0, 0.0, 0.0, "close")}
        b2 = {t: Month(0.0, pd.Series({"x": 0.4}), pd.Series({"x": 0.4}),
                       0.0, 0.0, 0.0, "close")}
        books = {"L1": b1, "L2": b2}
        W = pd.DataFrame({"L1": [1.0], "L2": [1.0]}, index=[t])
        short = c1.net_short_by_name(books, W.loc[t], t)
        self.assertAlmostEqual(short[("close", "x")], 0.2, places=9)
        exp = p03.exposure_from_books(books, W, cost=c1.COST)
        self.assertAlmostEqual(float(exp["short_notional"].iloc[0]), 0.2, places=9)

    def test_size_tiers_degenerate(self):
        q33, q66 = c1.size_tiers(pd.Series([100.0, np.nan]))
        self.assertTrue(np.isnan(q33) and np.isnan(q66))

    def test_size_tiers_breakpoints(self):
        q33, q66 = c1.size_tiers(pd.Series([100., 200., 300., 400., 500., 600.]))
        self.assertAlmostEqual(q33, self.hand["q33"], places=6)
        self.assertAlmostEqual(q66, self.hand["q66"], places=6)

    def test_no_short_month(self):
        """纯多头月：S=0，mix=(1,0,0)，borrow_fee=0。"""
        t = c1.TOY_DATES[0]
        b = {t: Month(0.01, pd.Series({"f": 1.0}), pd.Series({"f": 1.01}),
                      0.0, 0.0, 0.0, "close")}
        books = {"L": b}
        W = pd.DataFrame({"L": [1.0]}, index=[t])
        mix = c1.measured_short_mix(books, W, self.mcap, self.univ)
        self.assertEqual(float(mix["short_notional"].iloc[0]), 0.0)
        self.assertAlmostEqual(float(mix["mix_large"].iloc[0]), 1.0)

    def test_future_mcap_perturbation_invariant(self):
        """未来扰动（P2-2 加固：秩改变型，非均匀缩放）：反转未来行截面秩。

        均匀缩放对三分位秩不变 → 即使偷看未来也抓不到。改用列反转（秩改变）：
        正确实现 t0 mix 不变；若实现偷看未来行（shift(-1)），t0 mix 必变 → 可检出。
        """
        mix0 = c1.measured_short_mix(self.books, self.W, self.mcap, self.univ)
        mcap2 = self.mcap.copy()
        # 反转未来 rows 的列顺序（截面秩改变，非均匀缩放）。
        mcap2.iloc[1:] = mcap2.iloc[1:].iloc[:, ::-1].to_numpy()
        mix1 = c1.measured_short_mix(self.books, self.W, mcap2, self.univ)
        pd.testing.assert_series_equal(mix0.iloc[0], mix1.iloc[0])
        # 反证检出力：秩改变扰动确实改变了未来月 mix（证明扰动非秩不变）。
        self.assertFalse(np.allclose(mix0.iloc[1:]["mix_small"].values,
                                     mix1.iloc[1:]["mix_small"].values))

    def test_missing_book_month_skipped(self):
        """某腿缺 book 月 → 跳过（与 exposure_from_books 同，不静默错算）。"""
        books = {"core": self.books["core"], "small": {}}
        mix = c1.measured_short_mix(books, self.W, self.mcap, self.univ)
        self.assertEqual(len(mix), 0)

    def test_out_of_universe_short_by_actual_mcap(self):
        """宇宙外空头按实际 mcap 分类（微盘自然归 small），非盲目整月回退。

        加 g（mcap=5，univ=False，rank>3000 微盘）为空头。宇宙内 a..f 断点仍有限
        → 不整月回退；g 实际 mcap=5<q33 → 归 small；n_out_univ 计数=1。
        """
        t = c1.TOY_DATES[0]
        # core 空 a(宇宙内,100) + g(宇宙外,5)；权重各 0.5 → 净空 a=0.25,g=0.25。
        b = {t: Month(0.0, pd.Series({"a": -0.5, "g": -0.5}),
                      pd.Series({"a": -0.5, "g": -0.5}), 0.0, 0.0, 0.0, "close")}
        books = {"L": b}
        W = pd.DataFrame({"L": [1.0]}, index=[t])
        mcap2 = self.mcap.copy()
        mcap2["g"] = 5.0
        univ2 = self.univ.copy()
        univ2["g"] = False
        mix = c1.measured_short_mix(books, W, mcap2, univ2)
        r = mix.iloc[0]
        # a=100<q33(266.67)→small, g=5<q33→small ⇒ mix_small=1.0
        self.assertAlmostEqual(float(r["mix_small"]), 1.0, places=9)
        self.assertEqual(int(r["n_out_univ"]), 1)
        self.assertFalse(bool(r["fallback_uniform"]))  # 断点有限，非整月回退


class TestAttachGates(unittest.TestCase):
    def setUp(self):
        self.books = c1.toy_books_two_leg()
        self.W = c1.toy_weights()
        self.mcap = c1.toy_mcap()
        self.exp = p03.exposure_from_books(self.books, self.W, cost=c1.COST)
        self.mix = c1.measured_short_mix(self.books, self.W, self.mcap, c1.toy_univ())

    def test_attach_ok(self):
        out = c1.attach_measured_mix(self.exp, self.mix)
        self.assertIn("mix_small", out.columns)

    def test_S_mismatch_raises(self):
        bad = self.mix.copy()
        bad["short_notional"] = bad["short_notional"] + 0.5
        with self.assertRaises(RuntimeError):
            c1.attach_measured_mix(self.exp, bad)

    def test_mix_sum_not_one_raises(self):
        bad = self.mix.copy()
        bad["mix_small"] = bad["mix_small"] + 0.1
        with self.assertRaises(RuntimeError):
            c1.attach_measured_mix(self.exp, bad)

    def test_missing_month_raises(self):
        bad = self.mix.iloc[:1]  # 缺后两月
        with self.assertRaises(RuntimeError):
            c1.attach_measured_mix(self.exp, bad)

    def test_mutation_gross_short_caught(self):
        """变异：若用毛空头（/net 前）→ S 与 exposure 不一致，闸门必抓。"""
        # 构造跨腿多空相消场景，毛空 != 净空。
        t = c1.TOY_DATES[0]
        b1 = {t: Month(0.0, pd.Series({"x": -0.6}), pd.Series({"x": -0.6}),
                       0.0, 0.0, 0.0, "close")}
        b2 = {t: Month(0.0, pd.Series({"x": 0.4}), pd.Series({"x": 0.4}),
                       0.0, 0.0, 0.0, "close")}
        books = {"L1": b1, "L2": b2}
        W = pd.DataFrame({"L1": [1.0], "L2": [1.0]}, index=[t])
        exp = p03.exposure_from_books(books, W, cost=c1.COST)
        # 毛空头（错误）= 0.6，净空头（正确）= 0.2
        gross_mix = pd.DataFrame({"mix_large": [0.0], "mix_mid": [0.0],
                                  "mix_small": [1.0], "short_notional": [0.6],
                                  "n_short_names": [1], "fallback_uniform": [False]},
                                 index=[t]).rename_axis("date")
        with self.assertRaises(RuntimeError):
            c1.attach_measured_mix(exp, gross_mix)


class TestBorrowFee(unittest.TestCase):
    def test_measured_ge_uniform_when_small_heavy(self):
        books = c1.toy_books_two_leg()
        W = c1.toy_weights()
        mcap = c1.toy_mcap()
        rf_m = c1.toy_rf_m()
        exp = p03.exposure_from_books(books, W, cost=c1.COST)
        mix = c1.measured_short_mix(books, W, mcap, c1.toy_univ())
        exp_m = c1.attach_measured_mix(exp, mix)
        cfg = p03.CapitalConfig(borrow_tiers_bp={"large": 60., "mid": 120., "small": 240.},
                                short_mix={"large": 0.4, "mid": 0.3, "small": 0.3},
                                margin_violation_policy="warn")
        led_u, _ = p03.build_ledger(exp, rf_m, cfg)
        led_m, _ = p03.build_ledger(exp_m, rf_m, cfg)
        self.assertGreaterEqual(float(led_m["borrow_fee"].iloc[0]),
                                float(led_u["borrow_fee"].iloc[0]) - 1e-12)

    def test_mutation_reversed_tiers_caught(self):
        """变异（P2-8 加固：实跑反转规则）：small=顶1/3 → mix_small 由 2/3 变 0。

        正确实现 a(100)/b(200) 归 small；反转后 a/b 归 large → mix_small=0。
        断言正确 mix_small=2/3 且与反转实现不同 → 手算闸门具真实变异检出力。
        """
        books = c1.toy_books_two_leg()
        W = c1.toy_weights()
        mcap = c1.toy_mcap()
        mix = c1.measured_short_mix(books, W, mcap, c1.toy_univ())
        hand = c1.toy_hand_mix()
        self.assertAlmostEqual(float(mix["mix_small"].iloc[0]), hand["mix_small"], places=9)
        # 实跑反转档变异：small=cap>=q66, large=cap<q33（与正确相反）。
        mc = mcap.iloc[0]
        q33, q66 = c1.size_tiers(mc)
        short = c1.net_short_by_name(books, W.iloc[0], c1.TOY_DATES[0])
        rev = {"large": 0.0, "mid": 0.0, "small": 0.0}
        for (clock, k), v in short.items():
            cap = mc.get(k)
            if cap >= q66:      # 反转：大市值归 small
                rev["small"] += v
            elif cap >= q33:
                rev["mid"] += v
            else:               # 反转：小市值归 large
                rev["large"] += v
        S = sum(rev.values())
        rev_small = rev["small"] / S
        self.assertAlmostEqual(rev_small, 0.0, places=9)   # a/b/c 全 <q66 → 反转 small=0
        self.assertNotAlmostEqual(float(mix["mix_small"].iloc[0]), rev_small, places=6)


class TestBootstrap(unittest.TestCase):
    def test_reproducible(self):
        a, b = c1.toy_excess_pair()
        r1 = c1.paired_block_bootstrap(a, b, reps=200, seed=c1.BOOT_SEED)
        r2 = c1.paired_block_bootstrap(a, b, reps=200, seed=c1.BOOT_SEED)
        self.assertEqual(r1["d_sharpe_lo"], r2["d_sharpe_lo"])
        self.assertEqual(r1["d_sharpe_hi"], r2["d_sharpe_hi"])

    def test_different_seed_differs(self):
        a, b = c1.toy_excess_pair()
        r1 = c1.paired_block_bootstrap(a, b, reps=200, seed=1)
        r2 = c1.paired_block_bootstrap(a, b, reps=200, seed=2)
        self.assertNotEqual(r1["d_sharpe_lo"], r2["d_sharpe_lo"])

    def test_significant_pair(self):
        """a 明显优于 b（同期相关+恒定正差）→ CI 应不含 0（sig=True）。"""
        rng = np.random.default_rng(3)
        idx = pd.period_range("2015-01", periods=60, freq="M").to_timestamp(how="end")
        common = rng.normal(0.004, 0.015, 60)
        a = pd.Series(common + 0.004, index=idx)
        b = pd.Series(common, index=idx)
        r = c1.paired_block_bootstrap(a, b, reps=500, seed=c1.BOOT_SEED)
        self.assertTrue(r["sig_sharpe"])
        self.assertGreater(r["d_sharpe_lo"], 0)

    def test_null_pair_not_significant(self):
        """a=b（完全相同）→ ΔSharpe=0，CI 含 0，sig=False。"""
        a, _ = c1.toy_excess_pair()
        r = c1.paired_block_bootstrap(a, a.copy(), reps=300, seed=c1.BOOT_SEED)
        self.assertAlmostEqual(r["d_sharpe"], 0.0, places=9)
        self.assertFalse(r["sig_sharpe"])

    def test_short_sample_nan(self):
        a = pd.Series([0.01, 0.02], index=pd.to_datetime(["2015-01-31", "2015-02-28"]))
        r = c1.paired_block_bootstrap(a, a)
        self.assertTrue(np.isnan(r["d_sharpe"]))


class TestSubsetReweight(unittest.TestCase):
    def test_drop_leg_changes_weights(self):
        books = c1.toy_books_two_leg()
        W_full = c1.toy_weights()
        hold_ns = {"core": books["core"]}
        W_ns = pd.DataFrame({"core": [1.0, 1.0, 1.0]}, index=c1.TOY_DATES)
        port_full = combined_net(books, W_full, cost=c1.COST).dropna()
        port_ns = combined_net(hold_ns, W_ns, cost=c1.COST).dropna()
        self.assertEqual(len(port_full), 3)
        self.assertEqual(len(port_ns), 3)
        # 去 small 腿后组合净收益序列改变（small 贡献非零）。
        self.assertFalse(np.allclose(port_full.values, port_ns.values))

    def test_subsets_economically_motivated(self):
        """子集定义：base5 全腿；no_small 去 small；core_ipca 仅两价值腿。"""
        self.assertEqual(c1.SUBSETS["base5"], c1.LEGS)
        self.assertNotIn("small", c1.SUBSETS["no_small"])
        self.assertEqual(c1.SUBSETS["core_ipca"], ["core", "ipca"])
        self.assertNotIn("small", c1.SUBSETS["no_small_no_neiss"])
        self.assertNotIn("neissQ", c1.SUBSETS["no_small_no_neiss"])


class TestCaliber(unittest.TestCase):
    def test_pure_diagnostic_no_rf_subtraction(self):
        """纯 P&L 诊断 Sharpe = √12·mean/std（不减 rf），与 capital 行区分。"""
        books = c1.toy_books_two_leg()
        W = c1.toy_weights()
        rf_m = c1.toy_rf_m()
        met, mon = c1.pure_run(books, W, rf_m)
        self.assertIn("sharpe_pure_pnl_DIAGNOSTIC", met)
        self.assertNotIn("sharpe_rf_excess_STANDARD", met)

    def test_capital_has_standard_sharpe(self):
        books = c1.toy_books_two_leg()
        W = c1.toy_weights()
        rf_m = c1.toy_rf_m()
        cfg = p03.CapitalConfig(margin_violation_policy="warn")
        met, sub, _ = c1.capital_run(books, W, rf_m, cfg, None, None, measured=False)
        self.assertIn("sharpe_rf_excess_STANDARD", met)


if __name__ == "__main__":
    unittest.main(verbosity=2)