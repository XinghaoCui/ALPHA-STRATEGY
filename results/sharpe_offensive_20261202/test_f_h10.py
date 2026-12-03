# -*- coding: utf-8 -*-
"""F-H10 单测：原式手算 / PIT 复权恒等 / 前视扰动 / 缺失反例 / 恒等与中性闸门变异。

全部合成数据，不载 CRSP。独立参照用 scipy.rankdata + numpy.std/corrcoef，
不复用 alpha_ops，避免"自己验自己"。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import f_h10_wq40_fidelity as h
from factors import FactorData
from holdings_ledger import Month


def make_case(n=12, ndays=45, seed=3, n_nonuniv=2):
    days = pd.bdate_range("2020-01-01", periods=ndays)
    rebal = pd.DatetimeIndex(days.to_series().groupby([days.year, days.month]).max().values)
    cols = [f"1{i:04d}" for i in range(n)]
    rng = np.random.default_rng(seed)
    close = pd.DataFrame(50.0 * np.cumprod(1 + rng.normal(0, 0.02, (ndays, n)), axis=0),
                         index=days, columns=cols)
    ret = close.pct_change().fillna(0.0)
    mc = pd.DataFrame(1e8, index=days, columns=cols)
    dv = pd.DataFrame(1e7, index=days, columns=cols)
    ff = pd.DataFrame({"mktrf": 0.0, "rf": 0.0}, index=days)
    univ = pd.DataFrame(True, index=rebal, columns=cols)
    if n_nonuniv:
        univ.iloc[:, :n_nonuniv] = False
    d = FactorData(close, ret, mc, dv, ff, rebal, univ)
    high = (close.values * rng.uniform(1.0, 1.03, (ndays, n))).astype(np.float32)
    vol = rng.uniform(1e5, 1e7, (ndays, n)).astype(np.float32)
    panels = {"high": high, "vol": vol,
              "cfacpr": np.ones((ndays, n), dtype=np.float32),
              "cfacshr": np.ones((ndays, n), dtype=np.float32)}
    return d, panels


def independent_v0(panels, i, n):
    """独立参照：逐日全截面百分位秩 → 时序 Pearson，取负。"""
    s = slice(i - 9, i + 1)
    hi = np.asarray(panels["high"][s], dtype=float)
    vo = np.asarray(panels["vol"][s], dtype=float)
    rh = np.array([rankdata(hi[k]) / n for k in range(10)])
    rv = np.array([rankdata(vo[k]) / n for k in range(10)])
    return np.array([-np.corrcoef(rh[:, k], rv[:, k])[0, 1] for k in range(n)])


def independent_faithful(ph, pv, n):
    """独立参照原式：(-1*rank(stddev(high,10))) * correlation(high,volume,10)。"""
    sd = np.std(ph, axis=0, ddof=1)
    rk = rankdata(sd) / n
    corr = np.array([np.corrcoef(ph[:, k], pv[:, k])[0, 1] for k in range(n)])
    return (-1.0 * rk) * corr


class TestPIT(unittest.TestCase):
    def test_pit_no_action_equals_raw(self):
        d, p = make_case()
        i = 30
        ph, pv = h.pit_window(p, i)
        np.testing.assert_allclose(ph, np.asarray(p["high"][i - 9:i + 1], float), rtol=0, atol=0)
        np.testing.assert_allclose(pv, np.asarray(p["vol"][i - 9:i + 1], float), rtol=0, atol=0)

    def test_pit_hand_computation_split(self):
        """1:5 反向拆股在窗口内：cfacpr 0.2→1.0，pit_high = high*cfacpr_i/cfacpr_t。"""
        d, p = make_case(n=12)
        p["cfacpr"][:30, 0] = 0.2
        p["cfacshr"][:30, 0] = 0.2
        i = 34                                   # 窗口 [25,34] 跨越第30日拆股
        ph, pv = h.pit_window(p, i)
        hi = np.asarray(p["high"][i - 9:i + 1], float)
        vo = np.asarray(p["vol"][i - 9:i + 1], float)
        cp = np.asarray(p["cfacpr"][i - 9:i + 1], float)
        cs = np.asarray(p["cfacshr"][i - 9:i + 1], float)
        exp_h = hi[:, 0] * (float(p["cfacpr"][i, 0]) / cp[:, 0])
        exp_v = vo[:, 0] * (cs[:, 0] / float(p["cfacshr"][i, 0]))
        np.testing.assert_allclose(ph[:, 0], exp_h, rtol=1e-12, atol=0)
        np.testing.assert_allclose(pv[:, 0], exp_v, rtol=1e-12, atol=0)
        # 拆股前 raw high 被放大 5 倍到拆股后基准；量被缩小 5 倍
        self.assertAlmostEqual(ph[0, 0] / hi[0, 0], 5.0, places=5)
        self.assertAlmostEqual(pv[0, 0] / vo[0, 0], 0.2, places=5)
        # 其余股票无公司行动 → 不变
        np.testing.assert_allclose(ph[:, 1:], hi[:, 1:], rtol=0, atol=0)

    def test_pit_equals_adjhigh_when_i_after_all_actions(self):
        d, p = make_case()
        p["cfacpr"][:30, 0] = 0.2
        i = 40
        ph, _ = h.pit_window(p, i)
        adj = np.asarray(p["high"][i - 9:i + 1], float) / np.asarray(p["cfacpr"][i - 9:i + 1], float)
        np.testing.assert_allclose(ph[:, 0], adj[:, 0], rtol=1e-6)

    def test_pit_rejects_bad_factors(self):
        for bad in (0.0, -1.0, np.nan, np.inf):
            d, p = make_case()
            p["cfacpr"][28, 0] = bad
            ph, _ = h.pit_window(p, 34)
            self.assertTrue(np.isnan(ph[3, 0]), f"cfacpr={bad} 未置 NaN")
            d, p = make_case()
            p["cfacshr"][28, 1] = bad
            _, pv = h.pit_window(p, 34)
            self.assertTrue(np.isnan(pv[3, 1]), f"cfacshr={bad} 未置 NaN")

    def test_pit_window_end_factor_bad(self):
        d, p = make_case()
        p["cfacpr"][34, 2] = 0.0
        ph, _ = h.pit_window(p, 34)
        self.assertTrue(np.isnan(ph[:, 2]).all())

    def test_pit_short_window_raises(self):
        d, p = make_case()
        with self.assertRaises(ValueError):
            h.pit_window(p, 8)

    def test_pit_nan_price_stays_nan(self):
        d, p = make_case()
        p["high"][28, 3] = np.nan
        ph, _ = h.pit_window(p, 34)
        self.assertTrue(np.isnan(ph[3, 3]))


class TestSignals(unittest.TestCase):
    def test_v0_matches_independent_full_crosssection(self):
        """V0 = 生产式；秩用全 12 截面（含 2 只非 universe），独立 rankdata 参照。"""
        d, p = make_case(n=12, n_nonuniv=2)
        sig, _ = h.wq40_signals(d, p)
        for j, t in enumerate(d.rebal):
            i = d.close.index.get_loc(t)
            if i < 9:
                continue
            exp = independent_v0(p, i, 12)
            got = sig["V0_prod"].loc[t].to_numpy()
            cidx = np.where(d.univ.iloc[j].values)[0]
            np.testing.assert_allclose(got[cidx], exp[cidx], rtol=1e-12, atol=1e-12)
            self.assertTrue(np.isnan(got[~d.univ.iloc[j].values]).all())

    def test_faithful_matches_original_formula_by_hand(self):
        """V1 = (-1*rank(stddev(high,10)))*corr(high,volume,10)，无公司行动时 PIT=raw。"""
        d, p = make_case(n=12, n_nonuniv=2)
        sig, _ = h.wq40_signals(d, p)
        for j, t in enumerate(d.rebal):
            i = d.close.index.get_loc(t)
            if i < 9:
                continue
            ph, pv = h.pit_window(p, i)
            exp = independent_faithful(ph, pv, 12)
            got = sig["V1_faithful"].loc[t].to_numpy()
            cidx = np.where(d.univ.iloc[j].values)[0]
            np.testing.assert_allclose(got[cidx], exp[cidx], rtol=1e-10, atol=1e-12)

    def test_multiplier_isolation_identities(self):
        """V2 = V0 × cs_rank(ts_std(raw_high))；V1 = V3 × cs_rank(ts_std(pit_high))。"""
        import alpha_ops as ops
        d, p = make_case(n=12, n_nonuniv=2)
        sig, _ = h.wq40_signals(d, p)
        for j, t in enumerate(d.rebal):
            i = d.close.index.get_loc(t)
            if i < 9:
                continue
            cidx = np.where(d.univ.iloc[j].values)[0]
            hi = np.asarray(p["high"][i - 9:i + 1], float)
            ph, _ = h.pit_window(p, i)
            m_raw = ops.cs_rank(ops.ts_std(hi, ddof=1, min_obs=8))
            m_pit = ops.cs_rank(ops.ts_std(ph, ddof=1, min_obs=8))
            v0 = sig["V0_prod"].loc[t].to_numpy()
            v2 = sig["V2_mult_rank"].loc[t].to_numpy()
            v1 = sig["V1_faithful"].loc[t].to_numpy()
            v3 = sig["V3_pearson"].loc[t].to_numpy()
            np.testing.assert_allclose(v2[cidx], (m_raw * v0)[cidx], rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(v1[cidx], (m_pit * v3)[cidx], rtol=1e-12, atol=1e-14)

    def test_std_uses_ddof1(self):
        import alpha_ops as ops
        rng = np.random.default_rng(5)
        W = rng.normal(10, 2, (10, 4))
        np.testing.assert_allclose(ops.ts_std(W, ddof=1, min_obs=8),
                                   np.std(W, axis=0, ddof=1), rtol=1e-12)

    def test_min_obs_guard(self):
        d, p = make_case(n=12, n_nonuniv=0)
        p["high"][36:44, 0] = np.nan            # 末窗[35,44]内仅 2 个有效观测
        sig, _ = h.wq40_signals(d, p)
        t = d.rebal[-1]
        i = d.close.index.get_loc(t)
        self.assertGreaterEqual(i, 44)
        for v in ("V0_prod", "V1_faithful", "V3_pearson"):
            self.assertTrue(np.isnan(sig[v].loc[t].iloc[0]), f"{v} min_obs 未守住")

    def test_placebo_is_permutation_and_seed_reproducible(self):
        d, p = make_case(n=12, n_nonuniv=0)
        s1, _ = h.wq40_signals(d, p, seed=h.SEED)
        s2, _ = h.wq40_signals(d, p, seed=h.SEED)
        s3, _ = h.wq40_signals(d, p, seed=h.SEED + 1)
        pd.testing.assert_frame_equal(s1["V5_placebo"], s2["V5_placebo"])
        self.assertFalse(np.allclose(s1["V5_placebo"].fillna(-9), s3["V5_placebo"].fillna(-9)))
        # 安慰剂与 V1 的相关项相同、乘子被置换 → 一般不等
        self.assertFalse(np.allclose(s1["V5_placebo"].fillna(-9), s1["V1_faithful"].fillna(-9)))

    def test_no_lookahead_perturbation(self):
        """扰动 cutoff 之后的所有日频数据 → cutoff 当日及之前的信号逐位不变。"""
        d, p = make_case(n=12, ndays=90, n_nonuniv=0)
        base, _ = h.wq40_signals(d, p)
        cut = 70
        p2 = {k: v.copy() for k, v in p.items()}
        rng = np.random.default_rng(99)
        for k in p2:
            p2[k][cut + 1:] = rng.uniform(0.1, 5.0, p2[k][cut + 1:].shape).astype(np.float32)
        pert, _ = h.wq40_signals(d, p2)
        kept = [t for t in d.rebal if d.close.index.get_loc(t) <= cut]
        self.assertGreater(len(kept), 0)
        for v in h.VARIANTS:
            a = base[v].loc[kept].to_numpy()
            b = pert[v].loc[kept].to_numpy()
            np.testing.assert_array_equal(a, b, err_msg=f"{v} 前视：未来扰动改写了历史信号")

    def test_short_history_row_nan(self):
        d, p = make_case(n=12, ndays=45, n_nonuniv=0)
        sig, _ = h.wq40_signals(d, p)
        early = [t for t in d.rebal if d.close.index.get_loc(t) < 9]
        for t in early:
            self.assertTrue(sig["V0_prod"].loc[t].isna().all())

    def test_coverage_diag(self):
        d, p = make_case(n=12, n_nonuniv=2)
        _, diag = h.wq40_signals(d, p)
        self.assertGreater(diag["windows"], 0)
        for v in h.VARIANTS:
            self.assertGreater(diag[v]["coverage"], 0.5)
            self.assertEqual(diag[v]["n_universe_obs"], diag["universe_stockwindows"])
        self.assertEqual(diag["split_cfacpr_stockwindows"], 0)

    def test_constant_rank_nan_is_intended_guard(self):
        """秩恒定→方差0→ts_corr NaN（生产同款守卫）；Pearson 用水平值仍有限。

        这是秩相关与水平相关的真实覆盖差异，不是缺陷：相对位置长期不变的股票
        在秩相关下无定义，在 Pearson 下仍有信息。
        """
        d, p = make_case(n=12, n_nonuniv=0)
        # 恒为全截面最高价（秩恒=1.0）但价格水平仍波动 → 只触发秩零方差，不触发水平零方差
        p["high"][:, 0] = (1e6 * (1.0 + 0.01 * np.sin(np.arange(len(p["high"]))))).astype(np.float32)
        sig, _ = h.wq40_signals(d, p)
        t = d.rebal[-1]
        for v in ("V0_prod", "V2_mult_rank", "V4_data_ctrl"):
            self.assertTrue(np.isnan(sig[v].loc[t].iloc[0]), f"{v} 零方差秩未置 NaN")
        for v in ("V1_faithful", "V3_pearson", "V5_placebo"):
            self.assertTrue(np.isfinite(sig[v].loc[t].iloc[0]), f"{v} Pearson 不应因秩恒定而缺失")


class TestGates(unittest.TestCase):
    def _books(self):
        d, p = make_case(n=60, ndays=160, n_nonuniv=0)
        sig, _ = h.wq40_signals(d, p)
        books, targets = h.build_books(d, sig)
        return d, books, targets

    def test_books_quarterly_next_close_neutral(self):
        """账本按自然月出账；**决策日**必须恰为季末，且只在决策日刷新为 $1/side 中性。

        非决策月的 Month.target 是漂移旧库存（holdings_ledger.target_book:88,108），
        本来就不美元中性——这是连续持仓账本语义，不是缺陷。
        """
        d, books, _ = self._books()
        q = set(d.rebal[d.rebal.month % 3 == 0])
        me = set(pd.DatetimeIndex(d.close.index.to_series().groupby(
            [d.close.index.year, d.close.index.month]).max().values))
        for nm, b in books.items():
            self.assertTrue(q <= set(b), f"{nm} 缺季末决策日")
            self.assertTrue(set(b) <= me, f"{nm} 账本键不是自然月末")
            fresh = set()
            for t, m in b.items():
                lg = float(m.target[m.target > 0].sum())
                sh = float(m.target[m.target < 0].sum())
                if abs(lg - 1.0) < 1e-8 and abs(sh + 1.0) < 1e-8:
                    fresh.add(t)
            self.assertEqual(fresh, q & set(b), f"{nm} 刷新日不是季末集合")
            self.assertLess(h.assert_dollar_neutral(b, sorted(q)), 1e-8)

    def test_construction_gate_complete_prices(self):
        d, books, targets = self._books()
        q = d.rebal[d.rebal.month % 3 == 0]
        for nm, b in books.items():
            r = h.assert_book_construction(d, b, targets[nm], q)
            self.assertEqual(r["n_zeroed_untradable"], 0)
            self.assertLess(r["max_unexplained_deviation"], 1e-12)
            self.assertAlmostEqual(r["min_long_side"], 1.0, places=10)
            self.assertAlmostEqual(r["min_short_side"], 1.0, places=10)

    def test_construction_gate_explains_untradable_zeroing(self):
        """次日收盘缺失 → 生产置零 → 旧中性闸门误报，新构造闸门通过且偏差被完全解释。"""
        d, p = make_case(n=60, ndays=160, n_nonuniv=0)
        sig, _ = h.wq40_signals(d, p)
        books, targets = h.build_books(d, sig)
        q = list(d.rebal[d.rebal.month % 3 == 0])
        nm = "V0_prod"
        t0 = q[0]
        i = d.close.index.get_loc(t0)
        tg = targets[nm][t0]
        longs = list(tg[tg > 0].index)
        shorts = list(tg[tg < 0].index)
        # 长侧挖空1只、短侧挖空2只的次日收盘
        for name in [longs[0], shorts[0], shorts[1]]:
            d.close.iloc[i + 1, d.close.columns.get_loc(name)] = np.nan
        books2, targets2 = h.build_books(d, sig)
        with self.assertRaises(RuntimeError):
            h.assert_dollar_neutral(books2[nm], q)          # 旧闸门在真实机制下误报
        r = h.assert_book_construction(d, books2[nm], targets2[nm], q)
        self.assertGreaterEqual(r["n_zeroed_untradable"], 3)
        self.assertLess(r["max_unexplained_deviation"], 1e-12)
        self.assertLess(r["min_long_side"], 1.0)
        self.assertLess(r["min_short_side"], 1.0)

    def test_construction_gate_catches_unexplained_deviation(self):
        """权重扰动但无对应不可成交名字 → 偏差无法解释 → 必须 raise。"""
        d, books, targets = self._books()
        q = d.rebal[d.rebal.month % 3 == 0]
        nm = "V0_prod"
        good = books[nm]
        t0 = sorted(set(good) & set(q))[0]
        m = good[t0]
        tgt = m.target.copy()
        pos = tgt > 0
        tgt.loc[pos] = tgt.loc[pos] * 1.05        # 长侧放大5%，无置零可解释
        bad = dict(good)
        bad[t0] = Month(m.gross, tgt, m.end_value, m.internal_cost, m.internal_turnover,
                        m.overnight_carry, m.execution_clock)
        with self.assertRaises(RuntimeError):
            h.assert_book_construction(d, bad, targets[nm], q)

    def test_construction_gate_catches_name_set_change(self):
        d, books, targets = self._books()
        q = d.rebal[d.rebal.month % 3 == 0]
        nm = "V0_prod"
        good = books[nm]
        t0 = sorted(set(good) & set(q))[0]
        m = good[t0]
        bad = dict(good)
        bad[t0] = Month(m.gross, m.target.iloc[1:], m.end_value, m.internal_cost,
                        m.internal_turnover, m.overnight_carry, m.execution_clock)
        with self.assertRaises(RuntimeError):
            h.assert_book_construction(d, bad, targets[nm], q)

    def test_construction_gate_catches_zero_checked(self):
        d, books, targets = self._books()
        with self.assertRaises(RuntimeError):
            h.assert_book_construction(d, books["V0_prod"], targets["V0_prod"], [])

    def test_identity_gate_catches_weight_perturbation(self):
        d, books, _ = self._books()
        good = books["V0_prod"]
        t0 = sorted(good)[0]
        m = good[t0]
        tgt = m.target.copy(); tgt.iloc[0] += 1e-6
        bad = dict(good); bad[t0] = Month(m.gross, tgt, m.end_value, m.internal_cost,
                                         m.internal_turnover, m.overnight_carry, m.execution_clock)
        with self.assertRaises(RuntimeError):
            h.assert_v0_identity(bad, good)

    def test_identity_gate_catches_name_set_change(self):
        d, books, _ = self._books()
        good = books["V0_prod"]
        t0 = sorted(good)[0]
        m = good[t0]
        tgt = m.target.iloc[1:]
        bad = dict(good); bad[t0] = Month(m.gross, tgt, m.end_value, m.internal_cost,
                                         m.internal_turnover, m.overnight_carry, m.execution_clock)
        with self.assertRaises(RuntimeError):
            h.assert_v0_identity(bad, good)

    def test_identity_gate_catches_date_set_change(self):
        d, books, _ = self._books()
        good = books["V0_prod"]
        bad = {t: m for t, m in good.items() if t != sorted(good)[0]}
        with self.assertRaises(RuntimeError):
            h.assert_v0_identity(bad, good)

    def test_identity_gate_catches_clock_change(self):
        d, books, _ = self._books()
        good = books["V0_prod"]
        t0 = sorted(good)[0]
        m = good[t0]
        bad = dict(good); bad[t0] = Month(m.gross, m.target, m.end_value, m.internal_cost,
                                         m.internal_turnover, m.overnight_carry, "close")
        with self.assertRaises(RuntimeError):
            h.assert_v0_identity(bad, good)

    def test_identity_gate_passes_on_copy(self):
        d, books, _ = self._books()
        self.assertEqual(h.assert_v0_identity(books["V0_prod"], books["V0_prod"]), 0.0)

    def test_neutral_gate_catches_one_sided(self):
        d, books, _ = self._books()
        good = books["V0_prod"]
        t0 = sorted(good)[0]
        m = good[t0]
        tgt = m.target[m.target > 0]
        bad = dict(good); bad[t0] = Month(m.gross, tgt, m.end_value, m.internal_cost,
                                         m.internal_turnover, m.overnight_carry, m.execution_clock)
        q = d.rebal[d.rebal.month % 3 == 0]
        with self.assertRaises(RuntimeError):
            h.assert_dollar_neutral(bad, q)

    def test_neutral_gate_catches_unequal_sides(self):
        d, books, _ = self._books()
        good = books["V0_prod"]
        t0 = sorted(good)[0]
        m = good[t0]
        tgt = m.target.copy()
        pos = tgt > 0
        tgt.loc[pos] = tgt.loc[pos] * 1.1
        bad = dict(good); bad[t0] = Month(m.gross, tgt, m.end_value, m.internal_cost,
                                         m.internal_turnover, m.overnight_carry, m.execution_clock)
        q = d.rebal[d.rebal.month % 3 == 0]
        with self.assertRaises(RuntimeError):
            h.assert_dollar_neutral(bad, q)


class TestManifest(unittest.TestCase):
    def test_required_inputs_exist(self):
        missing = [str(p) for p in h.required_inputs() if not p.exists()]
        self.assertEqual(missing, [], f"manifest 缺失: {missing}")

    def test_variants_and_port_variants_consistent(self):
        self.assertEqual(h.VARIANTS[0], "V0_prod")
        self.assertIn("V1_faithful", h.VARIANTS)
        self.assertEqual(set(h.PORT_VARIANTS) - {"base", "no_wq40"}, set(h.VARIANTS[1:]))


if __name__ == "__main__":
    unittest.main(verbosity=2)