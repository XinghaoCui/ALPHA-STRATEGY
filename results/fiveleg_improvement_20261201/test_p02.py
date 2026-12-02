# -*- coding: utf-8 -*-
"""P0-2 合成玩具单元测试（不加载 CRSP，不启动全量 IPCA 拟合/回测）。

运行：py -3.14 -B results/fiveleg_improvement_20261201/test_p02.py
覆盖（预注册§6最低闸门 + P0-2 专项）：
  1. rf超额选K公式手算（ddof=1、实现月rf），且与旧mean/std口径可区分；
  2. choose_k_rf_excess 用合成桩验证：选K=rf超额argmax、弱识别排除、平手取小K、
     旧目标会选不同K（证明目标确实改变）；
  3. 选K只用已实现历史：validation/inner_train 含未结算月必须报错（P0闸门）；
  4. rf覆盖缺失 → 该K失败；全失败 → 显式报错（禁止静默）；
  5. 目标构造PIT：扰动全部/未来 ret 不改变任何目标（targets_for_model + 本地构造器）；
     扰动未来月特征不改变过去月目标；
  6. tangency Woodbury vs 直接求逆手算；对角/最小方差/逆波动构造器手算；
  7. 账本次日成交手算 gross/net；同日成交变异必抓；
  8. rf实现月匹配（label+1）；末完整期过滤（settled_only / fully_realized_common）；
  9. rolling iv 配比只用过去行（扰动未来腿收益不改变过去权重）；
 10. 五腿组合换IPCA book生效；严格四腿=剔除IPCA。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import p02_ipca_reconnect as p02  # noqa: E402
import p01_baseline as p01  # noqa: E402
import p03_capital_ledger as p03  # noqa: E402
import ipca_window_compare as iwc  # noqa: E402
import ipca_portfolio as ip  # noqa: E402
from holdings_ledger import Month, book_series, combined_net, target_book  # noqa: E402


def _toy_panel():
    d, me = p02.toy_d()
    z = p02.toy_z(me)
    targets, names, gamma, covf, d_master, mpos, b_ols = p02.toy_model_targets(z, me)
    return SimpleNamespace(d=d, me=me, z=z, targets=targets, names=names,
                           gamma=gamma, covf=covf, d_master=d_master,
                           mpos=mpos, b_ols=b_ols)


class TestRfExcessObjective(unittest.TestCase):
    def test_hand_formula_ddof1_realized_month(self):
        idx = pd.date_range("2015-01-31", periods=4, freq="ME")
        net = pd.Series([0.01, 0.02, -0.01, 0.03], index=idx)
        rf_m = pd.Series([0.001, 0.002, 0.001, 0.003, 0.002],
                         index=pd.period_range("2015-01", periods=5, freq="M"))
        # 实现月 = label+1 → rf = [0.002, 0.001, 0.003, 0.002]
        e = net.values - np.array([0.002, 0.001, 0.003, 0.002])
        mean = e.mean()
        var = ((e - mean) ** 2).sum() / (len(e) - 1)
        hand = np.sqrt(12) * mean / np.sqrt(var)
        self.assertAlmostEqual(p02.rf_excess_sharpe(net, rf_m), hand, places=12)
        # 标签月错配会给出不同值 → 必抓。
        e_label = net.values - np.array([0.001, 0.002, 0.001, 0.003])
        wrong = np.sqrt(12) * e_label.mean() / np.std(e_label, ddof=1)
        self.assertGreater(abs(hand - wrong), 1e-6)
        # 与旧 mean/std 口径不同。
        self.assertGreater(abs(hand - p01.sharpe_mean_std_deprecated(net)), 1e-6)

    def test_missing_rf_raises(self):
        net = pd.Series([0.01], index=pd.to_datetime(["2025-12-31"]))
        rf_m = pd.Series([0.001], index=pd.period_range("2025-12", periods=1, freq="M"))
        with self.assertRaises(ValueError):
            p02.rf_excess_sharpe(net, rf_m)   # 实现月2026-01无rf


class TestSelectK(unittest.TestCase):
    def test_argmax_tie_weak(self):
        tab = pd.DataFrame({"K": [2, 4, 6, 8],
                            "val_rf_excess_sharpe": [0.3, 1.0, 1.0, 0.9],
                            "weak_id": [False, False, False, False]})
        self.assertEqual(p02.select_k_from_table(tab), 4)   # 平手取小K
        tab.loc[1, "weak_id"] = True
        self.assertEqual(p02.select_k_from_table(tab), 6)   # 弱识别排除
        tab["val_rf_excess_sharpe"] = np.nan
        with self.assertRaises(ValueError):
            p02.select_k_from_table(tab)

    def _stub_setup(self):
        """合成内层/验证面板 + 桩 fit/eval/replica；资本化目标下最优K与旧口径不同。"""
        months = pd.date_range("2009-09-30", periods=4, freq="ME")
        decision = pd.Timestamp("2010-01-29")
        realized = pd.Series([months[1], months[2], months[3], months[3]],
                             index=months)  # 全部 ≤ decision
        rng = np.random.default_rng(5)
        inner = pd.concat([
            pd.DataFrame({"t": t, "permno": np.arange(60),
                          "a": rng.normal(size=60), "b": rng.normal(size=60),
                          "ret": rng.normal(0.005, 0.02, 60)})
            for t in months[:2]], ignore_index=True)
        validation = inner.copy()
        rf_m = pd.Series([0.001, 0.001, 0.002, 0.003, 0.004, 0.005],
                         index=pd.period_range("2009-09", periods=6, freq="M"))
        # val_ret（形成月2009-09..12）→ 实现月2009-10..2010-01 → rf=[.001,.002,.003,.004]
        val_ret = {
            2: pd.Series([0.004, 0.003, 0.002, 0.001], index=months),
            4: pd.Series([0.02, 0.016, 0.012, 0.008], index=months),
            6: pd.Series([0.006, 0.010, 0.014, 0.018], index=months),
            8: pd.Series([0.03, 0.03, 0.03, 0.03], index=months),
            10: pd.Series([0.001, 0.002, 0.001, 0.002], index=months),
        }
        weak = {8: True}
        master = np.arange(60)
        mpos = {p: i for i, p in enumerate(master)}
        # 桩目标：dollar-neutral L=S=0.5（前30多/后30空），每月同构。
        tgt = pd.Series([0.5 / 30] * 30 + [-0.5 / 30] * 30, index=master)
        targets = {t: tgt.copy() for t in months}

        def fake_eval(validation_, months_, d, names, gamma, lam, covf,
                      d_master, mpos_, b_ols):
            # 通过 lam 哨兵值识别K（fit桩把K编码进lam[0]）。
            K = int(round(lam[0]))
            return (val_ret[K], pd.Series(0.0, index=months_), 0.01,
                    weak.get(K, False))

        def fake_fit_encode(train, names, K, master_, mpos_, max_iter):
            # K 同时编码进 covf[0,0]（replica 桩无 lam 参数，经 covf 识别）。
            return None, np.eye(2), np.array([float(K), 0.0]), \
                np.array([[float(K), 0.0], [0.0, 1.0]]), np.ones(60), False

        def fake_replica(validation_, months_, d, names, gamma, covf,
                         d_master, mpos_, b_ols):
            K = int(round(covf[0, 0]))
            return val_ret[K], pd.Series(0.0, index=months_), targets

        return SimpleNamespace(inner=inner, validation=validation, months=months,
                               decision=decision, realized=realized, rf_m=rf_m,
                               master=master, mpos=mpos, val_ret=val_ret,
                               targets=targets, fake_fit=fake_fit_encode,
                               fake_eval=fake_eval, fake_replica=fake_replica)

    def test_choose_k_rf_excess_with_stubs(self):
        """P1-1：选K评分 = P03资本化 total_net−rf 的夏普（手算），非纯多空减rf。"""
        s = self._stub_setup()
        cfg = p03.toy_config()   # 干净手算费率：spread120bp→.001/月，借券60/120mix.5/.5
        with mock.patch.object(iwc, "fit_candidate_named", s.fake_fit), \
             mock.patch.object(iwc, "validation_ols_ipca", s.fake_eval), \
             mock.patch.object(p02, "validation_replica", s.fake_replica):
            chosen, table = p02.choose_k_rf_excess(
                s.inner, s.validation, s.months, None, ["a", "b"],
                s.master, s.mpos, 10, s.rf_m, s.realized, s.decision,
                candidates=(2, 4, 6, 8, 10), cap_cfg=cfg)
        # 手算资本化：dollar-neutral L=S=.5 → B=0, C=.25；全利息开关净rf基数=E−N=1
        # → total_net = net + rf − borrow_fee；excess = net − borrow_fee。
        # borrow_fee = (60bp·.5 + 120bp·.5)/1e4/12 × S=.5 = .000375。
        fee = (60.0 * 0.5 + 120.0 * 0.5) / 10000 / 12 * 0.5
        self.assertAlmostEqual(fee, 0.000375, places=12)
        hand = {}
        for K, r in s.val_ret.items():
            e = r.values - fee                    # rf 恰好入账一次后抵消
            sd = np.std(e, ddof=1)
            hand[K] = np.sqrt(12) * e.mean() / sd if sd > 0 else np.nan
        for K in (2, 4, 6, 10):
            self.assertAlmostEqual(
                table.loc[table["K"] == K, "val_rf_excess_sharpe"].iloc[0],
                hand[K], places=10)
        # K=8 弱识别 → 排除。
        self.assertTrue(bool(table.loc[table["K"] == 8, "weak_id"].iloc[0]))
        eligible = {K: v for K, v in hand.items() if K != 8 and np.isfinite(v)}
        expect = min([K for K, v in eligible.items()
                      if np.isclose(v, max(eligible.values()), rtol=1e-12)])
        self.assertEqual(chosen, expect)
        self.assertEqual(chosen, 4)   # 资本化口径下最优=4
        # 旧mean/std目标也选4；但旧"纯多空机械减rf"目标会选6 → 口径修正确实改变选择。
        old_chosen = p02.select_k_from_table(
            table, score_col="val_net_sharpe_old_DEPRECATED")
        self.assertEqual(old_chosen, 4)
        rf_real = np.array([0.001, 0.002, 0.003, 0.004])
        mech = {}
        for K, r in s.val_ret.items():
            e = r.values - rf_real
            sd = np.std(e, ddof=1)
            mech[K] = np.sqrt(12) * e.mean() / sd if sd > 0 else np.nan
        mech_tab = pd.DataFrame({"K": list(mech), "val_rf_excess_sharpe": list(mech.values()),
                                 "weak_id": [K == 8 for K in mech]})
        self.assertEqual(p02.select_k_from_table(mech_tab), 6)
        self.assertNotEqual(chosen, p02.select_k_from_table(mech_tab))

    def test_capital_score_differs_from_mechanical_rf(self):
        """经济语义反例：dollar-neutral 纯P&L被机械多减一次rf必抓（P1-1）。"""
        s = self._stub_setup()
        cfg = p03.toy_config()
        net = s.val_ret[4]
        cap = p02.capital_excess_sharpe(net, s.targets, s.rf_m, cfg)
        mech = p02.rf_excess_sharpe(net, s.rf_m)     # 错误口径：纯P&L直接减rf
        fee = 0.000375
        e = net.values - fee
        hand = np.sqrt(12) * e.mean() / np.std(e, ddof=1)
        self.assertAlmostEqual(cap, hand, places=10)
        self.assertGreater(abs(cap - mech), 1e-6)

    def test_guard_unrealized_validation_raises(self):
        s = self._stub_setup()
        realized = s.realized.copy()
        realized.iloc[-1] = s.decision + pd.Timedelta(days=30)  # 末月未结算
        with mock.patch.object(iwc, "fit_candidate_named", s.fake_fit), \
             mock.patch.object(iwc, "validation_ols_ipca", s.fake_eval):
            with self.assertRaises(ValueError):
                p02.choose_k_rf_excess(
                    s.inner, s.validation, s.months, None, ["a", "b"],
                    s.master, s.mpos, 10, s.rf_m, realized, s.decision)

    def test_guard_unrealized_inner_train_raises(self):
        s = self._stub_setup()
        realized = s.realized.copy()
        realized.iloc[0] = pd.NaT   # inner_train首月未结算
        with mock.patch.object(iwc, "fit_candidate_named", s.fake_fit), \
             mock.patch.object(iwc, "validation_ols_ipca", s.fake_eval):
            with self.assertRaises(ValueError):
                p02.choose_k_rf_excess(
                    s.inner, s.validation, s.months, None, ["a", "b"],
                    s.master, s.mpos, 10, s.rf_m, realized, s.decision)

    def test_all_k_fail_raises(self):
        s = self._stub_setup()
        rf_short = s.rf_m.iloc[:2]   # 实现月rf缺失 → 每个K评分失败
        with mock.patch.object(iwc, "fit_candidate_named", s.fake_fit), \
             mock.patch.object(iwc, "validation_ols_ipca", s.fake_eval):
            with self.assertRaises(ValueError):
                p02.choose_k_rf_excess(
                    s.inner, s.validation, s.months, None, ["a", "b"],
                    s.master, s.mpos, 10, rf_short, s.realized, s.decision)


class TestTargetPIT(unittest.TestCase):
    def test_ret_perturbation_does_not_change_targets(self):
        t = _toy_panel()
        z2 = t.z.copy()
        z2["ret"] = z2["ret"] * 100.0 + 5.0   # 扰动全部收益（含未来月）
        base = iwc.targets_for_model(t.z, t.me[:3], t.names, t.gamma, t.covf,
                                     t.d_master, t.mpos, t.b_ols)
        pert = iwc.targets_for_model(z2, t.me[:3], t.names, t.gamma, t.covf,
                                     t.d_master, t.mpos, t.b_ols)
        self.assertEqual(set(base), set(pert))
        for m in base:
            np.testing.assert_allclose(base[m].values, pert[m].values, atol=0, rtol=0)
        for builder in (p02.targets_diag, p02.targets_minvar, p02.targets_invvol):
            if builder is p02.targets_diag:
                b0 = builder(t.z, t.me[:3], t.names, t.gamma, t.d_master, t.mpos, t.b_ols)
                b1 = builder(z2, t.me[:3], t.names, t.gamma, t.d_master, t.mpos, t.b_ols)
            elif builder is p02.targets_minvar:
                b0 = builder(t.z, t.me[:3], t.names, t.gamma, t.covf, t.d_master, t.mpos)
                b1 = builder(z2, t.me[:3], t.names, t.gamma, t.covf, t.d_master, t.mpos)
            else:
                b0 = builder(t.z, t.me[:3], t.names, t.d_master, t.mpos)
                b1 = builder(z2, t.me[:3], t.names, t.d_master, t.mpos)
            for m in b0:
                np.testing.assert_allclose(b0[m].values, b1[m].values, atol=0, rtol=0)

    def test_future_feature_perturbation_does_not_change_past_targets(self):
        t = _toy_panel()
        z2 = t.z.copy()
        future = z2["t"] == t.me[2]
        z2.loc[future, ["a", "b"]] = z2.loc[future, ["a", "b"]] * 7.0 + 3.0
        base = iwc.targets_for_model(t.z, t.me[:3], t.names, t.gamma, t.covf,
                                     t.d_master, t.mpos, t.b_ols)
        pert = iwc.targets_for_model(z2, t.me[:3], t.names, t.gamma, t.covf,
                                     t.d_master, t.mpos, t.b_ols)
        for m in t.me[:2]:   # 过去月目标逐位不变
            np.testing.assert_allclose(base[m].values, pert[m].values, atol=0, rtol=0)
        self.assertFalse(np.allclose(base[t.me[2]].values, pert[t.me[2]].values))

    def test_small_month_skipped(self):
        t = _toy_panel()
        small = t.z[t.z["t"] == t.me[0]].iloc[:50]
        out = iwc.targets_for_model(small, [t.me[0]], t.names, t.gamma, t.covf,
                                    t.d_master, t.mpos, t.b_ols)
        self.assertEqual(len(out), 0)


class TestTangencyHand(unittest.TestCase):
    def test_woodbury_vs_direct_inverse(self):
        rng = np.random.default_rng(2)
        B = rng.normal(0, 1, (8, 3))
        A = rng.normal(0, 1, (3, 3))
        cf = A @ A.T + 0.1 * np.eye(3)
        D = rng.uniform(0.01, 0.06, 8)
        mu = rng.normal(0, 0.01, 8)
        Sigma = B @ cf @ B.T + np.diag(D)
        w = np.linalg.solve(Sigma, mu)
        w = w / np.abs(w).sum()
        np.testing.assert_allclose(ip.tangency_ls(mu, B, cf, D), w, atol=1e-10, rtol=0)

    def test_diag_builder_hand(self):
        t = _toy_panel()
        out = p02.targets_diag(t.z, t.me[:1], t.names, t.gamma, t.d_master,
                               t.mpos, t.b_ols)
        g = t.z[t.z["t"] == t.me[0]]
        mu = g[t.names].to_numpy(float) @ t.b_ols
        w = mu / 0.04
        w = w / np.abs(w).sum()
        np.testing.assert_allclose(out[t.me[0]].values, w, atol=1e-12, rtol=0)

    def test_minvar_long_only_normalized(self):
        t = _toy_panel()
        out = p02.targets_minvar(t.z, t.me[:3], t.names, t.gamma, t.covf,
                                 t.d_master, t.mpos)
        for s in out.values():
            self.assertTrue((s.values >= 0).all())
            self.assertAlmostEqual(float(s.sum()), 1.0, places=12)

    def test_invvol_hand(self):
        t = _toy_panel()
        out = p02.targets_invvol(t.z, t.me[:1], t.names, t.d_master, t.mpos)
        w = np.ones(120) / np.sqrt(0.04)
        w = w / w.sum()
        np.testing.assert_allclose(out[t.me[0]].values, w, atol=1e-12, rtol=0)


class TestLedgerTiming(unittest.TestCase):
    def test_next_close_hand_gross_and_net(self):
        t = _toy_panel()
        book = p02.ipca_leg_book(t.d, t.targets)
        bs = book_series(book, p02.COST)
        hand = p02.toy_hand_gross(t.d, t.targets, t.me)
        np.testing.assert_allclose(bs["gross"].reindex(hand.index).values,
                                   hand.values, atol=1e-12, rtol=0)
        first = t.targets[t.me[0]]
        self.assertAlmostEqual(bs["net"].iloc[0],
                               hand.iloc[0] - p02.COST * float(first.abs().sum()),
                               places=12)
        self.assertAlmostEqual(bs["turnover"].iloc[0],
                               float(first.abs().sum()) / 2, places=12)

    def test_same_close_mutation_detected(self):
        t = _toy_panel()
        hand = p02.toy_hand_gross(t.d, t.targets, t.me)
        empty = pd.Series(dtype=float)
        same = target_book(t.d, lambda tt, i: t.targets.get(tt, empty),
                           pd.DatetimeIndex(sorted(t.targets)), p02.COST)
        sc = book_series(same, p02.COST)
        self.assertFalse(np.allclose(sc["gross"].reindex(hand.index).values,
                                     hand.values, atol=1e-8))

    def test_rf_realized_month_match(self):
        t = _toy_panel()
        book = p02.ipca_leg_book(t.d, t.targets)
        nat = p02.leg_natural(book)
        rf_m = p02.toy_rf_m()
        monthly = p01.align_realized(nat["net"].loc[sorted(t.targets)], rf_m)
        self.assertEqual(list(monthly["realized_month"].dt.strftime("%Y-%m")),
                         ["2015-02", "2015-03", "2015-04"])
        expect = [float(rf_m.loc[pd.Period(p, "M")])
                  for p in ("2015-02", "2015-03", "2015-04")]
        np.testing.assert_allclose(monthly["rf"].values, expect, atol=0, rtol=0)

    def test_settled_only_terminal_filter(self):
        idx = pd.date_range("2025-08-31", periods=3, freq="ME")
        net = pd.Series([0.01, 0.02, 0.03], index=idx)
        realized = pd.Series([idx[1], idx[2], pd.NaT], index=idx)
        kept = p02.settled_only(net, realized)
        self.assertEqual(list(kept.index), list(idx[:2]))
        books = {"a": pd.DataFrame({"net": [0.01, 0.02, 0.03]}, index=idx)}
        common = iwc.fully_realized_common(books, realized)
        self.assertTrue(common.equals(idx[:2]))


class TestAllocationPIT(unittest.TestCase):
    def test_rolling_alloc_past_only(self):
        from exp_combo_methods import rolling_alloc
        idx = pd.date_range("2015-01-31", periods=10, freq="ME")
        rng = np.random.default_rng(9)
        legs = pd.DataFrame({"a": rng.normal(0.01, 0.02, 10),
                             "b": rng.normal(0.005, 0.015, 10)}, index=idx)
        W = rolling_alloc(legs, "iv", warmup=3, reest=1, vol_win=3)
        legs2 = legs.copy()
        legs2.iloc[-2] = [0.9, -0.9]   # 扰动倒数第2行（进入末行权重的trailing窗）
        W2 = rolling_alloc(legs2, "iv", warmup=3, reest=1, vol_win=3)
        pd.testing.assert_frame_equal(W.iloc[:-1], W2.iloc[:-1])
        self.assertFalse(np.allclose(W.iloc[-1].values, W2.iloc[-1].values))

    def test_strict4_excludes_ipca(self):
        books = p01.toy_books()
        idx = pd.DatetimeIndex(sorted(books["A"]))
        t1 = idx[0]
        books["ipca"] = {t1: Month(0.05, pd.Series({"z": 1.0}),
                                   pd.Series({"z": 1.05}), 0.0, 0.0, 0.0, "close")}
        W5 = pd.DataFrame({"A": 0.4, "B": 0.4, "ipca": 0.2}, index=idx[:1])
        W4 = pd.DataFrame({"A": 0.5, "B": 0.5}, index=idx[:1])
        with_ipca = combined_net(books, W5, cost=0.001)
        strict4 = combined_net(books, W4, cost=0.001)
        no_ipca_books = {k: v for k, v in books.items() if k != "ipca"}
        strict4_explicit = combined_net(no_ipca_books, W4, cost=0.001)
        self.assertAlmostEqual(strict4.iloc[0], strict4_explicit.iloc[0], places=12)
        self.assertNotAlmostEqual(with_ipca.iloc[0], strict4.iloc[0], places=8)

    def test_swap_ipca_book_changes_composite(self):
        books = p01.toy_books()
        idx = pd.DatetimeIndex(sorted(books["A"]))
        t1 = idx[0]
        books["ipca"] = {t1: Month(0.02, pd.Series({"z": 1.0}),
                                   pd.Series({"z": 1.02}), 0.0, 0.0, 0.0, "close")}
        W = pd.DataFrame({"A": 1 / 3, "B": 1 / 3, "ipca": 1 / 3}, index=idx[:1])
        base = combined_net(books, W, cost=0.001)
        swapped = {**books, "ipca": {t1: Month(0.04, pd.Series({"z": 1.0}),
                                               pd.Series({"z": 1.04}),
                                               0.0, 0.0, 0.0, "close")}}
        pert = combined_net(swapped, W, cost=0.001)
        self.assertAlmostEqual(pert.iloc[0] - base.iloc[0], (0.04 - 0.02) / 3,
                               places=12)


class TestValidationReplica(unittest.TestCase):
    """资本化敞口来源：只读复刻验证账本必须与生产逐位一致（P1-1 同源闸门）。"""

    def test_replica_matches_production_on_toy(self):
        t = _toy_panel()
        lam = np.zeros(2)
        prod_ret, prod_to, _, _ = iwc.validation_ols_ipca(
            t.z, t.me[:3], t.d, t.names, t.gamma, lam, t.covf,
            t.d_master, t.mpos, t.b_ols)
        rep_ret, rep_to, targets = p02.validation_replica(
            t.z, t.me[:3], t.d, t.names, t.gamma, t.covf,
            t.d_master, t.mpos, t.b_ols)
        self.assertTrue(rep_ret.index.equals(prod_ret.index))
        np.testing.assert_allclose(rep_ret.values, prod_ret.values, atol=1e-12, rtol=0)
        np.testing.assert_allclose(rep_to.values, prod_to.values, atol=1e-12, rtol=0)
        self.assertEqual(set(targets), set(prod_ret.index))
        for s in targets.values():
            # gross=1（tangency 归一），L/S 可提取。
            self.assertAlmostEqual(float(s.abs().sum()), 1.0, places=10)

    def test_replica_mutation_detected(self):
        """变异防护：复刻收益被扰动 → choose_k 硬核对必抓（不静默用错敞口）。"""
        s = TestSelectK()._stub_setup()
        cfg = p03.toy_config()

        def bad_replica(*a, **k):
            ret, to, tg = s.fake_replica(*a, **k)
            return ret + 0.01, to, tg

        with mock.patch.object(iwc, "fit_candidate_named", s.fake_fit), \
             mock.patch.object(iwc, "validation_ols_ipca", s.fake_eval), \
             mock.patch.object(p02, "validation_replica", bad_replica):
            with self.assertRaises(ValueError):
                # 每个K的replica核对失败→score NaN→全失败→显式报错
                p02.choose_k_rf_excess(
                    s.inner, s.validation, s.months, None, ["a", "b"],
                    s.master, s.mpos, 10, s.rf_m, s.realized, s.decision,
                    candidates=(2, 4), cap_cfg=cfg)


class TestCrossPanelGate(unittest.TestCase):
    """P2-1：跨面板一致性闸门反例（旧交集写法会空真通过的情形必抓）。"""

    def setUp(self):
        self.idx = pd.date_range("2015-01-31", periods=4, freq="ME")

    def test_identical_passes(self):
        a = pd.Series([0.01, 0.02, np.nan, 0.03], index=self.idx)
        diff = p02.assert_cross_panel_consistent(a, a.copy(), 1e-10, "toy")
        self.assertEqual(diff, 0.0)

    def test_disjoint_index_raises(self):
        a = pd.Series([0.01], index=pd.to_datetime(["2015-01-31"]))
        b = pd.Series([0.01], index=pd.to_datetime(["2016-01-31"]))
        with self.assertRaises(RuntimeError):
            p02.assert_cross_panel_consistent(a, b, 1e-10, "disjoint")

    def test_missing_month_raises(self):
        a = pd.Series([0.01, 0.02, 0.03, 0.04], index=self.idx)
        b = a.iloc[:-1]
        with self.assertRaises(RuntimeError):
            p02.assert_cross_panel_consistent(a, b, 1e-10, "missing month")

    def test_nan_position_mismatch_raises(self):
        a = pd.Series([np.nan, 0.02, 0.03, 0.04], index=self.idx)
        b = pd.Series([0.01, np.nan, 0.03, 0.04], index=self.idx)
        with self.assertRaises(RuntimeError):
            p02.assert_cross_panel_consistent(a, b, 1e-10, "nan mismatch")

    def test_all_nan_raises(self):
        a = pd.Series([np.nan] * 4, index=self.idx)
        with self.assertRaises(RuntimeError):
            p02.assert_cross_panel_consistent(a, a.copy(), 1e-10, "all nan")

    def test_value_diff_raises(self):
        a = pd.Series([0.01, 0.02, 0.03, 0.04], index=self.idx)
        b = a + 1e-6
        with self.assertRaises(RuntimeError):
            p02.assert_cross_panel_consistent(a, b, 1e-10, "diff")

    def test_warmup_nan_both_sides_passes(self):
        """热身NaN两侧同位置 → 共同有限样本上核对（P1-2同型闸门）。"""
        a = pd.Series([np.nan, np.nan, 0.03, 0.04], index=self.idx)
        b = pd.Series([np.nan, np.nan, 0.03, 0.04 + 1e-12], index=self.idx)
        diff = p02.assert_cross_panel_consistent(a, b, 1e-10, "warmup")
        self.assertLess(diff, 1e-10)


class TestUnivGate(unittest.TestCase):
    """P2-4：--univ 非3000必须报错（build_leg_variants 固定 top3000）。"""

    def test_3000_ok(self):
        p02.validate_univ(3000)

    def test_non_3000_raises(self):
        for bad in (1000, 5000, 0, 2999):
            with self.assertRaises(ValueError, msg=str(bad)):
                p02.validate_univ(bad)


class TestSummaryCaliber(unittest.TestCase):
    """P1-1：summary_row 口径分离——资本化行有STANDARD，纯P&L行只有DIAGNOSTIC。"""

    def _frames(self):
        idx = pd.date_range("2015-01-31", periods=6, freq="ME")
        net = pd.Series([0.01, 0.02, -0.01, 0.03, 0.005, 0.015], index=idx)
        rf_m = pd.Series([0.001, 0.002, 0.0015, 0.002, 0.001, 0.003, 0.002],
                         index=pd.period_range("2015-01", periods=7, freq="M"))
        pure = p01.align_realized(net, rf_m)
        led = pure.copy()
        led["total_net"] = led["port_net"] + led["rf"] - 0.0004
        led["excess_total"] = led["total_net"] - led["rf"]
        return pure, led

    def test_pure_row_no_standard_label(self):
        pure, _ = self._frames()
        row = p02.summary_row("leg", pure, (None, None), caliber="pure_pnl")
        self.assertNotIn("sharpe_rf_excess_STANDARD", row)
        self.assertNotIn("rf_cagr", row)
        self.assertIn("sharpe_pure_pnl_DIAGNOSTIC", row)
        hand = np.sqrt(12) * pure["port_net"].mean() / pure["port_net"].std(ddof=1)
        self.assertAlmostEqual(row["sharpe_pure_pnl_DIAGNOSTIC"], hand, places=10)

    def test_capital_row_standard_hand(self):
        _, led = self._frames()
        row = p02.summary_row("comp", led, (None, None), caliber="total_capital")
        e = led["excess_total"].values
        hand = np.sqrt(12) * e.mean() / np.std(e, ddof=1)
        self.assertAlmostEqual(row["sharpe_rf_excess_STANDARD"], hand, places=10)

    def test_unknown_caliber_raises(self):
        pure, _ = self._frames()
        with self.assertRaises(ValueError):
            p02.summary_row("x", pure, (None, None), caliber="bogus")


if __name__ == "__main__":
    unittest.main(verbosity=2)