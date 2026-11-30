"""闸门捕获力变异测试（审计 P1-J/K + R2-P1-13⑥ 防复发）：植入已知真 bug 的突变体，
断言重建后的闸门【必须失败】。证明闸门非空真、对历史 bug 类有捕获力。

M1 regime 全样本阈值（前视）→ regime 自测必失败
M2 成本半额（仅多头腿）→ 成本闸门 T1 必失败
M3 iv3 逐单元格 fillna(1/3)（行和≠1）→ 成本闸门 T5 必失败
M4 _leg_to 退回名替换（漏退出/留仓稀释）→ 成本闸门 T6 必失败（源码级）
M5 decile_weights 多空互换 → 独立 qcut 参照必失败（源码级）
M6 run_daily_signal netH 漏对冲成本项 → T3c 探针必失败（源码级函数体突变）
M7 oos_eval 弱识别守卫恒 False → IPCA 闸门 T4 必失败
M8 按报告期而非可用日排列 SUE 事件 → 迟报扰动闸门必失败
M9 daily_mask bfill（未来 universe 前视）→ T10 必失败（源码级）
运行：PYTHONIOENCODING=utf-8 py test_mutations.py
"""
from __future__ import annotations

import inspect
from unittest.mock import patch

import numpy as np
import pandas as pd

import regime_analysis as ra
import sota_additions as sa
import test_cost_convention as tcc
import factor_eval as fe
import daily_rebalance as dr
import ipca_kselect as ik
import test_ipca_fixes as tif
import characteristics_pead as cpead
import test_model_audit_boundaries as boundaries
import test_r2_regressions as trr
from factors import FactorData


def m1_regime_fullsample():
    def mutant(mk_daily, rebal):
        mk_daily = mk_daily.astype(float)
        level = (1.0 + mk_daily).cumprod()
        trend = (level / level.rolling(200, min_periods=200).mean() - 1.0).reindex(rebal)
        vol = (mk_daily.rolling(126, min_periods=60).std() * np.sqrt(252)).reindex(rebal)
        out = pd.DataFrame({"trend200": trend, "vol126": vol,
                            "vol_med": vol.median(),          # 全样本（前视突变）
                            "vol_q70": vol.quantile(0.70)}, index=rebal)
        out["cond_trend"] = (out["trend200"] < 0).where(out["trend200"].notna(), False)
        out["risk_off"] = ((out["trend200"] < 0) & (out["vol126"] > out["vol_med"])).fillna(False)
        out["high_vol"] = (out["vol126"] > out["vol_q70"]).fillna(False)
        return out
    orig = ra.market_regimes
    ra.market_regimes = mutant
    try:
        ra._selftest_market_regimes()
        raise SystemExit("FAIL: regime 闸门未捕获全样本阈值突变体（空真）")
    except AssertionError:
        print("  M1 全样本阈值突变体 → regime 闸门 FAIL（捕获）✓", flush=True)
    finally:
        ra.market_regimes = orig


def m2_half_cost():
    orig = tcc.evaluate

    def mutant(*a, **k):
        r = orig(*a, **k)
        to_half = r["turnover"] / 2.0          # 退回仅多头腿（半额成本突变）
        r["turnover"] = to_half
        r["net_series"] = r["ls_series"] - 2 * tcc.C * to_half
        r["net_ann"] = float(r["net_series"].mean() * 12)
        return r
    tcc.evaluate = mutant
    try:
        tcc.test_evaluate_full_cost()
        raise SystemExit("FAIL: 成本闸门未捕获半额成本突变体（空真）")
    except AssertionError:
        print("  M2 半额成本突变体 → 成本闸门 T1 FAIL（捕获）✓", flush=True)
    finally:
        tcc.evaluate = orig


def m3_iv3_fillna():
    def mutant(ls_dict, win, cap):
        ls = pd.DataFrame(ls_dict)
        sd = ls.rolling(win, min_periods=24).std().shift(1)
        inv = 1.0 / sd
        w = inv.div(inv.sum(axis=1), axis=0)
        for _ in range(3):
            over = w > cap
            if not over.any().any():
                break
            w = w.clip(upper=cap)
            w = w.div(w.sum(axis=1), axis=0)
        return w.fillna(1.0 / len(ls_dict))    # 逐单元格填充（行和≠1 突变）
    orig = tcc.iv3_weights
    tcc.iv3_weights = mutant
    try:
        tcc.test_iv3_weights_row_sums()
        raise SystemExit("FAIL: 成本闸门未捕获 iv3 行和突变体（空真）")
    except AssertionError:
        print("  M3 iv3 逐格 fillna 突变体 → 成本闸门 T5 FAIL（捕获）✓", flush=True)
    finally:
        tcc.iv3_weights = orig


def _synth(n=400, N=60, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    cols = range(N)
    rv = rng.normal(0.0005, 0.02, (n, N))
    rv[rng.random((n, N)) < 0.03] = np.nan
    cv = 100 * np.cumprod(1 + np.nan_to_num(rv), axis=0)
    close = pd.DataFrame(cv, index=idx, columns=cols)
    ret = pd.DataFrame(rv, index=idx, columns=cols)
    mcap = pd.DataFrame(rng.lognormal(10, 1, (n, N)), index=idx, columns=cols)
    dv = pd.DataFrame(rng.lognormal(10, 1, (n, N)), index=idx, columns=cols)
    rebal = idx[idx.is_month_end]
    univ = pd.DataFrame(True, index=rebal, columns=cols)
    ff = pd.DataFrame({"mktrf": rng.normal(0.0003, 0.01, n)}, index=idx)
    return FactorData(close, ret, mcap, dv, ff, rebal, univ)


def _sig_of(d):
    sig = pd.DataFrame(np.nan, index=d.close.index, columns=d.close.columns)
    cvv = d.close.values
    sig.iloc[252:] = cvv[231:-21] / cvv[:-252] - 1
    return sig


def _gross_ref(d, sig, mask):
    """独立 qcut 分组手算 gross（不经过 decile_weights）。"""
    rvv, svv, mvv = d.ret.values, sig.values, mask.values
    n = len(d.close.index)
    gh = np.full(n, np.nan)
    for t in range(n - 1):
        idxs = np.where(mvv[t] & np.isfinite(svv[t]))[0]
        if len(idxs) < 50:
            continue
        sv = pd.Series(svv[t, idxs], index=idxs)
        q = pd.qcut(sv.rank(method="first"), 10, labels=False).values
        li, si = idxs[q == 9], idxs[q == 0]
        rn = rvv[t + 1]
        gl = np.nanmean(rn[li]) if np.isfinite(rn[li]).any() else np.nan
        gs = np.nanmean(rn[si]) if np.isfinite(rn[si]).any() else np.nan
        gh[t + 1] = gl - gs
    return pd.Series(gh, index=d.close.index).dropna()


def m4_leg_to_name_replace():
    orig = fe._leg_to

    def mutant(new, prev):
        # 退回名替换口径：仅进入名×1/n_new，漏退出与留仓稀释（R2-P1-1 历史 bug）
        return len(new - prev) / len(new) if new else 0.0
    fe._leg_to = mutant
    try:
        tcc.test_varying_leg_size_cross_engine()
        raise SystemExit("FAIL: 成本闸门 T6 未捕获名替换突变体（空真）")
    except AssertionError:
        print("  M4 _leg_to 名替换突变体 → 成本闸门 T6 FAIL（捕获）✓", flush=True)
    finally:
        fe._leg_to = orig


def m5_decile_swap():
    orig = dr.decile_weights

    def mutant(sig_row, mask_row):
        w = orig(sig_row, mask_row)
        if w is None:
            return None
        li, lw, si, sw = w
        return (si, sw, li, lw)             # 多空互换（源码级突变）
    dr.decile_weights = mutant
    try:
        d = _synth()
        sig = _sig_of(d)
        mask = dr.daily_mask(d.univ, d.close.index)
        res = dr.run_daily_signal(d, sig, mask, d.ff["mktrf"], overlay=False)
        ref = _gross_ref(d, sig, mask)
        common = ref.index.intersection(res["gross"].index)
        dev = np.abs(ref.loc[common].values - res["gross"].loc[common].values)
        assert dev.max() > 1e-6, "多空互换突变体竟与独立参照一致——闸门失效"
        print("  M5 decile_weights 多空互换 → 独立qcut参照 FAIL（捕获）✓", flush=True)
    finally:
        dr.decile_weights = orig


def m6_neth_missing_hedge():
    orig = dr.run_daily_signal

    def mutant(d, sig, mask, mk, overlay):
        # 源码级函数体突变：复制生产 run_daily_signal，netH 漏对冲成本项（P1-L 历史 bug）
        rv, sv, mv = d.ret.values, sig.values, mask.values
        n = len(d.close.index)
        gross = np.full(n, np.nan)
        to = np.zeros(n)
        prevL = prevS = None
        for t in range(n - 1):
            w = dr.decile_weights(sv[t], mv[t])
            if w is None:
                prevL = prevS = None
                continue
            li, lw, si, sw = w
            rnext = rv[t + 1]
            gl = np.nanmean(rnext[li]) if np.isfinite(rnext[li]).any() else np.nan
            gs = np.nanmean(rnext[si]) if np.isfinite(rnext[si]).any() else np.nan
            gross[t + 1] = gl - gs
            to[t + 1] = dr.leg_turnover(prevL, (li, lw)) + dr.leg_turnover(prevS, (si, sw))
            prevL, prevS = (li, lw), (si, sw)
        idx = d.close.index
        g = pd.Series(gross, index=idx).dropna()
        tos = pd.Series(to, index=idx).reindex(g.index).fillna(0.0)
        out = dict(gross=g, net=g - 2 * dr.C10 * tos, net15=g - 2 * dr.C15 * tos, to=tos)
        if overlay:
            sd = g.rolling(126, min_periods=60).std().shift(1) * np.sqrt(252)
            w = (0.12 / sd).clip(upper=1.5).where(sd.notna(), 1.0)
            mka = mk.reindex(g.index)
            beta = g.rolling(126, min_periods=60).cov(mka).shift(1) / \
                mka.rolling(126, min_periods=60).var().shift(1)
            wh = w.reindex(g.index).fillna(1.0)
            bh = beta.reindex(g.index).fillna(0.0)
            lev_to = wh * tos + wh.diff().abs().fillna(0.0)     # ← 漏 0.5|Δ(wβ)| 项
            out["netH"] = wh * (g - bh * mka) - 2 * dr.C10 * lev_to
            out["w"] = wh
            out["beta"] = bh
        return out
    dr.run_daily_signal = mutant
    try:
        d = _synth()
        sig = _sig_of(d)
        mk = d.ff["mktrf"]
        res = dr.run_daily_signal(d, sig, dr.daily_mask(d.univ, d.close.index), mk, overlay=True)
        g_ = res["gross"]
        tos_ = res["to"].reindex(g_.index).fillna(0.0)
        wh, bh = res["w"], res["beta"]
        nohedge = wh * (g_ - bh * mk.reindex(g_.index)) \
            - 2 * dr.C10 * (wh * tos_ + wh.diff().abs().fillna(0.0))
        act = (wh * bh).diff().abs().fillna(0.0) > 1e-8
        # T3c 探针：漏项突变体 netH == nohedge（探针要求 netH < nohedge）→ 必失败
        assert act.any() and np.allclose(res["netH"][act].values, nohedge[act].values, atol=1e-12)
        print("  M6 netH 漏对冲成本突变体 → T3c 探针 FAIL（捕获）✓", flush=True)
    finally:
        dr.run_daily_signal = orig


def m7_weak_id_always_false():
    orig = tif.oos_eval

    def mutant(*a, **k):
        r, to, r2t, r2p, cm, weak = orig(*a, **k)
        return r, to, r2t, r2t, cm, False   # 守卫恒 False + pred 冒充 total（历史 bug）
    tif.oos_eval = mutant
    try:
        tif.test_weak_id_guard_and_nan_poison()
        raise SystemExit("FAIL: IPCA 闸门 T4 未捕获弱识别守卫突变体（空真）")
    except AssertionError:
        print("  M7 弱识别守卫恒False突变体 → IPCA 闸门 T4 FAIL（捕获）✓", flush=True)
    finally:
        tif.oos_eval = orig


def m8_sue_late_filing():
    boundaries.test_late_sue_reference()
    current = inspect.getsource(cpead.build_sue_panel)
    order = 'fq.sort_values(["gvkey", "avail", "datadate"])'
    if current.count(order) != 1:
        raise AssertionError("M8 mutation site changed")
    mutant = current.replace(order, 'fq.sort_values(["gvkey", "datadate", "avail"])')
    namespace = {}
    exec(mutant, vars(cpead), namespace)
    with patch.object(boundaries, "build_sue_panel", namespace["build_sue_panel"]):
        try:
            boundaries.test_late_sue_reference()
        except AssertionError as caught:
            # Only a changed pre-disclosure SUE value counts as a successful kill.
            if "sue" not in str(caught) or "values are different" not in str(caught):
                raise
            print("  M8 财季排序使迟报改写早期 SUE：已捕获", flush=True)
            return
    raise AssertionError("M8 survived the late-filing test")


def m9_daily_mask_bfill():
    orig = dr.daily_mask

    def mutant(monthly, daily_idx):
        return monthly.reindex(daily_idx, method="bfill").fillna(False).astype(bool)  # 前视
    dr.daily_mask = mutant
    try:
        d = _synth()
        sig = _sig_of(d)
        mk = d.ff["mktrf"]
        univ_b = d.univ.copy()
        late = d.rebal[-3]
        univ_b.loc[late:, 0] = False
        db = FactorData(d.close, d.ret, d.mcap, d.dollarvol, d.ff, d.rebal, univ_b)
        ra_ = dr.run_daily_signal(d, sig, dr.daily_mask(d.univ, d.close.index), mk, overlay=False)
        rb_ = dr.run_daily_signal(db, sig, dr.daily_mask(univ_b, d.close.index), mk, overlay=False)
        cut = d.close.index[d.close.index.get_loc(late)]
        pa = ra_["net"].reindex(d.close.index[d.close.index < cut])
        pb = rb_["net"].reindex(d.close.index[d.close.index < cut])
        m = pa.notna().values & pb.notna().values
        assert not np.allclose(pa.values[m], pb.values[m], atol=1e-12), \
            "bfill 突变体竟无前视泄漏——T10 闸门失效"
        print("  M9 daily_mask bfill 突变体 → T10 FAIL（捕获）✓", flush=True)
    finally:
        dr.daily_mask = orig


if __name__ == "__main__":
    print("[闸门捕获力变异测试]", flush=True)
    m1_regime_fullsample()
    m2_half_cost()
    m3_iv3_fillna()
    m4_leg_to_name_replace()
    m5_decile_swap()
    m6_neth_missing_hedge()
    m7_weak_id_always_false()
    m8_sue_late_filing()
    m9_daily_mask_bfill()
    print("全部 9 突变体被捕获 ✓（闸门非空真，源码级）", flush=True)
