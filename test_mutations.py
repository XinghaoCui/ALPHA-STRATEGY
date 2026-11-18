"""闸门捕获力变异测试（审计 P1-J/K 防复发）：植入已知真 bug 的突变体，
断言重建后的闸门【必须失败】。证明闸门非空真、对历史 bug 类有捕获力。

M1 regime 全样本阈值（前视）→ regime 自测必失败
M2 成本半额（仅多头腿）→ 成本闸门 T1 必失败
M3 iv3 逐单元格 fillna(1/3)（行和≠1）→ 成本闸门 T5 必失败
运行：PYTHONIOENCODING=utf-8 py test_mutations.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import regime_analysis as ra
import sota_additions as sa
import test_cost_convention as tcc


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


if __name__ == "__main__":
    print("[闸门捕获力变异测试]", flush=True)
    m1_regime_fullsample()
    m2_half_cost()
    m3_iv3_fillna()
    print("全部突变体被捕获 ✓（闸门非空真）", flush=True)