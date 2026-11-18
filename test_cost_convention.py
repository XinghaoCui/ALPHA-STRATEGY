"""统一成本口径回归闸门（2026-11-18 审计 P0-1/P1-C/E/F/R 修复的防复发测试）。

约定（全项目唯一）：多空两腿各名义 1，τL/τS=各腿成分替换比例，
  总成交 Σ|Δw| = 2(τL+τS)；单边成本 c 的全成本 = c·Σ|Δw| = 2c·(τL+τS)。
  换手 to ≡ Σ|Δw|/2 = τL+τS（双腿和）；净 = 毛 − 2·c·to。
  杠杆 w：成分 to 乘 w；杠杆变化 |Δw| 两腿各交易 |Δw| → to 项 +|Δw|；
  期货对冲单腿名义 w·beta → 成交 |Δ(w·beta)| → to 项 +|Δ(w·beta)|/2。

本文件用合成数据独立手算参照，断言各引擎逐位一致。任何把成本改回半额、
漏收留仓稀释、期货项双倍、iv3 行和≠1 的突变体都必须在这里失败。
运行：PYTHONIOENCODING=utf-8 py test_cost_convention.py
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from factors import FactorData
from factor_eval import evaluate, forward_returns, COST
from momentum_targetvol import build_ls, realized_vol
from portfolio_multifactor import hedge_series
from portfolio_multifactor_strategy import core_net
from rerun_sota_costv2 import cost_series, C10
from sota_additions import iv3_weights
from cost_model import FIM_MI_BP, OPEN_PREMIUM_BP

C = 0.0010


def _toy_factor_data(n_months=48, n_stocks=60, seed=7):
    """合成 FactorData：日频收益/FF，月末调仓（最后交易日），全 universe。"""
    daily = pd.bdate_range("1998-01-01", "2005-12-31")
    s = daily.to_series()
    me = s.groupby([s.index.year, s.index.month]).max()
    rebal = pd.DatetimeIndex(me.values)
    rebal = rebal[rebal.year >= 2000][:n_months]
    rng = np.random.default_rng(seed)
    cols = pd.Index(np.arange(10000, 10000 + n_stocks), name="permno")
    ret = pd.DataFrame(rng.normal(0.0003, 0.015, (len(daily), n_stocks)),
                       index=daily, columns=cols)
    close = pd.DataFrame(100.0, index=daily, columns=cols)
    mcap = pd.DataFrame(1e6, index=daily, columns=cols)
    dv = pd.DataFrame(1e7, index=daily, columns=cols)
    ff = pd.DataFrame({"mktrf": rng.normal(0.0003, 0.01, len(daily)),
                       "smb": rng.normal(0.0, 0.005, len(daily)),
                       "hml": rng.normal(0.0, 0.005, len(daily)),
                       "rf": np.full(len(daily), 0.0001)}, index=daily)
    univ = pd.DataFrame(True, index=rebal, columns=cols)
    return FactorData(close, ret, mcap, dv, ff, rebal, univ)


def _flip_signal(d, n_stocks=60):
    """每月十分位完全翻转的多空信号 → τL=τS=1 → to=2（独立手算参照）。"""
    base = np.arange(n_stocks, dtype=float)
    return pd.DataFrame([np.roll(base, 30 * k) for k in range(len(d.rebal))],
                        index=d.rebal, columns=d.close.columns)


def test_evaluate_full_cost():
    d = _toy_factor_data()
    sig = _flip_signal(d)
    fwd = forward_returns(d)
    res = evaluate(sig, d, fwd, "flip", cost=C)
    # 完全翻转 → 每月 τL=τS=1 → to=2（旧版仅多头腿=1 → 半额成本，必失败）
    np.testing.assert_allclose(res["turnover"], 2.0, rtol=1e-12)
    # 恒等式 (毛年化−净年化) = 2·c·to·12 → / (24·to) == c
    implied = (res["ls_ann"] - res["net_ann"]) / (24 * res["turnover"])
    np.testing.assert_allclose(implied, C, rtol=1e-10)
    # 逐月净 = 毛 − 2c·to
    np.testing.assert_allclose(res["net_series"].values,
                               res["ls_series"].values - 2 * C * 2.0, rtol=1e-12)
    print("  T1 evaluate 双腿全成本 + 隐含成本恒等式：PASS", flush=True)


def test_build_ls_and_cross_engine():
    d = _toy_factor_data()
    sig = _flip_signal(d)
    daily, monthly, base_to = build_ls(d, sig)
    # base_to = τL+τS = 2（旧版 0.5(tl+ts)=1 → 半额，必失败）
    np.testing.assert_allclose(base_to.dropna().values, 2.0, rtol=1e-12)
    fwd = forward_returns(d)
    res = evaluate(sig, d, fwd, "flip", cost=C)
    # 跨引擎换手一致（同名单/同窗口；evaluate 标量均值 == build_ls 月均值）
    np.testing.assert_allclose(res["turnover"], float(base_to.mean()), rtol=1e-10)
    print("  T2 build_ls 双腿和 + 与 evaluate 换手跨引擎一致：PASS", flush=True)


def test_core_net_overlay_convention():
    d = _toy_factor_data()
    sig = _flip_signal(d)
    args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)
    net = core_net(d, sig, args, C)
    # 独立重算组件（同函数），手算统一口径净收益
    daily, monthly, base_to = build_ls(d, sig)
    sigma = realized_vol(daily, monthly.index, args.window)
    w = (args.target / sigma).clip(upper=args.cap).where(sigma.notna(), 1.0)
    mk, beta = hedge_series(monthly, d, args.beta_win)
    to_base = base_to.fillna(float(base_to.mean()))
    dw = w.diff().abs().fillna(0.0)
    dwbeta = (w * beta).diff().abs().fillna(0.0)
    gross = w * (monthly - beta * mk)
    to_full = w * to_base + dw + 0.5 * dwbeta     # 期货单腿 ÷2（旧版双倍必失败）
    ref = gross - 2 * C * to_full.where(gross.notna())
    pd.testing.assert_series_equal(net, ref, check_names=False, rtol=1e-12, atol=1e-14)
    # 期货项方向性探针：dwbeta>0 的月份，净收益必须高于「期货双倍成本」突变体
    mut = gross - 2 * C * (w * to_base + dw + dwbeta).where(gross.notna())
    active = dwbeta > 1e-8
    assert active.any() and (net[active] > mut[active]).all()
    print("  T3 core_net 杠杆缩放 + 期货项÷2（逐位==手算）：PASS", flush=True)


def _toy_cost_data():
    """6 股 toy，ADV=K=$1M → part=|Δw|，FIM 手算闭合。"""
    dates = pd.DatetimeIndex(["2020-01-31", "2020-02-28", "2020-03-31"])
    cols = pd.Index([1, 2, 3, 4, 5, 6], name="permno")
    close = pd.DataFrame(10.0, index=dates, columns=cols)
    dv = pd.DataFrame(1e6, index=dates, columns=cols)
    mcap = pd.DataFrame(1e6, index=dates, columns=cols)
    univ = pd.DataFrame(True, index=dates, columns=cols)
    return SimpleNamespace(close=close, ret=close * 0, dollarvol=dv, mcap=mcap,
                           rebal=dates, univ=univ)


def _fim(aw, mi=None):
    """单名 FIM 成本（K=ADV=1e6 → part=aw），收益单位。"""
    mi = FIM_MI_BP["large"] if mi is None else mi
    return aw * mi * np.sqrt(min(aw, 1.0) / 0.01) * 1e-4


def test_cost_series_full_weight_diff():
    d = _toy_cost_data()
    A, B, Cc, D, E, F = 1, 2, 3, 4, 5, 6
    changed = [
        ({A, B}, set(), {Cc, D}, set()),          # m1 建仓 2+2
        ({A, B, E}, {A, B}, {Cc, D, F}, {Cc, D}),  # m2 扩腿 2→3（留仓稀释）
        ({Cc, D, F}, {A, B, E}, {A, B, E}, {Cc, D, F}),  # m3 多空互换
    ]
    K = 1e6
    cost, to = cost_series(d, changed, K, False, dates=d.rebal)
    # 手算：m1 每腿 2 名×1/2；m2 进入 1/3 + 留仓 2×|1/3−1/2|=1/3 → Σ|Δw|=2/3/腿；
    #       m3 退出 3×1/3 + 进入 3×1/3 = 2/腿
    aw1 = [0.5, 0.5]
    aw2 = [1 / 3, 1 / 6, 1 / 6]
    aw3 = [1 / 3] * 6
    ref1 = 2 * sum(_fim(a) for a in aw1)
    ref2 = 2 * sum(_fim(a) for a in aw2)
    ref3 = 2 * sum(_fim(a) for a in aw3)
    np.testing.assert_allclose(cost.values, [ref1, ref2, ref3], rtol=1e-12)
    np.testing.assert_allclose(to.values, [1.0, 2 / 3, 2.0], rtol=1e-12)
    # 突变体探针：旧版「仅对称差名×新权重」在 m2 漏收留仓稀释 → 必须少收
    # （m2 对称差只有进入名 E，A/B 留仓；旧版每腿仅收 _fim(1/3)）
    mutant2 = 2 * _fim(1 / 3)
    assert cost.iloc[1] > mutant2
    # lev=2 常数：|Δw| 与 Q 同乘 2 → 成本×2^1.5（part=2aw<1 未触帽）
    cost2, to2 = cost_series(d, changed, K, False, dates=d.rebal,
                             lev=np.full(3, 2.0))
    np.testing.assert_allclose(cost2.values, cost.values * 2 ** 1.5, rtol=1e-12)
    np.testing.assert_allclose(to2.values, to.values * 2, rtol=1e-12)
    # dw overlay：m2 |Δlev|=0.1 → 存量 3+3 名各交易 0.1/3
    dw = np.array([0.0, 0.1, 0.0])
    cost3, to3 = cost_series(d, changed, K, False, dates=d.rebal, dw=dw)
    ov2 = 2 * 3 * _fim(0.1 / 3)
    np.testing.assert_allclose(cost3.values, [ref1, ref2 + ov2, ref3], rtol=1e-12)
    np.testing.assert_allclose(to3.values, [1.0, 2 / 3 + 0.1, 2.0], rtol=1e-12)
    # dwbeta 期货单腿：平价 C10×|Δ(w·beta)|；to 项 +dwbeta/2
    db = np.array([0.0, 0.2, 0.0])
    cost4, to4 = cost_series(d, changed, K, False, dates=d.rebal, dwbeta=db)
    np.testing.assert_allclose(cost4.values, [ref1, ref2 + C10 * 0.2, ref3], rtol=1e-12)
    np.testing.assert_allclose(to4.values, [1.0, 2 / 3 + 0.1, 2.0], rtol=1e-12)
    # open_premium：按成交名义 Σ|Δw| 全额 2bp（旧版半额必失败）
    cost5, _ = cost_series(d, changed, K, True, dates=d.rebal)
    prem = [2 * sum(aw1), 2 * sum(aw2), 2 * sum(aw3)]
    np.testing.assert_allclose(cost5.values - cost.values,
                               np.array(prem) * OPEN_PREMIUM_BP * 1e-4, rtol=1e-12)
    print("  T4 cost_series 全权重差/留仓稀释/lev^1.5/overlay/期货/开盘溢价：PASS", flush=True)


def test_iv3_weights_row_sums():
    idx = pd.date_range("2000-01-31", periods=60, freq="ME")
    rng = np.random.default_rng(3)
    m = pd.Series(rng.normal(0.01, 0.05, 60), index=idx)
    i = pd.Series(rng.normal(0.01, 0.05, 60), index=idx)
    h = pd.Series(np.nan, index=idx, dtype=float)
    h.iloc[20:] = rng.normal(0.01, 0.05, 40)      # 第三腿第20月起才有
    w = iv3_weights({"m": m, "i": i, "h": h}, 36, 0.6)
    sums = w.sum(axis=1)
    np.testing.assert_allclose(sums.values, 1.0, rtol=1e-12)   # 旧版部分缺失月=1.333 必失败
    # sd=rolling(36,min24).shift(1) → m/i 第24月起有效；h 第44月起有效
    np.testing.assert_allclose(w.iloc[:24].values, 1 / 3, rtol=1e-12)  # 全NaN热身→等权
    assert (w["h"].iloc[24:44] == 0.0).all()                    # 部分缺失月：缺失腿=0
    nan3 = {k: pd.Series(np.nan, index=idx) for k in ("m", "i", "h")}
    full = iv3_weights(nan3, 36, 0.6)
    np.testing.assert_allclose(full.values, 1 / 3, rtol=1e-12)  # 三腿全 NaN → 等权先验
    print("  T5 iv3_weights 行和恒1/缺失腿0/全NaN等权：PASS", flush=True)


if __name__ == "__main__":
    print("[统一成本口径回归闸门]", flush=True)
    test_evaluate_full_cost()
    test_build_ls_and_cross_engine()
    test_core_net_overlay_convention()
    test_cost_series_full_weight_diff()
    test_iv3_weights_row_sums()
    print("全部 PASS ✓（半额成本/留仓漏收/期货双倍/iv3行和 突变体均被捕获）", flush=True)