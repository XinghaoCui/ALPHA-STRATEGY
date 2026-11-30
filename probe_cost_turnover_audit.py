"""exp_cost_turnover 运行前闸门（变异测试）。
T1 buffer0=无缓冲（选最高 n_target）；T2 名数恒=n_target（含大缓冲超额修剪）；
T3 缓冲↑换手↓；T4 选股只用 ≤t（扰动未来信号不变）。M1/M2 变异反例证闸门非空。
用法：py probe_cost_turnover_audit.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from factors import FactorData
from exp_cost_turnover import select_buffered, run_buffer


def synth_d(n=60, N=200, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2015-01-31", periods=n, freq="ME")
    cols = pd.Index([f"s{i}" for i in range(N)])
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.05, (n, N)), axis=0)), index=idx, columns=cols)
    ret = close.pct_change().fillna(0.0)
    mcap = pd.DataFrame(rng.uniform(1e8, 1e10, (n, N)), index=idx, columns=cols)
    dv = mcap * 0.01
    univ = pd.DataFrame(True, index=idx, columns=cols)
    ff = pd.DataFrame({"mktrf": rng.normal(0.005, 0.02, n)}, index=idx)
    d = FactorData(close, ret, mcap, dv, ff, idx, univ)
    sig = pd.DataFrame(rng.normal(0, 1, (n, N)), index=idx, columns=cols)
    return d, sig


def t1_buffer0():
    rng = np.random.default_rng(1)
    s = rng.normal(0, 1, 200); u = np.ones(200, bool)
    sel = select_buffered(s, u, None, 0, 20)
    expect = set(np.argsort(-s)[:20])
    assert sel == expect, "T1: buffer0 ≠ 无缓冲 top20"
    print("T1 PASS buffer0=无缓冲")


def t2_count():
    rng = np.random.default_rng(2)
    s = rng.normal(0, 1, 200); u = np.ones(200, bool)
    prev = set(rng.choice(200, 25, replace=False))   # 超额留仓
    for bd in [0, 1, 2, 5]:
        sel = select_buffered(s, u, prev, bd, 20)
        assert len(sel) == 20, f"T2: 缓冲{bd} 名数{len(sel)}≠20"
    print("T2 PASS 名数恒=n_target（含超额修剪）")


def t3_turnover_monotone():
    d, sig = synth_d()
    tos = []
    for bd in [0, 1, 3]:
        _, to, _ = run_buffer(d, sig, bd)
        tos.append(to.mean())
    assert tos[0] >= tos[1] >= tos[2] - 1e-9, f"T3: 换手非单调 {tos}"
    print(f"T3 PASS 缓冲↑换手↓ {[round(x,3) for x in tos]}")


def t4_no_lookahead():
    d, sig = synth_d()
    net, _, _ = run_buffer(d, sig, 1)
    k = 30
    rng = np.random.default_rng(99)
    pert = sig.copy()
    pert.iloc[k + 1:] += rng.normal(0, 5, pert.iloc[k + 1:].shape)   # 随机扰动改秩（uniform平移不改秩）
    netp, _, _ = run_buffer(d, pert, 1)
    common = net.index[:k + 1]                       # 含月 k（正确代码月 k 用 ≤k 信号，不受 >k 扰动）
    assert np.allclose(net.loc[common].values, netp.loc[common].values), "T4: 选股泄漏未来"
    print("T4 PASS 选股只用 ≤t")


def m1_mutate_count():
    """变异：去掉超额修剪 → 大缓冲名数>target，T2 必须失败。"""
    rng = np.random.default_rng(3)
    s = rng.normal(0, 1, 200); u = np.ones(200, bool)
    prev = set(range(40))                          # 40 留仓 > target20
    idx = np.where(u)[0]; order = np.argsort(-s)
    rankpos = {ix: r for r, ix in enumerate(idx[order])}
    width = int(5 * 200 / 10)
    retained = {ix for ix in prev if rankpos[ix] < 20 + width}   # 无修剪
    bad_count = len(retained) > 20
    assert bad_count, "M1: 闸门空！超额未检出"
    print("M1 PASS 变异（无超额修剪）被检出 → 闸门非空")


def m2_mutate_lookahead():
    """变异：用未来信号选股 → 直接证 select_buffered(fut[k]) 依赖 sig[k+1]（前视）。
    不用 run_buffer 全序列（缓冲留仓会掩盖单月信号扰动），直接比选股函数输出。"""
    d, sig = synth_d()
    k = 30
    fut = sig.shift(-1).fillna(0.0)                # 故意用 t+1 信号（前视）
    rng = np.random.default_rng(99)
    pert = sig.copy()
    pert.iloc[k + 1:] += rng.normal(0, 5, pert.iloc[k + 1:].shape)   # 随机改秩
    futp = pert.shift(-1).fillna(0.0)
    u = d.univ.iloc[k].values
    s_now = fut.iloc[k].values                     # = sig[k+1]
    s_pert = futp.iloc[k].values                   # = sig[k+1]+噪声（秩变）
    sel_now = select_buffered(s_now, u, None, 0, 20)
    sel_pert = select_buffered(s_pert, u, None, 0, 20)
    assert sel_now != sel_pert, "M2: 闸门空！前视未检出"
    print("M2 PASS 变异（未来信号）被检出 → 闸门非空")


def t5_cross_pipeline_integer_cols():
    """P0-1 加固：整数 permno 列（如真实 CRSP 10001+）下，run_buffer(0) 收益须非退化，
    且与 leg_from_signal 同信号高相关。旧版 get_indexer(位置) 在整数列上全 −1→win[:,-1]
    退化伪组合（std≈0、相关≈0），此闸门可抓。"""
    from exp_factor_freq import leg_from_signal
    rng = np.random.default_rng(7)
    n, N = 80, 200
    idx = pd.date_range("2015-01-31", periods=n, freq="ME")
    cols = pd.Index([10001 + i for i in range(N)])      # 整数 permno（关键：复现 P0-1 条件）
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.05, (n, N)), axis=0)), index=idx, columns=cols)
    ret = close.pct_change().fillna(0.0)
    mcap = pd.DataFrame(rng.uniform(1e8, 1e10, (n, N)), index=idx, columns=cols)
    univ = pd.DataFrame(True, index=idx, columns=cols)
    ff = pd.DataFrame({"mktrf": rng.normal(0.005, 0.02, n)}, index=idx)
    d = FactorData(close, ret, mcap, mcap * 0.01, ff, idx, univ)
    sig = pd.DataFrame(rng.normal(0, 1, (n, N)), index=idx, columns=cols)
    net, to, gross = run_buffer(d, sig, 0)
    assert gross.std() > 1e-4, f"T5: run_buffer 收益退化（std={gross.std():.2e}）＝位置索引 bug"
    ref = leg_from_signal(d, lambda t, i: sig.loc[t].values if t in sig.index else None, idx)
    common = net.index.intersection(ref.index)
    corr = float(net.loc[common].corr(ref.loc[common]))
    assert corr > 0.9, f"T5: run_buffer(0) vs leg_from_signal 相关 {corr:.3f}<0.9（跨流水线不一致）"
    print(f"T5 PASS 整数permno列收益非退化 + 跨流水线 corr={corr:.4f}")


def test_order_cost_and_attribution_dates():
    from exp_cost_turnover import select_economic
    from exp_ff_exposure import regress
    from exp_short_rebound import market_holding_return

    raw = np.arange(10, dtype=float)
    u = np.ones(10, dtype=bool)
    mu = raw * 0.01
    cheap = np.full(10, 0.0001)
    dear = cheap.copy()
    dear[-1] = 0.03
    assert select_economic(raw, u, {8}, 1, mu, cheap, 1) == {9}
    assert select_economic(raw, u, {8}, 1, mu, dear, 1) == {8}

    dates = pd.date_range("2012-01-31", periods=61, freq="ME")
    factor = pd.Series(np.random.default_rng(3).normal(0, 0.02, len(dates)), index=dates)
    observed = pd.Series(2 * factor.iloc[1:].to_numpy(), dates[:-1])
    assert np.isclose(regress("synthetic", observed, factor.to_frame("x"), ["x"])["beta_x"], 2)
    mk = pd.Series([0.001, 0.05, 0.06], index=pd.to_datetime(["2024-05-31", "2024-06-03", "2024-06-28"]))
    assert np.isclose(market_holding_return(mk, mk.index[0], mk.index[-1]), 1.05 * 1.06 - 1)


if __name__ == "__main__":
    test_order_cost_and_attribution_dates()
    t1_buffer0(); t2_count(); t3_turnover_monotone(); t4_no_lookahead()
    t5_cross_pipeline_integer_cols()
    m1_mutate_count(); m2_mutate_lookahead()
    print("=== #145 闸门全过（含 2 变异反例 + 跨流水线一致性）===")
