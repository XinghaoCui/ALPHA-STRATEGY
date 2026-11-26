"""成本感知换手（路3 题2，负责人「哪些换仓其实可以省下」）。

假设 H3：排名刚越界的新股改善甚微但双边付成本；用经济校准的缓冲带（预期改善 vs 双边成本）
省净成本。在 WQ40 高换手腿（月频换手~0.89）上测。

四组对照（同信号/同十分位/同月频/flat10）：
  nobuffer  无缓冲：每月重选 top/bottom 十分位（基线）。
  fixed1    固定缓冲带：留仓若秩仍在目标十分位±1 decile 内，否则替换。
  costaware 成本感知缓冲：缓冲宽度由【训练段】排名→收益映射经济校准——
            边界名预期改善 ≈ decile_spread_train，双边成本 ≈ 2c·(2/n)，
            留仓条件＝预期改善 < 双边成本 → 缓冲 decile 数 = ceil(2c·(2/n)/spread_per_decile)。
  matched   换手匹配固定缓冲：扫固定缓冲宽度，选换手最接近 costaware 者（公平对照，
            区分「成本感知经济校准」vs「单纯少交易」）。

OOS 纪律：排名→收益映射只用训练段（<2016）估计；测试段（2016+）应用。缓冲决策只用 ≤t 秩。
持有期收益 t+1→下一调仓（日等权复合），换手 _leg_to（Σ|Δw|/2），净=毛−2c·to。
报告：净夏普全样本/近年/弱段＋月均换手＋成本；costaware vs nobuffer 省的成本 vs 错过的毛收益。
放弃判据：换手匹配后 costaware 与 matched 接近 → 简单缓冲带留基线（经济校准无增量）。

用法：py exp_cost_turnover.py
"""
from __future__ import annotations
import gc
from pathlib import Path
import numpy as np
import pandas as pd

from factors import FactorData, prepare
from factor_eval import _leg_to
from characteristics_alpha4 import all_chars_alpha4
from exp_rebalance_freq import sh

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010
NQ = 10
TRAIN_END = "2016-01-01"


def decile_ret_map(d, sig, train_end=TRAIN_END):
    """训练段（<train_end）各十分位平均月收益（用于经济校准缓冲宽度，OOS 无前视）。"""
    close = d.close
    rets = {q: [] for q in range(NQ)}
    rl = [t for t in d.rebal if t in close.index and t < pd.Timestamp(train_end)]
    for k in range(len(rl) - 1):
        t = rl[k]; i = close.index.get_loc(t)
        s = sig.loc[t].values
        u = d.univ.loc[t].values
        idx = np.where(u & np.isfinite(s))[0]
        if len(idx) < NQ * 5:
            continue
        sv = pd.Series(s[idx], index=idx)
        q = pd.qcut(sv.rank(method="first"), NQ, labels=False).values
        nxt = rl[k + 1]; j = close.index.get_loc(nxt)
        win = d.ret.values[i + 1:j + 1]
        for qq in range(NQ):
            pos = idx[q == qq]
            li = close.columns.get_indexer(close.columns[pos])
            r = np.nanprod(1.0 + np.nanmean(win[:, li], axis=1)) - 1.0
            rets[qq].append(r)
    return {q: float(np.mean(v)) if v else 0.0 for q, v in rets.items()}


def select_buffered(sig_t, u, prev, buffer_deciles, n_target):
    """缓冲带选股：留仓若秩在目标带±buffer 内；其余按信号补满 n_target。返回名集合。"""
    idx = np.where(u & np.isfinite(sig_t))[0]
    if len(idx) < n_target:
        return set(idx)
    ranks = pd.Series(sig_t[idx], index=idx).rank(method="first").values
    order = np.argsort(-sig_t[idx])           # 信号降序（多头取最高）
    top_idx = idx[order[:n_target]]
    if prev is None or buffer_deciles <= 0:
        return set(top_idx)
    n = len(idx)
    width = int(buffer_deciles * n / NQ)
    lo, hi = n - n_target - width, n - n_target + width   # 目标带秩区间（多头高位）
    # 留仓：prev 中秩仍在 [lo, hi) 者（用秩位置）
    rankpos = {ix: r for r, ix in enumerate(idx[order])}   # 0=最高信号
    retained = {ix for ix in prev if ix in rankpos and rankpos[ix] < n_target + width}
    # 留仓超额（大缓冲）→ 按信号秩取最优 n_target，保证 |result|=n_target（等权口径）
    if len(retained) > n_target:
        retained = set(sorted(retained, key=lambda ix: rankpos[ix])[:n_target])
    # 补满：从信号最高往下取不在 retained 者
    fill = []
    for ix in idx[order]:
        if len(retained) + len(fill) >= n_target:
            break
        if ix not in retained:
            fill.append(ix)
    return retained | set(fill)


def run_buffer(d, sig, buffer_deciles, rebal=None):
    """给定缓冲宽度跑多空腿，返回 (净收益序列, 换手序列, 毛收益序列)。"""
    close = d.close; cols = close.columns.values
    rl = [t for t in (rebal if rebal is not None else d.rebal) if t in close.index]
    rets, tos, gross, dates = [], [], [], []
    prevL = prevS = None
    n_target = None
    for k in range(len(rl) - 1):
        t = rl[k]; i = close.index.get_loc(t)
        s = sig.loc[t].values
        u = d.univ.loc[t].values
        idx = np.where(u & np.isfinite(s))[0]
        if len(idx) < NQ * 5:
            prevL = prevS = None; continue
        nt = len(idx) // NQ
        L = select_buffered(s, u, prevL, buffer_deciles, nt)
        # 空头：信号最低 nt（对 −sig 做同样缓冲）
        S = select_buffered(-s, u, prevS, buffer_deciles, nt)
        # P0-1 修复：select_buffered 返回的是【位置索引】（np.where 子集），不是 permno 标签。
        # 旧版 get_indexer(list(L)) 期望标签→整数位置几乎不匹配 permno→返回 −1→win[:,-1]
        # 静默取最后一列，多空均退化成伪组合。直接用位置索引 win[:, list(L)]。
        li = list(L); si = list(S)
        nxt = rl[k + 1]; j = close.index.get_loc(nxt)
        win = d.ret.values[i + 1:j + 1]
        if len(win) == 0:
            prevL = prevS = None; continue
        with np.errstate(invalid="ignore"):
            dl = np.nanmean(win[:, li], axis=1) - np.nanmean(win[:, si], axis=1)
        mret = float(np.nanprod(1.0 + dl) - 1.0)
        to = (_leg_to(L, prevL) + _leg_to(S, prevS)) if prevL is not None else 0.0
        rets.append(mret - 2 * C10 * to); tos.append(to); gross.append(mret); dates.append(t)
        prevL, prevS = L, S
    net = pd.Series(rets, index=pd.DatetimeIndex(dates))
    return net, pd.Series(tos, index=net.index), pd.Series(gross, index=net.index)


def main():
    print("[1/3] 数据 + WQ40 信号 ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    g4 = all_chars_alpha4(d)
    # 生产符号 +1（walk-forward 学习定向，与 exp_allfactor_freq_refresh SIGN_OVERRIDE 一致；
    # ES4 先验 −1 但实测 +IC，raw 信号须 ×(+1) 才是可交易方向）
    sig = (1 * g4["wq_alpha40"]).where(d.univ)
    del g4; gc.collect()

    print("[2/3] 训练段排名→收益映射 + 经济校准缓冲宽度 ...", flush=True)
    dmap = decile_ret_map(d, sig)
    spread = dmap[NQ - 1] - dmap[0]          # 多空 decile spread（训练段月收益）
    n_avg = int(d.univ.sum(axis=1).median()) // NQ
    bilateral = 2 * C10 * (2.0 / n_avg)      # 双边成本（替换一股近似 2/n 权重×2c）
    spread_per_decile = abs(spread) / NQ if spread != 0 else 1e-6
    ca_deciles = max(0, int(np.ceil(bilateral / spread_per_decile)))
    print(f"    训练段 decile spread={spread:.5f}/月，n_avg={n_avg}，双边成本≈{bilateral:.5f}，"
          f"成本感知缓冲≈{ca_deciles} decile", flush=True)

    print("[3/3] 四组对照 ...", flush=True)
    groups = {"nobuffer": 0, "fixed1": 1, "costaware": ca_deciles}
    res = {}
    for nm, bd in groups.items():
        net, to, gross = run_buffer(d, sig, bd)
        res[nm] = (net, to, gross)
        print(f"  {nm}(缓冲{bd}decile) 完成", flush=True)
    # 换手匹配固定缓冲：扫 0..5 decile，选换手最接近 costaware 者
    ca_to = res["costaware"][1].mean()
    best_bd, best_diff = 0, 1e9
    for bd in range(0, 6):
        _, to, _ = run_buffer(d, sig, bd)
        if abs(to.mean() - ca_to) < best_diff:
            best_diff, best_bd = abs(to.mean() - ca_to), bd
    net_m, to_m, gross_m = run_buffer(d, sig, best_bd)
    res[f"matched(缓冲{best_bd})"] = (net_m, to_m, gross_m)
    print(f"  换手匹配固定缓冲={best_bd} decile（目标换手{ca_to:.3f}）", flush=True)

    rows = []
    for nm, (net, to, gross) in res.items():
        rows.append(dict(组=nm, 全样本=sh(net), 近年=sh(net.loc["2021-01-01":]),
                         弱段=sh(net.loc["2016-01-01":"2020-12-31"]),
                         月均换手=float(to.mean()), 毛夏普=sh(gross)))
    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / "exp_cost_turnover.csv", index=False)
    print(tbl.round(4).to_string(index=False), flush=True)

    # costaware vs nobuffer：省的成本 vs 错过的毛收益
    nb_net, nb_to, nb_gross = res["nobuffer"]
    ca_net, ca_to, ca_gross = res["costaware"]
    common = nb_net.index.intersection(ca_net.index)
    cost_saved = float((2 * C10 * (nb_to - ca_to)).loc[common].mean()) * 12
    gross_missed = float((nb_gross - ca_gross).loc[common].mean()) * 12
    print(f"    costaware vs nobuffer：年化省成本 {cost_saved*1e4:.1f}bp，年化错过毛收益 {gross_missed*1e4:.1f}bp，"
          f"净差 {sh(ca_net)-sh(nb_net):.4f}", flush=True)
    pd.Series(dict(年化省成本bp=cost_saved * 1e4, 年化错过毛收益bp=gross_missed * 1e4,
                   净夏普差=sh(ca_net) - sh(nb_net), 成本感知缓冲decile=ca_deciles,
                   换手匹配缓冲decile=best_bd)).to_csv(R / "exp_cost_turnover_decomp.csv")
    print("已存 results/exp_cost_turnover.csv / exp_cost_turnover_decomp.csv", flush=True)


if __name__ == "__main__":
    main()