"""Compare fixed rank buffers with order-level cost-aware replacements.

Expected gross improvement is calibrated before 2016. Buy and sell orders use
the same per-name execution model and 1M dollars per side in every variant.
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


def order_costs(d, t, n, adv):
    from cost_model import FIM_MI_BP
    volume = adv.loc[t].to_numpy(dtype=float)
    valid = np.isfinite(volume) & (volume > 0)
    fallback = np.median(volume[valid]) if valid.any() else 1_000_000.0
    volume = np.where(valid, volume, fallback)
    rank = d.mcap.loc[t].rank(ascending=False, method="first").to_numpy()
    impact = np.where(rank <= 1000, FIM_MI_BP["large"], FIM_MI_BP["small"])
    participation = np.minimum(1_000_000.0 / n / volume, 1.0)
    return impact * 1e-4 * np.sqrt(participation / 0.01), volume, impact * 1e-4


def select_economic(signal, universe, previous, n, expected, unit_cost, side):
    ids = np.flatnonzero(universe & np.isfinite(signal))
    ordered = ids[np.argsort(-side * signal[ids], kind="stable")]
    if previous is None:
        return set(ordered[:n])
    # Forced exits leave the universe; resolve size changes before optional swaps.
    held = [i for i in ordered if i in previous][:n]
    current = set(held)
    outsiders = [i for i in ordered if i not in current]
    missing = n - len(current)
    current.update(outsiders[:missing])
    outsiders = outsiders[missing:]
    # Each replacement moves 1/n on both sides. Comparing per-dollar returns
    # cancels 1/n, while impact still depends on actual order dollars.
    wanted = set(ordered[:n])
    sellers = sorted((i for i in current if i not in wanted), key=lambda i: side * expected[i] + unit_cost[i])
    buyers = sorted((i for i in outsiders if i in wanted), key=lambda i: side * expected[i] - unit_cost[i], reverse=True)
    for old, new in zip(sellers, buyers):
        if side * (expected[new] - expected[old]) <= unit_cost[new] + unit_cost[old]:
            break
        current.remove(old)
        current.add(new)
    return current


def run_buffer(d, sig, buffer_deciles, rebal=None, *, expected_map=None, adv=None, orders=None):
    """给定缓冲宽度跑多空腿，返回 (净收益序列, 换手序列, 毛收益序列)。"""
    close = d.close; cols = close.columns.values
    rl = [t for t in (rebal if rebal is not None else d.rebal) if t in close.index]
    rets, tos, gross, dates = [], [], [], []
    prevL = prevS = None
    previous = np.zeros(len(cols))
    for k in range(len(rl) - 1):
        t = rl[k]; i = close.index.get_loc(t)
        s = sig.loc[t].values
        u = d.univ.loc[t].values
        idx = np.where(u & np.isfinite(s))[0]
        nt = max(1, len(idx) // NQ)
        fees = np.full(len(s), C10)
        if adv is not None:
            fees, volume_at, mi_at = order_costs(d, t, nt, adv)
        if len(idx) < NQ * 5:
            L, S = set(), set()
        elif expected_map is None:
            L = select_buffered(s, u, prevL, buffer_deciles, nt)
            S = select_buffered(-s, u, prevS, buffer_deciles, nt)
        else:
            bins = pd.qcut(pd.Series(s[idx]).rank(method="first"), NQ, labels=False)
            expected = np.full(len(s), np.nan)
            expected[idx] = bins.map(expected_map).to_numpy()
            L = select_economic(s, u, prevL, nt, expected, fees, +1)
            S = select_economic(s, u, prevS, nt, expected, fees, -1)
        target = np.zeros(len(s))
        if L:
            target[list(L)] += 1.0 / len(L)
        if S:
            target[list(S)] -= 1.0 / len(S)
        change = target - previous
        traded = np.flatnonzero(change)
        if orders is not None:
            orders[t] = dict(zip(traded, change[traded]))
        absolute = np.abs(change)
        to = absolute.sum() / 2
        if adv is None:
            fee = absolute.sum() * C10
        else:
            participation = np.minimum(1_000_000 * absolute / volume_at, 1.0)
            fee = float(absolute @ (mi_at * np.sqrt(participation / 0.01)))
        nxt = rl[k + 1]; j = close.index.get_loc(nxt)
        held = np.flatnonzero(target)
        cumulative = np.nanprod(1 + d.ret.values[i + 1:j + 1, held], axis=0)
        end = np.zeros(len(s))
        end[held] = target[held] * cumulative
        mret = float((end - target).sum())
        if 1 + mret - fee <= 0:
            raise ValueError(f"Portfolio exhausted capital in period beginning {t}")
        previous = end / (1 + mret - fee)
        rets.append(mret - fee); tos.append(to); gross.append(mret); dates.append(t)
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
    adv = d.dollarvol.rolling(21, min_periods=1).median().reindex(d.rebal)
    train = d.rebal[d.rebal < pd.Timestamp(TRAIN_END)]
    test = d.rebal[d.rebal >= pd.Timestamp(TRAIN_END)]
    train_to = run_buffer(d, sig, 0, train, expected_map=dmap, adv=adv)[1].mean()
    matched = min(range(6), key=lambda width: abs(run_buffer(d, sig, width, train, adv=adv)[1].mean() - train_to))
    res, names = {}, {}
    for label, width, mapping in [("nobuffer", 0, None), ("fixed1", 1, None),
                                  ("costaware", 0, dmap), (f"matched(缓冲{matched})", matched, None)]:
        names[label] = {}
        res[label] = run_buffer(d, sig, width, test, expected_map=mapping, adv=adv, orders=names[label])
    rows = []
    for nm, (net, to, gross) in res.items():
        rows.append(dict(组=nm, 测试期起始=TRAIN_END, 全样本=sh(net), 近年=sh(net.loc["2021-01-01":]),
                         弱段=sh(net.loc["2016-01-01":"2020-12-31"]),
                         月均换手=float(to.mean()), 毛夏普=sh(gross)))
    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / "exp_cost_turnover.csv", index=False)
    print(tbl.round(4).to_string(index=False), flush=True)

    # costaware vs nobuffer：省的成本 vs 错过的毛收益
    nb_net, nb_to, nb_gross = res["nobuffer"]
    ca_net, ca_to, ca_gross = res["costaware"]
    common = nb_net.index.intersection(ca_net.index)
    cost_saved = float(((nb_gross - nb_net) - (ca_gross - ca_net)).loc[common].mean()) * 12
    gross_missed = float((nb_gross - ca_gross).loc[common].mean()) * 12
    print(f"    costaware vs nobuffer：年化省成本 {cost_saved*1e4:.1f}bp，年化错过毛收益 {gross_missed*1e4:.1f}bp，"
          f"净差 {sh(ca_net)-sh(nb_net):.4f}", flush=True)
    ref = names[f"matched(缓冲{matched})"]
    different = sum(1 for t, orders in names["costaware"].items()
                    for key in orders.keys() | ref[t].keys()
                    if not np.isclose(orders.get(key, 0), ref[t].get(key, 0)))
    pd.Series(dict(年化省成本bp=cost_saved * 1e4, 年化错过毛收益bp=gross_missed * 1e4,
                   净夏普差=sh(ca_net) - sh(nb_net), 不同订单数=different,
                   换手匹配缓冲decile=matched)).to_csv(R / "exp_cost_turnover_decomp.csv")
    print("已存 results/exp_cost_turnover.csv / exp_cost_turnover_decomp.csv", flush=True)


if __name__ == "__main__":
    main()
