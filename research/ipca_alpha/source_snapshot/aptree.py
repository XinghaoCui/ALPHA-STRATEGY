"""Asset Pricing Tree（AP-tree, Bryzgalova-Pelger-Zhu 2025 JF）实现 + OOS 对比。

方法（子代理核实 jsliu 官方移植 + Cong et al. 2025）：
  阶段1 生长条件排序树：分裂目标 = 最大化节点组合切线组合的 Sharpe²（SR²=μ'Σ⁻¹μ），
        增益 = SR²(现有基差组合 ∪ 子组合) − SR²(现有基差)。候选分裂 = 逐月截面秩的中位数
        二分（默认 binary median）。贪心选最优 (特征, 切点)，递归到 max_depth，min-leaf 约束。
  阶段2 弹性网均值-方差剪枝：min_w w'(Σ+λ₂I)w − 2μ̃'w + λ₁‖w‖₁（LassoLars 增广系统），
        均值收缩 μ̃=(1−δ)μ+δ·grand_mean，深度归一 1/√(2^depth)，权重去均值+Σ|w|=1。
        时序 CV（expanding）选 (δ,λ₁)。节点组合 = 全部节点（中间+叶），等权。
  OOS：树结构只在 train_fit 生长；val 调参；test 应用同一分裂规则（相对中位数秩，无前视）。

对比基线：单排序（8 特征中位数多空）切线 / 等权 / 市值权 / 动量多空。判 AP-tree 是否优越
看 OOS 夏普/回撤，而非样本内（分裂过拟合 + 多重检验，须 deflated Sharpe，Bailey-López de Prado 2014）。

简化（明确标注，偏离论文处）：binary median 切点（非全分位网格）、depth=3、δ/λ₂ 小网格、
等权节点（论文基线权重未核实）。结果（派生）-> results/aptree_*。中文标签。
用法：py aptree.py [--univ 3000] [--split 2015-01-01] [--depth 3]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from sklearn.linear_model import LassoLars

from factors import prepare
from factor_eval import forward_returns, monthly_rf, COST
from characteristics import all_chars
from labels_zh import zh, ROW_ZH

RESULTS = Path(__file__).resolve().parent / "results"
CHARS = ["size", "mom", "rev", "bm", "gp", "ag", "accr", "lev"]
LAM2 = 1e-4


def perf(x):
    x = pd.Series(x).dropna()
    c = (1 + x).cumprod()
    mdd = float((c / c.cummax().clip(lower=1.0) - 1).min())
    ann = x.mean() * 12
    sh = ann / (x.std() * np.sqrt(12)) if x.std() else np.nan
    return dict(ann=ann, sharpe=sh, mdd=mdd, calmar=ann / abs(mdd) if mdd else np.nan)


def sharpe2(R, lam2=LAM2):
    """基差组合矩阵 (T x k) 的切线 Sharpe² = μ'Σ⁻¹μ（ ridge 稳定）。"""
    R = np.asarray(R, float)
    if R.ndim == 1:
        R = R[:, None]
    R = R[np.isfinite(R).all(1)]
    if R.shape[0] < 24 or R.shape[1] == 0:
        return 0.0
    mu = R.mean(0)
    S = np.cov(R.T) + lam2 * np.eye(R.shape[1])
    return float(mu @ np.linalg.solve(S, mu))


def node_returns(mask, excess):
    fin = np.isfinite(excess)
    num = np.where(mask & fin, excess, 0.0).sum(1)
    den = (mask & fin).sum(1)
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


@dataclass
class Node:
    path: tuple = ()          # ((char, side), ...) 从根到本节点
    depth: int = 0
    ret: np.ndarray = None
    char: int = -1
    children: tuple = ()


def mask_from_path(path, ranks, univ):
    m = univ.copy()
    for c, side in path:
        r = ranks[:, :, c]
        m = m & ((r <= 0.5) if side == "L" else (r > 0.5))
    return m


def grow_tree(ranks, excess, univ, max_depth, min_leaf):
    nodes = [Node(path=(), depth=0, ret=node_returns(univ, excess))]

    def split(idx):
        nd = nodes[idx]
        if nd.depth >= max_depth:
            return
        best = None
        basis = [n.ret for n in nodes]
        base_sr = sharpe2(np.column_stack(basis))
        for c in range(ranks.shape[2]):
            lm = mask_from_path(nd.path, ranks, univ) & (ranks[:, :, c] <= 0.5)
            rm = mask_from_path(nd.path, ranks, univ) & (ranks[:, :, c] > 0.5)
            if lm.sum() < min_leaf or rm.sum() < min_leaf:
                continue
            rl, rr = node_returns(lm, excess), node_returns(rm, excess)
            newb = [r for j, r in enumerate(basis) if j != idx] + [rl, rr]
            gain = sharpe2(np.column_stack(newb)) - base_sr
            if best is None or gain > best[0]:
                best = (gain, c, lm, rm, rl, rr)
        if best is None or best[0] <= 1e-8:
            return
        gain, c, lm, rm, rl, rr = best
        nd.char = c
        li, ri = len(nodes), len(nodes) + 1
        nodes.append(Node(nd.path + ((c, "L"),), nd.depth + 1, rl))
        nodes.append(Node(nd.path + ((c, "R"),), nd.depth + 1, rr))
        nd.children = (li, ri)
        split(li)
        split(ri)

    split(0)
    return nodes


def prune_weights(R_fit, depths, delta, lam1):
    """弹性网 MV 剪枝（LassoLars 增广），返回 (去均值+归一权重, 去均值【前】非零数)。
    优化在深度归一收益 R/√2^depth 上进行；【部署/验证必须用同一归一】
    （审计 P1-A：旧版拟合归一、部署用原始 R → 优化目标≠部署组合）。
    R2-B2-7 修复：nz 必须在去均值【前】计数——去均值把 Lasso 的零系数变成非零
    （w−mean），旧版在 main 里对去均值后权重数 nz，稀疏性守卫 nz<2 形同虚设。"""
    Rn = R_fit / np.sqrt(2.0 ** np.asarray(depths))[None, :]
    ok = np.isfinite(Rn).all(1)
    Rn = Rn[ok]
    mu = Rn.mean(0)
    mu_t = (1 - delta) * mu + delta * mu.mean()
    S = np.cov(Rn.T) + LAM2 * np.eye(Rn.shape[1])
    ev, V = np.linalg.eigh(S)
    ev = np.maximum(ev, 1e-8)
    Sq = (V * np.sqrt(ev)) @ V.T
    ISq = (V / np.sqrt(ev)) @ V.T
    k = Rn.shape[1]
    X = np.vstack([Sq, np.sqrt(LAM2) * np.eye(k)])
    y = np.concatenate([ISq @ mu_t, np.zeros(k)])
    w = LassoLars(alpha=lam1, fit_intercept=False).fit(X, y).coef_
    nz = int((np.abs(w) > 1e-6).sum())          # 去均值前（R2-B2-7）
    w = w - w.mean()
    g = np.abs(w).sum()
    return (w / g if g > 0 else w), nz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--split", default="2015-01-01")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--val", type=int, default=36)
    ap.add_argument("--start", default=None, help="样本起始（近年窗重测，负责人2026-11-17）")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = args.split.replace("-", "") + (f"_s{args.start[:4]}" if args.start else "")

    print("[1/4] 面板 + 秩 + 超额收益 ...", flush=True)
    d = prepare(args.start, top_univ=args.univ)
    fwd = forward_returns(d)
    rf = monthly_rf(d)
    chars = all_chars(d)
    months = d.rebal[:-1]
    split = pd.Timestamp(args.split)
    tr = months[months < split]
    te = months[months >= split]
    tr_fit, val = tr[:-args.val], tr[-args.val:]
    excess = (fwd.loc[months] - rf.reindex(months).values[:, None]).to_numpy(float)
    univ = d.univ.loc[months].to_numpy(bool)
    mcap = d.mcap.loc[months].to_numpy(float)
    # R2-B2-8 修复：先 where(univ) 再 rank——秩必须在【universe 内】计算（百分位），
    # 旧版先全截面 rank 再掩码，universe 外股票参与排名 → 分裂阈值口径混杂。
    ranks = np.stack([chars[c].loc[months].where(d.univ.loc[months]).rank(axis=1, pct=True)
                      .to_numpy(float) for c in CHARS], axis=2)
    mi = {t: i for i, t in enumerate(months)}
    idx_fit = [mi[t] for t in tr_fit]
    idx_val = [mi[t] for t in val]
    idx_te = [mi[t] for t in te]
    min_leaf = 50 * len(tr_fit)
    print(f"    train_fit {len(tr_fit)} / val {len(val)} / test {len(te)} 月, depth={args.depth}", flush=True)

    print("[2/4] 生长 AP-tree（仅 train_fit）...", flush=True)
    nodes = grow_tree(ranks[idx_fit], excess[idx_fit], univ[idx_fit], args.depth, min_leaf)
    depths = [n.depth for n in nodes]
    print(f"    节点数 {len(nodes)}（含根）, 分裂特征 {[CHARS[n.char] for n in nodes if n.char>=0]}", flush=True)

    def node_matrix(idx):
        return np.column_stack([node_returns(mask_from_path(n.path, ranks[idx], univ[idx]),
                                             excess[idx]) for n in nodes])
    R_fit, R_val, R_te = node_matrix(idx_fit), node_matrix(idx_val), node_matrix(idx_te)

    print("[3/4] 弹性网剪枝 + val 调参 + OOS ...", flush=True)
    # 深度归一（审计 P1-A）：拟合/验证/测试/部署同一口径 R/√2^depth，
    # 保证 prune_weights 的优化目标组合 == 实际部署组合。
    dscale = np.sqrt(2.0 ** np.asarray(depths))[None, :]
    R_val_n, R_te_n = R_val / dscale, R_te / dscale
    best = None
    for delta in [0.3, 0.6]:
        for lam1 in [1e-4, 1e-3, 1e-2]:
            w, nz = prune_weights(R_fit, depths, delta, lam1)   # nz=去均值前（R2-B2-7）
            if nz < 2:
                continue
            vsh = perf(R_val_n @ w)["sharpe"]
            if best is None or vsh > best[0]:
                best = (vsh, delta, lam1, w, nz)
    fallback = best is None
    if fallback:
        # 所有剪枝都 <2 非零节点：退化为等权全节点 SDF（明确告警，不静默崩溃）
        w = np.ones(len(nodes)) / max(len(nodes), 1)
        nz, delta, lam1 = len(nodes), float("nan"), float("nan")
        vsh = perf(R_val_n @ w)["sharpe"]
        print("    [警告] 弹性网剪枝无≥2非零节点解，AP-tree 退化为等权全节点", flush=True)
    else:
        vsh, delta, lam1, w, nz = best
    deployed = w / dscale.ravel()
    net_exposure = float(deployed.sum())
    ap_te = R_te @ deployed
    print(f"    选 δ={delta}, λ₁={lam1}, 非零节点 {nz}/{len(nodes)}, val夏普 {vsh:.2f}", flush=True)

    # 基线：单排序（8 特征中位数多空）切线
    single = []
    for c in range(len(CHARS)):
        hi = node_returns(univ & (ranks[:, :, c] > 0.5), excess)
        lo = node_returns(univ & (ranks[:, :, c] <= 0.5), excess)
        single.append(hi - lo)
    S = np.column_stack(single)
    Sf, Sv, St = S[idx_fit], S[idx_val], S[idx_te]
    Sf_c = Sf[np.isfinite(Sf).all(1)]
    mu = Sf_c.mean(0)
    Sv2 = np.cov(Sf_c.T) + LAM2 * np.eye(S.shape[1])
    ws = np.linalg.pinv(Sv2) @ mu
    ws = ws / np.abs(ws).sum()
    single_te = St @ ws
    print(f"    [debug] 单排序 nanS={np.isnan(S).sum()} nanws={np.isnan(ws).sum()} "
          f"finite_fit_rows={len(Sf_c)}/{len(Sf)}", flush=True)
    vw_te = np.array([
        np.nansum(np.where(univ[i], mcap[i] * np.nan_to_num(excess[i]), 0.0)) /
        max(np.nansum(np.where(univ[i], mcap[i], 0.0)), 1e-8) for i in idx_te])
    baselines = {"AP-tree_SDF": ap_te, "单排序切线": single_te,
                 "等权(单排序)": St.mean(1), "市值权": vw_te,
                 "动量多空": single[1][idx_te]}
    baselines["同净敞口市值权"] = net_exposure * vw_te
    baselines["现金(超额)"] = np.zeros(len(te))
    stats = pd.DataFrame({k: perf(v) for k, v in baselines.items()}).T
    print("\n===== AP-tree vs 常规排序（OOS, top%d, split=%s）=====" % (args.univ, args.split))
    print(zh(stats).round(3).to_string())

    print("[4/4] 图 + 中文报告 ...", flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    for k in ["AP-tree_SDF", "单排序切线", "动量多空"]:
        c = (1 + pd.Series(baselines[k])).cumprod()
        ax[0].plot(c.values, label=k)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=8); ax[0].set_title("AP-tree OOS 累计（log）")
    for k in ["AP-tree_SDF", "单排序切线"]:
        c = (1 + pd.Series(baselines[k])).cumprod()
        ax[1].plot((c / c.cummax().clip(lower=1.0) - 1).values, label=k)
    ax[1].legend(fontsize=8); ax[1].set_title("OOS 回撤")
    fig.tight_layout(); fig.savefig(RESULTS / f"aptree_oos_{tag}.png", dpi=110); plt.close(fig)
    stats.to_csv(RESULTS / f"aptree_stats_{tag}.csv")
    pd.DataFrame(baselines, index=pd.DatetimeIndex(te)).to_csv(
        RESULTS / f"aptree_series_{tag}.csv")   # OOS 月收益序列（供组合层拼腿）
    pd.DataFrame({"node": ["/".join(f"{CHARS[c]}{s}" for c, s in n.path) or "root" for n in nodes],
                  "depth": depths, "weight": w, "deployed_weight": deployed,
                  "net_exposure": net_exposure, "cash_weight": 1.0 - net_exposure,
                  "equal_weight_fallback": fallback}).to_csv(RESULTS / f"aptree_nodes_{tag}.csv")
    # RESULTS.md 由 make_report.py 统一从 CSV 生成（避免重复追加）。
    print(f"\n已存到 {RESULTS}")


if __name__ == "__main__":
    main()
