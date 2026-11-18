"""滑点敏感性回测：对目前表现最好的因子/组合，在【无滑点(0bp) / 滑点10bp / 15bp参照】
三档单边比例成本下重算净收益，回答「好因子是否只是低成本的假象」。

负责人指示（2026-11-16）：「用无滑点和滑点10bp再回测一下目前表现比较好的因子，以后回测
如果我不说默认滑点10bp」。口径经确认＝【整体当滑点】：无滑点=0bp(毛)，滑点10bp=单边10bp
(COST=0.0010)，以后默认单边10bp **替代**旧15bp（非费10+滑10=20bp 的分量解释）。

关键效率事实（已核 factor_eval/momentum_targetvol/portfolio_gate4）：
  * evaluate 的 ls_series 是【毛】LS，turnover 是标量换手——两者都与成本无关；
  * build_ls 返回 (daily, monthly, base_to) 全毛，成本在外部施加；
  * overlay 的 gross/to 字典也与成本无关。
  故每个信号/复合只算一次毛+换手，再对成本网格 {0, 0.0010, 0.0015} 各施一次成本即可。

定向不变式（逐字复制 factor_alpha4.py 282-288，防翻 net bug）：
  oriented_net(c) = EXPECT_SIGN·ls_series − 2·c·turnover_RAW
  （用【原始信号】换手，绝不用定向后信号的换手；绝不翻净收益序列。）

组合口径（逐字复制 portfolio_gate4_alpha4 / portfolio_multifactor）：
  z-score 仅当月截面 winsorize[1,99]；mom NaN 保留、候选 NaN→0；build_ls 十分位等权多空；
  target-vol σ̂≤t 过去126日；hedge beta=rolling.shift(1) 仅≤t-1；net=g−2·c·to[ov]。

sanity：15bp 列必须逐位复现已提交锚点——纯动量 0.534/0.779/1.038；+日内 1.191；+安静 1.127；
单因子定向净夏普 安静0.78/日内0.77/量价0.60/换手拆分0.36。

结果（派生聚合，无原始授权数据）-> results/slippage_sensitivity_*。中文标签。
用法：PYTHONIOENCODING=utf-8 py slippage_sensitivity.py [--univ 3000]
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from factors import prepare, raw_momentum
from factor_eval import forward_returns, evaluate, COST
from characteristics_alpha4 import all_chars_alpha4, EXPECT_SIGN
from factor_alpha4 import ZH_A4, _sharpe
from factor_fundamentals_ext import load_industry_map
from momentum_targetvol import build_ls, realized_vol, perf
from portfolio_multifactor import zscore_frame, hedge_series
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
OVERLAYS = ["未缩放", "+目标波动", "+目标波动+对冲"]
# 成本网格（单边比例成本，整体当滑点）：0bp=毛 / 10bp=新默认 / 15bp=旧参照
COST_GRID = [(0.0, "无滑点0bp"), (0.0010, "滑点10bp"), (0.0015, "参照15bp")]
# 目前表现最好的单因子（batch-4 ★ + 核心动量）
SINGLE = ["mom", "quiet_mom", "intra_mom", "pv_diverge", "to_split_rev"]
# 正式关4 复合（核心 ± 动量族精炼 ± 全部候选）
COMPOSITES = {
    "动量": {"mom": 1.0},
    "动量+日内动量": {"mom": 0.5, "intra_mom": 0.5},
    "动量+安静动量": {"mom": 0.5, "quiet_mom": 0.5},
    "动量+全部候选": {"mom": 0.5, "intra_mom": 0.125, "quiet_mom": 0.125,
                    "pv_diverge": 0.125, "to_split_rev": 0.125},
}


def make_composite(zs: dict, weights: dict) -> pd.DataFrame:
    """加权复合 z 得分。mom 保留 NaN（缺失→无头寸，与方向A同 universe）；候选 NaN→0。"""
    comp = weights["mom"] * zs["mom"]
    for nm, w in weights.items():
        if nm == "mom" or w == 0:
            continue
        comp = comp + w * zs[nm].fillna(0.0)
    return comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--window", type=int, default=126)
    ap.add_argument("--cap", type=float, default=1.5)
    ap.add_argument("--target", type=float, default=0.12)
    ap.add_argument("--beta-win", type=int, default=36)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"u{args.univ}"

    print("[1/4] 准备数据 + 构造候选逐月 z 得分（按 EXPECT_SIGN 定向原始信号）...", flush=True)
    d = prepare(top_univ=args.univ)
    fwd = forward_returns(d)
    ind = load_industry_map(d.close.columns, d.rebal)
    chars = all_chars_alpha4(d, ind=ind)
    chars["mom"] = raw_momentum(d)
    del ind
    gc.collect()

    mom = chars["mom"]
    # 单因子毛 LS + 换手（evaluate 的 ls_series/turnover 与成本无关，只算一次）
    single_gross, single_to, single_sign = {}, {}, {}
    for nm in SINGLE:
        sig = chars[nm].where(d.univ)
        r = evaluate(sig, d, fwd, nm, cost=COST)   # cost 仅影响 net_series，ls/to 无关
        single_gross[nm] = r["ls_series"]
        single_to[nm] = r["turnover"]
        single_sign[nm] = 1 if nm == "mom" else EXPECT_SIGN[nm]

    # 组合 z 得分（定向原始信号）
    zs = {"mom": zscore_frame(mom, d.univ)}
    for nm in ["intra_mom", "quiet_mom", "pv_diverge", "to_split_rev"]:
        zs[nm] = zscore_frame(EXPECT_SIGN[nm] * chars[nm], d.univ)
    del chars
    gc.collect()

    # sanity：纯动量 build_ls 月 LS vs factor_eval（corr≈1）
    mom_daily, mom_monthly, mom_to = build_ls(d, mom.where(d.univ))
    ref = evaluate(mom.where(d.univ), d, fwd, "mom")["ls_series"]
    common = mom_monthly.index.intersection(ref.index)
    corr = float(mom_monthly.loc[common].corr(ref.loc[common]))
    print(f"    {len(d.rebal)} 月, top{args.univ}; 纯动量 LS vs factor_eval 相关={corr:.4f}"
          f"（≈1 验证 build_ls 口径正确）", flush=True)

    print("[2/4] 单因子定向净夏普 × 成本网格 ...", flush=True)
    srows = []
    for nm in SINGLE:
        s = single_sign[nm]
        gls = single_gross[nm]
        to = single_to[nm]
        row = {"因子": ZH_A4.get(nm, nm), "换手": round(to, 3)}
        for c, lab in COST_GRID:
            oriented_net = s * gls - 2 * c * to      # 原始信号换手，绝不翻 net
            row[lab] = round(_sharpe(oriented_net.values), 3)
        srows.append(row)
    single_df = pd.DataFrame(srows).set_index("因子")
    print(zh(single_df).to_string(), flush=True)

    print("[3/4] 组合正式关4 × 3 overlay × 成本网格（毛/换手只算一次）...", flush=True)
    prows = []
    base_sharpe = {}     # 纯动量各 overlay 各成本净夏普，供 Δ
    series_store = {}    # (cname, ov, cost_lab) -> net，供画图
    for cname, weights in COMPOSITES.items():
        comp = make_composite(zs, weights)
        daily, monthly, base_to = build_ls(d, comp)
        sigma = realized_vol(daily, monthly.index, args.window)
        w = (args.target / sigma).clip(upper=args.cap)
        w = w.where(sigma.notna(), 1.0)
        mk, beta = hedge_series(monthly, d, args.beta_win)
        to_base = base_to.fillna(float(base_to.mean()))
        dw = w.diff().abs().fillna(0.0)
        dwbeta = (w * beta).diff().abs().fillna(0.0)
        gross = {"未缩放": monthly, "+目标波动": w * monthly,
                 "+目标波动+对冲": w * (monthly - beta * mk)}
        to = {"未缩放": to_base, "+目标波动": w * to_base + dw,
              # 期货对冲=单腿名义 w·beta，成交|Δ(w·beta)|→to项÷2（统一口径）
              "+目标波动+对冲": (w * to_base + dw + 0.5 * dwbeta)}
        for ov in OVERLAYS:
            g = gross[ov]
            for c, lab in COST_GRID:
                net = g - 2 * c * to[ov].where(g.notna())
                ns = perf(net)
                lev = 1.0 if ov == "未缩放" else float(w[g.notna()].mean())
                prows.append(dict(复合=cname, overlay=ov, 成本=lab,
                                  平均杠杆=lev, 换手=float(to[ov].dropna().mean()),
                                  **{f"净_{k}": v for k, v in ns.items()}))
                series_store[(cname, ov, lab)] = net
                if cname == "动量":
                    base_sharpe[(ov, lab)] = ns["sharpe"]
        del comp, daily, monthly, base_to, sigma, w, mk, beta, gross, to
        gc.collect()

    stats = pd.DataFrame(prows).set_index(["复合", "overlay", "成本"])
    stats["Δ净夏普"] = [stats.loc[(c, o, lab), "净_sharpe"] - base_sharpe[(o, lab)]
                       for c, o, lab in stats.index]

    print("\n===== 滑点敏感性：组合净夏普（vs 纯动量同 overlay 同成本）=====", flush=True)
    show = stats.reset_index()
    for lab in [l for _, l in COST_GRID]:
        piv = show[show["成本"] == lab].pivot(index="复合", columns="overlay", values="净_sharpe")
        piv = piv.reindex(index=list(COMPOSITES), columns=OVERLAYS)
        print(f"\n[{lab}] 净夏普：\n" + zh(piv).round(3).to_string(), flush=True)
        pivd = show[show["成本"] == lab].pivot(index="复合", columns="overlay", values="Δ净夏普")
        pivd = pivd.reindex(index=list(COMPOSITES), columns=OVERLAYS)
        print(f"[{lab}] Δ净夏普：\n" + zh(pivd).round(3).to_string(), flush=True)

    # sanity 锚点核对（15bp 列）
    print("\n[sanity] 15bp 参照列纯动量净夏普："
          + " / ".join(f"{o}={base_sharpe[(o, '参照15bp')]:.3f}" for o in OVERLAYS)
          + "（方向A 已知 0.534/0.779/1.038）", flush=True)
    for cname, anchor in [("动量+日内动量", 1.191), ("动量+安静动量", 1.127)]:
        v = stats.loc[(cname, "+目标波动+对冲", "参照15bp"), "净_sharpe"]
        print(f"    {cname} +对冲 15bp={v:.3f}（锚点≈{anchor}）", flush=True)

    print("[4/4] 图 + CSV ...", flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    colors = {"无滑点0bp": "tab:green", "滑点10bp": "tab:blue", "参照15bp": "tab:red"}
    for cname in ["动量", "动量+日内动量"]:
        for _, lab in COST_GRID:
            s = series_store[(cname, "+目标波动+对冲", lab)].dropna()
            c = (1 + s).cumprod()
            ax[0].plot(c.index, c.values, label=f"{cname}/{lab}",
                       color=colors[lab], lw=1.0,
                       ls="-" if cname == "动量" else "--")
    ax[0].set_yscale("log"); ax[0].legend(fontsize=8)
    ax[0].set_title("核心±日内动量 累计净值（+目标波动+对冲，三档成本，log）")
    ax[0].set_ylabel("净值（起始=1）")
    # 右图：净夏普 vs 成本（核心+日内，+对冲）
    xs = [c * 1e4 for c, _ in COST_GRID]
    for cname in COMPOSITES:
        ys = [stats.loc[(cname, "+目标波动+对冲", lab), "净_sharpe"] for _, lab in COST_GRID]
        ax[1].plot(xs, ys, marker="o", label=cname, lw=1.1)
    ax[1].set_xlabel("单边比例成本（bp，整体当滑点）"); ax[1].set_ylabel("净夏普（+目标波动+对冲）")
    ax[1].legend(fontsize=8); ax[1].set_title("净夏普对成本的敏感性")
    fig.tight_layout()
    fig.savefig(RESULTS / f"slippage_sensitivity_{tag}.png", dpi=110)
    plt.close(fig)

    single_df.to_csv(RESULTS / f"slippage_sensitivity_single_{tag}.csv")
    stats.to_csv(RESULTS / f"slippage_sensitivity_portfolio_{tag}.csv")
    out = pd.DataFrame({f"{c}|{o}|{lab}": s for (c, o, lab), s in series_store.items()})
    out.index.name = "date"
    out.to_csv(RESULTS / f"slippage_sensitivity_series_{tag}.csv")
    print(f"\n已存到 {RESULTS}: slippage_sensitivity_single_{tag}.csv / _portfolio_{tag}.csv /"
          f" _series_{tag}.csv / _{tag}.png", flush=True)
    del series_store, out, stats, d, fwd, zs
    gc.collect()


if __name__ == "__main__":
    main()