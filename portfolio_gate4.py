"""正式关4：cash_op / rd_op / 隔夜反转 / cash_op_q 进方向A 式真实组合（信号级复合 + target-vol + 对冲）。

回答：单因子粗筛的「简易关4」正边际（等权 50/50 两个净收益序列相加）在【真实组合
权重 + 含成本 + 控风险】下是否扛得住。复用 portfolio_multifactor / momentum_targetvol
的已验证机器（read-only import，不修改原文件）。

2026-11-14 扩展：加入 batch-2 唯一 ★ 候选 cash_op_q（季度现金经营盈利，单因子 NW-t
6.01 > 年报 cash_op 4.34、净夏普 0.46 > 0.39、naive 关4 Δ+0.05）。年报 cash_op 的
naive Δ+0.02 在正式关4 翻成 −0.219，故季度版必须同样过正式关4 才知是否可投。

口径：top3000、月调仓、十分位等权多空、tot_ret 含退市、单边 COST（默认10bp）。
严格无前视：z-score 仅当月截面；σ̂ 仅 ≤t 过去 126 日；beta=rolling.shift(1) 仅 ≤t-1；
前向收益 t→t+1。
隔夜反转定向：翻【原始信号】(-on_mom) 再 z-score（on_mom 的 IC 为负=反转）；绝不翻
净收益序列——翻 net 会把成本扣减变成补贴、虚增夏普（这是上一批修过的 bug）。
内存卫生：float32 + 列裁剪（prepare 默认），重中间框 del + gc.collect()，单进程串行。
结果（派生聚合，无原始授权数据）-> results/portfolio_gate4_*。中文标签。
用法：PYTHONIOENCODING=utf-8 py portfolio_gate4.py [--univ 3000] [--start 2018-01-01]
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
from characteristics_alpha import all_chars_alpha
from characteristics_alpha2 import quarterly_chars_alpha2
from momentum_targetvol import build_ls, realized_vol, perf
from portfolio_multifactor import zscore_frame, hedge_series
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
OVERLAYS = ["未缩放", "+目标波动", "+目标波动+对冲"]
# 主检验=50/50（与简易关4 可比）；其余次要，不过度调参
COMPOSITES = {
    "动量":               {"mom": 1.0},
    "动量+cash_op":       {"mom": 0.5, "cash_op": 0.5},
    "动量+cash_op_q":     {"mom": 0.5, "cash_op_q": 0.5},
    "动量+rd_op":         {"mom": 0.5, "rd_op": 0.5},
    "动量+隔夜反转":       {"mom": 0.5, "on_rev": 0.5},
    "动量+cash_op+rd_op": {"mom": 1/3, "cash_op": 1/3, "rd_op": 1/3},
    "动量+三候选":         {"mom": 0.25, "cash_op": 0.25, "rd_op": 0.25, "on_rev": 0.25},
    "动量倾斜0.6":         {"mom": 0.6, "cash_op": 0.4/3, "rd_op": 0.4/3, "on_rev": 0.4/3},
}
SIG_ZH = {"mom": "动量", "cash_op": "现金经营盈利", "cash_op_q": "季度现金经营盈利",
          "rd_op": "R&D调整经营盈利", "on_rev": "隔夜反转"}
COLORS = {"动量": "tab:red", "动量+cash_op": "tab:orange", "动量+cash_op_q": "tab:olive",
          "动量+rd_op": "tab:purple", "动量+隔夜反转": "tab:blue",
          "动量+cash_op+rd_op": "tab:green", "动量+三候选": "tab:brown",
          "动量倾斜0.6": "tab:pink"}


def make_composite(zs: dict[str, pd.DataFrame], weights: dict) -> pd.DataFrame:
    """泛化加权复合 z 得分。动量主 alpha：保留其 NaN（缺失动量→无头寸，与方向A 同
    universe，保证纯动量基线可复现）；其余信号缺失→z 填 0（中性 tilt）。"""
    comp = weights["mom"] * zs["mom"]
    for nm, w in weights.items():
        if nm == "mom" or w == 0:
            continue
        comp = comp + w * zs[nm].fillna(0.0)
    return comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--window", type=int, default=126)
    ap.add_argument("--cap", type=float, default=1.5)
    ap.add_argument("--target", type=float, default=0.12)
    ap.add_argument("--beta-win", type=int, default=36)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"u{args.univ}"

    print("[1/5] 准备数据 + 构造 mom/cash_op/rd_op/隔夜反转/cash_op_q 逐月 z 得分 ...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    fwd = forward_returns(d)
    chars = all_chars_alpha(d)
    mom = raw_momentum(d)
    on_rev_raw = -chars["on_mom"]          # 翻原始信号（反转定向），再 z-score
    # batch-2 唯一 ★ 候选：季度现金经营盈利（cash_op 季度版）。只取 cash_op_q，
    # 其余 5 个季频特征即弃，del + gc 释放季报中间框（内存卫生）。
    qchars = quarterly_chars_alpha2(d)
    cash_op_q = qchars["cash_op_q"]
    del qchars
    gc.collect()
    zs = {
        "mom":       zscore_frame(mom, d.univ),
        "cash_op":   zscore_frame(chars["cash_op"], d.univ),
        "rd_op":     zscore_frame(chars["rd_op"], d.univ),
        "on_rev":    zscore_frame(on_rev_raw, d.univ),
        "cash_op_q": zscore_frame(cash_op_q, d.univ),
    }
    del chars, on_rev_raw, cash_op_q
    gc.collect()

    # sanity：纯动量 build_ls 月 LS 应与 factor_eval 一致（corr≈1）
    mom_daily, mom_monthly, mom_to = build_ls(d, mom.where(d.univ))
    ref = evaluate(mom.where(d.univ), d, fwd, "mom")["ls_series"]
    common = mom_monthly.index.intersection(ref.index)
    corr = float(mom_monthly.loc[common].corr(ref.loc[common]))
    print(f"    {len(d.rebal)} 月, top{args.univ}; 纯动量 LS vs factor_eval 相关={corr:.4f}"
          f"（≈1 验证 build_ls 口径正确）", flush=True)

    print("[2/5] 成分多空相关（分散度证据）...", flush=True)
    comp_ls = {}
    for nm in ["mom", "cash_op", "cash_op_q", "rd_op", "on_rev"]:
        sig = mom.where(d.univ) if nm == "mom" else zs[nm]
        _, m, _ = build_ls(d, sig)
        comp_ls[nm] = m
    comp_df = pd.DataFrame(comp_ls)
    corr_mat = comp_df.corr()
    print(zh(corr_mat.rename(index=SIG_ZH, columns=SIG_ZH)).round(3).to_string(), flush=True)
    del comp_ls, comp_df
    gc.collect()

    print("[3/5] 逐复合 × 3 overlay 回测（含成本）...", flush=True)
    rows, series_store = [], {}
    base_sharpe = {}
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
        gross = {"未缩放": monthly,
                 "+目标波动": w * monthly,
                 "+目标波动+对冲": w * (monthly - beta * mk)}
        to = {"未缩放": to_base,
              "+目标波动": w * to_base + dw,
              # 期货对冲=单腿名义 w·beta，成交|Δ(w·beta)|→to项÷2（统一口径）
              "+目标波动+对冲": (w * to_base + dw + 0.5 * dwbeta)}
        for ov in OVERLAYS:
            g = gross[ov]
            net = g - 2 * COST * to[ov].where(g.notna())
            ps, ns = perf(g), perf(net)
            lev = 1.0 if ov == "未缩放" else float(w[g.notna()].mean())
            rows.append(dict(复合=cname, overlay=ov, 平均杠杆=lev,
                             换手=float(to[ov].dropna().mean()),
                             **ps, **{f"净_{k}": v for k, v in ns.items()}))
            series_store[(cname, ov)] = net
            if cname == "动量":
                base_sharpe[ov] = ns["sharpe"]
        c_corr = float(monthly.corr(mom_monthly.reindex(monthly.index)))
        print(f"    {cname:18s} 与纯动量 LS 相关={c_corr:+.3f} | "
              f"+目标波动+对冲 净夏普={rows[-1]['净_sharpe']:.3f} "
              f"净MDD={rows[-1]['净_mdd']*100:.1f}%", flush=True)
        del comp, daily, monthly, base_to, sigma, w, mk, beta, gross, to
        gc.collect()

    stats = pd.DataFrame(rows).set_index(["复合", "overlay"])
    stats["Δ净夏普"] = [stats.loc[(c, o), "净_sharpe"] - base_sharpe[o]
                       for c, o in stats.index]

    print("\n===== 正式关4：多因子合成（含成本，top%d，月调仓）=====" % args.univ, flush=True)
    show = stats.reset_index()
    piv = show.pivot(index="复合", columns="overlay", values="净_sharpe")
    piv = piv.reindex(index=list(COMPOSITES), columns=OVERLAYS)
    print("净夏普：\n" + zh(piv).round(3).to_string(), flush=True)
    pivm = show.pivot(index="复合", columns="overlay", values="净_mdd")
    pivm = pivm.reindex(index=list(COMPOSITES), columns=OVERLAYS)
    print("\n净最大回撤：\n" + zh(pivm).round(3).to_string(), flush=True)
    pivd = show.pivot(index="复合", columns="overlay", values="Δ净夏普")
    pivd = pivd.reindex(index=list(COMPOSITES), columns=OVERLAYS)
    print("\nΔ净夏普（vs 纯动量同 overlay，正式关4 边际贡献）：\n"
          + zh(pivd).round(3).to_string(), flush=True)
    # sanity 锚：纯动量各 overlay 净夏普
    print("\n[sanity] 纯动量各 overlay 净夏普："
          + ", ".join(f"{o}={base_sharpe[o]:.3f}" for o in OVERLAYS)
          + "（方向A 已知：未缩放≈0.53-0.58 / +目标波动≈0.78 / +对冲≈1.0）", flush=True)

    print("[4/5] 2009 崩溃窗聚焦（+目标波动+对冲）...", flush=True)
    cw = slice("2008-09-01", "2009-12-31")
    for cname in COMPOSITES:
        s = series_store[(cname, "+目标波动+对冲")].loc[cw].dropna()
        if len(s):
            print(f"    {cname:18s} 崩溃窗净累计={float((1+s).prod()-1)*100:+6.1f}%",
                  flush=True)

    print("[5/5] 图 + CSV ...", flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    for cname in COMPOSITES:
        s = series_store[(cname, "+目标波动+对冲")].dropna()
        c = (1 + s).cumprod()
        ax[0].plot(c.index, c.values, label=cname, color=COLORS[cname], lw=1.1)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=8)
    ax[0].set_title("正式关4 合成累计净值（+目标波动+对冲，含成本，log）")
    ax[0].set_ylabel("净值（起始=1）")
    for cname in ["动量", "动量+三候选", "动量+隔夜反转"]:
        s = series_store[(cname, "+目标波动+对冲")].dropna()
        c = (1 + s).cumprod()
        ax[1].plot(c.index, (c / c.cummax().clip(lower=1.0) - 1).values,
                   label=cname, color=COLORS[cname], lw=1.0)
    ax[1].axvspan(pd.Timestamp("2008-09-01"), pd.Timestamp("2009-06-01"),
                  color="grey", alpha=0.2)
    ax[1].legend(fontsize=8); ax[1].set_title("回撤（灰影=2009动量崩溃）")
    fig.tight_layout()
    fig.savefig(RESULTS / f"portfolio_gate4_{tag}.png", dpi=110)
    plt.close(fig)

    stats.to_csv(RESULTS / f"portfolio_gate4_stats_{tag}.csv")
    corr_mat.to_csv(RESULTS / f"portfolio_gate4_corr_{tag}.csv")
    out = pd.DataFrame({f"{c}_{o}": s for (c, o), s in series_store.items()})
    out.index.name = "date"
    out.to_csv(RESULTS / f"portfolio_gate4_series_{tag}.csv")
    print(f"\n已存到 {RESULTS}: portfolio_gate4_stats_{tag}.csv / _corr_{tag}.csv / "
          f"_series_{tag}.csv / _{tag}.png", flush=True)
    del series_store, out, stats
    gc.collect()


if __name__ == "__main__":
    main()
