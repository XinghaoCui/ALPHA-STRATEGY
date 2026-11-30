"""正式关4（batch-4）：把 batch-4 粗筛 ★ 候选进方向A 式真实组合（信号级复合 +
target-vol + 对冲），回答「简易关4 的正边际在真实组合权重 + 含成本 + 控风险下是否扛得住」。

复用 portfolio_gate4_alpha3 / momentum_targetvol / portfolio_multifactor 的已验证机器
（read-only import，不修改原文件）。候选自动从 results/alpha4_gate.csv 选 ★；
无 ★ 时回退到「关1过 + 方向正确」者；--factors 可手动指定（英文名，逗号分隔）。
A3 显著性以正交 MAX 版 salience_orth 进复合（gate CSV 已用其为代表，raw salience 不进）。
低波族（salience_orth/jumpiness）即使过关4 也须 verify_alpha4_beta 证伪 beta 渠道。

--gp：若 results/gplearn_selected.json 存在，append gplearn 幸存表达式为候选（默认 off）。
gp 因子由 factor_gplearn.load_gp_chars(d, ind) 重建为 (rebal×permno) 帧 + 定向符号。

口径：top3000、月调仓、十分位等权多空、tot_ret 含退市、单边 COST（默认10bp）。
严格无前视：z-score 仅当月截面；σ̂ 仅 ≤t 过去 126 日；beta=rolling.shift(1) 仅 ≤t-1；
前向收益 t→t+1。定向：翻【原始信号】(EXPECT_SIGN*raw) 再 z-score；绝不翻净收益序列
（翻 net 会把成本扣减变成补贴、虚增夏普——上一批修过的 bug）。
内存卫生：float32 + 列裁剪，重中间框 del + gc.collect()，单进程串行。
结果（派生聚合，无原始授权数据）-> results/portfolio_gate4_alpha4_*。中文标签。
用法：PYTHONIOENCODING=utf-8 py portfolio_gate4_alpha4.py [--univ 3000] [--factors pv_diverge,...] [--gp]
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
from characteristics_alpha4 import (all_chars_alpha4, EXPECT_SIGN, SOURCE,
                                    ALL_ALPHA4_CHARS, LOW_VOL_FAMILY)
from factor_alpha4 import ZH_A4
from momentum_targetvol import build_ls, realized_vol, perf
from portfolio_multifactor import zscore_frame, hedge_series
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
OVERLAYS = ["未缩放", "+目标波动", "+目标波动+对冲"]
REV_ZH = {v: k for k, v in ZH_A4.items()}


def select_candidates(args) -> list[str]:
    """从 alpha4_gate.csv 选 ★ 候选；无则回退关1过+方向正确；--factors 优先（允许 gp_*）。"""
    if args.factors:
        names = [f.strip() for f in args.factors.split(",") if f.strip()]
        return [n for n in names if n in ALL_ALPHA4_CHARS or n.startswith("gp_")]
    gate_path = RESULTS / "alpha4_gate.csv"
    if not gate_path.exists():
        raise SystemExit("缺 results/alpha4_gate.csv，请先跑 factor_alpha4.py")
    g = pd.read_csv(gate_path, index_col=0)
    stars = [REV_ZH[nm] for nm in g.index[g["候选"] == "★"] if nm in REV_ZH]
    if stars:
        return stars
    fallback = [REV_ZH[nm] for nm in g.index
                if (g.loc[nm, "关1(|NW-t|≥3)"] == "过" and g.loc[nm, "方向正确"] == "是"
                    and nm in REV_ZH)]
    return fallback


def make_composite(zs: dict, weights: dict) -> pd.DataFrame:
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
    ap.add_argument("--factors", default=None)
    ap.add_argument("--gp", action="store_true",
                    help="append gplearn 幸存表达式（results/gplearn_selected.json）为候选")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"u{args.univ}"

    cands = select_candidates(args)
    need_gp = args.gp or any(c.startswith("gp_") for c in cands)

    print("[1/4] 准备数据 + 构造候选逐月 z 得分（按 EXPECT_SIGN 定向原始信号）...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    fwd = forward_returns(d)
    chars = all_chars_alpha4(d)
    SIGN = dict(EXPECT_SIGN)
    ZH = dict(ZH_A4)

    if need_gp:
        from factor_fundamentals_ext import load_industry_map
        from factor_gplearn import load_gp_chars
        ind = load_industry_map(d.close.columns, d.rebal)
        gp_chars, gp_sign = load_gp_chars(d, ind)
        if gp_chars:
            chars.update(gp_chars)
            SIGN.update(gp_sign)
            ZH.update({nm: nm for nm in gp_chars})
            if args.gp:
                cands = cands + [nm for nm in gp_chars if nm not in cands]
            print(f"    [gp] 载入 {len(gp_chars)} 个 gplearn 幸存表达式：{list(gp_chars)}", flush=True)
        else:
            print("    [gp] 无 gplearn_selected.json 或零幸存 → 不 append（诚实记录）。", flush=True)
        del ind
        gc.collect()

    if not cands:
        print("[正式关4] 无 ★ 候选且无关1+方向回退者 → batch-4 无可投候选。"
              "仍跑纯动量基线作 sanity。", flush=True)
    print(f"[正式关4] batch-4 候选（{len(cands)}）：{[ZH.get(c, c) for c in cands]}", flush=True)
    lowvol_cands = [c for c in cands if c in LOW_VOL_FAMILY]
    if lowvol_cands:
        print(f"    [提醒] 低波族候选 {[ZH.get(c, c) for c in lowvol_cands]} 即使 Δ>0 "
              f"也须 verify_alpha4_beta.py 证伪 beta/对冲渠道（batch-3 教训：71~90% Δ 来自对冲）。",
              flush=True)

    mom = raw_momentum(d)
    zs = {"mom": zscore_frame(mom, d.univ)}
    for nm in cands:
        oriented = SIGN[nm] * chars[nm]      # 翻原始信号定向，再 z-score
        zs[nm] = zscore_frame(oriented, d.univ)
    del chars
    gc.collect()

    # sanity：纯动量 build_ls 月 LS 应与 factor_eval 一致（corr≈1）
    mom_daily, mom_monthly, mom_to = build_ls(d, mom.where(d.univ))
    ref = evaluate(mom.where(d.univ), d, fwd, "mom")["ls_series"]
    common = mom_monthly.index.intersection(ref.index)
    corr = float(mom_monthly.loc[common].corr(ref.loc[common]))
    print(f"    {len(d.rebal)} 月, top{args.univ}; 纯动量 LS vs factor_eval 相关={corr:.4f}"
          f"（≈1 验证 build_ls 口径正确）", flush=True)

    COMPOSITES = {"动量": {"mom": 1.0}}
    for nm in cands:
        COMPOSITES[f"动量+{ZH.get(nm, nm)}"] = {"mom": 0.5, nm: 0.5}
    if len(cands) >= 2:
        w = 0.5 / len(cands)
        COMPOSITES["动量+全部候选"] = {"mom": 0.5, **{nm: w for nm in cands}}
        COMPOSITES["动量倾斜0.6"] = {"mom": 0.6, **{nm: 0.4 / len(cands) for nm in cands}}
    COLORS = {c: plt.cm.tab10(i % 10) for i, c in enumerate(COMPOSITES)}

    print("[2/4] 成分多空相关（分散度证据）...", flush=True)
    comp_ls = {}
    for nm in ["mom"] + cands:
        sig = mom.where(d.univ) if nm == "mom" else zs[nm]
        _, m, _ = build_ls(d, sig)
        comp_ls[nm] = m
    comp_df = pd.DataFrame(comp_ls)
    corr_mat = comp_df.corr()
    print(zh(corr_mat.rename(index=ZH, columns=ZH)).round(3).to_string(), flush=True)
    del comp_ls, comp_df
    gc.collect()

    print("[3/4] 逐复合 × 3 overlay 回测（含成本）...", flush=True)
    rows, series_store, base_sharpe = [], {}, {}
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
        print(f"    {cname:20s} 与纯动量 LS 相关={c_corr:+.3f} | "
              f"+目标波动+对冲 净夏普={rows[-1]['净_sharpe']:.3f} "
              f"净MDD={rows[-1]['净_mdd']*100:.1f}%", flush=True)
        del comp, daily, monthly, base_to, sigma, w, mk, beta, gross, to
        gc.collect()

    stats = pd.DataFrame(rows).set_index(["复合", "overlay"])
    stats["Δ净夏普"] = [stats.loc[(c, o), "净_sharpe"] - base_sharpe[o] for c, o in stats.index]

    print("\n===== 正式关4（batch-4）：多因子合成（含成本，top%d，月调仓）=====" % args.univ)
    show = stats.reset_index()
    for val, lab in [("净_sharpe", "净夏普"), ("净_mdd", "净最大回撤"),
                     ("Δ净夏普", "Δ净夏普（vs 纯动量同 overlay，正式关4 边际贡献）")]:
        piv = show.pivot(index="复合", columns="overlay", values=val)
        piv = piv.reindex(index=list(COMPOSITES), columns=OVERLAYS)
        print(f"\n{lab}：\n" + zh(piv).round(3).to_string(), flush=True)
    print("\n[sanity] 纯动量各 overlay 净夏普（当前 COST=%.0fbp）：" % (COST * 1e4)
          + ", ".join(f"{o}={base_sharpe[o]:.3f}" for o in OVERLAYS)
          + "（历史锚@15bp：0.534/0.779/1.038；新默认@10bp：0.549/0.802/1.066，"
            "见 slippage_sensitivity）", flush=True)

    print("[4/4] 图 + CSV ...", flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    for cname in COMPOSITES:
        s = series_store[(cname, "+目标波动+对冲")].dropna()
        c = (1 + s).cumprod()
        ax[0].plot(c.index, c.values, label=cname, color=COLORS[cname], lw=1.1)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=8)
    ax[0].set_title("正式关4（batch-4）合成累计净值（+目标波动+对冲，含成本，log）")
    ax[0].set_ylabel("净值（起始=1）")
    for cname in list(COMPOSITES)[:4]:
        s = series_store[(cname, "+目标波动+对冲")].dropna()
        c = (1 + s).cumprod()
        ax[1].plot(c.index, (c / c.cummax().clip(lower=1.0) - 1).values, label=cname, color=COLORS[cname], lw=1.0)
    ax[1].axvspan(pd.Timestamp("2008-09-01"), pd.Timestamp("2009-06-01"), color="grey", alpha=0.2)
    ax[1].legend(fontsize=8); ax[1].set_title("回撤（灰影=2009动量崩溃）")
    fig.tight_layout()
    fig.savefig(RESULTS / f"portfolio_gate4_alpha4_{tag}.png", dpi=110)
    plt.close(fig)
    stats.to_csv(RESULTS / f"portfolio_gate4_alpha4_stats_{tag}.csv")
    corr_mat.to_csv(RESULTS / f"portfolio_gate4_alpha4_corr_{tag}.csv")
    out = pd.DataFrame({f"{c}_{o}": s for (c, o), s in series_store.items()})
    out.index.name = "date"
    out.to_csv(RESULTS / f"portfolio_gate4_alpha4_series_{tag}.csv")
    print(f"\n已存到 {RESULTS}: portfolio_gate4_alpha4_stats_{tag}.csv / _corr_{tag}.csv /"
          f" _series_{tag}.csv / _{tag}.png", flush=True)
    del series_store, out, stats, d, fwd, zs
    gc.collect()


if __name__ == "__main__":
    main()
