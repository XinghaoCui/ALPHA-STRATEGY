"""③ batch-2 因子回测（2026-11-14，负责人「把这三步都做」之第三步）。

把 characteristics_alpha2 的 8 个新特征 + sue 季末调仓版（sue_q）过常规单因子流水线，
并做两组「方法学修正」对照：
  * 季节性动量 horizon：seas_mom（原版，日历月错配）vs seas_mom_hs（Heston-Sadka 正确同月）
  * SUE 换手：sue（月调仓）vs sue_q（季末调仓、季内持有）——验证降换手是否保住净夏普
检验口径与 factor_alpha 完全一致：RankIC/ICIR、NW(6) HAC t、市值中性 IC、行业中性 IC、
十分组（等权）、含成本多空（单边COST，默认10bp）、换手、三段子时段、universe 内覆盖率。
关1稳健性（Harvey-Liu-Zhu 2016）：|NW-t|≥3 且子时段多数同号。经济方向按先验定向
（不用实现 IC 挑向）。定向净收益 = s*毛多空 − 成本（翻 gross 照扣成本，绝不翻 net）。
基准 mom（流水线 sanity，IC≈+0.0292）。结果（派生聚合，无原始授权数据）
-> results/alpha2_*。中文标签。不改动任何其他文件。

用法：PYTHONIOENCODING=utf-8 py factor_alpha2.py [--univ 3000] [--start ...] [--end ...]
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
from characteristics_alpha import quarterly_chars_alpha
from characteristics_alpha2 import (all_chars_alpha2, hold_quarterly,
                                    Q_CHARS2, A_CHARS2, P_CHARS2)
from factor_fundamentals import nw_t, subperiod_ic
from factor_fundamentals_ext import load_industry_map, industry_neutralize, gate_pass
from labels_zh import zh

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

NEW = Q_CHARS2 + A_CHARS2 + P_CHARS2 + ["sue_q"]      # 9 个新（含 sue 季末调仓版）
COMPARE = ["seas_mom", "sue"]                          # 既有，做方法学对照
BENCH = ["mom"]
CHARS = NEW + COMPARE + BENCH

ZH_A2 = {
    "roe_q": "季度ROE", "roa_q": "季度ROA", "op_q": "季度经营盈利",
    "cash_op_q": "季度现金经营盈利", "rd_q": "季度研发强度",
    "accr_bs_q": "季度资产负债表应计", "bm_p": "账面市值比(精修优先股)",
    "seas_mom_hs": "季节性动量(修正同月)", "sue_q": "SUE(季末调仓)",
    "seas_mom": "季节性动量(原版同月)", "sue": "标准化意外盈余(SUE)",
    "mom": "动量(12-1)",
}
EXPECT_SIGN = {
    "roe_q": +1, "roa_q": +1, "op_q": +1, "cash_op_q": +1, "rd_q": +1,
    "accr_bs_q": -1, "bm_p": +1, "seas_mom_hs": +1, "sue_q": +1,
    "seas_mom": +1, "sue": +1, "mom": +1,
}
SIGN_ZH = {1: "正(高→高收益)", -1: "负(高→低收益)"}


def _sharpe(x, ppy=12):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    sd = x.std()
    return float(x.mean() / sd * np.sqrt(ppy)) if sd > 0 else np.nan


def simple_gate4(mom_net, oriented_net):
    common = mom_net.index.intersection(oriented_net.index)
    mn = mom_net.reindex(common); fn = oriented_net.reindex(common)
    comb = 0.5 * mn + 0.5 * fn
    sh_m, sh_c = _sharpe(mn.values), _sharpe(comb.values)
    return sh_c - sh_m, sh_m, sh_c, len(common)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("[1/5] 准备数据 + 构造 batch-2 特征（季报语义已实测核实）...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    fwd = forward_returns(d)
    chars = all_chars_alpha2(d)          # 含 seas_mom_hs（修正）+ seas_mom（原版对照）
    # 对照：既有 SUE（月调仓）+ SUE 季末调仓版
    sue = quarterly_chars_alpha(d)["sue"]
    chars["sue"] = sue
    chars["sue_q"] = hold_quarterly(sue, d)
    chars["mom"] = raw_momentum(d)
    del sue
    univ_n = int(d.univ.values.sum())
    print(f"    {len(d.rebal)} 月, top{args.univ}, 平均 {d.univ.sum(axis=1).mean():.0f} 只",
          flush=True)

    ind = load_industry_map(d.close.columns, d.rebal)
    cov_ind = float((d.univ.values & ind.notna().values).sum() / univ_n)
    print(f"    行业映射：{int(ind.stack().nunique())} 个 2 位 SIC；universe 内覆盖 {cov_ind:.4f}",
          flush=True)

    print("[2/5] 常规单因子检验 + 行业中性化（各 %d 个）..." % len(CHARS), flush=True)
    rows, ind_rows, deciles, series = [], [], {}, {}
    for nm in CHARS:
        sig = chars[nm].where(d.univ)
        cov = float(sig.notna().values.sum() / univ_n)
        v = sig.values
        if cov == 0.0:
            print(f"    [警告] {nm}: universe 内全 NaN，请检查源字段！", flush=True)
        elif np.nanstd(v) == 0.0:
            print(f"    [警告] {nm}: universe 内为常数，无截面信息！", flush=True)
        elif cov < 0.5:
            print(f"    [覆盖旗标] {nm}: 覆盖率仅 {cov:.3f}（结论需谨慎）", flush=True)
        if nm == "rd_q":
            z = float((sig == 0).values.sum() / max(sig.notna().values.sum(), 1))
            print(f"    [数据旗标] rd_q 覆盖 {cov:.3f}，非缺失中 0 值占比 {z:.3f}"
                  f"（xrdq 缺→0，未披露研发≈无研发）", flush=True)

        r = evaluate(sig, d, fwd, nm, cost=COST)
        series[nm] = r
        sp = subperiod_ic(r["ic_series"])
        rows.append(dict(
            factor=nm, months=r["n_months"],
            IC=r["ic"]["mean"], ICIR=r["ic"]["icir"], IC_t=r["ic"]["tstat"],
            IC_t_NW=nw_t(r["ic_series"].values), IC_neu=r["ic_neutral"]["mean"],
            LS_ann=r["ls_ann"], LS_sharpe=r["ls_sharpe"],
            LS_t_NW=nw_t(r["ls_series"].values),
            net_ann=r["net_ann"], net_sharpe=r["net_sharpe"], turnover=r["turnover"],
            **sp, coverage=cov,
        ))
        deciles[nm] = r["decile_ew_ann"]

        neu = industry_neutralize(sig, ind)
        rn = evaluate(neu, d, fwd, nm + "_indneu", cost=COST)
        ind_rows.append(dict(
            factor=nm, IC=r["ic"]["mean"], IC_neu=r["ic_neutral"]["mean"],
            IC_indneu=rn["ic"]["mean"], IC_indneu_NW=nw_t(rn["ic_series"].values),
            IC_t_NW=nw_t(r["ic_series"].values),
            cov_indneu=float(neu.notna().values.sum() / univ_n),
        ))
        tag = "新" if nm in NEW else ("对照" if nm in COMPARE else "基准")
        print(f"    [{tag}] {nm:11s} IC={r['ic']['mean']:+.4f} NW-t={rows[-1]['IC_t_NW']:+.2f}"
              f" | 行业中性 IC={rn['ic']['mean']:+.4f} NW-t={ind_rows[-1]['IC_indneu_NW']:+.2f}"
              f" | 净夏普={r['net_sharpe']:+.2f} 换手={r['turnover']:.3f} | 覆盖 {cov:.3f}",
              flush=True)

    summary = pd.DataFrame(rows).set_index("factor")
    indneutral = pd.DataFrame(ind_rows).set_index("factor")
    dec_df = pd.DataFrame(deciles)
    summary.to_csv(RESULTS / "alpha2_summary.csv")
    indneutral.to_csv(RESULTS / "alpha2_indneutral.csv")
    dec_df.to_csv(RESULTS / "alpha2_deciles.csv")

    print(f"\n===== batch-2 常规检验（top{args.univ}, 月调仓, 含成本 {COST*1e4:.0f}bp）=====")
    print(zh(summary).rename(index=ZH_A2).round(3).to_string())
    print("\n===== 行业中性化对比（2 位 SIC, 当月截面去均值）=====")
    print(zh(indneutral).rename(index=ZH_A2).round(3).to_string())
    print("\n===== 十分组年化收益（等权, D1→D10）=====")
    print(dec_df.T.rename(index=ZH_A2).rename(
        columns={i: f"D{i+1}" for i in range(10)}).round(3).to_string())

    print("[3/5] 关1稳健性 + 经济方向 + 与动量分散度 + 简易关4 ...", flush=True)
    mom_ls = series["mom"]["ls_series"]
    mom_net = series["mom"]["net_series"]
    gate_rows = []
    for nm in NEW + COMPARE:
        row = summary.loc[nm]
        sp = {k: row[k] for k in ("IC_00_07", "IC_08_15", "IC_16_25")}
        ok, same, nseg = gate_pass(row["IC"], row["IC_t_NW"], sp)
        exp = EXPECT_SIGN[nm]
        act = int(np.sign(row["IC"]))
        sign_ok = act == exp
        irow = indneutral.loc[nm]
        if np.isfinite(irow["IC_indneu_NW"]) and np.isfinite(row["IC_t_NW"]):
            ratio = abs(irow["IC_indneu_NW"]) / max(abs(row["IC_t_NW"]), 1e-9)
            eff = ("提纯" if ratio >= 1.05 else "削弱(疑似行业押注)" if ratio <= 0.7 else "变化不大")
        else:
            eff = "—"
        s = exp
        fac_ls = series[nm]["ls_series"]; fac_net = series[nm]["net_series"]
        cost_per = fac_ls - fac_net                 # 翻 gross 照扣成本
        oriented_net = s * fac_ls - cost_per
        orient_netsh = _sharpe(oriented_net.values)
        common = mom_ls.index.intersection(fac_ls.index)
        corr = float(mom_ls.reindex(common).corr((s * fac_ls).reindex(common)))
        d4, sh_m, sh_c, n4 = simple_gate4(mom_net, oriented_net)
        cand = ok and sign_ok and np.isfinite(d4) and d4 > 0
        gate_rows.append({
            "因子": ZH_A2[nm], "类": "新" if nm in NEW else "对照",
            "NW-t": round(row["IC_t_NW"], 2),
            "子时段同号": f"{same}/{nseg}", "关1(|NW-t|≥3)": "过" if ok else "不过",
            "预期方向": SIGN_ZH[exp], "方向正确": "是" if sign_ok else "否",
            "行业中性效果": eff, "与动量相关": round(corr, 2),
            "定向净夏普": round(orient_netsh, 2),
            "Δ净夏普": round(d4, 2) if np.isfinite(d4) else np.nan,
            "候选": "★" if cand else "",
        })
    gate_df = pd.DataFrame(gate_rows).set_index("因子")
    gate_df.to_csv(RESULTS / "alpha2_gate.csv")
    print("\n===== 关1稳健性 + 经济方向 + 分散度 + 简易关4（等权50/50, 粗筛）=====")
    print(gate_df.to_string())
    cands = [g.name for _, g in gate_df.iterrows() if g["候选"] == "★"]
    print(f"\n初筛候选名单（关1过 + 方向正确 + 简易关4增量>0）：{cands or '无'}")
    print("注：简易关4 仅粗筛；正式关4（真实组合+目标波动+对冲）见 portfolio_gate4。")

    print("[4/5] 方法学修正对照 ...", flush=True)
    # (a) 季节性动量 horizon：原版 vs 修正同月
    print("\n--- (a) 季节性动量 horizon 修正（Heston-Sadka 同日历月对齐）---")
    for nm in ["seas_mom", "seas_mom_hs"]:
        r = series[nm]
        orn = EXPECT_SIGN[nm] * r["ls_series"] - (r["ls_series"] - r["net_series"])
        print(f"    {ZH_A2[nm]:18s} IC={r['ic']['mean']:+.4f} NW-t={nw_t(r['ic_series'].values):+.2f}"
              f" 净夏普={r['net_sharpe']:+.3f} 定向净夏普={_sharpe(orn.values):+.3f}"
              f" 换手={r['turnover']:.3f}")
    # (b) SUE 换手：月调仓 vs 季末调仓
    print("\n--- (b) SUE 季末调仓降换手 ---")
    for nm in ["sue", "sue_q"]:
        r = series[nm]
        orn = EXPECT_SIGN[nm] * r["ls_series"] - (r["ls_series"] - r["net_series"])
        print(f"    {ZH_A2[nm]:18s} IC={r['ic']['mean']:+.4f} NW-t={nw_t(r['ic_series'].values):+.2f}"
              f" 净夏普={r['net_sharpe']:+.3f} 定向净夏普={_sharpe(orn.values):+.3f}"
              f" 换手={r['turnover']:.3f}")
    to_cut = 1 - summary.loc["sue_q", "turnover"] / summary.loc["sue", "turnover"]
    print(f"    季末调仓换手降幅={to_cut*100:.1f}%（sue {summary.loc['sue','turnover']:.3f}"
          f" → sue_q {summary.loc['sue_q','turnover']:.3f}）")

    # 流水线 sanity：mom IC≈+0.0292, NW-t≈3.6~3.8
    mom_ic = summary.loc["mom", "IC"]; mom_nw = summary.loc["mom", "IC_t_NW"]
    ok_sanity = abs(mom_ic - 0.0292) < 0.003
    print(f"\n[流水线 sanity] mom IC={mom_ic:+.4f} (基线+0.0292), NW-t={mom_nw:+.2f}"
          f" (基线≈3.6~3.8) → {'一致 ✓' if ok_sanity else '不一致，需排查 ✗'}")

    print("[5/5] 图（9 个新因子 毛/净多空, 对数轴）...", flush=True)
    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    for ax, nm in zip(axes.ravel(), NEW):
        r = series[nm]
        gross = (1 + r["ls_series"]).cumprod()
        net = (1 + r["net_series"]).cumprod()
        ax.plot(gross.index, gross.values, label="毛多空", lw=1)
        ax.plot(net.index, net.values, label="净多空", lw=1)
        ax.set_yscale("log")
        ax.set_title(f"{ZH_A2[nm]}  IC={r['ic']['mean']:.3f}"
                     f"  NW-t={nw_t(r['ic_series'].values):.1f}", fontsize=10)
        ax.legend(fontsize=7)
    fig.suptitle(f"batch-2 新因子 多空累计净值（top{args.univ}, 月调仓, 对数轴, 成本单边{COST*1e4:.0f}bp）",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS / "alpha2_ls.png", dpi=110)
    plt.close(fig)

    print(f"\n已存到 {RESULTS}: alpha2_summary.csv / _indneutral.csv / _deciles.csv /"
          f" _gate.csv / _ls.png")
    del d, fwd, chars, series
    gc.collect()


if __name__ == "__main__":
    main()