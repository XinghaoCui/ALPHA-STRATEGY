"""④ batch-3 因子回测 + 按来源评估 alpha 质量（2026-11-14，负责人「把现在可以测试的
单因子都测试一遍，再按不同来源的因子质量判断四个方向哪个能真正挖出 alpha」）。

把 characteristics_alpha3 的 15 个本地可测新因子（按四来源打标）过常规单因子流水线，
再**按来源渠道聚合**，回答「哪个来源真能挖 alpha」：
  A 学术论文（10）/ B 机构研报（2）/ C 量化赛事（2）/ D Kaggle+因子库（1）

检验口径与 factor_alpha / factor_alpha2 完全一致：RankIC/ICIR、NW(6) HAC t、市值中性 IC、
行业中性 IC、十分组（等权）、含成本多空（单边COST，默认10bp）、换手、三段子时段、universe 内覆盖率。
关1稳健性（Harvey-Liu-Zhu 2016）：|NW-t|>=3 且子时段多数同号。经济方向按先验定向
（EXPECT_SIGN，绝不用实现 IC 挑向 → 防前视）。定向净收益 = s*毛多空 − 成本（翻 gross
照扣成本，绝不翻 net）。简易关4（等权 50/50 与动量核心）仅粗筛；正式关4（真实组合权重
+目标波动+对冲）见后续 portfolio_gate4。基准 mom（流水线 sanity，IC≈+0.0292）。

结果（派生聚合，无原始授权数据）-> results/alpha3_*。中文标签。不改动任何其他文件。
用法：PYTHONIOENCODING=utf-8 py factor_alpha3.py [--univ 3000] [--start ...] [--end ...]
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
from characteristics_alpha3 import (all_chars_alpha3, ALL_ALPHA3_CHARS,
                                    SOURCE, EXPECT_SIGN, A_CHARS3, B_CHARS3,
                                    C_CHARS3, D_CHARS3)
from factor_fundamentals import nw_t, subperiod_ic
from factor_fundamentals_ext import load_industry_map, industry_neutralize, gate_pass
from labels_zh import zh

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

BENCH = ["mom"]
CHARS = ALL_ALPHA3_CHARS + BENCH

ZH_A3 = {
    "net_equity_iss": "净股权融资", "asset_growth": "资产增长", "capital_inv": "资本投资",
    "f_score": "皮氏F分数", "idio_vol": "特质波动", "max_ret": "MAX效应",
    "amihud": "Amihud非流动性", "high52w": "52周高", "bab": "低beta(BAB)",
    "realized_skew": "已实现偏度", "low_vol": "低波动", "qmj_safety": "QMJ安全",
    "wq_alpha101": "WQ公式alpha101", "wq_alpha12": "WQ公式alpha12",
    "range_vol": "范围波动", "mom": "动量(12-1)",
}
SIGN_ZH = {1: "正(高→高收益)", -1: "负(高→低收益)"}
SRC_ORDER = ["A 学术论文", "B 机构研报", "C 量化赛事", "D Kaggle+因子库"]


def _sharpe(x, ppy=12):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    sd = x.std()
    return float(x.mean() / sd * np.sqrt(ppy)) if sd > 0 else np.nan


def simple_gate4(mom_net, oriented_net):
    common = mom_net.index.intersection(oriented_net.index)
    mn = mom_net.reindex(common)
    fn = oriented_net.reindex(common)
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

    print("[1/6] 准备数据 + 构造 batch-3 特征（15 新因子，按四来源打标）...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    fwd = forward_returns(d)
    chars = all_chars_alpha3(d)
    chars["mom"] = raw_momentum(d)
    univ_n = int(d.univ.values.sum())
    print(f"    {len(d.rebal)} 月, top{args.univ}, 平均 {d.univ.sum(axis=1).mean():.0f} 只", flush=True)

    ind = load_industry_map(d.close.columns, d.rebal)
    cov_ind = float((d.univ.values & ind.notna().values).sum() / univ_n)
    print(f"    行业映射：{int(ind.stack().nunique())} 个 2 位 SIC；universe 内覆盖 {cov_ind:.4f}", flush=True)

    print("[2/6] 常规单因子检验 + 行业中性化（各 %d 个）..." % len(CHARS), flush=True)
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

        r = evaluate(sig, d, fwd, nm, cost=COST)
        series[nm] = r
        sp = subperiod_ic(r["ic_series"])
        rows.append(dict(
            factor=nm, source=SOURCE.get(nm, "基准"), months=r["n_months"],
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
        tag = SOURCE.get(nm, "基准")
        print(f"    [{tag}] {nm:15s} IC={r['ic']['mean']:+.4f} NW-t={rows[-1]['IC_t_NW']:+.2f}"
              f" | 行业中性 IC={rn['ic']['mean']:+.4f} NW-t={ind_rows[-1]['IC_indneu_NW']:+.2f}"
              f" | 净夏普={r['net_sharpe']:+.2f} 换手={r['turnover']:.3f} | 覆盖 {cov:.3f}", flush=True)

    summary = pd.DataFrame(rows).set_index("factor")
    indneutral = pd.DataFrame(ind_rows).set_index("factor")
    dec_df = pd.DataFrame(deciles)
    summary.to_csv(RESULTS / "alpha3_summary.csv")
    indneutral.to_csv(RESULTS / "alpha3_indneutral.csv")
    dec_df.to_csv(RESULTS / "alpha3_deciles.csv")

    print(f"\n===== batch-3 常规检验（top{args.univ}, 月调仓, 含成本 {COST*1e4:.0f}bp）=====")
    print(zh(summary.drop(columns=["source"])).rename(index=ZH_A3).round(3).to_string())
    print("\n===== 行业中性化对比（2 位 SIC, 当月截面去均值）=====")
    print(zh(indneutral).rename(index=ZH_A3).round(3).to_string())
    print("\n===== 十分组年化收益（等权, D1→D10）=====")
    print(dec_df.T.rename(index=ZH_A3).rename(
        columns={i: f"D{i+1}" for i in range(10)}).round(3).to_string())

    print("[3/6] 关1稳健性 + 经济方向 + 与动量分散度 + 简易关4 ...", flush=True)
    mom_ls = series["mom"]["ls_series"]
    mom_net = series["mom"]["net_series"]
    gate_rows = []
    for nm in ALL_ALPHA3_CHARS:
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
        fac_ls = series[nm]["ls_series"]
        fac_net = series[nm]["net_series"]
        cost_per = fac_ls - fac_net
        oriented_net = s * fac_ls - cost_per
        orient_netsh = _sharpe(oriented_net.values)
        common = mom_ls.index.intersection(fac_ls.index)
        corr = float(mom_ls.reindex(common).corr((s * fac_ls).reindex(common)))
        d4, sh_m, sh_c, n4 = simple_gate4(mom_net, oriented_net)
        cand = ok and sign_ok and np.isfinite(d4) and d4 > 0
        gate_rows.append({
            "因子": ZH_A3[nm], "来源": SOURCE[nm],
            "NW-t": round(row["IC_t_NW"], 2),
            "子时段同号": f"{same}/{nseg}", "关1(|NW-t|≥3)": "过" if ok else "不过",
            "预期方向": SIGN_ZH[exp], "方向正确": "是" if sign_ok else "否",
            "行业中性效果": eff, "与动量相关": round(corr, 2),
            "定向净夏普": round(orient_netsh, 2),
            "Δ净夏普": round(d4, 2) if np.isfinite(d4) else np.nan,
            "候选": "★" if cand else "",
        })
    gate_df = pd.DataFrame(gate_rows).set_index("因子")
    gate_df.to_csv(RESULTS / "alpha3_gate.csv")
    print("\n===== 关1稳健性 + 经济方向 + 分散度 + 简易关4（等权50/50, 粗筛）=====")
    print(gate_df.to_string())
    cands = [ZH_A3[nm] for nm in ALL_ALPHA3_CHARS
             if gate_df.loc[ZH_A3[nm], "候选"] == "★"]
    print(f"\n初筛候选名单（关1过 + 方向正确 + 简易关4增量>0）：{cands or '无'}")
    print("注：简易关4 仅粗筛；正式关4（真实组合+目标波动+对冲）见后续 portfolio_gate4。")

    print("[4/6] 按四来源聚合评估 alpha 质量 ...", flush=True)
    src_rows = []
    for src in SRC_ORDER:
        members = [nm for nm in ALL_ALPHA3_CHARS if SOURCE[nm] == src]
        g = gate_df.loc[[ZH_A3[nm] for nm in members]]
        n = len(members)
        n_gate1 = int((g["关1(|NW-t|≥3)"] == "过").sum())
        n_sign = int((g["方向正确"] == "是").sum())
        n_cand = int((g["候选"] == "★").sum())
        best_sh = float(g["定向净夏普"].max())
        best_d4 = float(g["Δ净夏普"].max())
        mean_ic = float(summary.loc[members, "IC"].abs().mean())
        # 来源能否挖 alpha：有因子同时过关1+方向+简易关4（粗筛），且最佳定向净夏普>0
        verdict = ("能(有粗筛候选)" if n_cand > 0 else
                   "弱(统计真但无增量)" if n_gate1 > 0 else "否(未过关1)")
        src_rows.append({
            "来源": src, "因子数": n, "过关1": n_gate1, "方向正确": n_sign,
            "粗筛候选": n_cand, "最佳定向净夏普": round(best_sh, 2),
            "最佳Δ净夏普": round(best_d4, 2), "平均|IC|": round(mean_ic, 4),
            "初判": verdict,
        })
    src_df = pd.DataFrame(src_rows).set_index("来源")
    src_df.to_csv(RESULTS / "alpha3_by_source.csv")
    print("\n===== 按来源评估（哪个方向真能挖 alpha？粗筛，正式关4 见后续）=====")
    print(src_df.to_string())
    print("\n各来源候选明细：")
    for src in SRC_ORDER:
        members = [ZH_A3[nm] for nm in ALL_ALPHA3_CHARS if SOURCE[nm] == src]
        stars = [m for m in members if gate_df.loc[m, "候选"] == "★"]
        print(f"  {src}: 候选={stars or '无'}")

    # 流水线 sanity：mom IC≈+0.0292, NW-t≈3.6~3.8
    mom_ic = summary.loc["mom", "IC"]
    mom_nw = summary.loc["mom", "IC_t_NW"]
    ok_sanity = abs(mom_ic - 0.0292) < 0.003
    print(f"\n[流水线 sanity] mom IC={mom_ic:+.4f} (基线+0.0292), NW-t={mom_nw:+.2f}"
          f" (基线≈3.6~3.8) → {'一致 ✓' if ok_sanity else '不一致，需排查 ✗'}")

    print("[5/6] 图（15 新因子 毛/净多空, 对数轴, 按来源分色）...", flush=True)
    fig, axes = plt.subplots(4, 4, figsize=(20, 16))
    for ax, nm in zip(axes.ravel(), ALL_ALPHA3_CHARS):
        r = series[nm]
        gross = (1 + r["ls_series"]).cumprod()
        net = (1 + r["net_series"]).cumprod()
        ax.plot(gross.index, gross.values, label="毛多空", lw=1)
        ax.plot(net.index, net.values, label="净多空", lw=1)
        ax.set_yscale("log")
        ax.set_title(f"{ZH_A3[nm]} [{SOURCE[nm][:1]}]  IC={r['ic']['mean']:.3f}"
                     f"  NW-t={nw_t(r['ic_series'].values):.1f}", fontsize=9)
        ax.legend(fontsize=7)
    axes.ravel()[-1].axis("off")
    fig.suptitle(f"batch-3 新因子 多空累计净值（top{args.univ}, 月调仓, 对数轴, 成本单边{COST*1e4:.0f}bp）",
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(RESULTS / "alpha3_ls.png", dpi=110)
    plt.close(fig)

    print(f"\n[6/6] 已存到 {RESULTS}: alpha3_summary.csv / _indneutral.csv / _deciles.csv /"
          f" _gate.csv / _by_source.csv / _ls.png")
    del d, fwd, chars, series
    gc.collect()


if __name__ == "__main__":
    main()