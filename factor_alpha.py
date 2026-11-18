"""新一批 alpha 候选因子回测（2026-11-14，负责人「筛选可能存 alpha 的因子并用我们的数据回测」）。

把 characteristics_alpha.all_chars_alpha 的 10 个新候选（6 年报 + 1 季报 + 3 价量）
过常规单因子流水线，并加两道「组合价值」筛：
  * 关1 稳健性（Harvey-Liu-Zhu 2016）：|NW-t(6)|≥3 且三段子时段 IC 多数同号；
  * 与动量多空的相关（分散度）+ 简易关4（等权 50/50 与动量合成后的净夏普增量）。
    —— 简易关4 只是粗筛（未按波动缩放、非真实组合），正式关4 见组合优化阶段。
经济方向按 EXPECT_SIGN 先验定向（debt_iss 预期负），不用实现 IC 定向，避免样本内挑向。

基准：mom（12-1 动量，流水线 sanity）+ gp（毛利率，已测盈利水平因子）。
全部掩码到 top-N universe，月调仓，含成本单边 COST（默认10bp）。结果（派生聚合，无原始授权数据）
-> results/alpha_factors_*。中文标签。不改动任何其他文件。

用法：PYTHONIOENCODING=utf-8 py factor_alpha.py [--univ 3000]
"""
from __future__ import annotations

import argparse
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
from characteristics import fundamental_chars
from characteristics_alpha import all_chars_alpha, ALL_ALPHA_CHARS
from factor_fundamentals import nw_t, subperiod_ic
from factor_fundamentals_ext import load_industry_map, industry_neutralize, gate_pass
from labels_zh import zh

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

NEW = ALL_ALPHA_CHARS                       # 10 个新候选
BENCH = ["mom", "gp"]                       # 基准（动量 + 已测毛利率）
CHARS = NEW + BENCH

# 中文标签（新因子本地定义；基准复用既有语义）
ZH_ALPHA = {
    "op": "经营盈利(OP/资产)", "cash_op": "现金经营盈利", "rd_op": "R&D调整经营盈利",
    "debt_iss": "净债务发行", "dgp": "毛利率变化(ΔGP)", "droa": "ROA变化(ΔROA)",
    "sue": "标准化意外盈余(SUE)", "seas_mom": "季节性动量(5年同月)",
    "on_mom": "隔夜动量(12-1)", "oi_tug": "隔夜-日内拉锯",
    "mom": "动量(12-1)", "gp": "毛利率",
}
# 预期经济方向（+1 高→高收益; -1 高→低收益）
# on_mom 先验为负（反转）：idea2 已验证隔夜收益反转（f_on=-ON 正 IC，第 14.2 节），
#   故 12-1 隔夜分量按反转而非动量定向。oi_tug 与 idea2 f_oni 同构（IC≈0），先验弱。
EXPECT_SIGN = {
    "op": +1, "cash_op": +1, "rd_op": +1, "debt_iss": -1, "dgp": +1, "droa": +1,
    "sue": +1, "seas_mom": +1, "on_mom": -1, "oi_tug": +1,
}
SIGN_ZH = {1: "正(高→高收益)", -1: "负(高→低收益)"}


def _sharpe(x, ppy=12):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    sd = x.std()
    return float(x.mean() / sd * np.sqrt(ppy)) if sd > 0 else np.nan


def simple_gate4(mom_net: pd.Series, oriented_net: pd.Series):
    """等权 50/50 与动量合成（oriented_net 已按预期方向定向、且正确扣成本）。

    返回 (Δ净夏普, 动量净夏普, 合成净夏普, 月数)。仅粗筛：未按波动缩放、非真实可投
    组合。共同月对齐，避免覆盖差引入偏差。
    """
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

    print("[1/4] 准备数据 + 构造 10 个新 alpha 候选 ...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    fwd = forward_returns(d)
    chars = all_chars_alpha(d)
    chars["mom"] = raw_momentum(d)
    chars["gp"] = fundamental_chars(d)["gp"]
    univ_n = int(d.univ.values.sum())
    print(f"    {len(d.rebal)} 月, top{args.univ}, 平均 {d.univ.sum(axis=1).mean():.0f} 只",
          flush=True)

    ind = load_industry_map(d.close.columns, d.rebal)
    cov_ind = float((d.univ.values & ind.notna().values).sum() / univ_n)
    print(f"    行业映射：{int(ind.stack().nunique())} 个 2 位 SIC；universe 内覆盖 {cov_ind:.4f}",
          flush=True)

    print("[2/4] 常规单因子检验 + 行业中性化（各 12 个）...", flush=True)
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
        tag = "新" if nm in NEW else "基准"
        print(f"    [{tag}] {nm:9s} IC={r['ic']['mean']:+.4f} NW-t={rows[-1]['IC_t_NW']:+.2f}"
              f" | 行业中性 IC={rn['ic']['mean']:+.4f} NW-t={ind_rows[-1]['IC_indneu_NW']:+.2f}"
              f" | 净夏普={r['net_sharpe']:+.2f} | 覆盖 {cov:.3f}", flush=True)

    summary = pd.DataFrame(rows).set_index("factor")
    indneutral = pd.DataFrame(ind_rows).set_index("factor")
    dec_df = pd.DataFrame(deciles)
    summary.to_csv(RESULTS / "alpha_factors_summary.csv")
    indneutral.to_csv(RESULTS / "alpha_factors_indneutral.csv")
    dec_df.to_csv(RESULTS / "alpha_factors_deciles.csv")

    print(f"\n===== 新 alpha 候选 常规检验（top{args.univ}, 月调仓, 含成本 {COST*1e4:.0f}bp）=====")
    print(zh(summary).rename(index=ZH_ALPHA).round(3).to_string())
    print("\n===== 行业中性化对比（2 位 SIC, 当月截面去均值）=====")
    print(zh(indneutral).rename(index=ZH_ALPHA).round(3).to_string())
    print("\n===== 十分组年化收益（等权, D1→D10）=====")
    print(dec_df.T.rename(index=ZH_ALPHA).rename(
        columns={i: f"D{i+1}" for i in range(10)}).round(3).to_string())

    print("[3/4] 关1稳健性 + 经济方向 + 与动量分散度 + 简易关4 ...", flush=True)
    mom_ls = series["mom"]["ls_series"]
    mom_net = series["mom"]["net_series"]
    gate_rows = []
    for nm in NEW:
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
        # 与动量分散度 + 简易关4：按预期方向 s 定向。
        # 关键：翻转信号只翻毛收益，成本照扣（net=ls-cost ⇒ cost=ls-net；
        # 定向净 = s*ls - cost，绝不能 s*net 把成本也翻成补贴）。
        s = exp
        fac_ls = series[nm]["ls_series"]
        fac_net = series[nm]["net_series"]
        cost_per = fac_ls - fac_net
        oriented_net = s * fac_ls - cost_per
        orient_netsh = _sharpe(oriented_net.values)
        common = mom_ls.index.intersection(fac_ls.index)
        corr = float(mom_ls.reindex(common).corr((s * fac_ls).reindex(common)))
        d4, sh_m, sh_c, n4 = simple_gate4(mom_net, oriented_net)
        # 候选名单：关1过 + 方向正确 + 简易关4增量>0
        cand = ok and sign_ok and np.isfinite(d4) and d4 > 0
        gate_rows.append({
            "因子": ZH_ALPHA[nm],
            "NW-t": round(row["IC_t_NW"], 2),
            "子时段同号": f"{same}/{nseg}", "关1(|NW-t|≥3)": "过" if ok else "不过",
            "预期方向": SIGN_ZH[exp], "方向正确": "是" if sign_ok else "否",
            "行业中性效果": eff,
            "与动量相关": round(corr, 2),
            "定向净夏普": round(orient_netsh, 2),
            "Δ净夏普": round(d4, 2) if np.isfinite(d4) else np.nan,
            "候选": "★" if cand else "",
        })
    gate_df = pd.DataFrame(gate_rows).set_index("因子")
    gate_df.to_csv(RESULTS / "alpha_factors_gate.csv")
    print("\n===== 关1稳健性 + 经济方向 + 分散度 + 简易关4（等权50/50, 粗筛）=====")
    print(gate_df.to_string())
    cands = [g.name for _, g in gate_df.iterrows() if g["候选"] == "★"]
    print(f"\n初筛候选名单（关1过 + 方向正确 + 简易关4增量>0）：{cands or '无'}")
    print("注：简易关4 未按波动缩放、非真实组合，仅粗筛；正式关4 见组合优化阶段。")

    # 流水线 sanity：mom IC 应与 T0/基线一致（≈+0.0292, NW-t≈3.6~3.8）
    mom_ic = summary.loc["mom", "IC"]
    mom_nw = summary.loc["mom", "IC_t_NW"]
    ok_sanity = abs(mom_ic - 0.0292) < 0.003
    print(f"\n[流水线 sanity] mom IC={mom_ic:+.4f} (基线+0.0292), NW-t={mom_nw:+.2f}"
          f" (基线≈3.6~3.8) → {'一致 ✓' if ok_sanity else '不一致，需排查 ✗'}")

    print("[4/4] 图（10 个新候选 毛/净多空, 对数轴）...", flush=True)
    fig, axes = plt.subplots(2, 5, figsize=(22, 8))
    for ax, nm in zip(axes.ravel(), NEW):
        r = series[nm]
        gross = (1 + r["ls_series"]).cumprod()
        net = (1 + r["net_series"]).cumprod()
        ax.plot(gross.index, gross.values, label="毛多空", lw=1)
        ax.plot(net.index, net.values, label="净多空", lw=1)
        ax.set_yscale("log")
        ax.set_title(f"{ZH_ALPHA[nm]}  IC={r['ic']['mean']:.3f}"
                     f"  NW-t={nw_t(r['ic_series'].values):.1f}", fontsize=10)
        ax.legend(fontsize=7)
    fig.suptitle(f"新 alpha 候选 多空累计净值（top{args.univ}, 月调仓, 对数轴, 成本单边{COST*1e4:.0f}bp）",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS / "alpha_factors_ls.png", dpi=110)
    plt.close(fig)

    print(f"\n已存到 {RESULTS}: alpha_factors_summary.csv / _indneutral.csv /"
          f" _deciles.csv / _gate.csv / _ls.png")


if __name__ == "__main__":
    main()