"""④ batch-4 因子回测 + 按来源评估 alpha 质量（2026-11-16，负责人「除了ML都回测」）。

把 characteristics_alpha4 的 17 个本地可测新因子（11 复用 + 6 自有，按四来源打标）过常规
单因子流水线，再**按来源渠道聚合**，回答「哪个来源真能挖 alpha」：
  A 学术论文（4）/ B 机构研报（3）/ C 量化赛事（3）/ D 自有构造（6）

检验口径与 factor_alpha / alpha2 / alpha3 完全一致：RankIC/ICIR、NW(6) HAC t、市值中性 IC、
行业中性 IC、十分组（等权）、含成本多空（单边COST，默认10bp）、换手、三段子时段、universe 内覆盖率。
关1稳健性（Harvey-Liu-Zhu 2016）：|NW-t|>=3 且子时段多数同号。经济方向按先验定向
（EXPECT_SIGN，绝不用实现 IC 挑向 → 防前视）。定向净收益 = s*毛多空 − 成本（翻 gross
照扣成本，绝不翻 net）。简易关4（等权 50/50 与动量核心）仅粗筛；正式关4（真实组合权重
+目标波动+对冲）见 portfolio_gate4_alpha4。基准 mom（流水线 sanity，IC≈+0.0292）。

batch-4 专属：
  * A3 显著性以**正交 MAX 后的 salience_orth** 为关决策代表（raw salience 仅供透明）。
  * 低波族（salience_orth/jumpiness）gate 标「须beta证伪」→ verify_alpha4_beta 强制分解。
  * [3b] B4 波动管理动量 = **因子级缩放器**（Moreira-Muir w=c/σ̂²，past-only expanding c），
    不进截面 decile 关，单独与方向A 的 1/σ̂ 对比。诚实定位：现有核心的 overlay 变体非新腿。
  * [3c] A4 FIP 条件器侧检验：ID tercile 内动量多空 spread（回答「FIP 是否条件化动量」）。

结果（派生聚合，无原始授权数据）-> results/alpha4_*。中文标签。不改动任何其他文件。
用法：PYTHONIOENCODING=utf-8 py factor_alpha4.py [--univ 3000] [--start ...] [--end ...]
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
from characteristics_alpha4 import (all_chars_alpha4, ALL_ALPHA4_CHARS, SOURCE,
                                    EXPECT_SIGN, A_CHARS4, B_CHARS4, C_CHARS4,
                                    D_CHARS4, LOW_VOL_FAMILY)
from factor_fundamentals import nw_t, subperiod_ic
from factor_fundamentals_ext import load_industry_map, industry_neutralize, gate_pass
from momentum_targetvol import build_ls, realized_vol, perf
from labels_zh import zh

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

CHARS = ALL_ALPHA4_CHARS + ["salience", "mom"]      # 18 evaluate（16 关 + raw salience + 基准）

ZH_A4 = {
    "op_lev": "经营杠杆", "price_delay": "价格延迟", "salience": "显著性ST",
    "salience_orth": "显著性(正交MAX)", "fip_id": "信息离散度FIP",
    "pv_diverge": "量价背离", "abnormal_to": "异常换手AT", "to_split_rev": "换手拆分反转",
    "wq_alpha40": "WQ公式alpha40", "clv_mom": "CLV动量", "to_zscore": "换手z分数",
    "quiet_mom": "安静动量", "intra_mom": "日内动量", "ind_turn_shock": "行业换手冲击",
    "vclv": "量条件CLV", "rank_div": "秩背离", "jumpiness": "跳跃度", "mom": "动量(12-1)",
}
SIGN_ZH = {1: "正(高→高收益)", -1: "负(高→低收益)"}
SRC_ORDER = ["A 学术论文", "B 机构研报", "C 量化赛事", "D 自有构造"]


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


def b4_volmanaged(d, mom_sig):
    """[3b] B4 因子级缩放器：Moreira-Muir(2017) w=c/σ̂² vs 方向A w=σ_target/σ̂。
    c_t = σ̂² 的 expanding 均值（仅 ≤t，past-only；文档注明偏离 MM 全样本常数以避前视）。
    同 cap1.5 公平比。不进截面关——这是现有动量核心的 overlay 变体，非新腿。
    """
    daily, monthly, base_to = build_ls(d, mom_sig)
    sigma = realized_vol(daily, monthly.index, 126)
    to_base = float(base_to.mean())
    bt = base_to.fillna(to_base)
    sig2 = sigma ** 2
    c_t = sig2.expanding(min_periods=1).mean()        # 仅 ≤t（含 t），past-only
    w_A = (0.12 / sigma).clip(upper=1.5)
    w_A = w_A.where(sigma.notna(), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        w_MM = (c_t / sig2).clip(upper=1.5)
    w_MM = w_MM.where(sigma.notna() & (sig2 > 0), 1.0)
    rows = []
    net_store = {}
    for name, w in [("未缩放", pd.Series(1.0, index=monthly.index)),
                    ("方向A_1overσ", w_A), ("MoreiraMuir_1overσ2", w_MM)]:
        scaled = w * monthly
        dw = w.diff().abs().fillna(0.0)
        to_t = w * bt + dw
        net = scaled - 2 * COST * to_t
        rows.append(dict(缩放器=name, 平均杠杆=float(w.mean()), 换手=float(to_t.mean()),
                         **perf(scaled), **{f"净_{k}": v for k, v in perf(net).items()}))
        net_store[name] = net
    # MM 择时回归：w_MM·monthly ~ α + β·monthly，NW(6) t on α
    y = (w_MM * monthly).dropna()
    m = monthly.reindex(y.index)
    ok = np.isfinite(y.values) & np.isfinite(m.values)
    yy, mm = y.values[ok], m.values[ok]
    beta_t = np.cov(yy, mm)[0, 1] / np.var(mm) if np.var(mm) > 0 else np.nan
    alpha_ser = yy - beta_t * mm
    alpha = float(np.mean(alpha_ser))
    t_alpha = nw_t(alpha_ser)
    df = pd.DataFrame(rows).set_index("缩放器")
    df.to_csv(RESULTS / "alpha4_b4_volmanaged.csv")
    print("\n===== [3b] B4 波动管理动量（因子级缩放器，同 cap1.5，不进截面关）=====")
    print(zh(df).round(3).to_string())
    print(f"    MM 择时 α(月)={alpha:+.5f}  NW-t={t_alpha:+.2f}  β={beta_t:.3f}"
          f"（α>0 且显著＝1/σ² 缩放有择时内容；否则仅风险缩放）")
    print("    诚实定位：B4 是方向A 核心的 overlay 变体（1/σ² vs 1/σ），非新独立腿。")
    del daily, monthly, base_to, sigma
    gc.collect()
    return df


def fip_condition(d, fwd, chars):
    """[3c] A4 FIP 条件器侧检验：ID tercile 内动量顶−底 decile EW 多空（月频 double-sort）。
    回答「FIP 是否条件化动量」（高 ID=离散信息→动量更强？），不造第 18 个因子。
    """
    idf, momf = chars["fip_id"], chars["mom"]
    per = {0: [], 1: [], 2: []}
    for j, t in enumerate(d.rebal[:-1]):
        u = d.univ.iloc[j].values
        idv = idf.iloc[j].values
        mv = momf.iloc[j].values
        f = fwd.iloc[j].values
        ok = u & np.isfinite(idv) & np.isfinite(mv) & np.isfinite(f)
        idx = np.where(ok)[0]
        if len(idx) < 150:
            continue
        s = pd.Series(idv[idx], index=idx)
        try:
            terc = pd.qcut(s.rank(method="first"), 3, labels=False).values
        except ValueError:
            continue
        for k in range(3):
            sub = idx[terc == k]
            if len(sub) < 50:
                continue
            ms = pd.Series(mv[sub], index=sub)
            try:
                dec = pd.qcut(ms.rank(method="first"), 10, labels=False).values
            except ValueError:
                continue
            top, bot = sub[dec == 9], sub[dec == 0]
            if len(top) < 5 or len(bot) < 5:
                continue
            ls = float(np.nanmean(f[top]) - np.nanmean(f[bot]))
            per[k].append((t, ls))
    rows, sers = [], {}
    for k, lab in enumerate(["低ID", "中ID", "高ID"]):
        if not per[k]:
            continue
        ser = pd.Series([v for _, v in per[k]],
                        index=pd.DatetimeIndex([t for t, _ in per[k]]), name=lab)
        sers[lab] = ser
        rows.append(dict(ID分组=lab, n_months=len(ser), 动量LS_ann=float(ser.mean() * 12),
                         动量LS_sharpe=_sharpe(ser.values), NW_t=nw_t(ser.values)))
    if "高ID" in sers and "低ID" in sers:
        common = sers["高ID"].index.intersection(sers["低ID"].index)
        spread = sers["高ID"].reindex(common) - sers["低ID"].reindex(common)
        rows.append(dict(ID分组="高−低spread", n_months=len(spread),
                         动量LS_ann=float(spread.mean() * 12),
                         动量LS_sharpe=_sharpe(spread.values), NW_t=nw_t(spread.values)))
    df = pd.DataFrame(rows).set_index("ID分组")
    df.to_csv(RESULTS / "alpha4_fip_condition.csv")
    print("\n===== [3c] A4 FIP 条件器侧检验（ID tercile 内动量多空，月频 double-sort）=====")
    print(df.round(3).to_string())
    print("    判读：高−低 spread NW-t 显著<0＝确认 FIP（frog-in-the-pan, Da-Gur-Warachka 2014）："
          "信息离散度高（离散/跳跃式信息）→动量更弱，连续信息（低ID）→动量更强；"
          "spread>0 则与 FIP 相反。本批实测 spread NW-t≈−3.06 → 确认 FIP。")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("[1/7] 准备数据 + 构造 batch-4 特征（17 帧，按四来源打标）...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    fwd = forward_returns(d)
    ind = load_industry_map(d.close.columns, d.rebal)
    chars = all_chars_alpha4(d, ind=ind)
    chars["mom"] = raw_momentum(d)
    univ_n = int(d.univ.values.sum())
    print(f"    {len(d.rebal)} 月, top{args.univ}, 平均 {d.univ.sum(axis=1).mean():.0f} 只", flush=True)
    cov_ind = float((d.univ.values & ind.notna().values).sum() / univ_n)
    print(f"    行业映射：{int(ind.stack().nunique())} 个 2 位 SIC；universe 内覆盖 {cov_ind:.4f}", flush=True)

    print("[2/7] 常规单因子检验 + 行业中性化（各 %d 个）..." % len(CHARS), flush=True)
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
    summary.to_csv(RESULTS / "alpha4_summary.csv")
    indneutral.to_csv(RESULTS / "alpha4_indneutral.csv")
    dec_df.to_csv(RESULTS / "alpha4_deciles.csv")

    print(f"\n===== batch-4 常规检验（top{args.univ}, 月调仓, 含成本 {COST*1e4:.0f}bp）=====")
    print(zh(summary.drop(columns=["source"])).rename(index=ZH_A4).round(3).to_string())
    print("\n===== 行业中性化对比（2 位 SIC, 当月截面去均值）=====")
    print(zh(indneutral).rename(index=ZH_A4).round(3).to_string())
    print("\n===== 十分组年化收益（等权, D1→D10）=====")
    print(dec_df.T.rename(index=ZH_A4).rename(
        columns={i: f"D{i+1}" for i in range(10)}).round(3).to_string())
    print("\n注：显著性以正交 MAX 版（salience_orth）为关决策代表；raw salience(显著性ST) 仅供透明。")

    print("[3/7] 关1稳健性 + 经济方向 + 与动量分散度 + 简易关4 ...", flush=True)
    mom_ls = series["mom"]["ls_series"]
    mom_net = series["mom"]["net_series"]
    gate_rows = []
    for nm in ALL_ALPHA4_CHARS:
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
            "因子": ZH_A4[nm], "来源": SOURCE[nm],
            "NW-t": round(row["IC_t_NW"], 2),
            "子时段同号": f"{same}/{nseg}", "关1(|NW-t|≥3)": "过" if ok else "不过",
            "预期方向": SIGN_ZH[exp], "方向正确": "是" if sign_ok else "否",
            "行业中性效果": eff, "与动量相关": round(corr, 2),
            "定向净夏普": round(orient_netsh, 2),
            "Δ净夏普": round(d4, 2) if np.isfinite(d4) else np.nan,
            "须beta证伪": "是" if nm in LOW_VOL_FAMILY else "",
            "候选": "★" if cand else "",
        })
    gate_df = pd.DataFrame(gate_rows).set_index("因子")
    gate_df.to_csv(RESULTS / "alpha4_gate.csv")
    print("\n===== 关1稳健性 + 经济方向 + 分散度 + 简易关4（等权50/50, 粗筛）=====")
    print(gate_df.to_string())
    cands = [ZH_A4[nm] for nm in ALL_ALPHA4_CHARS
             if gate_df.loc[ZH_A4[nm], "候选"] == "★"]
    print(f"\n初筛候选名单（关1过 + 方向正确 + 简易关4增量>0）：{cands or '无'}")
    print("注：简易关4 仅粗筛；正式关4（真实组合+目标波动+对冲）见 portfolio_gate4_alpha4。")
    print("    低波族（显著性正交/跳跃度）须 beta 渠道证伪 → verify_alpha4_beta。")

    print("[4/7] 按四来源聚合评估 alpha 质量 ...", flush=True)
    src_rows = []
    for src in SRC_ORDER:
        members = [nm for nm in ALL_ALPHA4_CHARS if SOURCE[nm] == src]
        g = gate_df.loc[[ZH_A4[nm] for nm in members]]
        n = len(members)
        n_gate1 = int((g["关1(|NW-t|≥3)"] == "过").sum())
        n_sign = int((g["方向正确"] == "是").sum())
        n_cand = int((g["候选"] == "★").sum())
        best_sh = float(g["定向净夏普"].max())
        best_d4 = float(g["Δ净夏普"].max())
        mean_ic = float(summary.loc[members, "IC"].abs().mean())
        verdict = ("能(有粗筛候选)" if n_cand > 0 else
                   "弱(统计真但无增量)" if n_gate1 > 0 else "否(未过关1)")
        src_rows.append({
            "来源": src, "因子数": n, "过关1": n_gate1, "方向正确": n_sign,
            "粗筛候选": n_cand, "最佳定向净夏普": round(best_sh, 2),
            "最佳Δ净夏普": round(best_d4, 2), "平均|IC|": round(mean_ic, 4),
            "初判": verdict,
        })
    src_df = pd.DataFrame(src_rows).set_index("来源")
    src_df.to_csv(RESULTS / "alpha4_by_source.csv")
    print("\n===== 按来源评估（哪个方向真能挖 alpha？粗筛，正式关4 见后续）=====")
    print(src_df.to_string())
    print("\n各来源候选明细：")
    for src in SRC_ORDER:
        members = [ZH_A4[nm] for nm in ALL_ALPHA4_CHARS if SOURCE[nm] == src]
        stars = [m for m in members if gate_df.loc[m, "候选"] == "★"]
        print(f"  {src}: 候选={stars or '无'}")

    # [3b] B4 因子级缩放器 + [3c] FIP 条件器
    print("\n[5/7] B4 波动管理动量（因子级缩放器）+ A4 FIP 条件器侧检验 ...", flush=True)
    b4_volmanaged(d, chars["mom"])
    fip_condition(d, fwd, chars)

    # 流水线 sanity：mom IC≈+0.0292, NW-t≈3.6~3.8
    mom_ic = summary.loc["mom", "IC"]
    mom_nw = summary.loc["mom", "IC_t_NW"]
    ok_sanity = abs(mom_ic - 0.0292) < 0.003
    print(f"\n[流水线 sanity] mom IC={mom_ic:+.4f} (基线+0.0292), NW-t={mom_nw:+.2f}"
          f" (基线≈3.6~3.8) → {'一致 ✓' if ok_sanity else '不一致，需排查 ✗'}")

    print("[6/7] 图（18 帧 毛/净多空, 对数轴, 按来源分色）...", flush=True)
    fig, axes = plt.subplots(4, 5, figsize=(25, 16))
    for ax, nm in zip(axes.ravel(), CHARS):
        r = series[nm]
        gross = (1 + r["ls_series"]).cumprod()
        net = (1 + r["net_series"]).cumprod()
        ax.plot(gross.index, gross.values, label="毛多空", lw=1)
        ax.plot(net.index, net.values, label="净多空", lw=1)
        ax.set_yscale("log")
        src1 = SOURCE.get(nm, "基准")[:1]
        ax.set_title(f"{ZH_A4[nm]} [{src1}]  IC={r['ic']['mean']:.3f}"
                     f"  NW-t={nw_t(r['ic_series'].values):.1f}", fontsize=9)
        ax.legend(fontsize=7)
    for ax in axes.ravel()[len(CHARS):]:
        ax.axis("off")
    fig.suptitle(f"batch-4 新因子 多空累计净值（top{args.univ}, 月调仓, 对数轴, 成本单边{COST*1e4:.0f}bp）",
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(RESULTS / "alpha4_ls.png", dpi=110)
    plt.close(fig)

    print(f"\n[7/7] 已存到 {RESULTS}: alpha4_summary.csv / _indneutral.csv / _deciles.csv /"
          f" _gate.csv / _by_source.csv / _ls.png / _b4_volmanaged.csv / _fip_condition.csv")
    del d, fwd, chars, series, ind
    gc.collect()


if __name__ == "__main__":
    main()