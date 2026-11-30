"""batch-8 资本层权重优化 + 多腿组合（负责人 2026-11-18「继续组合优化 + 小盘 20→30
有增强就用 30% + 多因子放入策略比较 + 主策略保留若干选项」，任务 #101）。

结构：comb = w_c·核心 + w_s·隔夜小盘腿 + w_40·wq40学习定向腿 (+ w_b·BAB + w_t·seas)，
权重和=1。核心∈{A4 两信号逆波动（已采纳⑩-a）, B2 三信号逆波动（batch-7 候选⑪）}。

测试（全部 2010+ 同窗 190 月、净@10bp、静态先验网格＝描述性，标注事后选择）：
  W1 小盘×wq40 二维网格：w_s∈{0.20,0.24,0.30,0.35} × w_40∈{0.1,0.2,0.3}，双核心。
     **负责人条件式预批准**：w_s=0.30 vs 0.20（w_40=0.2 固定）若有增强→采纳 30%。
  W2 多腿联合网格：BAB w_b∈{0,0.1,0.2} × seas w_t∈{0,0.05,0.1}（w_s/w_40 取 W1 最优先验），
     其余资产按比例缩放保持和=1。BAB＝风险溢价倾斜（⑩-d 标注），seas＝MDD 改善候选。
  动态资本权重 batch-6/7 已 OOS 证伪（DeMiguel 2009），本批不再重试动态，专注静态先验族。

sanity：SOTA(A4, w_s0.24, w_40 0.2)=1.7859；B2 核心重建=1.4300（batch-7 逐位）。
B2 核心与新腿（seas/quiet/pv_diverge/wq12/high52w）序列保存供后续复用。
内存卫生：面板提取后即 del+gc。结果 -> results/sota_optimize2_*。
用法：PYTHONIOENCODING=utf-8 py sota_optimize2.py [--univ 3000]
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import forward_returns, evaluate, COST
from characteristics_alpha2 import all_chars_alpha2
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4, EXPECT_SIGN as ES4
from momentum_targetvol import build_ls, perf
from portfolio_multifactor import zscore_frame
from portfolio_multifactor_strategy import build_intra_mom, core_net
from sota_additions import iv3_weights, static_blend
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
WS_GRID = [0.20, 0.24, 0.30, 0.35]
W40_GRID = [0.1, 0.2, 0.3]
WB_GRID = [0.0, 0.1, 0.2]
WT_GRID = [0.0, 0.05, 0.1]


def perf_row(name, s, **extra):
    p = perf(s)
    return dict(方案=name, **{f"净_{k}": v for k, v in p.items()},
                净夏普2016起=perf(s.loc["2016-01-01":])["sharpe"],
                净夏普2021起=perf(s.loc["2021-01-01":])["sharpe"], **extra)


def mix_weights(assets: dict[str, pd.Series], weights: dict[str, float]) -> pd.Series:
    idx = None
    for s in assets.values():
        idx = s.index if idx is None else idx.intersection(s.index)
    out = pd.Series(0.0, index=idx)
    for k, w in weights.items():
        if w != 0.0:
            out = out + w * assets[k].reindex(idx)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"u{args.univ}"
    c10 = COST
    ov_args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)

    print("[1/5] 读已保存序列 + sanity ...", flush=True)
    fo = pd.read_csv(RESULTS / f"flagship_opt_series_{tag}.csv",
                     index_col=0, parse_dates=True)
    coreA4 = fo["sig_A4信号逆波动36月"].dropna()
    sleeve10 = fo["sleeve10"].dropna()
    del fo; gc.collect()
    fr = pd.read_csv(RESULTS / f"flagship_revisit_series_{tag}.csv",
                     index_col=0, parse_dates=True)
    legL1 = fr["leg_L1低波对冲BAB"].dropna()
    legL3 = fr["leg_L3wq40学习定向"].dropna()
    del fr; gc.collect()
    sota = static_blend(static_blend(coreA4, sleeve10, 0.3), legL3, 0.2)
    sota_sh = perf(sota)["sharpe"]
    _sas = pd.read_csv(RESULTS / f"sota_additions_stats_{tag}.csv", index_col=0)
    print(f"    [sanity] SOTA={sota_sh:.4f}(sota_additions {_sas.loc['SOTA基线(56/24/20)','净_sharpe']:.4f}) {len(sota)}月", flush=True)
    assert abs(sota_sh - _sas.loc["SOTA基线(56/24/20)", "净_sharpe"]) < 0.002

    print("[2/5] 重建 B2 核心 + 新腿序列（保存复用）...", flush=True)
    d = prepare(None, None, top_univ=args.univ)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active],
                   d.dollarvol[active], d.ff, d.rebal, d.univ[active])
    fwd = forward_returns(d)
    px = load_crsp(columns=["permno", "date", "adjopen", "adjclose"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    cl = px.pivot(index="date", columns="permno", values="adjclose").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    cl = cl.reindex(index=d.close.index, columns=d.close.columns)
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, cl), d.univ)
    del op, cl; gc.collect()
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    legs_new = {}
    for nm in ["high52w", "wq_alpha12"]:
        r = evaluate(ES3[nm] * g3[nm].where(d.univ), d, fwd, nm)
        legs_new[nm] = r["net_series"]
        del r; gc.collect()
    del g3; gc.collect()
    g4 = all_chars_alpha4(d)
    for nm in ["quiet_mom", "pv_diverge"]:
        r = evaluate(ES4[nm] * g4[nm].where(d.univ), d, fwd, nm)
        legs_new[nm] = r["net_series"]
        del r; gc.collect()
    del g4; gc.collect()
    g2 = all_chars_alpha2(d)
    r = evaluate(g2["seas_mom_hs"].where(d.univ), d, fwd, "seas_mom_hs")
    legs_new["seas_mom_hs"] = r["net_series"]
    del g2, r; gc.collect()
    _, ls_m, _ = build_ls(d, zm)
    _, ls_i, _ = build_ls(d, zi)
    _, ls_h, _ = build_ls(d, zh52)
    w3 = iv3_weights({"m": ls_m, "i": ls_i, "h": ls_h}, 36, 0.6)
    comp = zm.mul(w3["m"], axis=0) + zi.fillna(0.0).mul(w3["i"], axis=0) \
        + zh52.fillna(0.0).mul(w3["h"], axis=0)
    coreB2 = core_net(d, comp, ov_args, c10)
    b2_sh = perf(coreB2)["sharpe"]
    print(f"    [sanity] B2核心={b2_sh:.4f}(sota_additions {_sas.loc['核心:B2三信号IV(mom/intra/high52w)','净_sharpe']:.4f})", flush=True)
    assert abs(b2_sh - _sas.loc["核心:B2三信号IV(mom/intra/high52w)", "净_sharpe"]) < 0.002
    del zm, zi, zh52, ls_m, ls_i, ls_h, w3, comp, d, fwd; gc.collect()
    pd.DataFrame({"coreB2": coreB2, **{f"leg_{k}": v for k, v in legs_new.items()}}).to_csv(
        RESULTS / f"sota_optimize2_legs_{tag}.csv", index_label="date")

    print("[3/5] W1 小盘×wq40 二维网格（双核心，同窗描述性）...", flush=True)
    idx = sota.index                       # 2010+ 190 月统一窗
    assets = {"coreA4": coreA4.reindex(idx), "coreB2": coreB2.reindex(idx),
              "sleeve": sleeve10.reindex(idx), "wq40": legL3.reindex(idx),
              "BAB": legL1.reindex(idx), "seas": legs_new["seas_mom_hs"].reindex(idx)}
    rows, store = [], {"SOTA基线(A4/24/20)": sota}
    rows.append(perf_row("SOTA基线(A4/24/20)", sota, 类型="基线", n月=len(idx)))
    w1_best = {}
    for ck in ["coreA4", "coreB2"]:
        for ws in WS_GRID:
            for w40 in W40_GRID:
                wc = 1.0 - ws - w40
                if wc < 0.3:               # 核心下限先验（防核心被挤掉）
                    continue
                nm = f"W1 {ck} ws={ws:.2f} w40={w40:.1f}"
                comb = mix_weights(assets, {ck: wc, "sleeve": ws, "wq40": w40})
                d_sh = perf(comb)["sharpe"] - sota_sh
                rows.append(perf_row(nm, comb, 类型="静态描述性(同窗)",
                                     ΔvsSOTA=d_sh, n月=len(idx)))
                store[nm] = comb
        # 条件式采纳判定：ws=0.30 vs 0.20（w40=0.2）
        c20 = mix_weights(assets, {ck: 0.6, "sleeve": 0.20, "wq40": 0.2})
        c30 = mix_weights(assets, {ck: 0.5, "sleeve": 0.30, "wq40": 0.2})
        d3020 = perf(c30)["sharpe"] - perf(c20)["sharpe"]
        w1_best[ck] = d3020
        rows.append(perf_row(f"W1判定 {ck} 30%vs20%", c30, 类型="条件采纳判定",
                             Δ30vs20=d3020, 同窗20pct夏普=perf(c20)["sharpe"]))
        print(f"    {ck}: 30%={perf(c30)['sharpe']:.4f} vs 20%={perf(c20)['sharpe']:.4f} "
              f"Δ{d3020:+.4f} → {'采纳30%' if d3020 > 0 else '维持20%'}", flush=True)

    print("[4/5] W2 多腿联合网格（BAB×seas，双核心）...", flush=True)
    for ck in ["coreA4", "coreB2"]:
        ws_use = 0.30 if w1_best[ck] > 0 else 0.24
        for wb in WB_GRID:
            for wt in WT_GRID:
                if wb == 0 and wt == 0:
                    continue
                w40 = 0.2
                wc = 1.0 - ws_use - w40 - wb - wt
                if wc < 0.3:
                    continue
                nm = f"W2 {ck} BAB={wb:.1f} seas={wt:.2f} (ws={ws_use:.2f})"
                comb = mix_weights(assets, {ck: wc, "sleeve": ws_use, "wq40": w40,
                                            "BAB": wb, "seas": wt})
                rows.append(perf_row(nm, comb, 类型="静态描述性(多腿)",
                                     ΔvsSOTA=perf(comb)["sharpe"] - sota_sh, n月=len(idx)))
                store[nm] = comb
        print(f"    {ck} W2 完成（ws={ws_use:.2f}）", flush=True)

    print("[5/5] 汇总 + 图 + CSV ...", flush=True)
    stats = pd.DataFrame(rows).set_index("方案")
    print(zh(stats[["类型", "净_sharpe", "ΔvsSOTA", "净_mdd", "净夏普2016起",
                    "净夏普2021起"]]).round(3).to_string(), flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    top = stats[stats["类型"].str.startswith("静态")].sort_values("净_sharpe", ascending=False)
    plot_nms = ["SOTA基线(A4/24/20)"] + list(top.index[:4])
    colors = ["tab:red", "tab:green", "tab:blue", "tab:orange", "tab:purple"]
    for nm, color in zip(dict.fromkeys(plot_nms), colors):
        s = store[nm].dropna()
        c = (1 + s).cumprod()
        ax[0].plot(c.index, c.values, label=nm, color=color, lw=1.0)
        ax[1].plot(c.index, (c / c.cummax().clip(lower=1.0) - 1).values, label=nm, color=color, lw=1.0)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=7)
    ax[0].set_title("batch-8 选项族 累计净值（@10bp，2010+ 同窗，log）")
    ax[1].legend(fontsize=7); ax[1].set_title("回撤对比")
    fig.tight_layout()
    fig.savefig(RESULTS / f"sota_optimize2_{tag}.png", dpi=110)
    plt.close(fig)
    stats.to_csv(RESULTS / f"sota_optimize2_stats_{tag}.csv")
    out = pd.DataFrame(store); out.index.name = "date"
    out.to_csv(RESULTS / f"sota_optimize2_series_{tag}.csv")
    meta = pd.Series({
        "sanity_SOTA": sota_sh, "sanity_B2核心": b2_sh, "同窗月数": len(idx),
        "A4_30vs20Δ": w1_best["coreA4"], "B2_30vs20Δ": w1_best["coreB2"],
        "A4_30pct采纳": "是" if w1_best["coreA4"] > 0 else "否",
        "B2_30pct采纳": "是" if w1_best["coreB2"] > 0 else "否",
    }, name="value")
    meta.to_csv(RESULTS / f"sota_optimize2_meta_{tag}.csv")
    print(f"已存 {RESULTS}: sota_optimize2_stats/series/meta/legs_{tag}.csv + png", flush=True)
    del stats, out, store, assets, rows
    gc.collect()


if __name__ == "__main__":
    main()
