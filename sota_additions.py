"""近年强因子并入 SOTA 策略检验（负责人 2026-11-18 晨指令，任务 #99，batch-7）。

背景：负责人拍板⑩-a——A4 逆波动核心权重确为最佳诚实改进→采纳；保留稍差方案作备选；
「近年表现较好的因子能否加入目前 SOTA？日频策略 5/10 年窗口已经不小」；纸面交易免了。

SOTA 基线（batch-6 新领先候选，读已保存序列重建，不重算）：
  SOTA = 0.8·(0.7·A4核心 + 0.3·隔夜小盘腿) + 0.2·wq40学习定向腿
       = A4核心56% + 隔夜小盘24% + wq40腿20%（2010+ 同窗 190 月，净夏普 1.7859）。

两层检验（全部 2010+ 同窗对齐、净@单边10bp、先验定向、无前视）：
  A 资本层拼腿：SOTA + wx·腿X，wx∈{0.1,0.2}（静态先验网格，标注描述性）。
    腿清单＝batch-6 已存腿（L1低波BAB/ L2净发行/ L4SUE小盘）+ 近年★新腿：
    high52w(+1)/wq_alpha12(+1)/quiet_mom(+1)/pv_diverge(−1)/seas_mom_hs(+1)。
    低波族 idio_vol/range_vol 与 L1 相关 0.92~0.98＝同一 BAB 押注，不重复建腿（L1 代表）。
    rd_q 方向错+65%零＝数据质量缺陷非窗口问题，不入；fip_id 是条件器非独立腿（batch-4）。
    每腿报：与 SOTA 相关、同窗 Δ、2016+/2021+ 子时段、@15bp 部分敏感性（新腿）。
  B 信号层扩核心：A4 两信号逆波动 → 三信号逆波动（mom/intra/quiet 或 mom/intra/high52w，
    w_i ∝ 1/σ_i 滚动36月 shift(1)，单信号帽0.6，热身期等权1/3先验）+ A4+0.1安静tilt。
    各新核心按 SOTA 同结构（56/24/20）拼腿，同窗 Δ vs SOTA。
  C 保留备选（负责人「保留稍差方案」）：固定0.5/0.5（C1）核心、A2滚动择优36月核心
    按同结构拼腿，作采纳 A4 之外的文档化备选（非事后择优）。

sanity：SOTA 重建须复现 1.7859；A4 核心复现 1.2808；wm_iv 读已保存列逐字复用。
内存卫生：g3/g4/alpha2 面板提取信号后即 del+gc；op/cl 日频面板用完即释放。
结果（派生聚合，无原始授权数据）-> results/sota_additions_*。中文标签。
用法：PYTHONIOENCODING=utf-8 py sota_additions.py [--univ 3000]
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
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4, EXPECT_SIGN as ES4
from characteristics_alpha2 import all_chars_alpha2
from momentum_targetvol import build_ls, perf
from portfolio_multifactor import zscore_frame
from portfolio_multifactor_strategy import build_intra_mom, core_net
from flagship_optimize import dyn_composite
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
COST_REF = 0.0015
WX_GRID = [0.1, 0.2]
IV_WIN = 36
IV_CAP3 = 0.6                      # 三信号单权重帽（先验）
SQRT12 = np.sqrt(12.0)


def perf_row(name, s, **extra):
    p = perf(s)
    return dict(方案=name, **{f"净_{k}": v for k, v in p.items()},
                净夏普2016起=perf(s.loc["2016-01-01":])["sharpe"],
                净夏普2021起=perf(s.loc["2021-01-01":])["sharpe"], **extra)


def static_blend(base: pd.Series, leg: pd.Series, wx: float) -> pd.Series:
    idx = base.index.intersection(leg.index)
    return (1.0 - wx) * base.reindex(idx) + wx * leg.reindex(idx)


def iv3_weights(ls_dict: dict[str, pd.Series], win: int, cap: float) -> pd.DataFrame:
    """三信号逆波动权重 w_i ∝ 1/σ_i（滚动 win 月 shift(1)），帽 cap 迭代归一；
    热身期（全 NaN）→等权 1/3 先验。与 A4 两资产 ERC 同机制的三资产推广。"""
    ls = pd.DataFrame(ls_dict)
    sd = ls.rolling(win, min_periods=24).std().shift(1)
    inv = 1.0 / sd
    w = inv.div(inv.sum(axis=1), axis=0)
    for _ in range(3):
        over = w > cap
        if not over.any().any():
            break
        w = w.clip(upper=cap)
        w = w.div(w.sum(axis=1), axis=0)
    # 热身/部分缺失（审计 P1-F 修复）：缺失腿权重=0，可得腿已归一（行和=1）；
    # 仅全行 NaN（无任何信号 σ）才回退等权 1/3 先验。旧版逐单元格 fillna(1/3)
    # 使部分缺失月行和=1.333/1.667，人为抬高缺失腿相对权重。
    all_nan = w.isna().all(axis=1)
    w = w.fillna(0.0)
    s = w.sum(axis=1)
    w = w.div(s.where(s > 0), axis=0)
    w[all_nan] = 1.0 / len(ls_dict)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"u{args.univ}"
    c10 = COST
    ov_args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)

    print("[1/6] 读已保存序列重建 SOTA + sanity ...", flush=True)
    fo = pd.read_csv(RESULTS / f"flagship_opt_series_{tag}.csv",
                     index_col=0, parse_dates=True)
    coreA4 = fo["sig_A4信号逆波动36月"].dropna()
    coreC1 = fo["core10"].dropna()
    coreA2 = fo["sig_A2滚动择优36月"].dropna()
    sleeve10 = fo["sleeve10"].dropna()
    wm_iv = fo["wm_iv"]
    del fo; gc.collect()
    fr = pd.read_csv(RESULTS / f"flagship_revisit_series_{tag}.csv",
                     index_col=0, parse_dates=True)
    legL1 = fr["leg_L1低波对冲BAB"].dropna()
    legL2 = fr["leg_L2净发行"].dropna()
    legL3 = fr["leg_L3wq40学习定向"].dropna()
    legL4 = fr["leg_L4SUE小盘"].dropna()
    del fr; gc.collect()
    a4_30 = static_blend(coreA4, sleeve10, 0.3)
    sota = static_blend(a4_30, legL3, 0.2)          # 56/24/20，2010+ 同窗
    sota_sh = perf(sota)["sharpe"]
    a4_sh = perf(coreA4)["sharpe"]
    # 锚点改读同批重跑的上游 CSV（审计 P1-I：不硬编码旧口径数字）。
    # SOTA(56/24/20) 基线由本脚本定义（单一事实来源），下游 sota_optimize2/signals2/b2_check
    # 读本脚本 stats 的「SOTA基线(56/24/20)」行做跨脚本对齐。
    _fos = pd.read_csv(RESULTS / f"flagship_opt_signal_{tag}.csv", index_col=0)
    print(f"    [sanity] SOTA={sota_sh:.4f} {len(sota)}月 "
          f"A4核心={a4_sh:.4f}(flagship_opt {_fos.loc['A4信号逆波动36月','净_sharpe']:.4f})", flush=True)
    assert abs(a4_sh - _fos.loc["A4信号逆波动36月", "净_sharpe"]) < 0.002, "sanity 失败：A4 核心不对齐"
    assert len(sota) >= 150 and sota_sh > a4_sh, "sanity 失败：SOTA 结构异常"
    rows, series_store = [], {"SOTA基线(56/24/20)": sota}
    rows.append(perf_row("SOTA基线(56/24/20)", sota, 类型="基线(已采纳A4核心)",
                         n月=len(sota)))

    print("[2/6] 准备数据 + 裁活跃列 ...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active],
                   d.dollarvol[active], d.ff, d.rebal, d.univ[active])
    fwd = forward_returns(d)
    print(f"    {len(d.rebal)} 月, top{args.univ}; 活跃列 {len(active)}", flush=True)

    print("[3/6] 近年★新资本腿（先验定向）+ 保留 z 帧供信号层 ...", flush=True)
    new_legs, leg_ls_to = {}, {}
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    for nm in ["high52w", "wq_alpha12"]:
        sig = ES3[nm] * g3[nm].where(d.univ)
        r = evaluate(sig, d, fwd, nm)
        new_legs[nm] = r["net_series"]
        leg_ls_to[nm] = (r["ls_series"], r["turnover"])
        rows.append(perf_row(f"腿:{nm}", r["net_series"], 类型="近年★新腿",
                             换手=r["turnover"]))
        print(f"    {nm} 净夏普={perf(r['net_series'])['sharpe']:.4f} "
              f"换手={r['turnover']:.3f}", flush=True)
        del sig, r; gc.collect()
    del g3; gc.collect()
    g4 = all_chars_alpha4(d)
    zq = zscore_frame(ES4["quiet_mom"] * g4["quiet_mom"].where(d.univ), d.univ)
    for nm in ["quiet_mom", "pv_diverge"]:
        sig = ES4[nm] * g4[nm].where(d.univ)
        r = evaluate(sig, d, fwd, nm)
        new_legs[nm] = r["net_series"]
        leg_ls_to[nm] = (r["ls_series"], r["turnover"])
        rows.append(perf_row(f"腿:{nm}", r["net_series"], 类型="近年★新腿",
                             换手=r["turnover"]))
        print(f"    {nm} 净夏普={perf(r['net_series'])['sharpe']:.4f} "
              f"换手={r['turnover']:.3f}", flush=True)
        del sig, r; gc.collect()
    del g4; gc.collect()
    g2 = all_chars_alpha2(d)
    sig = g2["seas_mom_hs"].where(d.univ)           # 先验 +1（factor_alpha2 同）
    r = evaluate(sig, d, fwd, "seas_mom_hs")
    new_legs["seas_mom_hs"] = r["net_series"]
    leg_ls_to["seas_mom_hs"] = (r["ls_series"], r["turnover"])
    rows.append(perf_row("腿:seas_mom_hs", r["net_series"], 类型="近年★新腿(修正同月)",
                         换手=r["turnover"]))
    print(f"    seas_mom_hs 净夏普={perf(r['net_series'])['sharpe']:.4f} "
          f"换手={r['turnover']:.3f}", flush=True)
    del g2, sig, r; gc.collect()

    print("[4/6] A 资本层拼腿：SOTA + wx·腿（同窗 Δ，描述性静态网格）...", flush=True)
    all_legs = {"L1低波BAB(风险溢价)": legL1, "L2净发行": legL2, "L4SUE小盘": legL4,
                **{f"N{k}": v for k, v in new_legs.items()}}
    best_cap = (None, -np.inf)
    for lname, leg in all_legs.items():
        corr_sota = float(sota.reindex(leg.index).corr(leg))
        for wx in WX_GRID:
            comb = static_blend(sota, leg, wx)
            valid = comb.dropna().index
            base_same = perf(sota.reindex(valid))["sharpe"]
            d_sh = perf(comb)["sharpe"] - base_same
            nm = f"A拼腿 {lname} wx={wx:.1f}"
            extra = dict(类型="静态描述性(同窗2010+)", 腿相关=corr_sota,
                         同窗base夏普=base_same, ΔvsSOTA=d_sh, n月=len(valid))
            if lname.startswith("N") and wx == 0.2:   # 新腿 @15bp 部分敏感性
                ls, to = leg_ls_to[lname[1:]]
                net15 = ls - 2 * COST_REF * to
                comb15 = static_blend(sota, net15, wx)
                extra["mix15bp部分"] = perf(comb15)["sharpe"]
            rows.append(perf_row(nm, comb, **extra))
            series_store[nm] = comb
            if d_sh > best_cap[1]:
                best_cap = (nm, d_sh)
        print(f"    {lname}: corr(SOTA)={corr_sota:+.3f} | "
              + " ".join(f"wx={wx:.1f}→Δ{perf(static_blend(sota, leg, wx))['sharpe'] - perf(sota.reindex(static_blend(sota, leg, wx).dropna().index))['sharpe']:+.4f}"
                         for wx in WX_GRID), flush=True)

    print("[5/6] B 信号层扩核心（三信号逆波动/tilt）+ C 保留备选 ...", flush=True)
    px = load_crsp(columns=["permno", "date", "adjopen", "adjclose"],
                   start=args.start, end=args.end, float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    cl = px.pivot(index="date", columns="permno", values="adjclose").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    cl = cl.reindex(index=d.close.index, columns=d.close.columns)
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, cl), d.univ)
    del op, cl; gc.collect()
    _, ls_m, _ = build_ls(d, zm)
    _, ls_i, _ = build_ls(d, zi)
    _, ls_q, _ = build_ls(d, zq)
    _, ls_h, _ = build_ls(d, zh52)
    # sanity：用已存 wm_iv 重建 A4 核心须逐位对齐
    coreA4_re = core_net(d, dyn_composite(zm, zi, wm_iv), ov_args, c10)
    re_sh = perf(coreA4_re)["sharpe"]
    print(f"    [sanity] A4 重建={re_sh:.4f}(1.2808)", flush=True)
    assert abs(re_sh - a4_sh) < 0.002, "sanity 失败：A4 重建不对齐"
    del coreA4_re; gc.collect()
    sig_cores = {}
    for nm, ls_d in [("B1三信号IV(mom/intra/quiet)", {"m": ls_m, "i": ls_i, "q": ls_q}),
                     ("B2三信号IV(mom/intra/high52w)", {"m": ls_m, "i": ls_i, "h": ls_h})]:
        w = iv3_weights(ls_d, IV_WIN, IV_CAP3)
        zmap = {"m": zm, "i": zi, "q": zq, "h": zh52}
        comp = zmap["m"].mul(w["m"], axis=0)
        for k in w.columns[1:]:
            comp = comp + zmap[k].fillna(0.0).mul(w[k], axis=0)
        net = core_net(d, comp, ov_args, c10)
        sig_cores[nm] = net
        rows.append(perf_row(f"核心:{nm}", net, 类型="滚动OOS(三信号ERC)",
                             **{f"平均w_{k}": float(w[k].mean()) for k in w.columns}))
        print(f"    {nm} 核心净夏普={perf(net)['sharpe']:.4f} "
              + " ".join(f"w_{k}={w[k].mean():.3f}" for k in w.columns), flush=True)
        del comp, net, w; gc.collect()
    comp = 0.9 * dyn_composite(zm, zi, wm_iv) + 0.1 * zq.fillna(0.0)
    net = core_net(d, comp, ov_args, c10)
    sig_cores["B3 A4+0.1安静tilt"] = net
    rows.append(perf_row("核心:B3 A4+0.1安静tilt", net, 类型="先验tilt(0.1)"))
    print(f"    B3 A4+0.1安静tilt 核心净夏普={perf(net)['sharpe']:.4f}", flush=True)
    del comp, net, ls_m, ls_i, ls_q, ls_h; gc.collect()
    # 各新核心 + 保留备选核心 → SOTA 同结构拼腿（56/24/20），同窗 Δ
    alt_cores = {**sig_cores, "C1保留:固定0.5/0.5": coreC1, "C2保留:A2滚动择优36月": coreA2}
    best_sig = (None, -np.inf)
    for nm, cx in alt_cores.items():
        mix = static_blend(static_blend(cx, sleeve10, 0.3), legL3, 0.2)
        valid = mix.dropna().index
        base_same = perf(sota.reindex(valid))["sharpe"]
        d_sh = perf(mix)["sharpe"] - base_same
        label = "滚动OOS拼腿" if nm.startswith("B") else "保留备选(非择优)"
        rows.append(perf_row(f"SOTA换核心 {nm}", mix, 类型=label,
                             同窗base夏普=base_same, ΔvsSOTA=d_sh, n月=len(valid),
                             核心同窗夏普=perf(cx.reindex(valid))["sharpe"]))
        series_store[f"SOTA换核心 {nm}"] = mix
        if nm.startswith("B") and d_sh > best_sig[1]:
            best_sig = (nm, d_sh)
        print(f"    SOTA换核心 {nm}: {perf(mix)['sharpe']:.4f} Δ{d_sh:+.4f}", flush=True)

    print("[6/6] 汇总 + 图 + CSV ...", flush=True)
    stats = pd.DataFrame(rows).set_index("方案")
    print("\n===== SOTA 并入检验汇总（净@10bp，2010+ 同窗）=====", flush=True)
    show = ["类型", "净_sharpe", "ΔvsSOTA", "净_mdd", "净夏普2016起", "净夏普2021起", "腿相关"]
    print(zh(stats[[c for c in show if c in stats.columns]]).round(3).to_string(),
          flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    plot_nms = ["SOTA基线(56/24/20)"]
    if best_cap[0]:
        plot_nms.append(best_cap[0])
    if best_sig[0]:
        plot_nms.append(f"SOTA换核心 {best_sig[0]}")
    plot_nms += ["A拼腿 L2净发行 wx=0.1", "A拼腿 L1低波BAB(风险溢价) wx=0.1"]
    colors = ["tab:red", "tab:green", "tab:blue", "tab:orange", "tab:purple"]
    for nm, color in zip(dict.fromkeys(plot_nms), colors):
        if nm in series_store:
            s = series_store[nm].dropna()
            c = (1 + s).cumprod()
            ax[0].plot(c.index, c.values, label=nm, color=color, lw=1.0)
            ax[1].plot(c.index, (c / c.cummax() - 1).values, label=nm, color=color, lw=1.0)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=8)
    ax[0].set_title("SOTA 并入候选 累计净值（@10bp，2010+ 同窗，log）")
    ax[1].legend(fontsize=8); ax[1].set_title("回撤对比")
    fig.tight_layout()
    fig.savefig(RESULTS / f"sota_additions_{tag}.png", dpi=110)
    plt.close(fig)
    stats.to_csv(RESULTS / f"sota_additions_stats_{tag}.csv")
    out = pd.DataFrame(series_store)
    out.index.name = "date"
    out.to_csv(RESULTS / f"sota_additions_series_{tag}.csv")
    meta = pd.Series({
        "sanity_SOTA": sota_sh, "sanity_A4核心": a4_sh, "SOTA月数": len(sota),
        "资本层最佳Δ方案": best_cap[0] or "无", "资本层最佳Δ": best_cap[1],
        "信号层最佳Δ方案": best_sig[0] or "无", "信号层最佳Δ": best_sig[1],
        "采纳核心": "A4逆波动36月(负责人2026-11-18⑩-a)",
        "保留备选": "固定0.5/0.5(C1) + A2滚动择优36月",
    }, name="value")
    meta.to_csv(RESULTS / f"sota_additions_meta_{tag}.csv")
    print(f"\n已存到 {RESULTS}: sota_additions_stats_{tag}.csv / _series_{tag}.csv /"
          f" _meta_{tag}.csv / _{tag}.png", flush=True)
    print("提醒：A 拼腿静态网格＝描述性（事后挑权重）；B 三信号 IV 为滚动 OOS；"
          "L1 为风险溢价倾斜（beta 渠道）非纯 alpha。采纳须负责人拍板。", flush=True)
    del stats, out, series_store, all_legs, new_legs, leg_ls_to, alt_cores, sig_cores
    del zm, zi, zq, zh52, d, fwd, coreA4, coreC1, coreA2, sleeve10, sota, a4_30
    del legL1, legL2, legL3, legL4, wm_iv
    gc.collect()


if __name__ == "__main__":
    main()