"""batch-8 信号层多因子核心 + alpha 搜寻（负责人 2026-11-18「多因子放入策略 + 努力寻找
alpha + 多路并行」，任务 #102）。

新核心变体（全部滚动 OOS：IV 权重 shift(1) 只用 ≤t−1；信号 PIT；先验定向）：
  D1 四信号 ERC（mom/intra/high52w/quiet）——B2 加安静动量（batch-4 族内精炼）。
  D2 五信号 ERC（+pv_diverge）——高换手量价因子进核心：复合后换手由核心整体决定，
     检验「单飞被成本杀」的因子能否在复合核心里存活（新角度）。
  D3 四信号 ERC（mom/intra/high52w/wq_alpha12）——同上，赛事公式进核心。
  D4 FIP 条件化动量 A4 式两信号：**alpha 搜寻新构造**——Da-Gur-Warachka(2014)
     信息离散度 ID 条件器（batch-4 确认高−低 ID spread NW-t −3.05 显著）首次应用于核心：
     zm_fip = zm·(1−0.5·rank01(ID))（先验 λ=0.5：离散信息型动量降权，连续信息型保留）。
  D5 FIP 条件化 B2 式三信号（mom_fip/intra/high52w）。
  新腿 V1 成交量条件反转（自有构造，条件化语法）：过去 1 月高成交量日累计收益 −
     低成交量日累计收益，先验 −1（高量日过度反应→反转）；日量 > 当日截面中位为高量日。

各核心按 SOTA 结构拼腿（w_s∈{0.24,0.30}、w_40=0.2），2010+ 同窗 Δ vs SOTA 1.7859。
sanity：SOTA 重建 1.7859。结果 -> results/sota_signals2_*。
用法：PYTHONIOENCODING=utf-8 py sota_signals2.py [--univ 3000]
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
from momentum_targetvol import build_ls, perf
from portfolio_multifactor import zscore_frame
from portfolio_multifactor_strategy import build_intra_mom, core_net
from sota_additions import iv3_weights, static_blend
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
FIP_LAMBDA = 0.5          # 先验：ID rank 降权系数（单值，非网格）


def perf_row(name, s, **extra):
    p = perf(s)
    return dict(方案=name, **{f"净_{k}": v for k, v in p.items()},
                净夏普2016起=perf(s.loc["2016-01-01":])["sharpe"],
                净夏普2021起=perf(s.loc["2021-01-01":])["sharpe"], **extra)


def iv_composite(zmap: dict, ls_dict: dict, win: int = 36, cap: float = 0.6):
    w = iv3_weights(ls_dict, win, cap)
    keys = list(zmap.keys())
    comp = zmap[keys[0]].mul(w[keys[0]], axis=0)     # 首信号（mom）NaN 保留→剔股
    for k in keys[1:]:
        comp = comp + zmap[k].fillna(0.0).mul(w[k], axis=0)
    return comp, w


def vol_cond_reversal(d, vol: pd.DataFrame) -> pd.DataFrame:
    """V1 成交量条件反转：formation (t_{j-1}, t_j] 日，高量日（量>当日截面中位）
    累计收益 − 低量日累计收益，先验 −1（高量过度反应→反转）。严格 ≤t。"""
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    rv, vv = d.ret.values, vol.values
    out = np.full((len(d.rebal), rv.shape[1]), np.nan)
    for j in range(1, len(d.rebal)):
        a, b = rpos[j - 1] + 1, rpos[j] + 1
        if b - a < 10:
            continue
        rsl, vsl = rv[a:b], vv[a:b]
        with np.errstate(invalid="ignore"):
            med = np.nanmedian(vsl, axis=1, keepdims=True)
        high = vsl > med
        rh = np.where(high, rsl, np.nan)
        rl = np.where(~high & np.isfinite(vsl), rsl, np.nan)
        ch, cl = np.nanprod(1 + rh, axis=0) - 1, np.nanprod(1 + rl, axis=0) - 1
        nh, nl = np.isfinite(rh).sum(0), np.isfinite(rl).sum(0)
        raw = np.where((nh >= 5) & (nl >= 5), ch - cl, np.nan)
        out[j] = np.where(d.univ.iloc[j].values, -raw, np.nan)   # 先验 −1  baked
    return pd.DataFrame(out, index=d.rebal, columns=d.close.columns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"u{args.univ}"
    c10 = COST
    ov_args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)

    print("[1/4] 读已保存序列 + sanity ...", flush=True)
    fo = pd.read_csv(RESULTS / f"flagship_opt_series_{tag}.csv",
                     index_col=0, parse_dates=True)
    coreA4 = fo["sig_A4信号逆波动36月"].dropna()
    sleeve10 = fo["sleeve10"].dropna()
    del fo; gc.collect()
    fr = pd.read_csv(RESULTS / f"flagship_revisit_series_{tag}.csv",
                     index_col=0, parse_dates=True)
    legL3 = fr["leg_L3wq40学习定向"].dropna()
    del fr; gc.collect()
    sota = static_blend(static_blend(coreA4, sleeve10, 0.3), legL3, 0.2)
    sota_sh = perf(sota)["sharpe"]
    idx = sota.index
    _sas = pd.read_csv(RESULTS / f"sota_additions_stats_{tag}.csv", index_col=0)
    print(f"    [sanity] SOTA={sota_sh:.4f}(sota_additions {_sas.loc['SOTA基线(56/24/20)','净_sharpe']:.4f}) {len(idx)}月", flush=True)
    assert abs(sota_sh - _sas.loc["SOTA基线(56/24/20)", "净_sharpe"]) < 0.002

    print("[2/4] z 帧 + FIP 条件化 + V1 新构造 ...", flush=True)
    d = prepare(None, None, top_univ=args.univ)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active],
                   d.dollarvol[active], d.ff, d.rebal, d.univ[active])
    fwd = forward_returns(d)
    px = load_crsp(columns=["permno", "date", "adjopen", "adjclose", "vol"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    cl = px.pivot(index="date", columns="permno", values="adjclose").sort_index()
    vol = px.pivot(index="date", columns="permno", values="vol").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    cl = cl.reindex(index=d.close.index, columns=d.close.columns)
    vol = vol.reindex(index=d.close.index, columns=d.close.columns)
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, cl), d.univ)
    del op, cl; gc.collect()
    vcrev = vol_cond_reversal(d, vol)
    del vol; gc.collect()
    r_v = evaluate(vcrev, d, fwd, "V1成交量条件反转")
    leg_v = r_v["net_series"]
    v_to = r_v["turnover"]
    print(f"    V1 成交量条件反转 standalone 净夏普={perf(leg_v)['sharpe']:.4f} "
          f"换手={v_to:.3f}", flush=True)
    del vcrev, r_v; gc.collect()
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    zw12 = zscore_frame(ES3["wq_alpha12"] * g3["wq_alpha12"].where(d.univ), d.univ)
    del g3; gc.collect()
    g4 = all_chars_alpha4(d)
    zq = zscore_frame(ES4["quiet_mom"] * g4["quiet_mom"].where(d.univ), d.univ)
    zpv = zscore_frame(ES4["pv_diverge"] * g4["pv_diverge"].where(d.univ), d.univ)
    fip_rank = g4["fip_id"].where(d.univ).rank(axis=1, pct=True).fillna(0.5)
    zm_fip = zm * (1.0 - FIP_LAMBDA * fip_rank)
    del g4, fip_rank; gc.collect()
    _, ls_m, _ = build_ls(d, zm)
    _, ls_i, _ = build_ls(d, zi)
    _, ls_h, _ = build_ls(d, zh52)
    _, ls_q, _ = build_ls(d, zq)
    _, ls_pv, _ = build_ls(d, zpv)
    _, ls_w12, _ = build_ls(d, zw12)
    _, ls_mf, _ = build_ls(d, zm_fip)

    print("[3/4] D1–D5 新核心 + SOTA 结构拼腿（同窗 Δ）...", flush=True)
    rows = [perf_row("SOTA基线(A4/24/20)", sota, 类型="基线", n月=len(idx)),
            perf_row("腿:V1成交量条件反转", leg_v, 类型="新构造alpha腿",
                     换手=v_to)]
    cores = {}
    comp, w = iv_composite({"m": zm, "i": zi, "h": zh52, "q": zq},
                           {"m": ls_m, "i": ls_i, "h": ls_h, "q": ls_q})
    cores["D1四信号ERC(m/i/52w/quiet)"] = core_net(d, comp, ov_args, c10)
    del comp; gc.collect()
    comp, w = iv_composite({"m": zm, "i": zi, "h": zh52, "q": zq, "p": zpv},
                           {"m": ls_m, "i": ls_i, "h": ls_h, "q": ls_q, "p": ls_pv})
    cores["D2五信号ERC(+量价背离)"] = core_net(d, comp, ov_args, c10)
    del comp; gc.collect()
    comp, w = iv_composite({"m": zm, "i": zi, "h": zh52, "w": zw12},
                           {"m": ls_m, "i": ls_i, "h": ls_h, "w": ls_w12})
    cores["D3四信号ERC(m/i/52w/wq12)"] = core_net(d, comp, ov_args, c10)
    del comp; gc.collect()
    # D4：A4 式两信号（wm clip 0.2/0.8 与 flagship_optimize 同口径），mom 换 FIP 条件化
    sm = ls_mf.rolling(36, min_periods=24).std().shift(1)
    si = ls_i.rolling(36, min_periods=24).std().shift(1)
    wm_f = (si / (sm + si)).clip(0.2, 0.8)
    comp = zm_fip.mul(wm_f, axis=0) + zi.fillna(0.0).mul(1 - wm_f, axis=0)
    cores["D4 FIP条件动量A4式"] = core_net(d, comp, ov_args, c10)
    del comp, sm, si, wm_f; gc.collect()
    comp, w = iv_composite({"m": zm_fip, "i": zi, "h": zh52},
                           {"m": ls_mf, "i": ls_i, "h": ls_h})
    cores["D5 FIP条件B2式三信号"] = core_net(d, comp, ov_args, c10)
    del comp; gc.collect()
    store = {"SOTA基线": sota, "leg_V1": leg_v}
    best = (None, -np.inf)
    for nm, cx in cores.items():
        rows.append(perf_row(f"核心:{nm}", cx, 类型="滚动OOS"))
        store[f"core_{nm}"] = cx
        print(f"    {nm} 核心净夏普={perf(cx)['sharpe']:.4f}", flush=True)
        for ws in (0.24, 0.30):
            mix = static_blend(static_blend(cx, sleeve10, ws / (1 - 0.2)), legL3, 0.2)
            mix = mix.reindex(idx)
            d_sh = perf(mix)["sharpe"] - sota_sh
            mnm = f"拼腿 {nm} ws={ws:.2f}"
            rows.append(perf_row(mnm, mix, 类型="滚动OOS拼腿", ΔvsSOTA=d_sh, n月=len(idx)))
            store[mnm] = mix
            if d_sh > best[1]:
                best = (mnm, d_sh)
            print(f"      ws={ws:.2f}: {perf(mix)['sharpe']:.4f} Δ{d_sh:+.4f}", flush=True)

    print("[4/4] 汇总 + 图 + CSV ...", flush=True)
    stats = pd.DataFrame(rows).set_index("方案")
    print(zh(stats[["类型", "净_sharpe", "ΔvsSOTA", "净_mdd", "净夏普2016起",
                    "净夏普2021起"]]).round(3).to_string(), flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    top = stats[stats["类型"] == "滚动OOS拼腿"].sort_values("净_sharpe", ascending=False)
    plot_nms = ["SOTA基线"] + list(top.index[:4])
    colors = ["tab:red", "tab:green", "tab:blue", "tab:orange", "tab:purple"]
    for nm, color in zip(dict.fromkeys(plot_nms), colors):
        s = store[nm].dropna()
        c = (1 + s).cumprod()
        ax[0].plot(c.index, c.values, label=nm, color=color, lw=1.0)
        ax[1].plot(c.index, (c / c.cummax().clip(lower=1.0) - 1).values, label=nm, color=color, lw=1.0)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=7)
    ax[0].set_title("batch-8 信号层新核心 累计净值（@10bp，2010+ 同窗，log）")
    ax[1].legend(fontsize=7); ax[1].set_title("回撤对比")
    fig.tight_layout()
    fig.savefig(RESULTS / f"sota_signals2_{tag}.png", dpi=110)
    plt.close(fig)
    stats.to_csv(RESULTS / f"sota_signals2_stats_{tag}.csv")
    out = pd.DataFrame(store); out.index.name = "date"
    out.to_csv(RESULTS / f"sota_signals2_series_{tag}.csv")
    meta = pd.Series({
        "sanity_SOTA": sota_sh, "同窗月数": len(idx),
        "最佳方案": best[0] or "无", "最佳Δ": best[1],
        "FIP_lambda先验": FIP_LAMBDA,
        "V1净夏普": perf(leg_v)["sharpe"],
    }, name="value")
    meta.to_csv(RESULTS / f"sota_signals2_meta_{tag}.csv")
    print(f"已存 {RESULTS}: sota_signals2_stats/series/meta_{tag}.csv + png", flush=True)
    del stats, out, store, cores, rows, zm, zi, zh52, zw12, zq, zpv, zm_fip
    del ls_m, ls_i, ls_h, ls_q, ls_pv, ls_w12, ls_mf, d, fwd, coreA4, sleeve10, legL3, sota, leg_v
    gc.collect()


if __name__ == "__main__":
    main()
