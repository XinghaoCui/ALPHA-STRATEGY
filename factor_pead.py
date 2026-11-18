"""PEAD/SUE 盈余惊喜漂移因子检验（batch-5）：是不是真正独立于动量的新可投腿？

复用已验证流水线（read-only import）：evaluate（Spearman RankIC/市值中性/十分位EW/VW/
含成本多空/换手）、nw_t(6)、subperiod_ic、industry_neutralize（as-of SIC2 照妖镜）、
gate_pass（|NW-t|>=3 + 子时段多数同号）、build_ls/realized_vol/perf（target-vol）、
zscore_frame/hedge_series（合成对冲）。新默认成本单边 10bp（COST=0.0010），另列 15bp 参照。

检验阶梯（与既有 batch 同纪律）：
  [2] 单因子四关：IC/NW-t/子时段/行业中性提纯或削弱/十分位单调/含成本净夏普/换手/覆盖。
  [3] 与动量分散度（corr）+ 简易关4（等权 50/50 定向净，粗筛）。定向翻【原始信号】
      （EXPECT_SIGN=+1，SUE 正惊喜→正漂移），绝不翻 net（翻 net 把成本变补贴虚增夏普）。
  [4] 正式关4：动量+SUE 信号级真实复合 → build_ls → target-vol(σ12%/帽1.5/126日) →
      合成对冲 → Δ净夏普 vs 纯动量同 overlay（关4 边际贡献）。
  [5] beta 渠道证伪：未缩放净 LS 对市场回归 beta/R² + 对冲贡献分解 + 对冲渠道占比
      （协方差渠道教训：大 Δ 先问选股 alpha 还是 beta/对冲伪影）。
  [6] 小盘带变体（Martineau 2021：大盘 PEAD 2000 后消失、小盘/低关注度仍存）：
      band 0-1000(大盘) / 1000-3000(小盘) standalone 净夏普/NW-t 对照。

严格无前视：SUE 用 rdq 真 PIT（见 characteristics_pead，自测通过）；信号≤t；前向 t→t+1；
σ̂≤t 过去126日；beta=rolling.shift(1)≤t−1；tot_ret 含退市；gvkey 字符串。
内存卫生：del+gc，单进程串行。结果（派生聚合，无原始授权数据）-> results/pead_*。中文标签。
用法：PYTHONIOENCODING=utf-8 py factor_pead.py [--univ 3000]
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
from factor_fundamentals import nw_t, subperiod_ic
from factor_fundamentals_ext import load_industry_map, industry_neutralize, gate_pass
from characteristics_pead import sue_chars, EXPECT_SIGN
from momentum_targetvol import build_ls, realized_vol, perf
from portfolio_multifactor import zscore_frame, hedge_series
from overnight_smallcap_leg import rank_band
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
OVERLAYS = ["未缩放", "+目标波动", "+目标波动+对冲"]
COST_GRID = [(0.0010, "10bp默认"), (0.0015, "15bp参照")]
ZH = {"sue": "盈余惊喜SUE", "mom": "动量(12-1)"}
COMPOSITES = {
    "动量": {"mom": 1.0},
    "动量+SUE": {"mom": 0.5, "sue": 0.5},
    "动量倾斜0.7+SUE": {"mom": 0.7, "sue": 0.3},
}


def _sharpe(x, ppy=12):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    sd = x.std()
    return float(x.mean() / sd * np.sqrt(ppy)) if sd > 0 else np.nan


def make_composite(zs, weights):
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

    print("[1/6] 准备数据 + SUE（rdq 真 PIT）+ 动量 + as-of 行业 ...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    fwd = forward_returns(d)
    ind = load_industry_map(d.close.columns, d.rebal)
    chars = sue_chars(d)
    chars["mom"] = raw_momentum(d)
    univ_n = int(d.univ.values.sum())
    print(f"    {len(d.rebal)} 月, top{args.univ}, 平均 {d.univ.sum(axis=1).mean():.0f} 只", flush=True)

    print("[2/6] 单因子四关 + 行业中性照妖镜 ...", flush=True)
    rows, series = [], {}
    for nm in ["sue", "mom"]:
        sig = chars[nm].where(d.univ)
        cov = float(sig.notna().values.sum() / univ_n)
        r = evaluate(sig, d, fwd, nm, cost=COST)
        series[nm] = r
        sp = subperiod_ic(r["ic_series"])
        neu = industry_neutralize(sig, ind)
        rn = evaluate(neu, d, fwd, nm + "_indneu", cost=COST)
        ic_t_nw = nw_t(r["ic_series"].values)
        icneu_nw = nw_t(rn["ic_series"].values)
        ratio = abs(icneu_nw) / max(abs(ic_t_nw), 1e-9)
        eff = ("提纯" if ratio >= 1.05 else "削弱(疑似行业押注)" if ratio <= 0.7 else "变化不大")
        rows.append(dict(
            factor=nm, months=r["n_months"], IC=r["ic"]["mean"], ICIR=r["ic"]["icir"],
            IC_t_NW=ic_t_nw, IC_neu=r["ic_neutral"]["mean"],
            IC_indneu=rn["ic"]["mean"], IC_indneu_NW=icneu_nw, 行业中性效果=eff,
            LS_ann=r["ls_ann"], LS_sharpe=r["ls_sharpe"],
            net_ann=r["net_ann"], net_sharpe=r["net_sharpe"], turnover=r["turnover"],
            coverage=cov, **sp))
        print(f"    {ZH[nm]:12s} IC={r['ic']['mean']:+.4f} NW-t={ic_t_nw:+.2f} "
              f"行业中性NW={icneu_nw:+.2f}({eff}) 净夏普@10bp={r['net_sharpe']:+.3f} "
              f"换手={r['turnover']:.3f} 覆盖={cov:.3f}", flush=True)
    summary = pd.DataFrame(rows).set_index("factor")
    deciles = pd.DataFrame({nm: series[nm]["decile_ew_ann"] for nm in ["sue", "mom"]})

    print("[3/6] 关1稳健性 + 方向 + 与动量分散度 + 简易关4 ...", flush=True)
    mom_ls = series["mom"]["ls_series"]; mom_net = series["mom"]["net_series"]
    s = EXPECT_SIGN["sue"]
    fac_ls = series["sue"]["ls_series"]; fac_net = series["sue"]["net_series"]
    cost_per = fac_ls - fac_net
    oriented_net = s * fac_ls - cost_per            # 翻 gross 照扣成本（原始换手）
    orient_netsh = _sharpe(oriented_net.values)
    common = mom_ls.index.intersection(fac_ls.index)
    corr = float(mom_ls.reindex(common).corr((s * fac_ls).reindex(common)))
    row = summary.loc["sue"]
    sp = {k: row[k] for k in ("IC_00_07", "IC_08_15", "IC_16_25")}
    ok, same, nseg = gate_pass(row["IC"], row["IC_t_NW"], sp)
    sign_ok = int(np.sign(row["IC"])) == s
    comb = 0.5 * mom_net.reindex(common) + 0.5 * oriented_net.reindex(common)
    d4 = _sharpe(comb.values) - _sharpe(mom_net.reindex(common).values)
    cand = ok and sign_ok and np.isfinite(d4) and d4 > 0
    gate = pd.DataFrame([{
        "因子": ZH["sue"], "NW-t": round(row["IC_t_NW"], 2),
        "子时段同号": f"{same}/{nseg}", "关1(|NW-t|≥3)": "过" if ok else "不过",
        "预期方向": "+1(正惊喜→正漂移)", "方向正确": "是" if sign_ok else "否",
        "行业中性效果": row["行业中性效果"], "与动量相关": round(corr, 3),
        "定向净夏普@10bp": round(orient_netsh, 3),
        "简易关4Δ": round(d4, 3), "候选★": "★" if cand else "",
    }]).set_index("因子")
    print(gate.to_string(), flush=True)
    print(f"    与动量相关={corr:+.3f}（低相关=独立信息渠道证据；高=被动量吸收）", flush=True)

    print("[4/6] 正式关4：动量+SUE 真实复合 × 3 overlay × 成本 ...", flush=True)
    zs = {"mom": zscore_frame(chars["mom"], d.univ),
          "sue": zscore_frame(s * chars["sue"], d.univ)}
    prows, series_store, base_sharpe = [], {}, {}
    beta_rows = []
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
              "+目标波动+对冲": w * to_base + dw + 0.5 * dwbeta}
        for ov in OVERLAYS:
            g = gross[ov]
            for c, lab in COST_GRID:
                net = g - 2 * c * to[ov].where(g.notna())
                ns = perf(net)
                prows.append(dict(复合=cname, overlay=ov, 成本=lab,
                                  换手=float(to[ov].dropna().mean()),
                                  **{f"净_{k}": v for k, v in ns.items()}))
                series_store[(cname, ov, lab)] = net
                if cname == "动量":
                    base_sharpe[(ov, lab)] = ns["sharpe"]
        # beta 渠道分解（用 10bp 默认净序列；成本近常数小额拖累不改 beta）
        uns = series_store[(cname, "未缩放", "10bp默认")]
        tv = series_store[(cname, "+目标波动", "10bp默认")]
        hd = series_store[(cname, "+目标波动+对冲", "10bp默认")]
        m = uns.notna() & mk.reindex(uns.index).notna()
        x = mk.reindex(uns.index)[m].values; y = uns[m].values
        X = np.column_stack([np.ones(len(x)), x])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ b
        r2 = 1.0 - resid.var() / y.var() if y.var() > 0 else np.nan
        hedge_pnl = (hd - tv).dropna()
        beta_rows.append(dict(复合=cname, 未缩放LS_beta=round(b[1], 3),
                              未缩放LS_R2=round(r2, 3),
                              对冲贡献_ann=round(hedge_pnl.mean() * 12, 4),
                              对冲贡献_corr_mk=round(hedge_pnl.corr(mk.reindex(hedge_pnl.index)), 3)))
        del comp, daily, monthly, base_to, sigma, w, mk, beta, gross, to
        gc.collect()
    stats = pd.DataFrame(prows).set_index(["复合", "overlay", "成本"])
    stats["Δ净夏普"] = [stats.loc[(c, o, lab), "净_sharpe"] - base_sharpe[(o, lab)]
                       for c, o, lab in stats.index]
    beta_df = pd.DataFrame(beta_rows).set_index("复合")
    tv_d = stats.xs(("+目标波动", "10bp默认"), level=("overlay", "成本"))["Δ净夏普"]
    hd_d = stats.xs(("+目标波动+对冲", "10bp默认"), level=("overlay", "成本"))["Δ净夏普"]
    beta_df["Δ_仅目标波动"] = tv_d.reindex(beta_df.index).round(3)
    beta_df["Δ_加对冲"] = hd_d.reindex(beta_df.index).round(3)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = (beta_df["Δ_加对冲"] - beta_df["Δ_仅目标波动"]) / beta_df["Δ_加对冲"]
    beta_df["对冲渠道占比"] = share.where(beta_df["Δ_加对冲"] > 0).round(3)

    show = stats.reset_index()
    for _, lab in COST_GRID:
        piv = show[show["成本"] == lab].pivot(index="复合", columns="overlay", values="净_sharpe")
        piv = piv.reindex(index=list(COMPOSITES), columns=OVERLAYS)
        print(f"\n[{lab}] 净夏普：\n" + zh(piv).round(3).to_string(), flush=True)
        pivd = show[show["成本"] == lab].pivot(index="复合", columns="overlay", values="Δ净夏普")
        pivd = pivd.reindex(index=list(COMPOSITES), columns=OVERLAYS)
        print(f"[{lab}] Δ净夏普 vs 纯动量：\n" + zh(pivd).round(3).to_string(), flush=True)
    print("\n[5/6] beta 渠道核验：\n" + zh(beta_df).to_string(), flush=True)
    print("    判读：对冲渠道占比>0.6 且 beta<−0.5 → Δ 主要来自 beta/对冲伪影（batch-3 低波族 71~90%）；"
          "占比低（如 batch-4 动量族 27~41%）→ 增益主体是真选股。", flush=True)

    print("[6/6] 小盘带变体（Martineau 2021 大盘 PEAD 消失）+ 图 + CSV ...", flush=True)
    band_rows = []
    for bname, (lo, hi) in [("大盘0-1000", (0, 1000)), ("小盘1000-3000", (1000, 3000)),
                            ("全top3000", (0, 3000))]:
        band = rank_band(d, d.rebal, lo, hi, top=args.univ)
        sig = (s * chars["sue"]).where(band)
        r = evaluate(sig, d, fwd, bname, cost=COST)
        band_rows.append({"带": bname, "IC": r["ic"]["mean"], "NW_t": nw_t(r["ic_series"].values),
                          "净夏普@10bp": r["net_sharpe"], "换手": r["turnover"], "月数": r["n_months"]})
        print(f"    {bname:14s} IC={r['ic']['mean']:+.4f} NW={nw_t(r['ic_series'].values):+.2f} "
              f"净夏普@10bp={r['net_sharpe']:+.3f} 换手={r['turnover']:.3f}", flush=True)
        del band, sig; gc.collect()
    band_df = pd.DataFrame(band_rows).set_index("带")

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    dec = deciles["sue"]
    ax[0].bar(range(1, 11), dec.values, color="steelblue")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_title("SUE 十分组年化收益（等权，D1→D10）"); ax[0].set_xlabel("十分位（低→高）")
    for cname, color in [("动量", "tab:red"), ("动量+SUE", "tab:blue"), ("动量倾斜0.7+SUE", "tab:green")]:
        sn = series_store[(cname, "+目标波动+对冲", "10bp默认")].dropna()
        c = (1 + sn).cumprod()
        ax[1].plot(c.index, c.values, label=cname, color=color, lw=1.1)
    ax[1].set_yscale("log"); ax[1].legend(fontsize=9)
    ax[1].set_title("正式关4 累计净值（+目标波动+对冲，@10bp，log）")
    ic_c = series["sue"]["ic_series"].cumsum()
    ax[2].plot(ic_c.index, ic_c.values, color="darkgreen")
    ax[2].set_title(f"SUE 累计 RankIC（均值={summary.loc['sue','IC']:.3f}）")
    fig.tight_layout()
    fig.savefig(RESULTS / f"pead_ls_{tag}.png", dpi=110)
    plt.close(fig)

    summary.to_csv(RESULTS / f"pead_summary_{tag}.csv")
    gate.to_csv(RESULTS / f"pead_gate_{tag}.csv")
    deciles.to_csv(RESULTS / f"pead_deciles_{tag}.csv")
    stats.to_csv(RESULTS / f"pead_gate4_stats_{tag}.csv")
    beta_df.to_csv(RESULTS / f"pead_beta_verify_{tag}.csv")
    band_df.to_csv(RESULTS / f"pead_band_{tag}.csv")
    out = pd.DataFrame({f"{c}|{o}|{lab}": sn for (c, o, lab), sn in series_store.items()})
    out.index.name = "date"
    out.to_csv(RESULTS / f"pead_gate4_series_{tag}.csv")

    print("\n===== PEAD/SUE 诚实判定 =====", flush=True)
    g = gate.loc[ZH["sue"]]
    print(f"    关1={'过' if g['关1(|NW-t|≥3)']=='过' else '不过'} 方向={'正确' if g['方向正确']=='是' else '反'} "
          f"corr-mom={g['与动量相关']} 简易关4Δ={g['简易关4Δ']} 候选={g['候选★'] or '无'}", flush=True)
    fd = stats.loc[("动量+SUE", "+目标波动+对冲", "10bp默认"), "Δ净夏普"]
    print(f"    正式关4 动量+SUE +对冲 Δ净夏普@10bp={fd:+.3f}"
          f"（>0 且 beta 渠道占比低才是真独立增量）", flush=True)
    print(f"    已存到 {RESULTS}: pead_summary/gate/deciles/gate4_stats/beta_verify/band_{tag}.csv + pead_ls_{tag}.png", flush=True)
    del series_store, out, stats, d, fwd, chars, zs, ind
    gc.collect()


if __name__ == "__main__":
    main()