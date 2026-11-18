"""② 隔夜反转 on_mom 专项稳健性验证：真分散 alpha 还是微观结构假象？

背景：单因子粗筛 on_mom（过去12-1月隔夜收益复利）实为反转（IC≈−0.020/NW-t≈−4.60），
定向后净夏普≈0.57、与动量近零相关。但两红旗：行业中性后 t 削弱到 −2.49（行业押注？）
+ 隔夜收益微观结构噪声（stale open / 买卖价差 bounce）。正式关4（portfolio_gate4）显示
隔夜反转是组合最强分散腿（Δ净夏普+0.49）——本脚本回答：它经得起剔微盘/真实开盘执行/
行业中性/控制标准反转后还剩多少？诚实研究，负结果同样记录。

7 项检验（全部 evaluate 同口径，含成本COST默认10bp，top3000月调仓除非另说）：
  1 基线复现（sanity）  2 规模/价格过滤(top1000/500/价≥10)  3 stale-open诊断+剔除
  4 行业中性+市值中性分解  5 对标准1月反转+动量残差化(增量信息?)  6 真实开盘执行
  (open-to-open延迟建仓 vs close-to-close)  7 子时段稳定性
定向口径：翻【gross】照扣成本（oriented_net = -ls - 2·cost·to），绝不翻 net。
严格无前视：信号≤t；stale掩码用过去252日滚动；开盘执行建仓价在信号之后(t+1 open)；
行业/市值中性、残差化仅当月截面。tot_ret含退市。
内存卫生：日频只加载一次复用，重框 del+gc.collect()，单进程串行。
结果（派生）-> results/on_mom_verify_*。中文。
用法：PYTHONIOENCODING=utf-8 py on_mom_verify.py [--start 2018-01-01]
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

from data_loader import load_crsp
from factors import prepare, raw_momentum, short_term_reversal
from factor_eval import forward_returns, evaluate, COST
from characteristics_alpha import _monthly_from_daily
from factor_fundamentals import nw_t, subperiod_ic
from factor_fundamentals_ext import load_industry_map, industry_neutralize
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"


def oriented_metrics(r, cost=COST):
    """从 evaluate 结果算反转定向净夏普：翻 gross 照扣成本（不翻 net）。"""
    ls = r["ls_series"]
    to = r["turnover"]
    orn = -ls - 2 * cost * to
    sh = float(orn.mean() / orn.std() * np.sqrt(12)) if orn.std() else np.nan
    return sh


def topn_mask(d, n):
    """在 top3000 universe 内再按滞后市值取 top-n（逐月，无前视）。"""
    mask = pd.DataFrame(False, index=d.rebal, columns=d.close.columns)
    mc = d.mcap.loc[d.rebal]
    for t in d.rebal:
        m = mc.loc[t].where(d.univ.loc[t])
        mask.loc[t] = m.rank(ascending=False, method="first") <= n
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("[1/6] 准备数据 + 重构隔夜收益/信号（日频只加载一次）...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    fwd = forward_returns(d)                      # close→close, tot_ret 含退市
    px = load_crsp(columns=["permno", "date", "adjopen", "adjclose", "prc"],
                   start=args.start, end=args.end, float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    cl = px.pivot(index="date", columns="permno", values="adjclose").sort_index()
    prc = px.pivot(index="date", columns="permno", values="prc").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    cl = cl.reindex(index=d.close.index, columns=d.close.columns)
    prc = prc.reindex(index=d.close.index, columns=d.close.columns)
    with np.errstate(divide="ignore", invalid="ignore"):
        on = op / cl.shift(1) - 1.0               # 隔夜 = 今开/昨收 − 1
    on_m = _monthly_from_daily(d, on)             # 月复利隔夜

    # on_mom 信号：过去 j-12:j 月隔夜复利（跳当月，≥8有效月），与 characteristics_alpha 同口径
    onv = on_m.values
    on_mom = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        if j < 13:
            continue
        block = onv[j - 12:j]
        cnt = (~np.isnan(block)).sum(0)
        cum = np.nanprod(1.0 + block, axis=0) - 1.0
        cum[cnt < 8] = np.nan
        on_mom.iloc[j] = np.where(d.univ.iloc[j].values, cum, np.nan)

    # --- 微观结构诊断（过去252日滚动，无前视）---
    stale = (on.abs() < 1e-12) & on.notna()       # 隔夜恰为0=疑似无交易/stale open
    stale_frac = stale.rolling(252, min_periods=120).mean().loc[d.rebal]
    mid = (prc < 0)                               # CRSP 负价=买卖价差中点（无成交）
    mid_frac = mid.rolling(252, min_periods=120).mean().loc[d.rebal]
    diag = {
        "全样本隔夜收益=0占比": float(stale.values.sum() / max(on.notna().values.sum(), 1)),
        "universe内stale比例中位(逐月)": float(stale_frac.where(d.univ).median().median()),
        "universe内中点价比例中位(逐月)": float(mid_frac.where(d.univ).median().median()),
    }
    low_stale_mask = d.univ & (stale_frac <= 0.20)   # 剔 stale 比例>20% 的股票月
    del stale, stale_frac, mid, mid_frac, on; gc.collect()

    # --- 真实开盘执行前向收益（建仓价在信号之后，无前视）---
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    opv, clv = op.values, cl.values
    fwd_open = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    fwd_cc_price = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for k in range(len(d.rebal) - 1):
        a, b = rpos[k] + 1, rpos[k + 1] + 1       # t 之后第一个交易日开盘建仓
        if b >= opv.shape[0]:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            fwd_open.iloc[k] = opv[b] / opv[a] - 1.0          # open→open（延迟建仓）
            fwd_cc_price.iloc[k] = clv[rpos[k + 1]] / clv[rpos[k]] - 1.0  # close→close价格
    del op, cl, prc, opv, clv; gc.collect()

    # --- 基准信号 + 行业映射 ---
    mom = raw_momentum(d)
    rev = short_term_reversal(d, 21)
    ind = load_industry_map(d.close.columns, d.rebal)

    print("[2/6] 基线 sanity（raw on_mom 应 IC≈−0.020 / NW-t≈−4.60）...", flush=True)
    base = evaluate(on_mom, d, fwd, "on_mom")
    base_nw = nw_t(base["ic_series"].values)
    print(f"    raw on_mom: IC={base['ic']['mean']:+.4f} NW-t={base_nw:+.2f} "
          f"净夏普(raw)={base['net_sharpe']:+.3f} 定向净夏普={oriented_metrics(base):+.3f} "
          f"换手={base['turnover']:.3f}", flush=True)
    ok_sanity = abs(base["ic"]["mean"] + 0.020) < 0.004 and abs(base_nw + 4.60) < 0.8
    print(f"    sanity {'一致 ✓' if ok_sanity else '偏离，需排查 ✗'}", flush=True)

    print("[3/6] 逐条件检验（定向=反转，翻gross照扣成本）...", flush=True)
    rows = []

    def add(cond, sig, fw, note=""):
        r = evaluate(sig, d, fw, cond)
        sp = subperiod_ic(r["ic_series"])
        rows.append(dict(条件=cond, IC=r["ic"]["mean"], NW_t=nw_t(r["ic_series"].values),
                         市值中性IC=r["ic_neutral"]["mean"],
                         定向净夏普=oriented_metrics(r), 换手=r["turnover"],
                         月数=r["n_months"],
                         IC_00_07=sp["IC_00_07"], IC_08_15=sp["IC_08_15"],
                         IC_16_25=sp["IC_16_25"], 备注=note))
        print(f"    {cond:22s} IC={r['ic']['mean']:+.4f} NW={rows[-1]['NW_t']:+.2f} "
              f"定向净夏普={rows[-1]['定向净夏普']:+.3f} 换手={r['turnover']:.3f}", flush=True)

    add("基线top3000", on_mom, fwd)
    add("top1000", on_mom.where(topn_mask(d, 1000)), fwd, "更大盘")
    add("top500", on_mom.where(topn_mask(d, 500)), fwd, "超大盘")
    px10 = d.univ & (d.close.loc[d.rebal].values >= 10.0)
    add("股价≥$10", on_mom.where(px10), fwd, "剔低价股")
    add("剔stale>20%", on_mom.where(low_stale_mask), fwd, "剔疑似无交易")
    add("行业中性", industry_neutralize(on_mom, ind), fwd, "2位SIC去均值")
    # 对标准1月反转+动量残差化（逐月截面，无前视）→ 增量信息?
    resid = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    sig_corrs = []
    for t in d.rebal:
        y = on_mom.loc[t]; x1 = rev.loc[t]; x2 = mom.loc[t]
        ok = y.notna() & x1.notna() & x2.notna()
        if ok.sum() < 50:
            continue
        sig_corrs.append(float(y[ok].corr(x1[ok])))
        X = np.column_stack([np.ones(int(ok.sum())), x1[ok].values, x2[ok].values])
        beta = np.linalg.lstsq(X, y[ok].values, rcond=None)[0]
        resid.loc[t, y.index[ok]] = y[ok].values - X @ beta
    add("对rev+mom残差", resid, fwd, "控制标准反转+动量")
    add("开盘执行open→open", on_mom, fwd_open, "t+1开盘建仓,价格收益")
    add("close→close价格", on_mom, fwd_cc_price, "隔离股息,对照开盘")

    tab = pd.DataFrame(rows).set_index("条件")
    mean_sig_corr = float(np.mean(sig_corrs)) if sig_corrs else np.nan
    print(f"\n    on_mom 与 1月反转 逐月截面相关均值={mean_sig_corr:+.3f}", flush=True)

    print(f"\n===== 隔夜反转专项验证（定向净夏普=反转策略,含成本{COST*1e4:.0f}bp）=====", flush=True)
    print(zh(tab[["IC", "NW_t", "市值中性IC", "定向净夏普", "换手", "月数",
                  "IC_00_07", "IC_08_15", "IC_16_25"]]).round(3).to_string(), flush=True)

    print("[4/6] 微观结构诊断 ...", flush=True)
    for k, v in diag.items():
        print(f"    {k}: {v:.4f}", flush=True)
    diag_s = pd.Series({**diag, "on_mom与1月反转截面相关": mean_sig_corr}, name="value")

    print("[5/6] 判决逻辑 ...", flush=True)
    b = tab.loc["基线top3000", "定向净夏普"]
    verdict = []
    for cond in ["top500", "股价≥$10", "剔stale>20%", "行业中性", "对rev+mom残差", "开盘执行open→open"]:
        v = tab.loc[cond, "定向净夏普"]
        keep = v / b if b else np.nan
        verdict.append(f"{cond}: 定向净夏普{v:+.3f}（基线{b:+.3f}的{keep*100:.0f}%）")
    print("    " + "\n    ".join(verdict), flush=True)

    print("[6/6] 图 + CSV ...", flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    conds = ["基线top3000", "top500", "股价≥$10", "剔stale>20%", "行业中性",
             "对rev+mom残差", "开盘执行open→open"]
    vals = [tab.loc[c, "定向净夏普"] for c in conds]
    ax[0].barh(range(len(conds)), vals, color="steelblue")
    ax[0].set_yticks(range(len(conds))); ax[0].set_yticklabels(conds, fontsize=9)
    ax[0].axvline(0, color="k", lw=0.6); ax[0].invert_yaxis()
    ax[0].set_xlabel("定向净夏普（反转，含成本）")
    ax[0].set_title("隔夜反转：各稳健性检验下的净夏普")
    # 累计净值：基线 vs 开盘执行（定向）
    for cond, fw, color in [("基线top3000", fwd, "tab:red"), ("开盘执行open→open", fwd_open, "tab:blue")]:
        r = evaluate(on_mom, d, fw, cond)
        orn = -r["ls_series"] - 2 * COST * r["turnover"]
        c = (1 + orn).cumprod()
        ax[1].plot(c.index, c.values, label=cond, color=color, lw=1.1)
    ax[1].set_yscale("log"); ax[1].legend(fontsize=9)
    ax[1].set_title("定向累计净值：close→close vs 真实开盘执行（log）")
    fig.tight_layout()
    fig.savefig(RESULTS / "on_mom_verify.png", dpi=110)
    plt.close(fig)

    tab.to_csv(RESULTS / "on_mom_verify_summary.csv")
    diag_s.to_csv(RESULTS / "on_mom_verify_diag.csv")
    print(f"\n已存到 {RESULTS}: on_mom_verify_summary.csv / _diag.csv / .png", flush=True)
    del d, fwd, fwd_open, fwd_cc_price, on_mom, on_m, resid, mom, rev
    gc.collect()


if __name__ == "__main__":
    main()