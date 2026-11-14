"""基本面/规模因子过常规单因子流水线（非 IPCA 基线 + 圈定有价值因子）。

把 characteristics.py 的月频 PIT 特征当作截面信号，用 factor_eval.evaluate 检验：
RankIC/ICIR、Newey-West t、十分组（等权）、含成本多空、市值中性 IC、换手、子时段稳定性。
mom/rev 与 T0 价格版一致；此处补 size/bm/gp/ag/accr/lev（规模 + 基本面）。

目的：
  ① 圈定"有价值"因子（过关1稳健性：|NW-t|≥3、子时段 IC 多数同号）→ 作 IPCA 工具变量集；
  ② 提供"未使用 IPCA"的常规单因子基线，供后续组合优化对比。

所有特征掩码到 top-N universe（与价格因子/T0 一致）。结果（派生，无原始授权数据）
-> results/fundamentals_*。中文标签（labels_zh.zh）。

用法：py factor_fundamentals.py [--univ 3000]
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

from factors import prepare
from factor_eval import forward_returns, evaluate
from characteristics import all_chars
from labels_zh import zh, ROW_ZH

RESULTS = Path(__file__).resolve().parent / "results"
CHARS = ["size", "mom", "rev", "bm", "gp", "ag", "accr", "lev"]


def nw_t(x, lags=6):
    """均值的 Newey-West HAC t 值（Bartlett 核，滞后 lags）。关1稳健性。"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return np.nan
    mu = x.mean()
    e = x - mu
    s = e @ e / n
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        s += 2 * w * (e[l:] @ e[:-l] / n)
    se = np.sqrt(max(s, 0.0) / n)
    return mu / se if se > 0 else np.nan


def subperiod_ic(ic: pd.Series) -> dict:
    """三段子时段 IC 均值（2000-07 / 2008-15 / 2016-25），判稳健性。"""
    yr = ic.index.year
    out = {}
    for lab, lo, hi in [("IC_00_07", 2000, 2007), ("IC_08_15", 2008, 2015),
                        ("IC_16_25", 2016, 2025)]:
        seg = ic[(yr >= lo) & (yr <= hi)]
        out[lab] = float(seg.mean()) if len(seg) else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("[1/3] 准备数据 + 构造 PIT 特征 ...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    fwd = forward_returns(d)
    chars = all_chars(d)
    print(f"    {len(d.rebal)} 月, top{args.univ}, 平均 {d.univ.sum(axis=1).mean():.0f} 只", flush=True)

    print("[2/3] 常规单因子检验（含 NW-t / 子时段）...", flush=True)
    rows, deciles, series = [], {}, {}
    for nm in CHARS:
        sig = chars[nm].where(d.univ)          # 掩码到 universe，与价格因子一致
        r = evaluate(sig, d, fwd, nm)
        series[nm] = r
        sp = subperiod_ic(r["ic_series"])
        rows.append(dict(
            factor=nm, months=r["n_months"],
            IC=r["ic"]["mean"], ICIR=r["ic"]["icir"], IC_t=r["ic"]["tstat"],
            IC_t_NW=nw_t(r["ic_series"].values), IC_neu=r["ic_neutral"]["mean"],
            LS_ann=r["ls_ann"], LS_sharpe=r["ls_sharpe"], LS_t_NW=nw_t(r["ls_series"].values),
            net_ann=r["net_ann"], net_sharpe=r["net_sharpe"], turnover=r["turnover"],
            **sp,
        ))
        deciles[nm] = r["decile_ew_ann"]
    summary = pd.DataFrame(rows).set_index("factor")
    summary.to_csv(RESULTS / "fundamentals_summary.csv")
    pd.DataFrame(deciles).to_csv(RESULTS / "fundamentals_deciles.csv")

    print("\n===== 基本面/规模因子 常规检验（top%d, 月调仓, 含成本）=====" % args.univ)
    print(zh(summary).round(3).to_string())

    print("[3/3] 图 + 中文报告 ...", flush=True)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, nm in zip(axes.ravel(), CHARS):
        r = series[nm]
        gross = (1 + r["ls_series"]).cumprod()
        net = (1 + r["net_series"]).cumprod()
        ax.plot(gross.index, gross.values, label="毛多空", lw=1)
        ax.plot(net.index, net.values, label="净多空", lw=1)
        ax.set_yscale("log")
        ax.set_title(f"{ROW_ZH.get(nm, nm)}  IC={r['ic']['mean']:.3f}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "fundamentals_ls.png", dpi=110)
    plt.close(fig)

    # RESULTS.md 由 make_report.py 统一从 CSV 生成（避免重复追加）。
    print(f"\n已存到 {RESULTS}")


if __name__ == "__main__":
    main()