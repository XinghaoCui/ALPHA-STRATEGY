"""多因子合成：动量 + 最优新基本面(EP/CFO) + 目标波动 + 合成对冲 —— 可投资组合。

回答终极目标（AGENT.md §1）与关 4（边际贡献）：把项目唯一稳健 alpha（12-1 动量）
与方向 B 筛出的、抗行业中性的真 alpha（ep、cfo_at）合成，能否在【含成本、控风险】
后提升组合的风险调整净收益？判据不是单因子 IC，而是：
  * ΔSharpe：合成 vs 纯动量（同一 target-vol+对冲 overlay）的净夏普增量；
  * 分散度：成分多空收益相关 < 1（ep/cfo_at 与动量低相关 → 分散崩溃风险）；
  * 回撤：合成 + target-vol + 对冲的净 MDD 是否优于纯动量。

为什么选 ep / cfo_at（方向 B 结论，results/fundamentals_ext_*）：
  18 特征里仅 ep(IC+0.032/NW4.16→行业中性5.70)、cfo_at(+0.027/4.68→5.51) 既过
  |NW-t|>=3 又抗行业中性（提纯而非行业押注）；roe/roa 虽 IC 正但多空≈0（alpha 在
  中段秩、极端十分组不单调）；issuance 过 NW 但中性后消失（行业押注）→ 弃。
  故合成用【动量 + ep + cfo_at】三信号。

合成口径（信号级，可实盘）：
  逐月截面 winsorize(1/99)+z-score（仅用当月截面，无前视；与 characteristics.standardize
  同口径）→ 缺失基本面 z 填 0（中性，与 build_panel 中位数插补→z≈0 同一哲学）→
  加权复合得分 → build_ls 十分位等权多空（多顶/空底，tot_ret 含退市）→ 持有 t→t+1。
  对比 5 个复合：纯动量 / +EP / +CFO / +EP+CFO(等权) / 动量倾斜(0.5/0.25/0.25)。
  每个复合给 3 个 overlay：未缩放 / +目标波动 / +目标波动+对冲（与方向 A 同口径）。

严格无前视：z-score 仅当月截面；前向收益 t→t+1；σ̂_t 仅用 ≤t 日收益；beta=rolling.shift(1)
仅用 ≤t-1。成本从简（负责人 2026-11-14）：单边 COST（默认10bp），净=毛−2·COST·实际换手（统一口径 to=双腿和）。
结果（派生聚合，无原始授权数据）-> results/portfolio_multifactor_*。中文标签。
用法：PYTHONIOENCODING=utf-8 py portfolio_multifactor.py [--univ 3000]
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

from factors import prepare, _monthly_factors
from factor_eval import forward_returns, evaluate, COST
from characteristics import all_chars_ext
from labels_zh import zh
# 复用已验证脚本核心逻辑（read-only import，不修改原文件）
from momentum_targetvol import build_ls, realized_vol, perf

RESULTS = Path(__file__).resolve().parent / "results"
NQ = 10
# 复合权重（mom, ep, cfo_at）；None=纯动量基线
COMPOSITES = {
    "动量":            (1.0, 0.0, 0.0),
    "动量+EP":         (0.5, 0.5, 0.0),
    "动量+CFO":        (0.5, 0.0, 0.5),
    "动量+EP+CFO":     (1/3, 1/3, 1/3),
    "动量倾斜":         (0.5, 0.25, 0.25),
}
OVERLAYS = ["未缩放", "+目标波动", "+目标波动+对冲"]
COLORS = {"动量": "tab:red", "动量+EP": "tab:orange", "动量+CFO": "tab:purple",
          "动量+EP+CFO": "tab:blue", "动量倾斜": "tab:green"}


def zscore_frame(sig: pd.DataFrame, univ: pd.DataFrame) -> pd.DataFrame:
    """逐月截面 winsorize(1/99)+z-score，掩码到 universe。仅用当月截面→无前视。

    返回与 sig 同形 (rebal x permno) 的 z 帧；universe 外/缺失 → NaN。
    """
    vals = sig.where(univ).to_numpy(float)
    out = np.full_like(vals, np.nan)
    for k in range(vals.shape[0]):
        x = vals[k]
        ok = np.isfinite(x)
        if ok.sum() < NQ * 5:
            continue
        lo, hi = np.nanpercentile(x[ok], [1, 99])
        xw = np.clip(x, lo, hi)
        mu, sd = np.nanmean(xw[ok]), np.nanstd(xw[ok])
        if sd > 0:
            out[k] = (xw - mu) / sd
        else:
            out[k] = 0.0
    return pd.DataFrame(out, index=sig.index, columns=sig.columns)


def make_composite(zs: dict[str, pd.DataFrame], weights: tuple) -> pd.DataFrame:
    """加权复合 z 得分。weights=(mom,ep,cfo)。

    动量是主 alpha：缺失动量的股票 → 复合 NaN → build_ls 剔除（与方向 A 同 universe，
    保证纯动量基线可复现 A，ΔSharpe 干净隔离基本面 tilt 的边际贡献；绝不把缺失动量
    填 0 塞进中间组——那会撑大十分位边界、稀释多空腿极端性、人为压低基线）。
    基本面(ep/cfo)缺失 → z 填 0（中性 tilt，与 build_panel 中位数插补→z≈0 同哲学）。
    """
    wm, we, wc = weights
    comp = wm * zs["mom"]                 # 保留 NaN：缺失动量→无头寸（与 A 同口径）
    if we:
        comp = comp + we * zs["ep"].fillna(0.0)
    if wc:
        comp = comp + wc * zs["cfo_at"].fillna(0.0)
    return comp


def hedge_series(monthly: pd.Series, d, beta_win: int = 36):
    """合成市场对冲（与方向 A 同口径）：mk 前向对齐 + 滚动 past-only beta。"""
    mk_all = pd.Series(_monthly_factors(d)["mktrf"], index=d.rebal)
    mk = mk_all.shift(-1).reindex(monthly.index)
    cov = monthly.rolling(beta_win).cov(mk)
    var = mk.rolling(beta_win).var()
    beta = (cov / var).shift(1)
    return mk, beta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--window", type=int, default=126)
    ap.add_argument("--cap", type=float, default=1.5)
    ap.add_argument("--target", type=float, default=0.12)
    ap.add_argument("--beta-win", type=int, default=36)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("[1/5] 准备数据 + 构造 mom/ep/cfo_at 逐月 z 得分 ...", flush=True)
    d = prepare(top_univ=args.univ)
    fwd = forward_returns(d)
    chars = all_chars_ext(d)
    zs = {nm: zscore_frame(chars[nm], d.univ) for nm in ["mom", "ep", "cfo_at"]}
    # 流水线 sanity：纯动量复合应与方向 A / factor_eval 的动量多空一致
    mom_daily, mom_monthly, mom_to = build_ls(d, chars["mom"].where(d.univ))
    ref = evaluate(chars["mom"].where(d.univ), d, fwd, "raw_momentum")["ls_series"]
    common = mom_monthly.index.intersection(ref.index)
    corr = float(mom_monthly.loc[common].corr(ref.loc[common]))
    print(f"    {len(d.rebal)} 月, top{args.univ}; 纯动量 LS vs factor_eval 相关={corr:.4f}"
          f"（≈1 验证 build_ls 口径正确）", flush=True)

    print("[2/5] 成分多空相关（分散度证据）...", flush=True)
    comp_ls = {}
    for nm in ["mom", "ep", "cfo_at"]:
        _, m, _ = build_ls(d, chars[nm].where(d.univ))
        comp_ls[nm] = m
    comp_df = pd.DataFrame(comp_ls)
    corr_mat = comp_df.corr()
    print(zh(corr_mat.rename(index={"mom": "动量", "ep": "EP", "cfo_at": "CFO"},
                             columns={"mom": "动量", "ep": "EP", "cfo_at": "CFO"}))
          .round(3).to_string(), flush=True)

    print("[3/5] 逐复合 × 3 overlay 回测（含成本）...", flush=True)
    rows, series_store = [], {}
    base_sharpe = {}      # 纯动量各 overlay 净夏普，供 ΔSharpe
    for cname, weights in COMPOSITES.items():
        comp = make_composite(zs, weights)
        daily, monthly, base_to = build_ls(d, comp)
        sigma = realized_vol(daily, monthly.index, args.window)
        w = (args.target / sigma).clip(upper=args.cap)
        w = w.where(sigma.notna(), 1.0)
        mk, beta = hedge_series(monthly, d, args.beta_win)

        to_base = base_to.fillna(float(base_to.mean()))
        dw = w.diff().abs().fillna(0.0)
        dbeta = beta.diff().abs().fillna(0.0)
        dwbeta = (w * beta).diff().abs().fillna(0.0)
        gross = {"未缩放": monthly,
                 "+目标波动": w * monthly,
                 "+目标波动+对冲": w * (monthly - beta * mk)}
        to = {"未缩放": to_base,
              "+目标波动": w * to_base + dw,
              # 期货对冲=单腿名义 w·beta，成交|Δ(w·beta)|→to项÷2（统一口径）
              "+目标波动+对冲": (w * to_base + dw + 0.5 * dwbeta)}
        for ov in OVERLAYS:
            g = gross[ov]
            net = g - 2 * COST * to[ov].where(g.notna())
            ps, ns = perf(g), perf(net)
            lev = 1.0 if ov == "未缩放" else float(w[g.notna()].mean())
            rows.append(dict(复合=cname, overlay=ov, 平均杠杆=lev,
                             换手=float(to[ov].dropna().mean()),
                             **ps, **{f"净_{k}": v for k, v in ns.items()}))
            series_store[(cname, ov)] = net
            if cname == "动量":
                base_sharpe[ov] = ns["sharpe"]
        # 成分相关（复合 vs 纯动量，未缩放月 LS）
        c_corr = float(monthly.corr(mom_monthly.reindex(monthly.index)))
        print(f"    {cname:12s} 与纯动量 LS 相关={c_corr:+.3f} | "
              f"+目标波动+对冲 净夏普={rows[-1]['净_sharpe']:.3f} "
              f"净MDD={rows[-1]['净_mdd']*100:.1f}%", flush=True)

    stats = pd.DataFrame(rows).set_index(["复合", "overlay"])
    # ΔSharpe（vs 纯动量同 overlay）
    stats["Δ净夏普"] = [stats.loc[(c, o), "净_sharpe"] - base_sharpe[o]
                       for c, o in stats.index]

    print("\n===== 多因子合成（含成本，top%d，月调仓）=====" % args.univ, flush=True)
    show = stats.reset_index()
    piv = show.pivot(index="复合", columns="overlay", values="净_sharpe")
    piv = piv.reindex(index=list(COMPOSITES), columns=OVERLAYS)
    print("净夏普：\n" + zh(piv).round(3).to_string(), flush=True)
    pivm = show.pivot(index="复合", columns="overlay", values="净_mdd")
    pivm = pivm.reindex(index=list(COMPOSITES), columns=OVERLAYS)
    print("\n净最大回撤：\n" + zh(pivm).round(3).to_string(), flush=True)
    pivd = show.pivot(index="复合", columns="overlay", values="Δ净夏普")
    pivd = pivd.reindex(index=list(COMPOSITES), columns=OVERLAYS)
    print("\nΔ净夏普（vs 纯动量同 overlay，关4边际贡献）：\n"
          + zh(pivd).round(3).to_string(), flush=True)

    print("[4/5] 2009 崩溃窗聚焦（+目标波动+对冲）...", flush=True)
    cw = slice("2008-09-01", "2009-12-31")
    for cname in COMPOSITES:
        s = series_store[(cname, "+目标波动+对冲")].loc[cw].dropna()
        if len(s):
            print(f"    {cname:12s} 崩溃窗净累计={float((1+s).prod()-1)*100:+6.1f}%",
                  flush=True)

    print("[5/5] 图 + CSV ...", flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    for cname in COMPOSITES:
        s = series_store[(cname, "+目标波动+对冲")].dropna()
        c = (1 + s).cumprod()
        ax[0].plot(c.index, c.values, label=cname, color=COLORS[cname], lw=1.1)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=9)
    ax[0].set_title("多因子合成 累计净值（+目标波动+对冲，含成本，log）")
    ax[0].set_ylabel("净值（起始=1）")
    for cname in ["动量", "动量+EP+CFO", "动量倾斜"]:
        s = series_store[(cname, "+目标波动+对冲")].dropna()
        c = (1 + s).cumprod()
        ax[1].plot(c.index, (c / c.cummax().clip(lower=1.0) - 1).values,
                   label=cname, color=COLORS[cname], lw=1.0)
    ax[1].axvspan(pd.Timestamp("2008-09-01"), pd.Timestamp("2009-06-01"),
                  color="grey", alpha=0.2)
    ax[1].legend(fontsize=9); ax[1].set_title("回撤（灰影=2009动量崩溃）")
    fig.tight_layout()
    fig.savefig(RESULTS / "portfolio_multifactor.png", dpi=110)
    plt.close(fig)

    stats.to_csv(RESULTS / "portfolio_multifactor_stats.csv")
    corr_mat.to_csv(RESULTS / "portfolio_multifactor_corr.csv")
    out = pd.DataFrame({f"{c}_{o}": s for (c, o), s in series_store.items()})
    out.index.name = "date"
    out.to_csv(RESULTS / "portfolio_multifactor_series.csv")
    print(f"\n已存到 {RESULTS}: portfolio_multifactor_stats.csv / _corr.csv / "
          f"_series.csv / .png", flush=True)


if __name__ == "__main__":
    main()
