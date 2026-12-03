# -*- coding: utf-8 -*-
"""F-H10 推断统计与验收（预注册 §10.5；审查 P2(c) 采纳前闸门）。

只读全量落盘产物 + 已有 FF6 腿月度序列，不载 CRSP。
- 配对 12 月区块 bootstrap ≥2000：Δ夏普/ΔCAGR 95% CI（主口径 PB uniform）
- 早/晚半段、逐年、滚动 36 月符号一致性
- 与其余四腿相关（复用 ff6_leg_monthly.csv）、市场 β
- V0 standalone 与 FF6 leg_wq40Q 逐月恒等交叉校验
- BH-FDR（家族＝各变体 vs base，主口径）
- 覆盖率差异披露（审查 P2(g)）：V3−V4 / V4−V0 混入 intended 覆盖差，不可纯归因公式
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NBOOT = 2000
BLOCK = 12
SEED = 20261203
WIN = ("2015-02", "2025-12")
FF6_LEGS = HERE.parent / "fiveleg_improvement_20261201"
FF6_MONTHLY = HERE / "ff6_leg_monthly.csv"
FF_PATH = ROOT / "DAta.updated" / "Compustat" / "raw" / "ff_fivefactors.parquet"
PRIMARY = "PB_uniform"
VARIANTS = ["V1_faithful", "V2_mult_rank", "V3_pearson", "V4_data_ctrl", "V5_placebo", "no_wq40"]


def sharpe(excess) -> float:
    e = np.asarray(excess, float)
    e = e[np.isfinite(e)]
    if len(e) < 3:
        return np.nan
    sd = e.std(ddof=1)
    # 恒定序列的 std 因舍入可 ~1e-18>0，单靠 sd>0 会给出荒谬夏普；ptp 精确判恒定
    if not np.isfinite(sd) or sd <= 0 or np.ptp(e) == 0:
        return np.nan
    return float(np.sqrt(12.0) * e.mean() / sd)


def cagr(net) -> float:
    r = np.asarray(net, float)
    r = r[np.isfinite(r)]
    if len(r) < 3:
        return np.nan
    return float(np.prod(1.0 + r) ** (12.0 / len(r)) - 1.0)


def mdd(net) -> float:
    r = np.asarray(net, float)
    nav = np.cumprod(1.0 + r)
    return float((nav / np.maximum.accumulate(nav) - 1.0).min())


def window(df: pd.DataFrame) -> pd.DataFrame:
    per = df["realized_month"].dt.to_period("M")
    m = (per >= pd.Period(WIN[0], "M")) & (per <= pd.Period(WIN[1], "M"))
    out = df.loc[m].sort_values("realized_month")
    if not out["realized_month"].is_unique:
        raise ValueError("duplicate realized_month")
    return out


def block_bootstrap(v_ex, b_ex, v_net, b_net, nboot=NBOOT, block=BLOCK, seed=SEED):
    """配对区块 bootstrap：变体与基线用**同一**重采样月份索引。"""
    n = len(v_ex)
    if n != len(b_ex) or n < block + 6:
        raise ValueError(f"bootstrap needs aligned n>={block + 6}, got {n}")
    rng = np.random.default_rng(seed)
    starts = np.arange(0, n - block + 1)
    nb = int(np.ceil(n / block))
    ds, dc = np.empty(nboot), np.empty(nboot)
    for b in range(nboot):
        idx = np.concatenate([np.arange(s, s + block)
                              for s in rng.choice(starts, nb, replace=True)])[:n]
        ds[b] = sharpe(v_ex[idx]) - sharpe(b_ex[idx])
        dc[b] = cagr(v_net[idx]) - cagr(b_net[idx])
    def ci(x):
        return float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))
    def pval(x):
        x = x[np.isfinite(x)]
        if len(x) == 0:
            return np.nan
        return float(min(1.0, 2.0 * min((x <= 0).mean(), (x >= 0).mean())))
    lo_s, hi_s = ci(ds); lo_c, hi_c = ci(dc)
    return {"d_sharpe": sharpe(v_ex) - sharpe(b_ex), "sharpe_ci_lo": lo_s, "sharpe_ci_hi": hi_s,
            "sharpe_p_boot": pval(ds), "sharpe_boot_sd": float(np.nanstd(ds, ddof=1)),
            "d_cagr": cagr(v_net) - cagr(b_net), "cagr_ci_lo": lo_c, "cagr_ci_hi": hi_c,
            "cagr_p_boot": pval(dc), "nboot": nboot, "n": n,
            "ci_excludes_zero": bool(lo_s > 0 or hi_s < 0)}


def bh_fdr(pvals: list) -> list:
    p = np.asarray(pvals, float)
    ok = np.isfinite(p)
    out = np.full(len(p), np.nan)
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return out.tolist()
    order = idx[np.argsort(p[idx])]
    m = len(order)
    adj = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out[order] = np.clip(adj, 0, 1)
    return out.tolist()


def subperiod_stats(v_ex, b_ex, v_net, b_net, months: pd.DatetimeIndex) -> dict:
    n = len(months)
    half = n // 2
    # Half-open intervals keep the odd middle observation in the late sample
    # without allowing it to appear in both early and late diagnostics.
    seg = {"early": (0, half), "late": (half, n)}
    per = months.to_period("M")
    for y in sorted(set(per.year)):
        loc = np.where(per.year == y)[0]
        seg[f"y{y}"] = (int(loc[0]), int(loc[-1]) + 1)
    out = {}
    for nm, (a, b) in seg.items():
        sl = slice(int(a), int(b))
        if b - a < 6:
            out[f"{nm}_d_sharpe"] = np.nan
            continue
        out[f"{nm}_d_sharpe"] = sharpe(v_ex[sl]) - sharpe(b_ex[sl])
        out[f"{nm}_d_cagr"] = cagr(v_net[sl]) - cagr(b_net[sl])
        out[f"{nm}_n"] = int(b - a)
    early = out.get("early_d_sharpe", np.nan)
    late = out.get("late_d_sharpe", np.nan)
    out["early_late_same_sign"] = bool(np.isfinite(early) and np.isfinite(late)
                                       and np.sign(early) == np.sign(late) and early != 0)
    yr = [out.get(f"y{y}_d_sharpe", np.nan) for y in sorted(set(per.year))]
    yr = [x for x in yr if np.isfinite(x)]
    out["n_years"] = len(yr)
    out["n_years_positive"] = int(sum(x > 0 for x in yr))
    out["n_years_negative"] = int(sum(x < 0 for x in yr))
    return out


def rolling_sign(v_ex, b_ex, win=36) -> dict:
    n = len(v_ex)
    if n < win:
        return {"roll36_n": 0, "roll36_pos": np.nan, "roll36_neg": np.nan,
                "roll36_all_same_sign": False}
    d = np.array([sharpe(v_ex[i:i + win]) - sharpe(b_ex[i:i + win])
                  for i in range(n - win + 1)])
    d = d[np.isfinite(d)]
    return {"roll36_n": int(len(d)), "roll36_pos": int((d > 0).sum()),
            "roll36_neg": int((d < 0).sum()),
            "roll36_all_same_sign": bool(len(d) and ((d > 0).all() or (d < 0).all()))}


def adoption_mask(inference: pd.DataFrame) -> pd.Series:
    """Strict adoption gate; a statistically clear deterioration is never adoptable."""
    return (inference["d_sharpe"].gt(0)
            & inference["ci_excludes_zero"]
            & inference["early_d_sharpe"].gt(0)
            & inference["late_d_sharpe"].gt(0)
            & inference["sig_bh_0.05"]
            & inference["variant"].ne("V5_placebo"))


def market_monthly() -> pd.Series:
    d = pd.read_parquet(FF_PATH, columns=["date", "mktrf"])
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date").sort_index()["mktrf"].astype(float)
    m = (1.0 + d).groupby(d.index.to_period("M")).prod(min_count=1) - 1.0
    m.index = m.index.to_timestamp(how="end")
    return m


def run(outdir: Path) -> int:
    var = pd.read_csv(outdir / "h10_variants.csv")
    pm = pd.read_csv(outdir / "h10_port_monthly.csv", parse_dates=["realized_month"])
    lm = pd.read_csv(outdir / "h10_leg_monthly.csv",
                     parse_dates=["realized_month", "formation_date"])
    diag = pd.read_csv(outdir / "h10_signal_diag.csv")
    cfg = json.loads((outdir / "h10_config.json").read_text(encoding="utf-8"))

    # --- 主口径组合月度：base 与各变体对齐 ---
    piv_ex = pm.pivot(index="realized_month", columns="variant", values="excess")
    piv_net = pm.pivot(index="realized_month", columns="variant", values="total_net")
    base_ex_all = window(piv_ex[["base"]].rename(columns={"base": "excess"}).reset_index())
    months = base_ex_all["realized_month"]
    n = len(months)
    if n != 131:
        raise RuntimeError(f"primary window n={n} != 131")
    b_ex = base_ex_all.set_index("realized_month")["excess"].to_numpy()
    b_net = piv_net.loc[months, "base"].to_numpy()
    if abs(sharpe(b_ex) - cfg["baseline_reproduction"]["sharpe"]) > 1e-8:
        raise RuntimeError("base monthly Sharpe != config baseline")

    # --- V0 standalone 与 FF6 leg_wq40Q 交叉恒等 ---
    cross = {}
    if FF6_MONTHLY.exists():
        f6 = pd.read_csv(FF6_MONTHLY, parse_dates=["realized_month"])
        f6w = f6[f6.series == "leg_wq40Q"][["realized_month", "excess_total"]]
        v0 = lm[(lm.leg == "V0_prod") & (lm.caliber == "total_capital")][
            ["realized_month", "excess"]].rename(columns={"excess": "excess_total"})
        j = v0.merge(f6w, on="realized_month", suffixes=("_h10", "_ff6"))
        cross["n_common"] = int(len(j))
        cross["max_abs_diff"] = float((j.excess_total_h10 - j.excess_total_ff6).abs().max())
        if cross["max_abs_diff"] > 1e-10:
            raise RuntimeError(f"V0 vs FF6 leg_wq40Q mismatch: {cross}")
        # 与其余四腿相关（资本化超额，同实现月）
        others = f6[f6.series.isin(["leg_core", "leg_small", "leg_neissQ", "leg_ipca"])]
        opiv = others.pivot(index="realized_month", columns="series", values="excess_total")
        legs_cap = lm[lm.caliber == "total_capital"].pivot(
            index="realized_month", columns="leg", values="excess")
        allj = legs_cap.join(opiv, how="inner")
        per = allj.index.to_period("M")
        allj = allj.loc[(per >= pd.Period(WIN[0], "M")) & (per <= pd.Period(WIN[1], "M"))]
        corr = allj.corr()
        corr.to_csv(outdir / "h10_corr.csv")
        cross["corr_n"] = int(len(allj))
    else:
        corr = None

    # --- 市场 β ---
    mk = market_monthly()
    legs_cap = lm[lm.caliber == "total_capital"].pivot(
        index="realized_month", columns="leg", values="excess")
    beta = {}
    for lg in legs_cap.columns:
        s = legs_cap[lg].dropna()
        j = pd.concat([s.rename("y"), mk.rename("m")], axis=1).dropna()
        per = j.index.to_period("M")
        j = j.loc[(per >= pd.Period(WIN[0], "M")) & (per <= pd.Period(WIN[1], "M"))]
        if len(j) > 24 and j["m"].var() > 0:
            beta[lg] = float(np.cov(j.y, j.m, ddof=1)[0, 1] / np.var(j.m, ddof=1))
        else:
            beta[lg] = np.nan

    # --- 主口径 bootstrap + 子期 + 滚动 ---
    rows = []
    for v in VARIANTS:
        if v not in piv_ex.columns:
            raise RuntimeError(f"missing variant {v} in port monthly")
        sub = piv_ex[[v]].rename(columns={v: "excess"}).reset_index()
        sub = window(sub)
        if not np.array_equal(sub["realized_month"].to_numpy(), months.to_numpy()):
            raise RuntimeError(f"{v} months not aligned with base")
        v_ex = sub["excess"].to_numpy()
        v_net = piv_net.loc[months, v].to_numpy()
        bs = block_bootstrap(v_ex, b_ex, v_net, b_net)
        sp = subperiod_stats(v_ex, b_ex, v_net, b_net, pd.DatetimeIndex(months))
        rl = rolling_sign(v_ex, b_ex)
        rows.append({"variant": v, "caliber": PRIMARY, **bs, **sp, **rl,
                     "sharpe_variant": sharpe(v_ex), "sharpe_base": sharpe(b_ex),
                     "cagr_variant": cagr(v_net), "mdd_variant": mdd(v_net),
                     "mdd_base": mdd(b_net)})
    inf = pd.DataFrame(rows)
    inf["p_bh"] = bh_fdr(inf["sharpe_p_boot"].tolist())
    inf["sig_bh_0.05"] = inf["p_bh"] < 0.05
    inf["adoptable"] = adoption_mask(inf)
    inf.to_csv(outdir / "h10_inference.csv", index=False)

    # --- 其余口径：点估（无月度序列，不做 CI；按纪律不得据此采纳）---
    cap = var[var.level.str.startswith("fiveleg_cap_")].copy()
    cap.to_csv(outdir / "h10_capital_all.csv", index=False)

    # --- standalone 腿表 ---
    sa = var[var.level.isin(["standalone_cap_PB", "standalone_iv"])].copy()
    sa["market_beta"] = sa["variant"].map(beta)
    if corr is not None:
        for lg in ["leg_core", "leg_small", "leg_neissQ", "leg_ipca"]:
            if lg in corr.columns:
                sa[f"corr_{lg}"] = sa["variant"].map(
                    lambda v: corr.loc[v, lg] if v in corr.index else np.nan)
    sa.to_csv(outdir / "h10_standalone.csv", index=False)

    # --- 归因分解（主口径 Δ夏普）---
    d = inf.set_index("variant")["d_sharpe"]
    attrib = {"V2-V0_multiplier_only": d.get("V2_mult_rank"),
              "V4-V0_pit_data_only": d.get("V4_data_ctrl"),
              "V3-V4_pearson_vs_rank": d.get("V3_pearson") - d.get("V4_data_ctrl"),
              "V1-V3_multiplier_under_pearson": d.get("V1_faithful") - d.get("V3_pearson"),
              "V1-V0_total_fidelity": d.get("V1_faithful"),
              "V5-V1_placebo_gap": d.get("V5_placebo") - d.get("V1_faithful")}

    # --- 报告 ---
    cov = diag[diag.variant.isin(cfg["variants"])][["variant", "coverage"]]
    lines = ["# F-H10 WQ40 来源忠实度对照：推断统计与验收", "",
             "## 一、主口径结果（五腿资本化 PB uniform，131 实现月）", "",
             f"基线夏普 {sharpe(b_ex):.6f}（复现冻结值 {cfg['baseline_reproduction']['sharpe']:.6f}）。", "",
             "| 变体 | 夏普 | Δ夏普 | 95% CI | bootstrap p | BH p | ΔCAGR | MDD | 早晚同号 | 滚动36全同号 | 可采纳 |",
             "|---|---:|---:|---|---:|---:|---:|---:|---|---|---|"]
    for r in inf.itertuples():
        lines.append(f"| {r.variant} | {r.sharpe_variant:.4f} | {r.d_sharpe:+.4f} | "
                     f"[{r.sharpe_ci_lo:+.4f}, {r.sharpe_ci_hi:+.4f}] | {r.sharpe_p_boot:.4f} | "
                     f"{r.p_bh:.4f} | {r.d_cagr*100:+.2f}pp | {r.mdd_variant*100:.2f}% | "
                     f"{'是' if r.early_late_same_sign else '否'} | "
                     f"{'是' if r.roll36_all_same_sign else '否'} | "
                     f"{'是' if r.adoptable else '否'} |")
    lines += ["", f"配对 {BLOCK} 月区块 bootstrap，{NBOOT} 次，种子 {SEED}；变体与基线共用重采样索引。",
              "BH-FDR 家族＝6 变体 vs base（主口径）。**CI 含 0 或子期反号 → 候选，不采纳**。", "",
              "## 二、归因分解（Δ夏普，主口径）", "",
              "| 对比 | 含义 | Δ夏普 |", "|---|---|---:|"]
    meaning = {"V2-V0_multiplier_only": "只补波动乘子（同 raw 数据同秩相关）",
               "V4-V0_pit_data_only": "只换 PIT 复权数据（同公式）※含覆盖差",
               "V3-V4_pearson_vs_rank": "只换 Pearson（同 PIT 数据）※含覆盖差",
               "V1-V3_multiplier_under_pearson": "Pearson 下补乘子（覆盖干净）",
               "V1-V0_total_fidelity": "总忠实度效应（原式 vs 生产）",
               "V5-V1_placebo_gap": "安慰剂缺口：乘子信息 vs 纯缩放"}
    for k, v in attrib.items():
        lines.append(f"| `{k}` | {meaning[k]} | {v:+.4f} |" if np.isfinite(v)
                     else f"| `{k}` | {meaning[k]} | — |")
    lines += ["", "**※ 覆盖差警示（审查 P2(g)）**：秩相关变体对「横截面秩恒定」股票返回 NaN"
              "（零方差守卫，生产同款），Pearson 变体仍有限。因此 `V4−V0` 与 `V3−V4` 的差里"
              "**混入了 intended 覆盖差，不能纯归因于公式或数据口径**。乘子对比 `V2−V0`、"
              "`V1−V3` 覆盖一致，归因干净。", "",
              "### 信号覆盖率", "", "| 变体 | coverage |", "|---|---:|"]
    for r in cov.itertuples():
        lines.append(f"| {r.variant} | {r.coverage:.4f} |")
    lines += ["", "## 三、交叉校验", "",
              f"- V0 standalone 资本化超额 vs 已有 FF6 `leg_wq40Q`：共同月 {cross.get('n_common', '—')}，"
              f"max|diff| = {cross.get('max_abs_diff', float('nan')):.3e}。",
              f"- V0 book 与生产 wq40Q 逐季末 target 恒等：max|diff| = {cfg['v0_book_identity_maxdiff']:.3e}。",
              f"- 其余四腿 book 逐位不变（复用恒等闸门）。", "",
              "## 四、standalone 腿与市场 β", "",
              "| 腿 | 资本化夏普 | 纯P&L诊断夏普 | 平均换手 | 市场β |", "|---|---:|---:|---:|---:|"]
    for v in list(cfg["variants"]) + ["prod_wq40Q"]:
        c = sa[(sa.variant == v) & (sa.level == "standalone_cap_PB")]
        i = sa[(sa.variant == v) & (sa.level == "standalone_iv")]
        if len(c) != 1:
            continue
        cs = float(c.iloc[0]["sharpe_rf_excess_STANDARD"])
        ishp = float(i.iloc[0]["sharpe_pure_pnl_DIAGNOSTIC"]) if len(i) == 1 else np.nan
        to = float(i.iloc[0]["turnover_mean"]) if len(i) == 1 and "turnover_mean" in i.columns else np.nan
        lines.append(f"| {v} | {cs:.4f} | {ishp:.4f} | {to:.4f} | {beta.get(v, np.nan):.4f} |")
    lines += ["", "## 五、边界与未决", "",
              "- **CI 只对主口径 PB uniform 计算**；measured mix / regT 仅有月度汇总点估，"
              "无区块 bootstrap。按纪律「点估帕累托≠可靠升级」，其余口径不得单独驱动采纳。",
              "- 2015–2025 为开发历史/伪 OOS；借券/融资/基差 ESTIMATE；纯价量不涉 RESTATED 基本面。",
              "- raw 口径变体受窗口内拆股污染，占比见 `h10_signal_diag.csv`；PIT 变体已正确处理。",
              "- `cfacpr` float32 载入（与生产 parity）→ PIT 比值相对误差 ~1e-7，经济上可忽略。",
              "- `stddev` ddof=1、百分位秩 ∈(0,1] 为固定口径披露，未再开试验。",
              "- 原式忠实度结论**不等于**可投 alpha 结论；采纳须过 CI/子期/BH/安慰剂/容量全部闸门。", ""]
    (outdir / "h10_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(inf[["variant", "d_sharpe", "sharpe_ci_lo", "sharpe_ci_hi", "sharpe_p_boot",
               "p_bh", "early_late_same_sign", "roll36_all_same_sign", "adoptable"]]
          .to_string(index=False), flush=True)
    print(f"[cross] {cross}", flush=True)
    print(f"[out] {outdir / 'h10_report.md'}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    return run(Path(a.outdir) if a.outdir else HERE)


if __name__ == "__main__":
    raise SystemExit(main())
