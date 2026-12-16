# -*- coding: utf-8 -*-
"""采纳 IBES6 替代小盘腿为新生产基线：从已落盘 H8 月度账本独立复算 + 补齐展示统计。

预注册 PREREG.md；审查 code_review.md（BLOCK→修复见 code_review_fixes.md）。
H8 回测已完成且经独立审查；本脚本不重跑回测，只从 h8_replacement_monthly.csv 复算。

三变体消融（负责人要求）：
  base5            原五腿（含小盘）
  four_leg         删小盘留现金（四腿，remove_small_cash）
  ibes6            加 IBES 五腿（replace_small_ibes6）
关键增量 = ibes6 − four_leg（IBES 相对四腿的纯增量）；并 ibes6 − base5、four_leg − base5。

复用已验证函数：regress_ff6 / hac_regression / block_bootstrap / p01.stats_block。
用法：PYTHONIOENCODING=utf-8 py -B results/ibes6_baseline_20261209/adopt_ibes6_baseline.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIVE = ROOT / "results" / "fiveleg_improvement_20261201"
SHARPE = ROOT / "results" / "sharpe_offensive_20261202"
COREWIN = ROOT / "results" / "core_window_20261203"
IPCATRUE = ROOT / "results" / "ipca_true_20261209"
H8 = ROOT / "results" / "new_data_alpha_20261208"
for p in (ROOT, FIVE, SHARPE, COREWIN, IPCATRUE):
    sys.path.insert(0, str(p))

import p01_baseline as p01                                   # noqa: E402
from ff6_fiveleg_exposure import ff6_monthly, regress_ff6     # noqa: E402
from ipca_true_experiment import hac_regression              # noqa: E402
from core_window_experiment import block_bootstrap           # noqa: E402

SEED = 20261209
NBOOT, BLOCK = 2000, 12
HER_FACTORS = (ROOT / "research" / "ipca_alpha" / "final_delivery" / "run_001" /
               "IPCA_FINAL_RESEARCH" / "05_Final_Results" / "portfolio" / "ipca_factor_returns.csv")
AP_FACTORS = (ROOT / "research" / "aptree_alpha" / "final_research_delivery" / "run_001" /
              "results" / "LEVEL3_REBUILT_AP_FACTORS.csv")
H8_MONTHLY = H8 / "h8_replacement_monthly.csv"
H8_SUMMARY = H8 / "h8_replacement_summary.csv"
H8_RECON = H8 / "h8_replacement_reconciliation.csv"
EXPECTED_N = 130
WIN = pd.period_range("2015-02", "2025-11", freq="M")
# 标签 -> H8 variant 名
VARIANTS = {"ibes6": "replace_small_ibes6", "base5": "base5", "four_leg": "remove_small_cash"}
CALIBER = "PB实测借券/130月2015-02..2025-11/total_net−实现月rf"


def sharpe(e):
    e = np.asarray(e, float)
    if e.ndim != 1 or e.size < 2 or not np.isfinite(e).all():
        raise ValueError("Sharpe requires at least two finite monthly excess returns")
    sd = e.std(ddof=1)
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Sharpe requires positive finite sample volatility")
    return float(np.sqrt(12) * e.mean() / sd)


def cagr(r):
    r = np.asarray(r, float)
    return float(np.prod(1 + r) ** (12 / len(r)) - 1)


def mdd(r):
    nav = np.concatenate([[1.0], np.cumprod(1 + np.asarray(r, float))])
    return float((nav / np.maximum.accumulate(nav) - 1).min())


def load_variant(h8name: str) -> pd.DataFrame:
    m = pd.read_csv(H8_MONTHLY, parse_dates=["formation_date", "realized_month"])
    g = m[m["variant"] == h8name].copy().sort_values("realized_month").reset_index(drop=True)
    g["per"] = g["realized_month"].dt.to_period("M")
    g["idx"] = g["per"].dt.to_timestamp(how="end")
    g["excess"] = g["net"] - g["rf"]
    if not np.isfinite(g[["net", "rf", "excess"]].to_numpy(dtype=float)).all():
        raise RuntimeError(f"{h8name}: non-finite net/rf/excess input")
    if len(g) != EXPECTED_N:
        raise RuntimeError(f"{h8name}: {len(g)} months != {EXPECTED_N}")
    # P0-1 修复：Index 对 Index（pandas3 Series.equals(Index) 恒假）
    if not pd.PeriodIndex(g["per"].values).equals(WIN):
        raise RuntimeError(f"{h8name}: window not 2015-02..2025-11")
    return g


def gate(data: dict) -> None:
    """P1-1 修复：{Sharpe,CAGR,MDD}×三变体 对 H8 summary；+ 对账恒等式/违规闸门。"""
    hs = pd.read_csv(H8_SUMMARY)
    hs = hs[hs["period"] == "all"].set_index("variant")
    recon = pd.read_csv(H8_RECON).set_index("variant")
    for label, g in data.items():
        h8name = VARIANTS[label]
        row = hs.loc[h8name]
        checks = {"sharpe_rf": (sharpe(g["excess"]), row["sharpe_rf"]),
                  "net_cagr": (cagr(g["net"]), row["net_cagr"]),
                  "mdd": (mdd(g["net"]), row["mdd"])}
        for k, (got, exp) in checks.items():
            if not np.isfinite([got, exp]).all() or not np.isclose(got, exp, rtol=0.0, atol=1e-6):
                raise RuntimeError(f"闸门不符 {label}.{k}: {got} vs {exp}")
        rc = recon.loc[h8name]
        if float(rc["max_resid_identity"]) > 1e-10 or int(rc["n_margin_violations"]) != 0:
            raise RuntimeError(f"闸门不符 {label} 账本恒等式/违规: {rc.to_dict()}")
    print(f"[闸门] 三变体 Sharpe/CAGR/MDD 与 H8 summary ≤1e-6；账本恒等式=0、违规=0  PASS", flush=True)


def seg_stats(label: str, g: pd.DataFrame) -> list[dict]:
    # P2-1：早/晚段用 H8 口径（formation<2020 → 实现月 2015-02..2020-01 / 2020-02..2025-11）
    segs = {"全窗": ("2015-02", "2025-11"),
            "早段H8(实现2015-02..2020-01)": ("2015-02", "2020-01"),
            "晚段H8(实现2020-02..2025-11)": ("2020-02", "2025-11"),
            "P1(2015-02..2019-12)": ("2015-02", "2019-12"),
            "P2(2020-01..2022-12)": ("2020-01", "2022-12"),
            "P3(2023-01..2025-11)": ("2023-01", "2025-11"),
            "弱段(2016-2020)": ("2016-01", "2020-12"),
            "近年(2021+)": ("2021-01", "2025-11")}
    rows = []
    for nm, (a, b) in segs.items():
        s = g[(g["per"] >= pd.Period(a, "M")) & (g["per"] <= pd.Period(b, "M"))]
        rows.append(dict(variant=label, segment=nm, n=len(s), sharpe=sharpe(s["excess"]),
                         cagr=cagr(s["net"]), excess_ann=float(s["excess"].mean() * 12),
                         vol_ann=float(s["net"].std(ddof=1) * np.sqrt(12)), mdd=mdd(s["net"])))
    for y, s in g.groupby(g["realized_month"].dt.year):
        rows.append(dict(variant=label, segment=f"year_{y}", n=len(s), sharpe=sharpe(s["excess"]),
                         cagr=cagr(s["net"]), excess_ann=float(s["excess"].mean() * 12),
                         vol_ann=float(s["net"].std(ddof=1) * np.sqrt(12)), mdd=mdd(s["net"])))
    return rows


def main() -> int:
    data = {label: load_variant(name) for label, name in VARIANTS.items()}
    gate(data)
    new, old, four = data["ibes6"], data["base5"], data["four_leg"]

    summary = pd.DataFrame([
        {"variant": label, "caliber": CALIBER,
         **{r["metric"]: r["value"] for r in p01.stats_block(g["net"], g["rf"], "2015-02..2025-11")}}
        for label, g in data.items()])
    segments = pd.DataFrame(sum([seg_stats(l, g) for l, g in data.items()], []))
    nav = pd.DataFrame({"realized_month": new["realized_month"].values,
                        "ibes6_nav": (1 + new["net"]).cumprod().values,
                        "four_leg_nav": (1 + four["net"]).cumprod().values,
                        "base5_nav": (1 + old["net"]).cumprod().values,
                        "rf_nav": (1 + new["rf"]).cumprod().values})

    ff6m = ff6_monthly()
    her = pd.read_csv(HER_FACTORS)
    her_w = {}
    for K in (5, 6):
        h = her[her["K"] == K].pivot(index="month", columns="factor", values="return_decimal")
        h.index = pd.PeriodIndex(h.index, freq="M").to_timestamp(how="end")
        h.columns = [f"IPCA_F{int(c)}" for c in h.columns]
        her_w[K] = h
    ap = pd.read_csv(AP_FACTORS)
    ap["realized_month"] = pd.to_datetime(ap["realized_month"])
    ap10 = ap.set_index("realized_month")[["AP10_B"]]
    ap10.index = ap10.index.to_period("M").to_timestamp(how="end")

    ff6_rows, alpha_rows = [], []
    for label, g in data.items():
        y = pd.Series(g["excess"].values, index=g["idx"])
        for row in regress_ff6(y, ff6m, lags=(3, 4, 5), expected_n=EXPECTED_N):
            ff6_rows.append({"variant": label, "benchmark": "FF6", **row})
        joint = ff6m.join(ap10, how="inner")
        for row in hac_regression(y, joint.loc[y.index], lags=(4,), label="FF6+AP10_B"):
            alpha_rows.append({"variant": label, **row})
        for K in (5, 6):
            common = y.index.intersection(her_w[K].index)
            for row in hac_regression(y.loc[common], her_w[K].loc[common],
                                      lags=(4, 6, 12), label=f"IPCA_K{K}_her_archive"):
                alpha_rows.append({"variant": label, **row})
    ff6_df, alpha_df = pd.DataFrame(ff6_rows), pd.DataFrame(alpha_rows)

    # 三组配对 bootstrap（core_window.block_bootstrap, seed20261209；与 H8 c1 实现不同种子，须标注）
    pairs = [("ibes6_vs_base5", new, old),
             ("ibes6_vs_four_leg", new, four),        # 关键：IBES 纯增量
             ("four_leg_vs_base5", four, old)]
    boot_rows = []
    for nm, a, b in pairs:
        bt = block_bootstrap(a["excess"].values, b["excess"].values,
                             a["net"].values, b["net"].values,
                             nboot=NBOOT, block=BLOCK, seed=SEED)
        boot_rows.append({"comparison": nm, "n": EXPECTED_N,
                          "method": "core_window.block_bootstrap seed20261209", **bt})
    boot_df = pd.DataFrame(boot_rows)

    summary.to_csv(HERE / "adoption_summary.csv", index=False)
    segments.to_csv(HERE / "adoption_segments.csv", index=False)
    nav.to_csv(HERE / "adoption_nav.csv", index=False)
    ff6_df.to_csv(HERE / "adoption_ff6.csv", index=False)
    alpha_df.to_csv(HERE / "adoption_ipca_alpha.csv", index=False)
    boot_df.to_csv(HERE / "adoption_bootstrap.csv", index=False)
    for label, g in data.items():
        g.to_csv(HERE / f"adoption_monthly_{label}.csv", index=False)

    def sha(p):
        h = hashlib.sha256()
        with Path(p).open("rb") as f:
            for c in iter(lambda: f.read(1 << 20), b""):
                h.update(c)
        return h.hexdigest()

    sh = {l: sharpe(g["excess"]) for l, g in data.items()}
    key = boot_df[boot_df["comparison"] == "ibes6_vs_four_leg"].iloc[0]
    manifest = {
        "version": "ibes6-baseline-adoption-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "decision": "负责人2026-12-09拍板ibes6替代小盘（成本真实性驱动，非验证alpha升级）",
        "new_baseline": "core/ibes6/wq40Q/neissQ/ipca，H8冻结预算转移，PB实测借券，10bp",
        "window": "2015-02..2025-11 (130月，IBES无2025-12)",
        "caliber": CALIBER,
        "sharpe": {l: round(v, 6) for l, v in sh.items()},
        "old_formal_131_unified": 1.3662483821428273,
        "key_ablation_ibes6_vs_four_leg": {
            "d_sharpe": float(key["d_sharpe"]),
            "ci": [float(key["d_sharpe_ci_lo"]), float(key["d_sharpe_ci_hi"])],
            "significant": bool(key["d_sharpe_ci_lo"] > 0 or key["d_sharpe_ci_hi"] < 0)},
        "bootstrap_method": "core_window.block_bootstrap seed20261209（H8用c1实现，CI略异，点估同）",
        "inputs": {str(p): sha(p) for p in [H8_MONTHLY, H8_SUMMARY, H8_RECON, HER_FACTORS, AP_FACTORS]},
        "caveats": ["IBES增量CI跨零/早负晚正/2021+2024驱动/增益主要靠删小盘",
                    "130月非131（IBES覆盖）", "借券估计/10bp flat非实测冲击",
                    "IBES链接版本严格PIT待终验/81月借券fallback待查", "2015+伪OOS/容量未验证"],
    }
    (HERE / "adoption_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    write_report(summary, segments, ff6_df, alpha_df, boot_df, sh, manifest)

    print("\n=== 三变体（PB实测借券，130月）===", flush=True)
    print(summary[["variant", "sharpe_rf_excess_STANDARD", "port_cagr", "mdd", "cvar95", "skew"]]
          .round(4).to_string(index=False), flush=True)
    print("\n=== 三组 bootstrap ===", flush=True)
    print(boot_df[["comparison", "d_sharpe", "d_sharpe_ci_lo", "d_sharpe_ci_hi", "d_cagr"]]
          .round(4).to_string(index=False), flush=True)
    print("\n=== FF6 NW5 / IPCA K5 alpha ===", flush=True)
    print(ff6_df[ff6_df["lag"] == 5][["variant", "alpha_annual_arith", "alpha_t", "r2"]]
          .round(4).to_string(index=False), flush=True)
    a5 = alpha_df[(alpha_df["benchmark"] == "IPCA_K5_her_archive") & (alpha_df["lag"] == 4)]
    print(a5[["variant", "alpha_annual", "alpha_t", "alpha_p"]].round(4).to_string(index=False), flush=True)
    print(f"\n[done] 工件在 {HERE}", flush=True)
    return 0


def write_report(summary, segments, ff6, alpha, boot, sh, manifest) -> None:
    s = summary.set_index("variant")
    b = boot.set_index("comparison")
    f5 = ff6[ff6["lag"] == 5].set_index("variant")
    a5 = alpha[(alpha["benchmark"] == "IPCA_K5_her_archive") & (alpha["lag"] == 4)].set_index("variant")
    key = b.loc["ibes6_vs_four_leg"]
    lines = [
        "# 采纳报告：IBES6 替代小盘腿为新生产基线（2026-12-09）",
        "",
        "## 决策定性（诚实）",
        "负责人拍板，**动机=成本真实性+去昂贵借券+降回撤，非经验证的alpha升级**。",
        "小盘腿10bp冲击假设偏乐观（小盘流动性差）+借券2.78%/年最贵；IBES腿分析师覆盖大中盘~880名，10bp更可信。",
        "",
        "## 基线定义与口径",
        "- 新五腿 core/ibes6/wq40Q/neissQ/ipca；H8冻结预算转移（小盘外层权重→ibes，其余逐位不变）；PB实测借券；10bp。",
        f"- 窗口130月（2015-02..2025-11，IBES无2025-12）。口径：{manifest['caliber']}。",
        f"- 旧正式头条1.366248=统一借券+131月，**口径不同勿混**；同口径同窗旧base5={sh['base5']:.6f}。",
        "",
        "## 三变体主表",
        "| 变体 | Sharpe | CAGR | MDD | CVaR95 | 偏度 | FF6年化alpha(t) | IPCA_K5年化alpha(t) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in ["base5", "four_leg", "ibes6"]:
        r = s.loc[v]
        lines.append(f"| {v} | {r['sharpe_rf_excess_STANDARD']:.4f} | {r['port_cagr']:.2%} | "
                     f"{r['mdd']:.2%} | {r['cvar95']:.2%} | {r['skew']:.2f} | "
                     f"{f5.loc[v,'alpha_annual_arith']:.2%}({f5.loc[v,'alpha_t']:.2f}) | "
                     f"{a5.loc[v,'alpha_annual']:.2%}({a5.loc[v,'alpha_t']:.2f}) |")
    lines += [
        "",
        "## 关键消融（配对12月区块bootstrap 2000，seed20261209，core_window实现）",
        "| 对比 | ΔSharpe | 95%CI | 显著 | ΔCAGR |",
        "|---|---:|---|---|---:|",
    ]
    for nm in ["ibes6_vs_four_leg", "four_leg_vs_base5", "ibes6_vs_base5"]:
        r = b.loc[nm]
        sig = "是" if (r["d_sharpe_ci_lo"] > 0 or r["d_sharpe_ci_hi"] < 0) else "否(跨零)"
        lines.append(f"| {nm} | {r['d_sharpe']:+.4f} | [{r['d_sharpe_ci_lo']:+.4f},{r['d_sharpe_ci_hi']:+.4f}] | "
                     f"{sig} | {r['d_cagr']*100:+.3f}pp |")
    lines += [
        "",
        f"**IBES 纯增量（ibes6−四腿）= {key['d_sharpe']:+.4f}，CI [{key['d_sharpe_ci_lo']:+.4f},{key['d_sharpe_ci_hi']:+.4f}] 跨零→不显著。**",
        f"总替代效应 {b.loc['ibes6_vs_base5','d_sharpe']:+.4f} = 删小盘 {b.loc['four_leg_vs_base5','d_sharpe']:+.4f} + IBES增量 {key['d_sharpe']:+.4f}；两段CI均跨零。",
        "注：H8用c1.paired_block_bootstrap（不同种子），CI略异但点估同、均跨零。",
        "",
        "## 边界",
        "- 早段（H8口径2015-02..2020-01）ibes6低于base5，晚段才高；改善集中2021/2024。",
        "- 借券估计/10bp flat非实测冲击；IBES链接版本严格PIT待终验；81月借券fallback待查；2015+伪OOS；容量未验证。",
        "- FF6/IPCA定价alpha：ibes6与base5相近（替代不增定价alpha，主要降波动）→风险渠道非alpha渠道。",
        "",
        "## 工件",
        "adoption_{summary,segments,nav,ff6,ipca_alpha,bootstrap,manifest}.csv/json + adoption_monthly_{ibes6,base5,four_leg}.csv",
    ]
    (HERE / "ADOPTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
