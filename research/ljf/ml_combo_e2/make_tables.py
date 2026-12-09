"""把 out/test 与 out/posthoc 的 CSV 汇成 README 用的 Markdown 表（out/tables.md）。
2000–2025 段的 (ii)(iii) 相关列取 posthoc 修正版（2000-01 成本补齐）；其余列取原始 summary（不受影响）。"""
import numpy as np
import pandas as pd
from e2_common import OUT

T = OUT / "test"; PH = OUT / "posthoc"
S = pd.read_csv(T / "summary.csv"); FX = pd.read_csv(PH / "fix_summary.csv")
key = ["模型", "变体", "组合", "区间"]
m = S.merge(FX, on=key, suffixes=("", "_fx"))
assert np.allclose(m["毛夏普"], m["毛夏普_fx"]) and np.allclose(m["alpha_毛"], m["alpha_毛_fx"])
for c in ["净夏普_ii", "净夏普_iii", "alpha_ii", "t_ii", "alpha_iii", "t_iii", "年化成本ii_pct"]:
    m[c] = m[c + "_fx"]
m["多头alpha_iii"], m["多头t_iii"] = m["alpha_多头iii"], m["t_多头iii"]
m["空头alpha_iii"], m["空头t_iii"] = m["alpha_空头iii"], m["t_空头iii"]
m["alpha_iii_难借"], m["t_iii_难借"] = m["alpha_iii_难借_fx"], m["t_iii_难借_fx"]
m.drop(columns=[c for c in m.columns if c.endswith("_fx")]).to_csv(OUT / "final_summary.csv", index=False)
I = pd.read_csv(T / "incremental.csv"); I = I[I["口径"] == "net_iii"]
D = pd.read_csv(PH / "fix_diff.csv")
f = lambda a, t: f"{a:.1f} ({t:.2f})"
lines = []
for pn in ["2000-2025", "2010+"]:
    lines.append(f"\n### 主表，{pn}\n")
    lines.append("| 模型 | 变体 | 组合 | 毛夏普 | 月换手 | 净夏普 (i) | 净夏普 (ii) | 净夏普 (iii) | 成本(ii) %/年 | FF6 alpha 毛 (t) | FF6 alpha (iii) (t) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in m[m["区间"] == pn].iterrows():
        lines.append(f"| {r.模型} | {r.变体} | {r.组合} | {r.毛夏普:.2f} | {r.月换手:.2f} | {r.净夏普_i:.2f} | {r.净夏普_ii:.2f} | "
                     f"{r.净夏普_iii:.2f} | {r.年化成本ii_pct:.1f} | {f(r.alpha_毛, r.t_毛)} | {f(r.alpha_iii, r.t_iii)} |")
    lines.append(f"\n### 做多端与做空端的 FF6 alpha（年化 %，t），{pn}\n")
    lines.append("| 模型 | 变体 | 组合 | 多头 毛 | 空头 毛 | 多头 (iii) | 空头 (iii) |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for _, r in m[m["区间"] == pn].iterrows():
        lines.append(f"| {r.模型} | {r.变体} | {r.组合} | {f(r.多头alpha_毛, r.多头t_毛)} | {f(r.空头alpha_毛, r.空头t_毛)} | "
                     f"{f(r.多头alpha_iii, r.多头t_iii)} | {f(r.空头alpha_iii, r.空头t_iii)} |")
lines.append("\n### 与 core_net 的相关及 FF6 + core_net 之外的增量 alpha（(iii) 净收益）\n")
lines.append("| 模型 | 变体 | 组合 | 相关 2004–2025 | 增量 alpha 2004–2025 (t) | 相关 2010+ | 增量 alpha 2010+ (t) |")
lines.append("|---|---|---|---:|---:|---:|---:|")
for (mo, v, c), g in I.groupby(["模型", "变体", "组合"], sort=False):
    a = g[g["区间"] == "2004-2025"].iloc[0]; b = g[g["区间"] == "2010+"].iloc[0]
    lines.append(f"| {mo} | {v} | {c} | {a.与core_net相关:.2f} | {f(a.增量alpha, a.增量t)} | {b.与core_net相关:.2f} | {f(b.增量alpha, b.增量t)} |")
lines.append("\n### 相对 V0 的变化：差值序列的 FF6 alpha（年化 %，t）\n")
lines.append("| 模型 | 比较 | 毛 2000–2025 | (iii) 2000–2025 | 毛 2010+ | (iii) 2010+ |")
lines.append("|---|---|---:|---:|---:|---:|")
for (mo, cmp_), g in D.groupby(["模型", "比较"], sort=False):
    q = lambda p, k: g[(g["区间"] == p) & (g["口径"] == k)].iloc[0]
    lines.append(f"| {mo} | {cmp_} | " + " | ".join(f(q(p, k).alpha差, q(p, k).t) for p, k in
                 [("2000-2025", "gross"), ("2000-2025", "net_iii"), ("2010+", "gross"), ("2010+", "net_iii")]) + " |")
(OUT / "tables.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
