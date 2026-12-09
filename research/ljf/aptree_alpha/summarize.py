"""汇总：把各配置的结果拼成 README 用的表（滞后 4）。输出 out/key_table*.csv 与 out/summary_tables.md。"""
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parent / "out"
cfgs = ["d3_scaled", "d3_scaled_shrinkS", "d3_unscaled", "d4_scaled", "d3_scaled_single"]
res = pd.concat([pd.read_csv(OUT / f"alpha_results_{c}.csv") for c in cfgs])
sdf = pd.concat([pd.read_csv(OUT / f"sdf_summary_{c}.csv") for c in cfgs])
grid = pd.concat([pd.read_csv(OUT / f"hyperparam_sensitivity_{c}.csv") for c in cfgs])
ff6 = pd.read_csv(OUT / "ff6_reference.csv")
res.to_csv(OUT / "alpha_results_all.csv", index=False)
sdf.to_csv(OUT / "sdf_summary_all.csv", index=False)
s = pd.read_csv("/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv",
                index_col=0, parse_dates=True)
SER = ["total_new", "core_net", "smallcap_on_rev_net", "wq40_net", "ipca_olsmu_net"]
md = []


def mdt(df, index=False):
    """不依赖 tabulate 的 markdown 表。"""
    if index:
        df = df.reset_index()
    df.columns = [" ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in df.columns]
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def fmt(a, t):
    return f"{a:.2f} ({t:.2f})"


# 表 1：主配置 d3_scaled，(i) SDF，2010+ 与全部可用期
r = res[(res.config == "d3_scaled") & (res.lag == 4)]
rows = []
for ser in SER:
    for win in [w for w in ["2010+", "全部"] if (r[r.series == ser].window.str[:2] == w[:2]).any()]:
        y = s[ser].dropna() if not win.startswith("2010") else s[ser].loc["2010":].dropna()
        f6 = ff6[(ff6.series == ser) & (ff6.lag == 4) &
                 (ff6.window == ("2010+" if win.startswith("2010") else "全部可用期"))].iloc[0]
        row = {"序列": ser, "窗口": "2010+" if win.startswith("2010") else ("全部可用期" + ("" if ser in ("total_new", "ipca_olsmu_net") else "(2004-)")),
               "月数": len(y), "原始年化均值%": round(y.mean() * 1200, 2),
               "FF6 alpha%(t)": fmt(f6["alpha年化%"], f6["t(alpha)"])}
        for bm in ["(i) SDF", "(ii) 选中节点"]:
            for g in ["MOM", "NOMOM", "NOMOMREV", "ALL"]:
                for v in ["A", "A0", "B", "Bcv"]:
                    x = r[(r.series == ser) & (r.window.str[:2] == win[:2]) & (r.group == g) &
                          (r.version == v) & (r.benchmark == bm)]
                    if len(x):
                        x = x.iloc[0]
                        row[f"{bm.split()[0]}|{g}|{v}"] = fmt(x.alpha年化pct, x.t_alpha)
                        row[f"{bm.split()[0]}|{g}|{v}|R2"] = round(x.R2, 3)
        rows.append(row)
kt = pd.DataFrame(rows)
kt.to_csv(OUT / "key_table_d3_scaled.csv", index=False)

for bm in ["(i)", "(ii)"]:
    for v in ["A", "A0", "B", "Bcv"]:
        cols = ["序列", "窗口", "原始年化均值%", "FF6 alpha%(t)"] + \
               [f"{bm}|{g}|{v}" for g in ["MOM", "NOMOM", "NOMOMREV", "ALL"]]
        sub = kt[[c for c in cols if c in kt.columns]].dropna(axis=0, how="all", subset=cols[4:])
        r2 = kt[[f"{bm}|{g}|{v}|R2" for g in ["MOM", "NOMOM", "NOMOMREV", "ALL"]]]
        sub = sub.copy()
        sub["R2(MOM/NOMOM)"] = r2.iloc[:, 0].astype(str) + "/" + r2.iloc[:, 1].astype(str)
        md.append(f"\n### 基准 {'(i) SDF 单因子' if bm == '(i)' else '(ii) 选中节点'}，版本 {v}（深度3，深度缩放）\n")
        md.append(mdt(sub))

# 表 2：SDF 概况
cols = ["config", "group", "version", "n_nodes", "delta", "c2", "K", "crit_value", "sr_est", "sr_2010plus",
        "rms_alpha_nodes_2010plus", "rms_mean_nodes_2010plus", "net_weight_over_gross",
        "ff6_b_mktrf", "ff6_b_smb", "ff6_b_hml", "ff6_b_rmw", "ff6_b_cma", "ff6_b_umd", "ff6_R2"]
md.append("\n### SDF 概况（全部配置）\n")
md.append(mdt(sdf[cols].round(3).assign(c2=sdf["c2"].map(lambda v: f"{v:.0e}"))))

# 表 3：稳健性，(i) SDF，total_new / core_net，2010+
rr = res[(res.lag == 4) & (res.benchmark == "(i) SDF") & (res.window == "2010+") &
         (res.series.isin(["total_new", "core_net", "smallcap_on_rev_net"]))]
piv = rr.assign(v=rr.apply(lambda x: fmt(x.alpha年化pct, x.t_alpha), axis=1)).pivot_table(
    index=["config", "group"], columns=["series", "version"], values="v", aggfunc="first")
piv.to_csv(OUT / "robustness_table.csv")
md.append("\n### 稳健性：(i) SDF，2010+，alpha%(t)\n")
md.append(mdt(piv, index=True))

# 表 4：超参灵敏度范围（主配置）
gg = grid[grid.config == "d3_scaled"]
sens = gg.groupby(["group", "version", "series"]).agg(
    alpha_min=("alpha年化pct", "min"), alpha_max=("alpha年化pct", "max"),
    t_min=("t_alpha", "min"), t_max=("t_alpha", "max"), R2_max=("R2", "max"),
    sr_sdf2010_min=("sr_sdf_2010plus", "min"), sr_sdf2010_max=("sr_sdf_2010plus", "max")).round(2)
sens.to_csv(OUT / "sensitivity_ranges_d3_scaled.csv")
md.append("\n### 超参灵敏度（深度3缩放；K∈{10,15,20,30,40} × delta 7 档 × c2 6 档，全部在估计样本上重估）\n")
md.append(mdt(sens, index=True))
sub = gg[(gg.c2 == 1e-4) & (gg.K.isin([10, 20, 40])) & (gg.series == "total_new") & (gg.version == "A")]
md.append("\n### total_new 在 K∈{10,20,40} × delta 下的 alpha%(t)（版本 A，c2=1e-4）\n")
md.append(mdt(sub.assign(v=sub.apply(lambda x: fmt(x.alpha年化pct, x.t_alpha), axis=1))
          .pivot_table(index=["group", "delta"], columns="K", values="v", aggfunc="first"), index=True))
(OUT / "summary_tables.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
