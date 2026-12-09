"""几种组合结构在同一风险水平下的比较（2010+，191 月）。
按同学最终权重的相对比例重新归一化，再整体缩放到与 total_new 相同的年化波动。
夏普和 alpha 的 t 值不受缩放影响；年化收益、最大回撤、alpha 数值是在同波动下的口径。"""
import sys, pandas as pd, numpy as np
sys.path.insert(0, "/path/to/quant_lab/class/analysis")
from ff6_alpha import forward_monthly_factors, regress, FACTORS
from pathlib import Path
s = pd.read_csv("/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv", index_col=0, parse_dates=True).loc["2010":]
FF5 = "/path/to/quant_lab/class/data_views/full/Compustat/raw/ff_fivefactors.parquet"
d = pd.read_parquet(FF5, columns=["date"])["date"]
F = forward_monthly_factors(Path(FF5), pd.DatetimeIndex(d.groupby(d.dt.to_period("M")).max().values))
W = {"core_net": 0.448, "smallcap_on_rev_net": 0.192, "wq40_net": 0.16, "ipca_olsmu_net": 0.20}
CFG = {"只有动量组合": ["core_net"],
       "动量+小盘隔夜反转": ["core_net", "smallcap_on_rev_net"],
       "动量+小盘+IPCA（去掉WQ40）": ["core_net", "smallcap_on_rev_net", "ipca_olsmu_net"],
       "动量+小盘+WQ40（去掉IPCA）": ["core_net", "smallcap_on_rev_net", "wq40_net"],
       "现状（四部分）": list(W)}
target = s["total_new"].std()
rows = []
for nm, cols in CFG.items():
    ws = np.array([W[c] for c in cols]); ws = ws / ws.sum()
    r = (s[cols] * ws).sum(axis=1)
    r = r * target / r.std()
    c = (1 + r).cumprod(); dd = (c / c.cummax() - 1)
    f6 = regress(r, F[FACTORS], 4)
    sub = {lab: r.loc[a:b].mean() / r.loc[a:b].std() * np.sqrt(12) for lab, a, b in
           [("夏普10-15", "2010", "2015"), ("夏普16-20", "2016", "2020"), ("夏普21-25", "2021", "2025")]}
    rows.append({"结构": nm, "权重": " / ".join(f"{c.split('_')[0]}{w:.2f}" for c, w in zip(cols, ws)),
                 "年化%": r.mean() * 1200, "波动%": r.std() * np.sqrt(12) * 100,
                 "夏普": r.mean() / r.std() * np.sqrt(12), "最大回撤%": dd.min() * 100, "最差月%": r.min() * 100,
                 "FF6_alpha%": f6["alpha年化%"], "t": f6["t(alpha)"], **sub})
out = pd.DataFrame(rows)
out.to_csv(Path(__file__).resolve().parent / "config_table_2010.csv", index=False)
pd.set_option("display.width", 250)
print(out.round(2).to_string(index=False))
