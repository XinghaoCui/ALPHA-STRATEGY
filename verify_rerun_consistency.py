"""审计修复后全量重跑一致性核验（只读 results/ CSV，不载原始数据）。

核验项：
  1. 跨引擎 FIM 恒等：rerun O2 == execution V0 == regime 固定O2（同 cost_series 口径）。
  2. 隐含成本恒等式：portfolio_momentum V1 (ann−净_ann)/(24·turnover)==COST。
  3. evaluate vs build_ls 换手一致（raw_momentum）。
  4. daily IPCA 净行 == ipca_recent choice 净夏普（P1-B 修复）。
  5. RESULTS.md §26 表头含「名义本金K($)」、该节不含「因子数K」（P1-Q）。
  6. factor_ic_daily.csv 含 NW-t 列且 M 类 |NW-t|<|naive-t|（P1-G）。
  7. dashboard.html MathJax onerror 回退存在（P1-V）。
用法：PYTHONIOENCODING=utf-8 py verify_rerun_consistency.py
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "results"
OK = True


def check(name, cond, detail=""):
    global OK
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        OK = False


# 1. 跨引擎 FIM 恒等
cv = pd.read_csv(R / "sota_costv2_stats_u3000.csv")
o2 = cv[(cv["对象"] == "O2(B2)") & (cv["K"] == 1e6)].iloc[0]["FIM净夏普"]
ec = pd.read_csv(R / "execution_capacity_stats_u3000.csv", index_col=0)
v0 = ec.loc["V0 基线(B2 56/24/20)", "FIM净夏普"]
rg = pd.read_csv(R / "regime_switch_stats_u3000.csv", index_col=0)
r0 = rg.loc["固定O2(B2)", "FIM净夏普"]
check("1 跨引擎FIM恒等 O2==V0==regime", abs(o2 - v0) < 0.01 and abs(o2 - r0) < 0.01,
      f"O2={o2:.4f} V0={v0:.4f} regime={r0:.4f}")

# 2. 隐含成本恒等式（V1 纯动量多空，无 overlay）
pa = pd.read_csv(R / "portfolio_momentum_stats.csv", index_col=0)
v1 = pa.loc["动量多空"]
implied = (v1["ann"] - v1["净_ann"]) / (24 * v1["turnover"])
check("2 隐含成本==10bp", abs(implied - 0.0010) < 1e-6, f"implied={implied*1e4:.4f}bp")

# 3. evaluate vs build_ls 换手（top3000 口径，output/univ3000）
fs_path = Path(__file__).resolve().parent / "output" / "univ3000" / "factor_summary.csv"
fs = pd.read_csv(fs_path, index_col=0) if fs_path.exists() else None
tv = pd.read_csv(R / "momentum_targetvol_series_u3000.csv", index_col=0, parse_dates=True)
to_eval = float(fs.loc["raw_momentum", "turnover"]) if fs is not None else np.nan
to_build = float(tv["base_to"].mean())
check("3 evaluate换手==build_ls换手", fs is not None and abs(to_eval - to_build) < 0.01,
      f"evaluate={to_eval:.4f} build_ls={to_build:.4f}")

# 4. daily IPCA 净行 == choice 净夏普
dr = pd.read_csv(R / "daily_rebalance_stats_u3000.csv", index_col=0)
ips = pd.read_csv(R / "ipca_recent_summary.csv", index_col=0)
k15 = int(ips.loc["15y", "K星"])
ch = pd.read_csv(R / "ipca_recent15y_choice_20220101.csv", index_col=0)
ipca_daily = dr.loc["IPCA K*切线(月频OOS,净)", "净夏普2022+"]
ipca_choice = ch.loc[f"IPCA_K{k15}", "净_sharpe"]
check("4 daily IPCA净==choice净", abs(ipca_daily - ipca_choice) < 0.005,
      f"daily={ipca_daily:.4f} choice={ipca_choice:.4f}")
check("4b daily IPCA 2011+/2016+为NaN",
      pd.isna(dr.loc["IPCA K*切线(月频OOS,净)", "净夏普2011+"])
      and pd.isna(dr.loc["IPCA K*切线(月频OOS,净)", "净夏普2016+"]))

# 5. RESULTS.md K 标签
txt = (R / "RESULTS.md").read_text(encoding="utf-8")
sec26 = txt.split("\n## 26.")[1].split("\n## 27.")[0] if "\n## 26." in txt else ""
check("5 §26含名义本金K($)", "名义本金K($)" in sec26)
check("5b §26不含因子数K", "因子数K" not in sec26)

# 6. 日频 IC NW-t
ic = pd.read_csv(R / "factor_ic_daily.csv")
check("6 NW-t列存在", "IC_t_NW" in ic.columns and "RankIC_t_NW" in ic.columns)
m = ic[ic["freq"] == "M"]
check("6b M类多数|NW-t|<|naive-t|",
      bool((m["RankIC_t_NW"].abs() < m["RankIC_t"].abs()).mean() > 0.75),
      f"占比{(m['RankIC_t_NW'].abs() < m['RankIC_t'].abs()).mean():.2f}（少数因子IC负自相关→NW更大，属正常）")

# 7. dashboard MathJax onerror
html = (R / "dashboard.html").read_text(encoding="utf-8")
check("7 MathJax onerror回退", "onerror=" in html and "cdn.jsdelivr.net" in html)

print("\n==== 一致性核验:", "ALL PASS" if OK else "存在 FAIL", "====")
raise SystemExit(0 if OK else 1)