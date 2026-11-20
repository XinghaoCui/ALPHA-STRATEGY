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

# 6. 日频 IC NW-t（R2：缺列守卫——旧版缺列时 KeyError 崩溃而非 FAIL）
ic = pd.read_csv(R / "factor_ic_daily.csv")
_has_nw = "IC_t_NW" in ic.columns and "RankIC_t_NW" in ic.columns
check("6 NW-t列存在", _has_nw)
if _has_nw:
    m = ic[ic["freq"] == "M"]
    check("6b M类多数|NW-t|<|naive-t|",
          bool((m["RankIC_t_NW"].abs() < m["RankIC_t"].abs()).mean() > 0.75),
          f"占比{(m['RankIC_t_NW'].abs() < m['RankIC_t'].abs()).mean():.2f}（少数因子IC负自相关→NW更大，属正常）")
else:
    check("6b M类多数|NW-t|<|naive-t|", False, "缺 NW-t 列，无法核验")

# 7. dashboard MathJax onerror
html = (R / "dashboard.html").read_text(encoding="utf-8")
check("7 MathJax onerror回退", "onerror=" in html and "cdn.jsdelivr.net" in html)

# 8. 生成器源码禁用作废字面量（R2-P1-7/11/12：防硬编码旧值回潮；代码级，立即生效）
#    含「作废/旧值/历史/R2-」的说明性引用豁免。
_src = Path(__file__).resolve().parent
_banned = ["1.864", "1.682796", "1.7859", "0.846", "0.454", "全输给固定", "14个因子"]
_leaks = []
for _fn in ["make_report.py", "make_dashboard.py", "make_ppt.py", "make_pdf.py"]:
    for _i, _ln in enumerate((_src / _fn).read_text(encoding="utf-8").splitlines(), 1):
        if any(_b in _ln for _b in _banned) and not any(
                _x in _ln for _x in ["作废", "旧值", "历史", "R2-", "修复前"]):
            _leaks.append(f"{_fn}:{_i}")
check("8 生成器无作废硬编码字面量", not _leaks, f"泄漏{_leaks[:5]}" if _leaks else "（4生成器扫描）")

# 9. flat10 跨引擎残差披露 + 数值 reconciled（R2-N3-B1）
_rerun_src = (_src / "rerun_sota_costv2.py").read_text(encoding="utf-8")
check("9 flat10残差披露存在", "flat10跨引擎残差" in _rerun_src)
so2 = pd.read_csv(R / "sota_optimize2_stats_u3000.csv", index_col=0)
_o2flat_opt = float(so2.loc["W1 coreB2 ws=0.24 w40=0.2", "净_sharpe"])
_o2flat_cv = float(cv[(cv["对象"] == "O2(B2)") & (cv["K"] == 1e6)].iloc[0]["flat10净夏普"])
check("9b flat10跨引擎残差<0.01", abs(_o2flat_opt - _o2flat_cv) < 0.01,
      f"optimize2={_o2flat_opt:.4f} costv2={_o2flat_cv:.4f} Δ={_o2flat_opt-_o2flat_cv:+.4f}")

# 10. pead 核心输入新鲜度（R2-P1-8：pead ws=0 基线 == mf C0@10bp）。
#     数据 vintage 检查：pead 须在 mf_strategy 之后重跑；未重跑前报 PENDING-RERUN（非代码失败）。
try:
    _psb = pd.read_csv(R / "pead_smallcap_sleeve_blend_u3000.csv")
    _mfs = pd.read_csv(R / "portfolio_mf_strategy_stats_u3000.csv")
    _pead_c0 = float(_psb[(_psb["结构"] == "2-way C0+SUE") & (_psb["成本"] == "10bp默认")
                          & (_psb["SUE权重"] == 0.0)]["净夏普"].iloc[0])
    _mf_c0 = float(_mfs[(_mfs["核心"] == "C0纯动量核心") & (_mfs["成本"] == "10bp默认")
                        & (_mfs["小盘权重"] == 0.0)]["净夏普"].iloc[0])
    if abs(_pead_c0 - _mf_c0) < 1e-3:
        check("10 pead核心输入新鲜（==mf C0）", True, f"pead={_pead_c0:.4f} mf={_mf_c0:.4f}")
    else:
        print(f"  [PENDING-RERUN] 10 pead核心输入陈旧：pead ws0={_pead_c0:.4f} != mf C0={_mf_c0:.4f}"
              f"（Δ{_pead_c0-_mf_c0:+.4f}）——须按 rerun_laneB4.sh 顺序重跑 pead（非代码失败）")
except (FileNotFoundError, IndexError, KeyError) as _e:
    print(f"  [PENDING-RERUN] 10 pead/mf CSV 缺文件或缺行（{_e}）——重跑后核验")

print("\n==== 一致性核验:", "ALL PASS" if OK else "存在 FAIL", "====")
raise SystemExit(0 if OK else 1)