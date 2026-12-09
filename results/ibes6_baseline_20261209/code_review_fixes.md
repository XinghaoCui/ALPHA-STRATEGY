# 采纳脚本审查修复日志（2026-12-09）

裁决 BLOCK（P0×1/P1×1/P2×3）。逐项修复 + 按负责人要求扩三变体消融。

- **P0-1**（Series.equals(Index) 恒假→必崩）：改 `pd.PeriodIndex(g["per"].values).equals(WIN)`（Index对Index，同 core_window:171 模式）。✅
- **P1-1**（闸门缺项）：gate() 扩为 {Sharpe,CAGR,MDD}×{ibes6,base5,four_leg} 对 H8 summary（1e-6）；+ 读 h8_replacement_reconciliation.csv 断言 max_resid_identity≤1e-10 且 n_margin_violations==0（四变体实测=0）。✅
- **P2-1**（早/晚段与H8差一月）：segments 早/晚段改 H8 口径（实现月 2015-02..2020-01 / 2020-02..2025-11，formation<2020 切），标签明示；保留 P1/P2/P3/弱段/近年/逐年。✅
- **P2-2**（manifest硬编码+bootstrap口径）：Sharpe 动态 f-string 注入；bootstrap 标注 core_window.block_bootstrap seed20261209（H8用c1实现，CI略异点估同）。✅
- **P2-3**（ADOPTION报告缺/caliber丢）：write_report() 产出 ADOPTION.md；summary 保留 caliber 列。✅

## 负责人新增要求（扩三变体）
- 三变体 base5 / four_leg(remove_small_cash) / ibes6(replace_small_ibes6)，各自全指标+分段+FF6(NW3/4/5)+IPCA K5/K6+FF6+AP10_B。
- 三组 bootstrap：**ibes6−four_leg（IBES纯增量，关键）**、four_leg−base5（删小盘效应）、ibes6−base5（总替代）。
- 不重跑回测（H8已做且经审查），仅从落盘月度独立复算（评分要求的独立验证，非重复）。

## 放行
- 审查员已实跑验证下游路径（p01/FF6/IPCA/bootstrap）n=130 无错位。
- 修复后脚本内置三变体闸门对账 H8 summary + reconciliation；运行通过即独立复算验收。