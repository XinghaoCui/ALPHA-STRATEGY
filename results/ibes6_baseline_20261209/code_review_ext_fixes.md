# 扩展批次审查修复日志（2026-12-10）

裁决 BLOCK（P0×1/P1×8/P2×9）。逐项修复：

- **P0-1** mu4/zib 改用 `signal_panel()`=prepare(None,None)+active列过滤（与ipca_true/生产同口径）；
  signal_books/容量/orth_book 执行仍用2010-2025面板 dB；两面板串行 del+gc。warmup截断问题随之消失。
- **P1-1** 正交残差含截距：`(y−ȳ)−β(x−x̄)`。
- **P1-2** gate FAIL → 写 orth_gate.csv 后 return（停车）。
- **P1-3** 加收益相关闸门：ibes6自然月net vs 四腿等权复合net Pearson，并入 gate（|ρ|<0.3 双条件）。
- **P1-4** B 加 block_bootstrap(orth vs base_new, seed20261209) + H8口径早/晚分段 → orth_summary.csv。
- **P1-5** base_new {sharpe,cagr,mdd} 对 adoption_summary ibes6 ≤1e-6 + 月度net对 adoption_monthly ≤1e-10，不符raise。
- **P1-6** breakeven 主口径=FF6 NW5 alpha（adoption_ff6 ibes6 lag5），双列总超额口径；√AUM推导保留。
- **P1-7** 参与率标AUM（$1e8与breakeven）；small vs ibes6 参与率对照（leg_participation）；AUM-Sharpe曲线
  （AUM∈{10M,50M,100M,300M,1B,breakeven}，net−imp0·√AUM/12）→ capacity_aum_sharpe.csv。
- **P1-8** blend 加逐年分段。
- **P2-1** β 用 np.var(mkt,ddof=1)。**P2-2** 同跌行只留本w blend_own。**P2-3** blend 窗口 PeriodIndex 守卫。
  **P2-4** 相关零方差/非有限守卫+报n_eff。**P2-5** z_panel permno⊆生产列断言。**P2-6** W列序/预算/非small逐位+exp.index+det.net≈ls_net 断言。
  **P2-7** ADV缺失跳过占比 skipped_frac 披露+adv_median。**P2-8** [5] load_crsp start=2009-12-01；docstring改"单进程串行多次列式读取"。**P2-9** 删未用 iv3_weights import。

## 复审说明
MCP builtin 断开，无法再派独立复审会话。修复均按 code_review_ext.md 精确处方实施；
正确性由内置闸门自证：base_new 对冻结采纳逐位复算（≤1e-6/1e-10）、窗口/列集/预算断言、gate停车。
运行顺序：blend(A) → orth(B/C) 串行。