# F-H10 闸门修复快审

**裁决：放行重跑。P0=0 P1=0 P2=4**（另1项范围外）
测试 56/56 OK EXIT=0（f_h10 32＝原27+新5；analysis 24）。dry-run EXIT=0，6变体 max_unexplained_deviation 均 1.11e-16。
探针 Temp/alphalab_audit_verify/probe_h10_gate_fix.py：手工±1/n目标＋直调生产 target_book（绕开 build_books）。

1. **代数✅** net=(1−zl)+(−1+zs)=zs−zl，符号对(fidelity:280-282)。探针C zl=.1/zs=.2→net=+.1，反号残差.2>tol；D 仅短置零→net=+.2。
2. **逐行✅** 滤序/px掩码/×nav 对齐 ledger:101-106；execution_prices=d.close(:227)＝闸门 d.close.iloc[i+1](:261)；nav=1、start 扣费前(ledger:87,108)。决策日必为 i0（_month_ends:36≡freq_dates:26，探针A True）；非决策月＝漂移库存，按 check 跳过；若 t≠i0 则名集/±1/n 必 raise（fail-closed）。max_target_diff=0.0。
3. **更强✅** 逐名＋±1/n_side＋归因，tol 1e-12 未放宽。探针B 7/7 raise：×1.05、+1e-6、删名、加名、翻号、零检查日、错时钟。
4. **未触碰✅** 8/10 基线SHA256不变（仅 fidelity/test 变）；ledger/factors/ecm 不在 git modified；SEED:60、BASE_SHARPE:65 行号不变，下游+90行＝新块体量；p03:570、p04:594,610 资本口径同上轮。
5. **值 0.024137931034482807：相容，未证实。** ×290=7.000000000000014；n≤300 内唯一最简 7/290（差4.86e-17＝14ulp）；位级复现 sum(289×1/290)−sum(282×1/290)==v ⇒ 长置零1/短置零8（权重式 decile_target:43）。名数未证实，重跑须核 n_zeroed、min_long≈.996552、min_short≈.972414。

P2 ①第三残差被前两项蕴含（冗余）②`.abs().max()` skipna：置零槽 NaN 穿过（E1 NO RAISE；生产 where→0.0 不可达）③targets_q 缺日静默 continue（E2 n_checked 2→1；不可达）④min_side 无下限断言，大面积置零仍放行→重跑核分布。范围外 f_h08:276 仍旧闸门。
只读：唯一写入＝本报告。