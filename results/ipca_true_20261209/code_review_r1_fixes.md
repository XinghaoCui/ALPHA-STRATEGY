# R1 审查修复日志（2026-12-09）

裁决：BLOCK（P0×2、P1×1、P2×12）。逐项处置如下；修复后轻量测试全绿才进入阶段1/2。

## P0（已修）
- **P0-1** B 族部署窗前月份 KeyError：`risk_leg_targets` passthrough 条件改为
  `t not in art["z"] or t < LEG_START`（ipca_true_experiment.py）。部署窗前腿保持生产 EW，
  仅供热身；评分窗不受影响。反例测试 `test_risk_leg_targets_pre_deploy_passthrough`
  （t=2005-01-31 有 z 无风险工件 → passthrough）。PREREG §2 已冻结该规则。
- **P0-2** 4 腿 frozen_outer 含 ipca 列 → KeyError：新增 `frozen_outer_weights()`，
  4 腿删 ipca 预算逐行重归一（NaN 热身保持）；PREREG §2 先冻结规则再实现；
  主循环加 `weights.columns ⊆ books` 守卫。反例测试 `test_frozen_outer_four_leg_renorm`。

## P1（已修）
- **P1-1** summary 缺算术超额/偏度/最长水下：每变体每模式直接取 `p01.stats_block` 全块
  并入 summary（保留原键），交付与 PREREG §5.2 一致。

## P2（处置）
1. B1 截负代理写入 PREREG 正文（Σ PD ⇒ EW 回退不可达，已注明）。✅
2. B2 空头侧 μ 方向：**审查前已自行修复**（μ_side = 侧方向×z，空头 −z），PREREG 已更新，
   方向性反例测试 `test_signalmv_short_side_direction`。审查员读到的是修复前快照。✅
3. 跨源包含断言前置：部署月模型 permno 全集 ⊆ 生产列 + 形成日 ⊆ 生产日历，开跑即查。✅
4. AP10_B 存在性守卫（缺失则跳过联合基准并打印披露）。✅
5. natural_month_labels 补 tot_ret≥−1 守卫（她的 bad_ret 判据）+ 自检反例。✅
6. min-50 近似披露入 manifest caveats；阶段1 audit 核实。✅
7. fit_audited 传真实 yy，training_diagnostics.csv 的 SSE 与她的诊断同口径可直接比。✅
8. PREREG 注明 K6 同闸门。✅
9. verify 容差统一 1e-10；外部锚用全精度 29.764561258808463、容差 1e-6 bp；PREREG §5.8 同步。✅
10. DSR excess 口径写入 PREREG §5.7。✅
11. 基线闸门显式按 variant/outer_mode 取行，不再依赖排序。✅
12. 补 accounting_available_at 前视审计（逐 chunk future==0 断言 + audit 列）。✅

## 审查员要求补的反例（全部已加）
a) 部署窗前 passthrough（P0-1）✅
b) 4 腿 frozen_outer 列/归一/NaN（P0-2）✅
c) fm_b 训练窗截止（窗外 +100 极端收益不入 b）✅
d) rolling_D 未来扰动不变性 ✅
e) C1 frozen covf 取 regime 首月 ✅
f) hac_regression 缺月 raise ✅

## 放行条件核对
- 修复后：`ipca_true_experiment.py --dry-run` + `test_ipca_true.py` + `ipca_true_model.py --self-test` 全绿。
- 然后阶段1 --full（忠实度闸门 K5/K6 corr≥0.99）→ 阶段2 --full（基线同一性硬闸门）→ verify 全绿。