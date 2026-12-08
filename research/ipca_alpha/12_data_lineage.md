# 数据血缘

1. `research/ipca_alpha/audit_data.py` 和 Phase 1 latest_data_inventory.csv 固定最新数据、模式和时间范围。原始 CRSP 提取器的本地副本在数据根 `Code/_crsp/DataExtraction.py`，其源文件指纹见 Phase 7.2 input_manifest.json。
2. `factors.prepare` 构造月末历史合格股票，交易所 1/2/3、绝对价格至少 5、价格及滞后市值齐全，市值前 3000。形成后持有路径仍须独立核验。
3. `data_loader.merge_comp_crsp` 把证券和公司映射后做报告可用日的 as-of。约定 `avail=datadate+6 months` 用于年报，stale 年报上限 549 日。形成期公司身份修复见 `missing_data/formation_gvkey_repair.py` 的 audit、repair 与 validate。
4. `characteristics.all_chars_ext` 聚合三项价格和十五项财务特征，`build_panel` 与 `standardize` 做当月截面处理。Phase 2 的 `phase2_panel.main` 衔接到有日期和标签字段的面板。
5. `factor_eval.forward_returns_delayed` 按执行窗口聚合股票收益，`phase2_panel.main` 同窗复利 RF。2.5 的 `freeze_return_eligibility.audit_crossings` 与 holding_return_final 处理事件证据及 257 个候选键。
6. `estimate_panel_ipca.preflight / estimate` 在已形成工具上的有效标签子集建矩。组合阶段 `portfolio_alpha_phase7_2/run.py:labels` 使用同一冻结形成工具重新定自然月标签及风险评估时钟。
7. `portfolio_alpha_phase7_2/run.py:observed_capital / regression` 将 P03 资本超额与实现因子对齐。Phase 7.3 重核账本与覆盖，Phase 7.4–7.6 的 common.py、bootstrap.py、attribution.py、stability.py 延续同一冻结输入。

日期、ID 和共同键验证的可执行部分在 scripts/verify_archive.py。函数行区间和所有可解析调用在 CODE_FUNCTION_INDEX.csv。
