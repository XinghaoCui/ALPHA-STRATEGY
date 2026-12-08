# 数据转换与依赖血缘

1. WRDS 原始 CRSP CIZ 日表、历史证券身份及退市事件 → v10 手册所述清洗、退市合成和年度合并 → `CRSP/crsp_clean_daily.parquet`。授权清洗版为 Level 3 的起点。
2. `canonical_market_cache.aggregate_month` 用日历、日收益与 FF3 构造年度月观测。 `canonical_panel_cache.assemble` 在截至形成收盘时限定证券状态、链接与会计报告，构建 Canonical L10 和下一实现月 `holding_return`。
3. `canonical_nodes_fast.score` 枚举 36 组和有序路径，以形成市值、资格收益和月 RF 生成候选矩阵。 `canonical_production_fit.fit_stage` 与 `canonical_hierarchy.estimate_hierarchy` 只读取 1985–2014 候选。 `canonical_benchmark.score_test` 绑定冻结版本重建测试月因子及 SDF。
4. 另一路从 P03 历史信号、冻结目标及已归档重放产生五腿账和组合父订单，`p03_capital_ledger.build_ledger` 产出 PB 与 Reg T 月度账本。旧月标签按实际实现月对齐，账本超额收益保存为 `excess_total`。
5. 官方 French 两份 zip 经 `baseline.french` 转小数后形成 FF6。 `reproduce.py` 验证 FF6、P03 两资本及 AP10_B 的 131 月主键，通过后执行正式 OLS/HAC 与 Stage 2 统计。五腿日账、费用汇总和资本项目单独复核。
6. 历史阶段来源的完整路径、行数、主键、范围、SHA-256、已记录缺失和历史版本见相邻 CSV。出于授权边界，交付只含代码、汇总和证据，不含成份股逐行授权数据。

