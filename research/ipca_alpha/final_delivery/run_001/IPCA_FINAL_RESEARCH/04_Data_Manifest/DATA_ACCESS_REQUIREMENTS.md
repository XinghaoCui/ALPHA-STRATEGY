# 合法数据及访问需求

权威数据根按 DATA_HASH_MANIFEST.csv 的 relative_path 放置。必需文件为 CRSP 日频和 RF、Compustat 清洗年报及季度、有效期 Link 与自然月事件 CSV。WRDS、CRSP 和 Compustat 的机构账户与许可由复现者自行取得，能访问最新数据不能保证能取得同一历史快照。受限资料按单位许可本地保管。

R1/R2 的证据根需要精确签名的 M1_candidate_A/B.parquet、Phase 7.2 natural_month_label_audit.parquet、同阶段评价载荷和参考回归表、P03 PB 账本、Phase 7.4 正式抽样统计、Phase 7.5/7.6 报告所列输入及 Phase 8 正式诊断。Phase 8 原样重跑还需要 Phase 6.2 逐股票标记与已执行仓位、Phase 7.3 持仓键。确切相对位置由 BASELINE_INPUT_HASH_MANIFEST.json 及追溯表提供，CLI 每条读取按角色标识。

本地交付的论文、聚合统计和研究源码用于依法审阅。原始及受限证券级数据、WRDS 凭据、训练或因子检查点目录和独立虚拟环境均在交付包之外。公开分发也需核对项目代码与结果的授权。
