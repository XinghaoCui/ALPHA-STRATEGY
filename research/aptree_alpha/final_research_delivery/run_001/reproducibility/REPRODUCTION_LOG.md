# 终版复现记录

| 级别 | 实际结果 | 日志 |
|---|---|---|
| 1 | 正式统计与归因通过，检验输出和历史对照全数一致至容差 | `level1.log` |
| 2 | 冻结评分按字节相同，PowerShell 终版入口含统计、单元与异常输入测试通过 | `level2.log`、`clean_delivery.log` |
| 3 | 从指定授权清洗数据完成市场缓存、面板、剪枝、独立留出评分与统计，评分按字节相同 | `level3.log`、`cube_comparison.log`、`level3_inference.log` |
| 归因 | 历史输入哈希、655 腿月、418,093 父订单及两个资本账本独立核对 | `attribution_source_validation.log` |

见 [详细清洁运行验收](../code_audit/CLEAN_RUN_LOG.md)。原始 v10 清洗之前的下载不属于本次运行。

