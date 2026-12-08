# 数据访问要求

- **统计复现**。在 `ProjectRoot` 保留 `INPUT_DATA_MANIFEST.csv` 列明的冻结策略、因子、原始 French zip、历史对照结果及归因账。历史结果文件仅用于比较，实际结果从月序列复算。第三方需持有 P03 档案的内部授权。
- **基准复现**。另提供 `cache/aptree_alpha/canonical_l10_test_panels_v1/YYYY-MM.parquet`（2015-02 至 2025-12）、冻结清单和 `DataRoot/CRSP/ff_factors_daily.parquet`。测试面板含逐证券授权数据。
- **端到端 AP-tree**。使用 `DataRoot/CRSP/crsp_clean_daily.parquet`、`CRSP/ff_factors_daily.parquet`、`Compustat/clean/comp_funda.parquet`、`Compustat/link.parquet`、`Compustat/raw/crsp_secinfo.parquet` 以及冻结 CIZ 退市文件 `cache/aptree_alpha/phase_04_07/run_001/crsp_daily_raw/_delist.parquet`。退市事件来自 `Supplememt_data_APT/CRSP_RAW.rar` 中同名条目。指定版本的 SHA-256 在来源清单中。为核对 P03 RF，可取得 `_legacy/CRSP/ff_factors_daily.parquet`，这一历史归档快照月复利与 P03 一致。

WRDS CRSP/Compustat 数据由有权限的研究者提供。新版文件与冻结版数值可能不同，需按历史指纹获取。终版复现起点是已明确指定的 v10 清洗数据，并保留 RESTATED 的信息版本限制。P03 的早期代码与重放输入走内部授权及历史存档，真实券商明细和 2025 年后有效交易数据在已审范围缺失。

