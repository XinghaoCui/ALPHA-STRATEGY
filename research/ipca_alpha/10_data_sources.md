# 数据来源与版本

唯一数据根为 `E:\Alpha lab data\Data\Data`。仓库 Data 是指向该目录的 junction。16_data_manifest.json 列出实际路径、字节数、SHA256、可读表的字段、行列数、日期和缺失率。Compustat/raw/_manifest.json 的 written_at 是文件记录或回填，部分条目明确为 backfilled。实际发布日、首次可见财报版本和全量原始冷启动血缘仍待认证。

| 数据 | 路径（数据根相对） | 粒度和连接键 | 阶段及用途 |
|---|---|---|---|
| CRSP CIZ 派生交易表 | CRSP/crsp_clean_daily.parquet | 证券日 permno/date | Phase 1–2、2.5、7.2。月末形成、股票收益、自然月路径 |
| CRSP 证券史 | Compustat/raw/crsp_secinfo.parquet；Supplement_data_IPCA/crsp_endpoint_security_history.csv | PERMNO 加有效区间 | 上游资格及定向路径证据 |
| 事件补件 | Supplement_data_IPCA/crsp_stkdelists_allpermno_2000_2025.csv | PERMNO 和退市事件日期 | 2.5 与 7.2 验证终止及事件附着。配套 SQL 作为文本证据 |
| 财报年／季 | Compustat/{clean,raw}/comp_funda.parquet、comp_fundq.parquet | GVKEY、DATADATE，原表还含报表筛选属性 | 年报喂入 L18，季报用于源清点和其他历史策略特征 |
| 身份辅助表 | Compustat/raw/comp_company.parquet、comp_security.parquet、comp_sec_history.parquet、comp_sec_idhist.parquet | GVKEY 以及证券发行标识／有效区间 | 身份证据，实际列见数据清单 |
| 有效链接 | Compustat/link.parquet | PERMNO↔GVKEY，带有效起止日和匹配方法 | Phase 2、2.5 |
| RF | CRSP/ff_factors_daily.parquet | date | 交易窗口及自然月各自按日复利 |
| P01–P04 | results/fiveleg_improvement_20261201/ | 阶段、账本或腿标识、日期 | 历史冻结交易和资本记录。P03 PB 对应主收益，P02 四腿为重配比较 |
| 补件 | Supplement_data_IPCA、L36_supplement | 依交付表 | 定向审计和可行性；L36 正式构造认证 0/36 |

Phase 2 的版本证据是 data_version_manifest.json，Phase 2.5 的最终资格目录包含候选面板签名，Phase 7.2 的 input_manifest.json 单独锁定自然月使用的数据及 Panel A。P01–P04 的生产档案以自身记录为准。历史源只按原签名追溯，_legacy 从本次研究输入排除。
