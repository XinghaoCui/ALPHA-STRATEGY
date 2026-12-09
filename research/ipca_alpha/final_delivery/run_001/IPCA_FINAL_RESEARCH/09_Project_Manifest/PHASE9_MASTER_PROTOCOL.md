# ALPHA LAB — FINAL IPCA RESEARCH DELIVERY

# PHASE 9 MASTER PROTOCOL V2.0

## Final Scientific Validation, Global Code Audit, End-to-End Reproducibility and Academic Delivery

---

## 0. FINAL MISSION — 最终任务与执行边界

本任务为 IPCA Alpha Research 的最终研究交付阶段。

本协议整合此前 IPCA Phase 9、Final Protocol Addendum V1.1，以及 AP-tree 最终交付协议 V1.0–V1.2 中适用于本研究的全部通用质量标准。

目标是交付一套面向北京大学 Alpha Lab 课程老师、助教和独立研究人员的完整 IPCA 实证资产定价研究项目。

最终质量标准：

- Accuracy — 准确性。
- Completeness — 完整性。
- Transparency — 透明性。
- Auditability — 可审计性。
- Reproducibility — 可复现性。
- Professionalism — 专业性。

第三方必须能够理解研究、检查数学、定位代码、追踪数据、核验结果，并在合法取得必要数据后重新运行正式研究。

本阶段不是新的模型开发阶段。

不得：

- 重新优化 P03。
- 改变五腿策略配置。
- 搜索更高 Alpha 或更低 p-value。
- 重新启动 L36。
- 虚构或模拟缺乏数据支持的 2026 年收益。
- 自动开展新的预测模型。
- 重启无关历史实验。
- 修改独立 AP-tree 研究。
- 静默覆盖历史冻结代码、数据与结果。

允许为数学正确性、数据准确性及复现性进行必要纠错。任何实质性修复必须在独立版本完成，并重新计算受到影响的正式结果。

最终任务不是维护历史数值不变，而是保证科学研究正确。

---

## 1. PROJECT ROOTS AND EXECUTION CONFIGURATION

原策略与 IPCA 研究项目：

`C:/Users/Han/Projects/ALPHA-STRATEGY`

数据根目录：

`E:/Alpha lab data/Data/Data`

原研究环境：

`C:/Users/Han/Projects/ALPHA-STRATEGY/.venv_ipca/Scripts/python.exe`

独立 AP-tree 项目：

`C:/Users/Han/Projects/ALPHA-APTREE`

AP-tree 项目只允许在必要时进行只读的共同 P03 口径核验，不得修改其文件或重新运行 AP-tree 模型。

首先检查上述路径的真实存在性及当前项目布局。以实际文件为准，不得假定所有历史路径仍然有效。

建议建立独立最终交付目录：

`research/ipca_alpha/final_delivery/run_001/IPCA_FINAL_RESEARCH/`

如果目录已经存在，创建新的版本化运行目录，不得覆盖已有交付。

历史数据、历史研究目录与冻结结果保持只读。

最终复现 Toolkit 不得依赖上述个人绝对路径，必须通过统一配置或 CLI 参数指定数据根和输出目录。

---

## 2. PHASE 8 BASELINE — 最新正式研究状态

首先阅读 Phase 8 全部实际研究报告、源码、结果、验收矩阵、输入输出清单及运行日志。

不得仅依据以下摘要直接生成最终论文。

### 2.1 原自然月主规格

- L18 / K5 / Panel A / NM_B / Restricted IPCA。
- 训练期：2001-08 至 2015-01。
- 评价期：2015-02 至 2025-11。
- 130 个评价月。
- P03 PB 月度 Alpha：约 29.76 bp。
- 算术年化 Alpha：约 3.572%。
- HAC(4) t-stat：历史参考约 3.688。
- 双侧 p-value：约 0.000226。
- K6 为主要敏感性规格。

上述数值均为待核验参考值，不得硬编码为计算输出。

### 2.2 Gate D

Phase 8 最新状态为 FAIL。

已知事实：

- 针对性原始路径审计改善了 2,724 条历史终止路径的日频证据覆盖。
- 完整事件认证与财报历史版本仍不足。
- PERMNO 90507 旧持有窗口收益归属错误得到确认。
- 自然月因子已排除相应问题股票月，具体范围必须依据实际代码确认。
- P03 另有实际持仓路径及来源证据缺口。
- 严格路径和排除问题键的自然月敏感性中，K5/K6 主截距改变均低于 0.27 bp/月。

不得将最后一项推广为所有历史数据缺陷均无实质影响。

必须分别说明对以下对象的影响：

1. 旧持有窗口 Characteristic Alpha。
2. Restricted / Unrestricted IPCA。
3. 自然月 K5/K6 评价因子。
4. P03 Portfolio Alpha。
5. P03 生产持仓及资本账本。
6. Bootstrap 和经济归因。

历史 Gate D FAIL 必须保留，除非存在新增且充分的正式认证证据。

本阶段不重新启动已经完成且仍受外部数据阻断的大规模历史审计。

### 2.3 Extended Holdings Exclusion

Phase 8 状态：PARTIAL PASS。

- 两种排除范围均已完成 0–90% 删除研究。
- 评价月份均保持 130 个月。
- 所有可识别规格 Alpha 点估计为正。
- 部分降幅具有经济意义。
- 预设配对检验经 Holm 校正后未在 5% 水平拒绝零差。
- 两种完整删除均 BLOCKED。

必须从真实结果文件重建完整曲线。

不得将正点估计等同于统计显著。

不得将未拒绝零差描述为已经证明统计等价。

不得强行估计无法满足识别条件的完整删除规格。

### 2.4 Cross-fitting

Phase 8 状态：PARTIAL PASS。

历史参考：

- Two-fold CF-1：44.05 bp/月。
- Two-fold CF-2：44.20 bp/月。
- 相对同口径基准约 +1.94 / +2.08 bp/月。
- 两项差异区间均包含零。
- Five-fold CF-1 方向一致。

这些结果是可核验股票损益贡献的交叉拟合截距，不是完整 P03 PB 资本净 Alpha。

不得将 44.05 / 44.20 bp 与原完整净 Alpha 29.76 bp 直接比较。

完整共享资本净成本及对冲损益的独立截距保持 BLOCKED。

必须验证：

- 证券及发行主体划分。
- Fold 隔离。
- CF-1 固定训练 Gamma。
- CF-2 独立训练 Gamma。
- 被评价股票收益不进入对应实现因子。
- 逐股票损益对账。
- Fold 间同期相关。
- 同步时间区块抽样。
- 截距汇总的数学含义。
- 共享资本及对冲处理边界。

不得重新搜索更有利的 Fold、随机种子或模型定义。

### 2.5 IPCA 第五腿经济价值

Phase 8 状态：PASS，限于历史匹配比较口径。

历史参考：

- P02 年化波动率：6.16%。
- P03 年化波动率：3.05%。
- P02 Sharpe Ratio：0.859。
- P03 Sharpe Ratio：1.348。
- 波动率与 Sharpe 配对差异区间均排除零。

历史直接 Alpha 贡献约为 +11.59 bp/月。

历史五腿减重新配资四腿 Alpha 差约为 −10.34 bp/月，HAC 双侧 p 约为 0.16435。

必须明确：

第五腿主要目的为降低组合风险、改善组合风险收益效率，不要求其具有显著正增量 Alpha。

历史匹配结果支持 P03 风险收益效率改善，但配置、杠杆、净额交易和成本同时变化，不能将全部改善严格因果归属于 IPCA 模型。

不得重新优化第五腿。

### 2.6 2025-12 历史扩展

已重建 2025-11 月末形成特征，并生成 2025-12 历史评价结果。

K5 扩展规格参考 Alpha 为 30.05 bp/月。

保留：

- 130 个月原历史主规格。
- 131 个月历史扩展规格。

两者分别登记模型参数、输入签名、评价月份、统计结果及 Bootstrap。

不得静默改变原历史主规格。

131 个月结果不属于真正前瞻验证。

### 2.7 冻结 Phase 8

生成：

- PHASE8_ACCEPTED_BASELINE.md
- AUTHORITATIVE_SPECIFICATION_REGISTRY.csv
- BASELINE_INPUT_HASH_MANIFEST.json
- PHASE8_RESULT_EVIDENCE_MAP.csv
- PHASE9_MASTER_PROTOCOL.md

如果摘要与实际正式输出不一致，定位真实原因并记录，不得直接选择有利数值。

---

## 3. GLOBAL CODE AND DATA INVENTORY

完整审计 Phase 1–7.6、Phase 8 及其所有正式依赖。

覆盖：

- Python。
- SQL。
- PowerShell。
- 配置文件。
- 数据处理 Manual。
- CRSP / Compustat 清洗程序。
- 特征构建。
- 模型估计。
- 缓存及模型序列化。
- IPCA 软件包及自定义实现。
- P03 生产策略。
- 统计推断。
- 归因。
- 图表与报告生成。
- 第三方依赖。

逐文件记录：

路径、SHA-256、用途、输入、输出、上游依赖、下游依赖、实际调用状态、历史版本、复现必要性。

区分：

1. Production code。
2. Validation code。
3. Diagnostic / Pilot code。
4. Legacy code。
5. Unused code。

建立完整正式研究依赖图。

静态 AST 分析与动态执行证据必须区分，不得仅凭静态代码存在认定已经实际运行。

必须处理历史归档中的 3 条哈希不一致、87 条未定位及 28 条候选歧义引用，或明确登记无法解决的原因及对正式复现的影响。

输出：

- CODE_INVENTORY.csv
- CODE_DEPENDENCY_GRAPH.svg
- CODE_EXECUTION_MAP.csv
- SOURCE_CODE_MANIFEST.csv
- AUTHORITATIVE_FILE_REGISTRY.csv
- HISTORICAL_TO_FINAL_SOURCE_MAP.csv
- UNRESOLVED_PROVENANCE_REGISTER.csv
- REPORT_RESULT_CODE_CROSSWALK.csv

---

## 4. IPCA MATHEMATICAL AND SCIENTIFIC COMPUTING AUDIT

建立完整映射：

数学公式 → 理论来源 → 项目规范 → 代码文件 → 函数 → 代码行 → 测试证据 → 正式结果。

### 4.1 L18 特征

逐项核验：

size、mom、rev、bm、gp、ag、accr、lev、ep、roe、roa、cfo_at、ato、pm、capx_at、issuance、accr_bs、rd_at，以及常数列。

每项记录：

- 经济定义。
- 数学公式。
- 原始字段。
- 数据来源。
- 单位。
- 观察窗口。
- 形成日期。
- 数据可用时点。
- 财务滞后。
- 缺失值处理。
- Winsorization。
- Cross-sectional standardization。
- 股票池资格。

区分 L18 的18项特征及包含常数项后的19维工具向量。

明确原始论文定义与本项目适配性选择。

### 4.2 数据面板与收益时钟

检查：

- 原交易窗口标签。
- 自然月 NM_B 标签。
- P03 实际模拟收益时钟。
- Panel A/B。
- M0–M5。
- CRSP 日收益复利。
- 退市收益归属。
- 终止路径。
- 证券身份。
- 有效期内 PERMNO/GVKEY 链接。
- RESTATED 数据限制。
- 主键唯一性。
- 合并关系。
- 缺失值及隐式填零。
- 形成期和收益实现期隔离。

必须区分数据资格问题与软件实现错误。

### 4.3 Restricted / Unrestricted IPCA

逐项核验：

- Characteristic Alpha。
- Gamma_beta。
- Gamma_alpha。
- Latent Factors。
- Q_t、W_t 和 N_t 权重。
- ALS 目标函数。
- Factor update。
- Gamma update。
- 常数因子。
- QR identification。
- 因子旋转、排序和符号规则。
- Gamma_beta 正交性。
- Gamma_alpha 投影处理。
- 旋转前后拟合值不变性。
- 多初值。
- SSE。
- 收敛容差。
- Fixed-point validation。
- 最大迭代次数。
- 失败初值及接受规则。

使用独立矩阵计算和小规模逐股票人工计算验证核心公式。

不得仅凭模型返回 converged 认定正确。

必须检查矩阵维度、奇异矩阵、非有限数值、数值秩及条件数。

### 4.4 生产端 K9 与评价端 L18/K5

分别核验其真实代码、参数、数学定义和经济目的。

生产端：

- Fama–MacBeth 或历史实际采用的收益预测。
- K9 风险结构。
- 协方差估计。
- 优化器。
- 风险预算。
- 组合约束。
- 目标仓位与交易时钟。

评价端：

- Restricted IPCA。
- 固定训练 Gamma。
- 当期股票实现收益。
- 潜在因子。
- P03 Portfolio Alpha。

不得将事后风险因子描述为事前可交易收益预测。

### 4.5 Phase 8 专项

独立审计：

- Gate D 重新认证。
- 持仓排除排序。
- 删除敞口定义。
- Trace coverage。
- 因子识别条件。
- 共同月份比较。
- Holm 校正。
- Cross-fitting 证券及发行主体隔离。
- Gamma 重估。
- 因子空间比较。
- Fold 收益对账。
- 联合推断。
- 2025-12 扩展。

不得将 Phase 8 的 BLOCKED 规格转化为未经认证的新正式结果。

---

## 5. FINANCIAL LOGIC AND DATA LEAKAGE AUDIT

检查完整金融时间逻辑及生产资本核算。

必须覆盖：

- Look-ahead bias。
- Survivorship bias。
- Data leakage。
- Point-in-time availability。
- RESTATED 与 As-reported 差异。
- 全样本预处理泄露。
- 财报滞后。
- 月末形成与实际成交时钟。
- P02 与 P03 样本一致性。
- P03 五腿目标与实际模拟持仓。
- Gross / Net Return。
- Excess Return。
- RF 单次扣除。
- Trading costs。
- Shared parent-order costs。
- Carry。
- Financing。
- Borrow costs。
- Unborrowable costs。
- Cash and margin interest。
- Basis-roll costs。
- Capital denominator。
- NAV。
- Volatility。
- Sharpe Ratio。

共享费用和资本项目不得被重复扣除，不得任意归属于单腿。

核验 IPCA 与 AP-tree 共用 P03 数据契约：

- 策略版本。
- PB / Reg T 账本。
- 同期收益。
- 资本口径。
- RF 来源。
- 成本规则。
- 样本差异。

不要求两种资产定价模型的 Alpha 相同。

输出：

- DATA_LEAKAGE_AUDIT.md
- FINANCIAL_LOGIC_AUDIT.md
- SHARED_P03_SOURCE_MANIFEST.csv
- P03_RETURN_CLOCK_AND_CAPITAL_CONTRACT.md
- CROSS_PROJECT_CONSISTENCY_REPORT.md

---

## 6. STATISTICAL IMPLEMENTATION AUDIT

### 6.1 Characteristic Alpha

核验：

- Restricted / Unrestricted 对照。
- 联合零假设。
- W_alpha。
- KPS 矩残差抽样构造。
- IID 月份抽样。
- 循环区块抽样。
- L6/L12/L24。
- 随机乘子。
- 目标月份与来源月份。
- 正式复制次数。
- 接受及失败规则。
- Monte Carlo p-value 修正。
- Monte Carlo uncertainty。

采用各历史阶段真实冻结协议。

不得将股票级联合检验与组合层面 Alpha Bootstrap 混为一谈。

### 6.2 Portfolio Alpha

核验：

- OLS 截距。
- 因子系数。
- 完整设计矩阵。
- 样本月份。
- 残差。
- Bartlett HAC(4)。
- HAC(6/12) 敏感性。
- 有限样本修正。
- 正态渐近尾概率。
- t-statistic。
- 双侧 p-value。
- 95% CI。
- 完整 HAC 协方差。
- R²。
- 算术年化。

Annualized arithmetic alpha = 12 × monthly alpha。

不得与 CAGR 混淆。

必须采用独立统计实现与 Statsmodels 或其他可信参考实现交叉验证。

### 6.3 Two-stage Bootstrap

历史正式规格：

L6/L12/L24，各2,000次，共6,000个正式复制槽位。

核验：

- 训练期及评价期分别抽样。
- 循环区块。
- 随机种子规则。
- Gamma 实际重新拟合。
- 评价因子重新构造。
- 评价期配对抽样。
- 中心化统计量。
- Studentization。
- 条件 HAC 分母。
- Percentile、Basic、Bootstrap-t 区间。
- 尾部命中。
- 有限次数 p-value 修正。
- 失败起点。
- 最终有效槽位。
- 第一阶段参数不确定性。

不得把读取冻结分布描述为 Gamma 重新估计。

不得将条件 HAC 分母描述为已经完整估计全部两阶段方差。

### 6.4 Phase 8 正式统计

复现：

- 扩展删除敏感性。
- 配对差异及 Holm 校正。
- CF-1 / CF-2。
- Five-fold 稳健性。
- Fold 同步区块推断。
- 130月及131月历史结果。
- 新增评价期 Bootstrap。
- 第五腿波动率与 Sharpe 配对检验。

根据真实正式协议复现，不得擅自修改抽样次数、区块长度、随机种子及有效样本。

### 6.5 Rolling and Economic Attribution

验证：

- 36个月滚动 Alpha。
- P1/P2/P3。
- 滚动窗口重叠。
- 五腿与 Shared 截距加总。
- 直接 Alpha 贡献。
- 四腿与五腿 Alpha 差异。
- 风险收益效率。
- 资本账本与交易损益贡献。

完整记录不同归因指标的定义及不可比较之处。

输出：

- STATISTICAL_IMPLEMENTATION_AUDIT.md
- HAC_INDEPENDENT_VALIDATION.csv
- BOOTSTRAP_DESIGN_REGISTRY.csv
- BOOTSTRAP_EXECUTION_RECEIPTS.csv
- STATISTICAL_RESULT_VALIDATION.csv

---

## 7. BUG CLASSIFICATION AND CORRECTION

使用 P0–P3 分级。

P0 Critical：可能导致主要科学结论无效。

P1 Major：可能改变重要因子、Alpha、统计推断、风险、成本或归因。

P2 Moderate：影响复现、软件完整性、异常处理或可移植性。

P3 Minor：非实质性格式、注释或组织问题。

P0/P1 必须：

1. 保存原始证据。
2. 建立最小错误复现案例。
3. 确定受影响计算链。
4. 在独立版本修复。
5. 完成针对性测试。
6. 重新计算受影响结果。
7. 比较修复前后差异。
8. 重新评估科学结论。
9. 记录独立审查依据。

正确修复即使导致 Alpha 下降或失去显著性，也必须如实报告。

外部数据权限、历史版本缺失、经济识别限制与软件错误分别登记。

不要求无关的大规模代码重构。

未解决且影响核心研究结论的 P0/P1 不得通过最终验收。

---

## 8. TESTING REQUIREMENTS

建立并实际执行：

- Unit Tests。
- Integration Tests。
- Regression Tests。
- Negative Tests。
- Data Validation Tests。
- Data Leakage Tests。
- Reproduction Tests。

至少测试：

- L18 每项特征。
- 收益复利。
- 退市收益跨期归属。
- RF 单次扣除。
- 数据有效期合并。
- Q_t、W_t 与逐股票目标函数一致性。
- ALS 更新。
- Gamma 识别。
- 旋转前后拟合值一致。
- Restricted / Unrestricted。
- 收敛及失败初值。
- OLS、HAC。
- Bootstrap 抽样和尾部统计。
- 持仓删除规则。
- Cross-fitting 证券隔离。
- 逐股票损益对账。
- 资本桥。
- Sharpe Ratio。
- 图表和报告一致性。
- Checkpoint 恢复。

异常测试至少覆盖：

- 输入缺失。
- 文件哈希错误。
- 重复主键。
- 错误收益单位。
- 日期错位。
- 无效模型配置。
- 非有限数值。
- 奇异矩阵。
- 无效协方差。
- 不满足识别条件。
- 训练与评价数据重叠。
- Cross-fitting 意外重叠。
- 过期缓存。
- 不完整 Bootstrap。
- 污染输出目录。
- 无权限写入。
- 历史冻结目录写保护。

每项记录：

测试编号、目标模块、代码位置、输入、预期、实际结果、数值容差、状态、失败原因、影响及修复情况。

不得删除失败测试。

不得以人工写入预期值冒充独立计算。

---

## 9. SELF-CONTAINED REPRODUCTION TOOLKIT

最终交付必须包含实际可执行的完整源代码、配置、环境、测试与运行入口。

不能只提供：

- 原电脑绝对路径。
- 代码清单。
- 伪代码。
- 快捷方式。
- 未实际运行的脚本。
- 依赖历史 Codex 对话的说明。

应尽量保留真实生产源码及其哈希，仅进行必要的可移植性适配。

所有修改必须登记。

### 9.1 Required Pipeline Modules

A. Data audit。

B. Data processing。

C. Characteristic construction。

D. Panel construction。

E. IPCA estimation。

F. Characteristic Alpha inference。

G. P03 production and capital accounting。

H. Portfolio Alpha。

I. Bootstrap and robustness。

J. Holdings exclusion。

K. Cross-fitting。

L. Economic attribution。

M. Report generation。

每个模块必须记录输入、输出、参数、公式、代码入口、上下游依赖、测试及正式结果。

### 9.2 Execution Entry Points

至少提供下列真实可执行功能：

- validate_environment。
- validate_data。
- smoke_test。
- verify_results。
- reproduce_statistics。
- reproduce_models。
- reproduce_full。
- reproduce_p03。
- run_all_tests。
- resume。
- generate_report。

允许统一 CLI 实现这些功能，不要求重复创建大量脚本。

提供 Windows PowerShell 与通用 Python 命令。

入口必须具备：

- 环境版本检查。
- 输入路径及哈希检查。
- 主键及日期检查。
- 参数检查。
- 资源预检。
- 实际计算。
- 独立输出目录。
- 运行日志。
- 结果验证。
- 失败非零退出码。
- 安全恢复。

正式 full 模式不得读取预先生成的 Gamma、正式因子和 Bootstrap 结果来替代应当重新进行的估计。

### 9.3 Environment

提供：

- 精确 Python 版本。
- requirements.lock.txt 或等效文件。
- NumPy、Pandas、SciPy、Statsmodels 等实际版本。
- IPCA 包版本。
- 自定义源码及修改差异。
- 软件许可。
- 安装命令。
- 系统要求。
- 线程及随机数配置。
- 环境验证程序。

在新的独立虚拟环境中实际安装与验证。

保持原历史环境不变。

不得把整个 .venv_ipca 作为正式依赖管理方案。

未测试的平台不得声明兼容通过。

---

## 10. INDEPENDENT REPRODUCTION LEVELS

统一 AP-tree 与 IPCA 的科研工程复现标准。

### R0 — Documentation and Traceability

验证报告、数学、数据、代码及结果可以独立阅读和追踪。

必须通过。

### R1 — Statistical Reproduction

从明确的冻结统计输入独立复算：

- Alpha。
- Beta。
- HAC。
- Bootstrap 统计。
- Rolling Alpha。
- Phase 8 统计结果。
- 风险收益比较。
- 归因。
- 资本账本及 NAV。

必须实际执行。

### R2 — Model Re-estimation

从冻结数据面板或明确的必要模型输入重新执行：

- Restricted / Unrestricted IPCA。
- ALS。
- Gamma identification。
- 潜在因子。
- Characteristic Alpha。
- Portfolio Alpha。
- 正式 Bootstrap。
- Phase 8 可识别模型及统计结果。

必须实际重新估计参数。

特别是报告保留的正式6,000次两阶段 Bootstrap，必须具备真实 Gamma 重估证据。

对其他正式股票级推断及敏感性研究，也必须提供对应的实际估计或明确的复现边界。

### R3 — Clean Data End-to-End Reproduction

从明确版本且合法访问的 CRSP、Compustat 等清洗数据开始，重新构建：

收益标签 → L18 → 股票面板 → IPCA 模型 → 潜在因子 → Alpha → 统计推断 → Phase 8 结果 → 正式报告。

这是 IPCA 最终交付的核心要求。

不能仅重新运行报告或验证旧产物。

### R4 — P03 Production Reproduction

独立生产策略复现维度。

从正式生产输入重新生成：

- 五腿信号。
- 目标持仓。
- 模拟成交。
- 交易损益。
- 净额订单。
- 成本。
- 资本账本。
- 月度净超额收益。
- P02/P03 比较。

可以复用同一权威 P03 生产复现模块，不需要为 IPCA 与 AP-tree 分别开发一套交易策略。

如果完整生产输入或源码不可取得，明确标记 PARTIAL PASS 或 BLOCKED。

冻结账本独立复算不得称为完整生产策略冷启动。

### R5 — Original Raw Data Reconstruction

从合法获取的原始 WRDS 数据及明确历史版本开始重建清洗层及后续研究。

取决于授权和历史版本。

如无法取得 As-reported 财报或原始历史数据库版本，必须披露实际阻断。

### Reproduction Efficiency Rule

先建立正式研究计算 DAG，消除重复计算。

如果 R3 的一次独立冷启动已经覆盖 R2 与相关 Bootstrap，则允许使用同一真实运行证据验收多个层级。

如果 Phase 8 已有满足独立环境、固定代码版本、完整输入签名及真实重跑要求的证据，可以经核验后纳入最终验收。

不得为了形式上的重复验收重新执行完全相同的昂贵计算。

但不得将未实际执行的计算标记为 PASS。

### Acceptance

每个等级分别登记：

- PASS。
- PARTIAL PASS。
- FAIL。
- BLOCKED。
- NOT TESTED。

记录实际命令、输入、输出、代码版本、环境、资源、日志及失败原因。

数值容差必须在运行前确定。

IPCA 潜在因子存在旋转不唯一性，应使用识别后参数、拟合值和因子空间等适当比较方法。

---

## 11. THIRD-PARTY CLEAN-ROOM ACCEPTANCE

在与历史开发目录隔离的位置，使用新环境及空白输出目录，模拟未参与本研究的助教。

仅允许使用：

- 最终交付包。
- 中文复现手册。
- 明确列出的合法授权数据。
- 已锁定依赖。
- 正式配置。

不能依赖未声明的历史目录、缓存、个人解释或进程变量。

必须实际验证：

1. 找到正式报告。
2. 理解数据准备要求。
3. 安装依赖。
4. 验证数据。
5. 运行快速测试。
6. 运行独立统计复算。
7. 重新估计模型。
8. 生成评价因子。
9. 复现正式推断。
10. 核验 Phase 8 结果。
11. 生成正式报告。
12. 查阅数据、代码及文献证据。

对受数据授权阻断的项目，明确说明第三方需要自行取得哪些精确版本及文件。

不得将单纯新建输出目录描述为完整 Clean-room 验收。

输出：

- CLEAN_ENVIRONMENT_SETUP_LOG.md
- CLEAN_RUN_LOG.md
- THIRD_PARTY_REPRODUCTION_CHECKLIST_CN.md
- REPRODUCIBILITY_LEVELS.csv
- EXPECTED_VS_REPRODUCED_RESULTS.csv
- REPRODUCTION_FAILURE_REGISTER.csv
- FINAL_REPRODUCTION_RECEIPT.json

---

## 12. FINAL RESEARCH PAPER — 中文学术论文

主报告建议标题：

《基于特征驱动潜在风险因子的五腿股票投资组合 Alpha 研究：IPCA 模型、统计推断、独立性检验与经济归因》

正式论文至少包括：

1. 摘要。
2. 研究动机与研究问题。
3. 相关学术文献。
4. IPCA 理论与数学框架。
5. 数据来源、样本及数据资格。
6. L18 特征与股票面板。
7. Restricted / Unrestricted IPCA。
8. Characteristic Alpha 联合检验。
9. P03 五腿策略及资本账本。
10. K9 生产模型与 L18/K5 评价模型。
11. 组合 Alpha 正式回归。
12. HAC 与两阶段 Bootstrap。
13. 时间稳定性及维度敏感性。
14. Gate D 与数据影响评估。
15. 扩展持仓删除。
16. Cross-fitting 独立性检验。
17. 第五腿风险收益效率及经济归因。
18. 2025-12 历史扩展。
19. 研究局限性。
20. 结论。
21. 参考文献。

技术附录必须解释完整数学公式、符号、矩阵维度、时间下标、数据变换、估计程序及统计检验。

不得将 Characteristic Alpha、Portfolio Alpha、Sleeve Alpha Contribution 及 Cross-fitting 股票损益贡献截距混为一谈。

最终论文必须明确回答：

- P03 是否存在显著正历史净 Alpha？
- 该结果在数据敏感性下是否保持？
- IPCA 评价基准与生产持仓重叠的影响是什么？
- Cross-fitting 能够支持哪些独立性结论？
- 第五腿为何具有组合经济价值？
- 哪些研究限制仍然存在？
- 哪些结果已经能够被第三方复现？

每个表和图必须包含：

标题、单位、样本、方法、来源、解释。

全部正式数字必须追溯至真实结果文件、行列位置、计算代码、输入签名与复现命令。

使用自动化生成或可追溯的图表与报告生成程序。

不得手工修改结果以符合预期。

---

## 13. COMPLETE CHINESE REPRODUCTION MANUAL

必须独立交付：

REPRODUCTION_MANUAL_CN.md。

不能只提供简单 README。

完整章节：

1. 项目介绍与研究目标。
2. IPCA 理论。
3. K9 与 L18/K5 的区别。
4. 研究设计及样本时间划分。
5. 数据来源及访问要求。
6. 数据字典与文件清单。
7. 空白环境安装。
8. 数据验证及面板重建。
9. IPCA 模型估计。
10. Characteristic Alpha。
11. Portfolio Alpha。
12. Bootstrap 与滚动分析。
13. Phase 8 数据及独立性研究。
14. P03 生产复现与第五腿经济归因。
15. 正式结果解读。
16. 图表和报告生成。
17. 常见错误及解决方法。
18. 中断恢复。
19. 第三方复现检查清单。

每个运行步骤注明：

- 实际命令。
- 输入文件。
- 输出文件。
- 目的。
- 预期结果。
- 资源需求。
- 失败判据。
- 核验方法。

计算资源及运行耗时优先引用真实日志；估计值必须明确标注。

同时提供 QUICK_START.md 和 TA_REVIEW_GUIDE_CN.md。

助教不应需要阅读历史对话或数百个历史脚本才能开始操作。

---

## 14. DATA MANIFEST AND ACCESS REQUIREMENTS

建立完整数据血缘。

每个关键数据文件记录：

- 官方数据名称。
- 数据来源。
- 表及字段。
- 文件格式。
- 主键。
- 行数。
- 日期范围。
- 单位。
- 缺失率。
- 数据版本。
- 获取日期。
- SHA-256。
- 处理程序。
- 下游依赖。
- 数据访问及分发条件。

提供：

- DATA_CATALOG.csv
- DATA_DICTIONARY_CN.md
- DATA_SOURCE_REGISTER.csv
- DATA_HASH_MANIFEST.csv
- DATA_LINEAGE_CN.md
- DATA_ACCESS_REQUIREMENTS.md

区分：

- 可公开分发的代码与研究材料。
- 需要授权的数据。
- 不可替代的冻结历史输入。
- 可由程序重新生成的中间文件。

不得公开上传未经授权的 WRDS、CRSP、Compustat 原始或受限衍生数据。

如提供合成数据，只用于测试代码流程，不得替代正式实证研究复现。

---

## 15. REFERENCES AND ACADEMIC TRACEABILITY

建立：

- BIBLIOGRAPHY_CN.md
- REFERENCES.bib
- SOURCE_TO_CLAIM_MAP.csv
- DATA_AND_MANUAL_REFERENCES.csv
- SOFTWARE_REFERENCES.csv
- CITATION_AUDIT_REPORT_CN.md

核对实际使用的：

- Kelly、Pruitt、Su IPCA 原始论文。
- 正式发表版本。
- Working Paper。
- 可获得的补充材料。
- 原始或可核验的 IPCA 软件实现。
- Fama–MacBeth 方法。
- Newey–West HAC。
- 实际 Bootstrap 方法。
- 协方差及组合优化。
- CRSP / Compustat 官方资料。
- WRDS。
- 项目 v10 Manual。
- 实际 SQL 及数据清洗代码。
- Python 与第三方软件。

区分：

1. Direct Methodological Reference。
2. Background Literature。
3. Data and Manual Reference。
4. Software Reference。

每篇文献登记真实作者、年份、完整标题、版本、期刊、卷期、页码、DOI或官方来源、引用位置及用途。

未能核验的内容标记 UNVERIFIED。

不得编造 DOI、页码、作者及文献结论。

不得将项目自定义规则归为原论文规定。

SOURCE_TO_CLAIM_MAP.csv 至少记录：

Claim ID、报告论点、来源、页码/章节/公式、对应代码、结果文件、验证状态。

文献证据与实际结果证据不得相互替代。

---

## 16. SEPARATE LIMITATIONS REPORTS

独立生成：

- RESEARCH_LIMITATIONS_CN.md
- REPRODUCIBILITY_LIMITATIONS_CN.md
- DATA_ACCESS_LIMITATIONS_CN.md

研究局限性回答：

即使成功复现，科学结论仍受到哪些限制？

必须包括：

- Gate D FAIL。
- 90507 及历史标签问题。
- RESTATED。
- 数据版本。
- 策略开发与历史评价期重合。
- 生产与评价模型重叠。
- 扩展持仓排除的经济降幅。
- Cross-fitting 部分识别。
- 共享资本及对冲的完整独立截距 BLOCKED。
- 条件 Bootstrap 推断。
- 滚动窗口重叠。
- 第五腿经济归因非严格因果识别。
- 模拟执行与真实交易区别。
- L36 暂停。
- 2026年数据不足。

复现局限性回答：

第三方实际能否重新生成研究结果？

覆盖：

授权数据、历史版本、冻结输入、生产源码、依赖环境、硬件资源、随机数及浮点差异、未运行环节。

每项限制记录：

事实、数据及代码证据、影响范围、是否能够量化、处理方式、是否影响主结论。

无法量化时明确说明原因。

不得将早期诊断数字未经核对地写入最终正式结论。

---

## 17. GLOBAL LANGUAGE REQUIREMENT — CHINESE PRIMARY

全部最终交付材料必须以专业简体中文为主。

包括：

- 主研究论文。
- 执行摘要。
- 技术附录。
- 数学方法。
- 数据说明。
- 统计推断。
- 经济归因。
- 代码审计。
- 测试说明。
- 复现手册。
- 数据字典说明。
- 研究及复现局限性。
- 图表标题和表注。
- 最终验收报告。
- ChatGPT Handoff。

标准英文术语首次出现时可保留括号中的英文。

保留原始数学符号、Python 标识符、函数名、文件名、路径、命令及原始文献标题。

不得因翻译修改数学定义、统计口径或结果。

---

## 18. FINAL DELIVERY STRUCTURE

建立一个具有明确唯一权威版本的最终项目。

建议目录：

IPCA_FINAL_RESEARCH/

- README.md
- README_CN.md
- 01_Research_Report/
- 02_Technical_Appendix/
- 03_Reproduction_Toolkit/
- 04_Data_Manifest/
- 05_Final_Results/
- 06_Code_Audit/
- 07_References/
- 08_Reproducibility_and_Research_Limitations/
- 09_Project_Manifest/

复现 Toolkit 包含：

src/、scripts/、configs/、tests/、environment/、examples/、logs/、docs/。

可根据实际项目结构合理调整，但不得遗漏必要交付内容，不得为了目录形式重复复制大量无关代码。

主要正式文件必须包括：

- FINAL_IPCA_RESEARCH_REPORT_CN.md
- FINAL_IPCA_RESEARCH_REPORT_CN.pdf
- EXECUTIVE_SUMMARY_CN.md
- EXECUTIVE_SUMMARY_CN.pdf
- FINAL_RESEARCH_CONCLUSIONS_CN.md
- MATHEMATICAL_METHODOLOGY_CN.md
- TECHNICAL_APPENDIX_CN.md
- REPRODUCTION_MANUAL_CN.md
- TA_REVIEW_GUIDE_CN.md
- QUICK_START.md
- GLOBAL_CODE_AUDIT_REPORT_CN.md
- FORMULA_CODE_MAPPING.csv
- FINANCIAL_LOGIC_AUDIT.md
- DATA_LEAKAGE_AUDIT.md
- STATISTICAL_IMPLEMENTATION_AUDIT.md
- UNIT_TEST_RESULTS.csv
- INTEGRATION_TEST_RESULTS.csv
- REGRESSION_TEST_RESULTS.csv
- NEGATIVE_TEST_RESULTS.csv
- BUG_AND_RISK_REGISTER.csv
- CODE_CHANGE_LOG.md
- FINAL_CODE_ACCEPTANCE_REPORT_CN.md
- REPRODUCIBILITY_LEVELS.csv
- RESEARCH_LIMITATIONS_CN.md
- REPRODUCIBILITY_LIMITATIONS_CN.md
- DATA_ACCESS_LIMITATIONS_CN.md
- REFERENCES.bib
- SOURCE_TO_CLAIM_MAP.csv
- REPORT_RESULT_CODE_CROSSWALK.csv
- FINAL_DELIVERY_MANIFEST.json
- FILE_HASHES.csv
- VERSION_HISTORY.md
- FINAL_PROJECT_ACCEPTANCE_REPORT_CN.md
- FINAL_RESEARCH_COMPLETION_REPORT.md
- FINAL_CHATGPT_HANDOFF.md

此外必须交付本协议其他章节要求的真实源码、结果表、数据清单及日志。

PDF 必须实际生成、渲染并逐页检查中文、公式、表格、图表和分页。

PDF 无法生成时明确记录阻断，不得宣称已完成 PDF 交付。

---

## 19. FINAL ACCEPTANCE GATES

为避免与历史数据 Gate D 混淆，最终交付门统一采用 DEL-GATE 编号。

### DEL-GATE 01 — Data and Provenance

正式输入可追溯，数据问题得到准确界定。

### DEL-GATE 02 — Mathematics

L18、IPCA、ALS、识别条件与数学实现一致。

### DEL-GATE 03 — Financial Logic

交易时钟、收益、成本、资本及 RF 正确。

### DEL-GATE 04 — Statistical Inference

正式统计推断具有真实独立验证。

### DEL-GATE 05 — Phase 8 Research

Gate D、扩展删除、Cross-fitting、第五腿及历史扩展的真实结果得到核验。

### DEL-GATE 06 — Code Quality

完整源码、必要修复、测试及错误分级。

### DEL-GATE 07 — Reproducibility

R0–R3 核心研究复现及 R4/R5 边界。

### DEL-GATE 08 — Academic Documentation

专业中文报告、技术附录、文献及来源映射。

### DEL-GATE 09 — Third-party Usability

独立环境与助教复现手册实际验收。

### DEL-GATE 10 — Frozen Research Protection

历史文件、输入及输出完整保护。

每项登记：

- 验收状态。
- 验收依据。
- 实际执行命令。
- 运行日志。
- 结果文件。
- 未解决问题。
- 对主要结论的影响。

最终交付总评：

PASS：

核心科学计算、必要复现及交付要求均已实际完成。

PASS WITH DISCLOSED LIMITATIONS：

核心数学、主要研究结论及必要复现已经通过，但仍存在明确披露的数据版本、授权、经济识别或非核心生产复现限制。

FAIL：

存在影响核心研究结论的未解决 P0/P1，或必要科学计算及核心复现没有实际通过。

BLOCKED、PARTIAL PASS、NOT TESTED 可用于单项验收。

不得将未执行的核心 R2/R3 复现包装为 PASS WITH DISCLOSED LIMITATIONS。

历史 Gate D FAIL 本身不自动等同于最终代码交付 FAIL，但必须明确其实际影响范围。若某项正式主张仍缺乏必要数据证据，应限制或撤回该主张。

不得为了获得 PASS 隐藏失败测试或改变研究标准。

---

## 20. EXECUTION MANAGEMENT

在执行期间维护：

- PHASE9_EXECUTION_PLAN.md
- PHASE9_STATUS_REGISTRY.csv
- COMPUTATION_DAG.json
- CHECKPOINT_MANIFEST.json
- RUN_LOG.md
- OPEN_ISSUES_REGISTER.csv

对于耗时 Bootstrap、面板重建及模型估计：

- 固定输入及模型规格。
- 记录随机种子和复制槽位。
- 按批保存真实中间结果。
- 支持安全恢复。
- 验证 checkpoint 与当前代码、输入及配置一致。
- 不允许重复计入复制槽位。
- 不允许使用不兼容的历史缓存。
- 不重复已经取得充分正式复现证据的计算。

如果计算或会话中断，从实际文件状态恢复，不依赖此前对话中的口头总结。

---

## 21. FINAL EXECUTION ORDER

严格依次完成：

1. Phase 8 正式结果核验及基线冻结。
2. 全局代码和数据依赖盘点。
3. 数学、数据、金融逻辑及统计实现审计。
4. 分层测试。
5. 必要纠错与影响分析。
6. 独立复现 Toolkit 构建。
7. Clean-room 实际复现。
8. 中文复现手册。
9. 数据血缘和数据授权说明。
10. 独立研究及复现局限性报告。
11. 文献和 Source-to-Claim 审计。
12. 正式研究报告及图表生成。
13. 第三方操作验收。
14. 最终交付签署。

最终报告只能依据通过实际核验的结果生成。

不得先编写预定科学结论，再倒推代码及数据使其一致。

---

## 22. FINAL HANDOFF AND STOP CONDITION

最终 ChatGPT Handoff 必须明确回答：

1. 实际完成了哪些研究工作？
2. 哪些历史结果发生修正？
3. 最终正式 K5/K6 Alpha 是多少？
4. Characteristic Alpha 联合检验结果是什么？
5. 两阶段 Bootstrap 是否实际重跑？
6. Gate D 最终状态及影响如何？
7. 扩展持仓删除结论是什么？
8. Cross-fitting 的识别与限制是什么？
9. 第五腿经济价值如何解释？
10. 130月与131月结果如何比较？
11. R0–R5 分别达到什么状态？
12. 哪些运行路径实际完成？
13. 助教需要准备哪些外部数据？
14. 如何从空白环境开始复现？
15. 哪些研究限制仍然存在？
16. 最终项目验收是否通过？

同时提供最终交付目录、权威文件清单、关键结果文件、真实复现命令和运行证据。

最终检查 Git 差异、文件哈希、历史冻结文件、数据许可、敏感信息及交付文件体积。

未经用户授权不得 push 公共 GitHub。

完成全部必要工作后停止。

不得自动创建 Phase 10。

不得重新开启 L36。

不得重新开发五腿策略。

不得自动扩展至2026年。

最终目标是交付一个完整、准确、专业、透明、可审计、可复现的 IPCA 研究项目，而不是无休止地开展更多实证研究。

END OF IPCA PHASE 9 MASTER PROTOCOL V2.0.