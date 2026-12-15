# 从 V10 到 REFINE03 的修复路径

[阶段登记](REGISTRY.csv) 中的 parent 与 adoption 表示研究依赖及分支身份。[逐项修复](REPAIR_MAP.csv) 保留前次验收原文，current 是本轮补充。[源码映射](CODE_MAP.csv) 给出历史文件与整理本的两套 SHA-256，路径相对 history_src。历史代码统一换行、移除行末空白、用环境变量替代机器路径。SEC 接触标识只支持显式环境变量，历史获取程序本次没有执行。旧文件和签名保持原样。原始签名应在原件上核验，不能用整理本覆盖原件。

## 版本与因果范围

1. [75c087d2](https://github.com/XinghaoCui/ALPHA-STRATEGY/commit/75c087d2d516568c7e480ab285e99eaab8253c80) 记录 IBES6 采用。[233936d5 的分析](https://github.com/XinghaoCui/ALPHA-STRATEGY/blob/233936d5157736e68346eac334b7e9d0f3a683f1/results/ibes6_baseline_20261209/blend_analysis.py) 与 [说明](https://github.com/XinghaoCui/ALPHA-STRATEGY/blob/233936d5157736e68346eac334b7e9d0f3a683f1/results/ibes6_baseline_20261209/PRESENTATION_MAP.md) 明确采用 V10。目录日期为 12 月 9 日，提交日期为 12 月 10 日。两 blob 依次为 8450a58507dc3b01f70a9f792d84fd4fbcdade32 和 28142985895ca16cb4b574ce1ac8fdff176b8e29，与本地 06cafe9e9bc13c1a1d693f32905a92590e18f553 对应文件相同。本地 H0 依赖 dc9a953264c4d8a040f68a83e64942ba6bca0066，保留此独立快照。公式 V10 为 0.9 V0 加 0.1 市场总收益，旧 H8 把 small 当期风险预算交给 IBES6。原 H0 的 CAGR 7.2406%、超额 Sharpe 1.7500，尚未计入市场工具费用。
2. GA03 保留 NOT_PASSED。月初重启库存、缺价目标清零、跨期净额和资本分母的联合偏差无法仅靠旧月报逐项还原。DATA01 重建 IBES 期限与有效链接，排除 2,638 条过期映射，保持六个月规则。NEISS 用调整股本两端的负对数比，间隔由 251 改为 252 个交易日。WQ40 保留十日价量秩负相关，八对以上有效，排除近常数。Core 沿用原三信号、内层权重、风险缩放与市场对冲。Core 原始逐券面板仍缺档。D04 的上一年分母单独检查可得性，普通股权益扣减限 SEQ 回退路径。旧 A 到同数据重拟合 B 在 341,313 键无反号，B 到修正输入 C 有 37,556 个反号。此处 A/B/C 为 DATA01 模型对照。
3. LEDGER02 的 L0、L1F、L1、L2 同时保留 V0、V10 公式和 V10 资金账户。K9 留现金为独立消融。REFINE 一期核对原始行情、日期和 PB。二期 R0 复用 L2。R1 直接消费普通 RET，R2 排除全部正应收并保留应付，R3 引入结算与独立空头义务，B 取最近已知月末池，C 接入五腿自身风险预算。B、C 是账户步骤。[4985592a](https://github.com/XinghaoCui/ALPHA-STRATEGY/commit/4985592a969e5454f831ebe9f8b79c21b223333a) 为 12 月 14 日 IBES 风险版本。60 个月预热，最近 36 个已实现月估波动，半年调整。C 后分叉到 D 挑战者与 REFINE02 的完整借券档。D 的 Core V2 和上游后续风险配置均未进入本次重放。
4. FINAL 在 REFINE02 上改结算证据和解除时点。D04 检查公开申报及版本，D04-B 只给 S2 增加完整资金账户。S0、S0R、S1、S3 留作模型诊断。基于冻结指令分别运行 FINAL-R、S2-R。变更见 [实际引擎差异](engine.diff) 及 [准入模块](admission.py)。未修改交易时钟、组合配比、K、风险窗口或费率。

## 复现深度

原文档和验收表可读回。FINAL-R 与 S2-R 已用签名输入从期初库存复算。旧版代码为有条件的分阶段入口，依赖已授权的历史分区、原项目锁和本地快照。未从空白原始库重建 H0、GA03、D04 缓存或训练 K9。缺完整原 Core 面板、历史供应商版本及生产模型分数和协方差，不能宣称端到端原始重建。

在独立私有位置设置 ALPHA_SCRATCH 为尚不存在的目录，运行 `python -B -m t12 rebuild prepare` 复制整理源码。在该新树按 REGISTRY 的 source 路径挂接输入副本。STRATEGY 与新树的相邻 ALPHA-STRATEGY-LATEST 需指向本地历史策略快照，ALPHA_RISK_SOURCE 指向 4985592a。ALPHADATA 和 ALPHA_DATA 指向同一授权库。ALPHA_DELIST 指向 StkDelists。抵押专项还用 ALPHA_PB_SOURCE 与 ALPHA_COLLATERAL_BRIEF。Windows 的原始 H0 缓存及每日 flags、GA03 建模材料按旧路径放到新树 .local。使用原锁时逐项检查绝对路径、源码和输出摘要，异机需独立的路径映射与新锁。不要在已签目录调用生成程序。

运行 `python -B -m t12 rebuild` 查看步骤。指定单一登记 ID，如 `python -B -m t12 rebuild R1`，执行对应阶段，先备齐前驱。阶段顺序为 H0、挂接 GA03、DATA01、LEDGER02、可选消融、REFINE、R1/R2/R3、B、C、REFINE02、FINAL。D04 依赖固定索引、公开试点和本地 SEC 缓存。D04B 需要原始 approved 文件、签名代码、FINAL 和 D04 工件，原锁和转换后的源码哈希不同，须使用匹配原件。仅获得独立训练授权时才能对 DATA01 或 D04B 追加 --allow-historical-fit。本轮只测试重建目录、清单与代码完整性。复算两条账户直接使用 [README](README.md) 的 replay 和 verify。

