# 中文复现手册

## 1　研究目标

分别检验股票工具空间的特征截距、P03 组合风险调整后的实现截距，以及第五腿在历史配置中的风险效率。正式论文与结果表位于交付根一级目录。

## 2　IPCA 理论

工具 zᵢₜ₋₁ 决定时变载荷，Q/W/N 对逐股目标函数作矩压缩。带常数因子的非受限 Γα 可与受限模型比较。数学、符号、矩阵维度及识别规则见技术附录。

## 3　生产 K9 和评价 L18/K5

K9 生成冻结策略内部的风险结构与目标。K5/K6 用自然月事后实现因子做风险调整，评价端不会下单。不可混用因子或训练时间。

## 4　样本与时钟

主自然月训练 2001-08 至 2015-01，评价 2015-02 至 2025-11。2025-12 单列扩展。旧延迟交易窗标签属于完整的 292 个形成月。股票标签与 P03 资本月时钟分别建表。

## 5　数据访问

数据根需有 CRSP、Compustat、Supplement_data_IPCA。证据根需按 DATA_ACCESS_REQUIREMENTS.md 准备冻结面板、标签、交易与账本归档。正式推断依赖所列版本和签名，授权衍生数据在内部路径提供。

## 6　数据字典

查 04_Data_Manifest 的 DATA_CATALOG、DATA_HASH_MANIFEST 和 L18 特征口径表。用 ROOT 选择合法副本，文件路径按逻辑相对键定位。

## 7　创建空白环境

Windows Python 3.11.9，先运行 QUICK_START。可从合规公共包镜像下载 wheel 或使用可信离线 wheelhouse。实际第三方演练使用与原项目分离的 venv，未拷贝原 venv。PDF 使用系统中文 TrueType 字体。

## 8　数据验证和特征重建

~~~powershell
$p = ".venv/Scripts/python.exe"
& $p -B scripts/reproduce.py validate_data --evidence-root $EvidenceRoot --data-root $DataRoot --output work/data
& $p -B scripts/rebuild_features.py --evidence-root $EvidenceRoot --data-root $DataRoot --output work/features
& $p -B scripts/reproduce.py reproduce_labels --evidence-root $EvidenceRoot --data-root $DataRoot --output work/labels
~~~

数据验证重算数据文件 SHA-256，缺失或签名失配退出。特征按年份落盘 25 个 Parquet 与签名；冷标签对所有 784,100 个形成键作状态及逐值验证。首次 DuckDB 全截面运行内存失败，已分年度并限制 SQL 预算为 1 GB。空闲磁盘应至少 5 GiB，组合并发模型按可用内存调节。

## 9　IPCA 模型估计

~~~powershell
& $p -B scripts/reproduce.py reproduce_models --evidence-root $EvidenceRoot --data-root $DataRoot --output work/R2
~~~

输入 Panel A/B 及现有自然月标签。输出自然月 K5/K6、旧窗口 A/B Restricted/Unrestricted 与所有初值记录。固定点与 moment 对逐股目标需通过后才接受。

## 10　股票层 Characteristic Alpha

~~~powershell
& $p -B scripts/characteristic_inference.py --method block --panels A --dimensions 5 --evidence-root $EvidenceRoot --data-root $DataRoot --models work/R2 --output work/characteristic_block
& $p -B scripts/characteristic_inference.py --method iid --panels A --dimensions 5 --evidence-root $EvidenceRoot --data-root $DataRoot --models work/R2 --output work/characteristic_iid
~~~

去掉维度和面板筛选则执行 A/B、K5/K6 全规格。每次正式分组固定 1,000 槽和两起点接受规则。Phase 5 M0–M5 的全部复制边界单列。

## 11　组合 Alpha

~~~powershell
& $p -B scripts/reproduce.py reproduce_statistics --evidence-root $EvidenceRoot --data-root $DataRoot --output work/R1
~~~

由股票级自然月收益和冻结 Γ 重算风险因子。独立 QR、Bartlett 核和 Statsmodels 交叉验证，输出完整系数与协方差。该入口仅复算冻结统计量。

## 12　两阶段 Bootstrap、滚动与冷数据贯通

~~~powershell
& $p -B scripts/reproduce.py reestimate_bootstrap --evidence-root $EvidenceRoot --data-root $DataRoot --output work/R2_bootstrap --workers 8
& $p -B scripts/reproduce.py reproduce_full --evidence-root $EvidenceRoot --data-root $DataRoot --rebuilt-features work/features --replayed-labels work/labels/clean_daily_to_labels --output work/R3_natural --workers 8
~~~

第一个入口从冻结训练面板每槽真实拟合 Γ。第二个入口从逐年重建特征和重建标签开始，校验通过后新建矩、参数、评价因子和 6,000 个正式槽，使用冻结 P03 资本路径。滚动统计由 R1 独立核验。R3 其他分支见验收边界。

## 13　Phase 8 敏感性和独立性

~~~powershell
& $p -B scripts/reproduce_phase8.py --evidence-root $EvidenceRoot --data-root $DataRoot --output work/phase8
~~~

需要合规取得逐证券持仓标记。按两个既定净敞口范围重建完整排除曲线。CF-2 使用既定发行主体分折，399 个重抽训练和评价块，不选择新的随机种子。样本、对账和拒绝门槛在输出中登记。

## 14　P03 生产与经济归因

~~~powershell
& $p -B scripts/p03_capital_replay.py --evidence-root $EvidenceRoot --data-root $DataRoot --output work/P03
~~~

独立使用生产资本公式重算 PB 和 Reg T 的费用、利息、净超额及 NAV。输入冻结的敞口和交易损益，信号层完整冷启动单列。用 R1 核对截距归因，P02 证券配置变化不得解释为因果效应。

## 15　结果解读

正式比较使用每月基点、算术年化、HAC p 与置信区间。CF 截距统计量按股票损益贡献，完整共享现金及对冲无法逐折唯一拆分。130 月主规格与 131 月历史扩展分别报告。

## 16　生成论文与图

~~~powershell
& $p -B scripts/reproduce.py generate_report --output work/paper
~~~

生成 Markdown、HTML、中文嵌入字体 PDF 与 PNG。用 pdftoppm 渲染每页并检查文本、表、图。自动表读取签名聚合结果。

## 17　错误检查

SHA 错误意味着输入内容有变化；不能通过改签名掩盖。检查 Python 版本与依赖、授权根、是否使用新输出目录、阈值以及标签单位。内存不足优先减少 workers、采用原年份批次，保留失败日志。冻结文件写保护由工具路径检查和前后哈希度量。

## 18　中断恢复

~~~powershell
& $p -B scripts/reproduce.py resume --evidence-root $EvidenceRoot --data-root $DataRoot --output work/R2_bootstrap --workers 8
~~~

恢复 R3 时同时提供与原运行一致的 --rebuilt-features 和 --replayed-labels。Bootstrap 检查输入签名、源码与种子、槽位和阶段。重读签名的历史存量只用于相同运行的兼容检查点，不得替代新正式估计。

## 19　第三方核查

依次核验版本、授权路径、试样、R1、R2 和清洗数据重建，比较验收矩阵及报告数字。若只取得聚合表，不应将本机重跑结论扩展为第三方 R2/R3 执行。所有 Windows 入口已指定 Python 参数，在未执行平台上请复核依赖。
