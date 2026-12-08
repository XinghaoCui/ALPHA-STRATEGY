# 独立复现指南

在 Windows PowerShell 中从 ALPHA-APTREE 项目根目录执行。 `OutputRoot` 指向一个尚不存在、可写的目录。使用项目现有审核环境，依赖版本见环境清单。

```powershell
$entry = 'research/aptree_alpha/final_research_delivery/run_001/reproducibility/REPRODUCE_ALL.ps1'
$python = 'C:/Users/Han/Projects/ALPHA-STRATEGY/.venv_ipca/Scripts/python.exe'
$data = 'E:/Alpha lab data/Data/Data'
& $entry -ProjectRoot . -Python $python -Level 1 -OutputRoot './repro-l1'
& $entry -ProjectRoot . -Python $python -Level 2 -DataRoot $data -OutputRoot './repro-l2'
& $entry -ProjectRoot . -Python $python -Level 3 -DataRoot $data -OutputRoot './repro-l3'
```

级别 1 从冻结账本、FF6、AP10_B 和匹配基准表重算统计与五腿归因控制。级别 2 复制 131 个既有测试面板至新目录，按冻结路径评分后执行级别 1。级别 3 从授权 v10 清洗数据及冻结退市事件重建市场缓存、预检及测试面板、候选与双层剪枝，再以已核对的冻结参数计算测试因子和正式统计。级别 3 读取 1979–2025 的历史行情，产生大体积候选矩阵及临时授权中间数据。选择本地可写位置并保证有数 GB 可用空间。正式 P03 部分均从冻结资本账本及重放归因资料起算。

PowerShell 与 Python 启动时核对代码摘要。正式推断比较冻结输入及历史预期输出，数值定义、双侧／单侧口径和报告精度按原协议。异常会中止并返回失败。各次清洁运行的日志及已知差异见 `REPRODUCTION_LOG.md` 和 `code_audit/CLEAN_RUN_LOG.md`。 `EXPECTED_RESULTS.csv` 由独立复算结果生成，作为可核查索引。

