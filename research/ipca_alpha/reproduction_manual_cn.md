# 复现说明

在原项目根使用归档 scripts/verify_all.ps1。逐项验证输出写至 logs/verify_*.json，遇到 FAIL 退出非零；历史 Gate D 和完全持仓留出保持 WARNING 提示。直接 Python 检查用 .venv_ipca/Scripts/python.exe -B scripts/verify_archive.py，其中 Python 脚本路径须指向归档。--numeric-only 只用于调试，正式核验需 --full-hashes。

三个阶段 PowerShell 入口以及 reproduce_all.ps1 默认只验证和打印执行规模。原历史 CLI 经源码核对，允许 --output 的 Phase 3/4/5 入口还各自检查父目录和命名。Phase 7.2/7.3 的 run.py 无输出参数，finalize.py 使用位置 out。Phase 7.4–7.6 的 common.initialize 固定父目录，各后续入口使用位置 run。归档适配器调用原函数，重定向其输出基准，保留各阶段固定输入、哈希、参数、抽样次数和种子。每阶段以该阶段历史冻结前序作输入，运行目录彼此独立。

仅在未来获准执行正式估计时对相应 PowerShell 脚本传 -ExecuteHistoricalModels。Phase 7.2 使用本地 DuckDB SQL 构造标签，该模式超出本次只读验证范围。执行前应检查输出目录、内存和磁盘、本机环境及绝对路径匹配。本次验证默认路径与未来运行计划；正式适配器执行路径、逐阶段冷启动及上游原始数据构建尚未运行验收。
