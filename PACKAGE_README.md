# ALPHA STRATEGY 代码包

美股系统化量化策略研究代码（CRSP 日频 2000–2025，top3000）。本包仅含**代码与文档**，不含任何数据。

## 重要：数据未包含（许可证限制）
- 回测依赖 **CRSP / Compustat / TAQ 授权数据**，许可证不允许再分发，故 **Data/、TAQ/、results/ 均未打包**。
- 需自行通过 WRDS 等渠道获取授权数据，按 `data_loader.py` 的格式放入 `Data/` 后方可运行。
- 因此本包用于**代码审阅/方法交流**，不能直接复现回测数字。

## 目录结构（核心模块）
- `data_loader.py` — CRSP/Compustat 加载，固定滞后 PIT、月末 as-of、退市收益(tot_ret)。
- `factors.py` / `factor_eval.py` — 因子构造与单因子检验流水线（IC/分组/换手/成本，统一成本口径 net=gross−2c·to）。
- `characteristics*.py` — 基本面/价量因子特征面板（alpha/alpha2/alpha3/alpha4/pead）。
- `alpha_ops.py` — 共享算子语法（ts_rank/ts_corr/cs_rank 等，含无前视自测）。
- `momentum_targetvol.py` / `backtest_momentum.py` — 动量核心 + target-vol 崩溃管理 + 合成对冲。
- `overnight_smallcap_leg.py` — 隔夜反转小盘分散腿。
- `ipca_full.py` / `ipca_kselect.py` / `aptree.py` — IPCA 风险模型 / AP-tree。
- `portfolio_multifactor*.py` / `sota_*.py` — 多因子旗舰组合与权重优化。
- `exp_weight_opt.py` — 资本权重网格搜索（样本内）。
- `exp_grid_oos.py` — 网格配比滚动 OOS 验证（证实过拟合）。
- `exp_combo_methods.py` — 多配比法（逆波动/ERC风险平价/均值方差/随机森林/回归树），滚动 OOS + 同腿 CI。
- `exp_*freq*.py` — 因子频次扫描（月/半月/周，信号逐调仓日刷新）。
- `exp_cost_turnover.py` — 成本感知换手实验。
- `cost_model.py` / `execution_capacity.py` — FIM 逐名冲击成本与容量。
- `probe_*_audit.py` — 运行前可信性闸门（变异测试）。
- `make_stage_ppt.py` / `make_morning_report.py` — 汇报 PPT / 报告生成器（数字动态读 results/ CSV）。
- `AGENT.md` — 完整项目指南（数据清单/方法/结论/参考文献/规则）。

## 核心结论（详见 AGENT.md）
- 唯一稳健选股 alpha = 动量；target-vol + 对冲治崩溃。
- 已采纳新基线 = 旗舰×0.8 + OLS期望+IPCA协方差×0.2（2010+ 净夏普 1.553，MDD −8.6%）。
- 配比方法：**风险平价（逆波动/ERC）OOS 稳健**（iv 1.978 / erc 1.921）；**网格最优过拟合**（IS 1.693 → 滚动OOS 1.382，跑输等权）。
- 频次：价量月频稳健、慢基本面季频优、提频近年 regime 依赖。

## 运行环境
Python 3.10+；依赖 numpy/pandas/scipy/scikit-learn/matplotlib/python-pptx/Pillow（见各脚本 import）。
成本默认单边 10bp；频率口径"日频数据·月频调仓（慢基本面季频）"。

## 许可与合规
代码仅供研究交流。CRSP/Compustat/TAQ 数据版权归属原数据商，使用者须自行获得授权。