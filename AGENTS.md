# AlphaLab 项目入口

V0 和 V10 的正式研究基准是 [四腿重配 four_iv_k6](四腿交易策略完整说明.md)，默认 V10，入口 [strategy_current.py](strategy_current.py)。使用 Core V2、IBES6、季度净发行和冻结 OLS18 + IPCA6 的独立净损益逆波动重配，不含 WQ40。[正式月账](results/k6_adoption_20261215/out/current_monthly.csv)采用成交修复版、单边 10bp。[选 K 记录](results/k6_adoption_20261215/README.md)说明年报修订与 S2 证据缺口。旧 four_iv 是原财报 K9 对照。历史回放中 selected 才是新版，原 ipca 列仍是 K9。

接手项目先读 [项目指南](AGENT.md)。执行跑赢美股大盘、高夏普、指数增强或主动收益研究时，按 [大盘超额研究提示词](MARKET_OUTPERFORMANCE.md) 执行。用户最新指示决定当前任务及是否开始回测。

代码写完后，必须先由一个独立子智能体做针对性代码审查；修复确认有效的 P0/P1 后，才运行轻量测试和全量回测。全量回测结束后，再由独立路径从保存的月度输出复算结果。高内存 CRSP 任务严格串行，同一时间最多一个进程；不要堆积无必要的后台子智能体或重复数据加载。
