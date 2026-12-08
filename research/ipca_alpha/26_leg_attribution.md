# 五腿归因

P03 同期初资本下恢复 Core、Small、WQ40Q、NeissQ、IPCA 的股票交易损益及原 carry，对冲归 Core，净额订单费用与共同资本项归 Shared，RF 只在 Shared 扣一次。核心三信号为动量、日内动量和 52 周高点。Small 为隔夜反转，WQ40Q 为高价与成交量截面秩相关反向信号，NeissQ 为低净发行，IPCA 使用历史 K9 风险与 Fama–MacBeth 预测。归因保留各自执行时钟。

对六列各用同一自然月份、设计矩阵及截距估计，OLS 线性保证系数和残差加回主结果。相同 L12 评价索引与因子复用 2,000 次，逐次重估分腿直接贡献。观测第五腿 11.59 bp/月，百分位区间 [7.42, 16.68]。同期 P03 五腿减 P02 重新配资四腿为 −10.34 bp/月，HAC(4) p=0.16435，比较包含重新配置及费用变化，无法单独识别第五腿的因果增量。证据见 Phase 7.5 leg_alpha_attribution.csv、leg_bootstrap_inference.csv 和 paired_alpha_difference.csv。完整动态特征归因仍待完成。
