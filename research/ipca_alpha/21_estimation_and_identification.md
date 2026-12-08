# ALS、识别与数值验收

每月计算 \(Q_t=Z_t'r_t/N_t\)、\(W_t=Z_t'Z_t/N_t\)。使用 \(N_t\) 的股票数权重，以 \(c_t=\Gamma_\beta f_t+\Gamma_\alpha\) 写目标为 \(\sum r_{it}^2+\sum_tN_t(c_t'W_tc_t-2Q_t'c_t)\)。`l18_core.py:55` 实现该式。

给定载荷，受限因子更新解 \((\Gamma_\beta'W_t\Gamma_\beta)f_t=\Gamma_\beta'Q_t\)。非受限对 \(Q_t-W_t\Gamma_\alpha\) 做同样运算。给定 \(h_t=(f_t',1)'\) 或 \(f_t\)，Gamma 更新的法方程为 \(\sum_t N_t W_t\Gamma h_th_t'=\sum_t N_t Q_t h_t'\)。参见 `l18_core.py:21` 的向量化矩构造、`AuditedIPCA._ALS_fit_portfolio` 及本地 ipca 0.6.7 的两个 _Ft_fit 例程。包提供 ALS 外循环与底层求解，AuditedIPCA 覆盖组合矩更新与识别。

`identify` 在第 8 行对 Gamma_beta 做 QR，把 R 吸收到因子，把非受限 Gamma_alpha 的列空间投影放入因子均值。旋转使未中心化因子二阶矩对角化并按对角元降序，符号使因子均值非负。前后拟合系数保持相等，Gamma_beta 转置乘 Gamma_alpha 为零。Phase 7.4 批量解仍采用该识别。

`fit` 第 38 行无惩罚、Float64，以 SVD（seed 0）和正态矩阵 QR（101、202）初始化观测模型。tol 为 1e-8，max_iter 为 2,000。多做一步验证固定点，接受上限 2e-8。非受限固定点主要看 Gamma，受限同时看 Gamma 和 F。起点通过识别和收敛后择最小 SSE。包循环可能包含第 2,000 次索引。识别及固定点指标应从每个阶段的 diagnostics 文件读取。
