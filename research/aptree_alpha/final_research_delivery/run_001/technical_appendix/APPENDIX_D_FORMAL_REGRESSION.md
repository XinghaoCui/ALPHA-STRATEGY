# 附录 D · 正式回归与 HAC

令 `D=[1,FF6,AP10_B]`、残差 `u=y−Dθ̂`、分数向量 `g_t=d_t u_t`。 `V=(D′D)^−1 [Σ_t g_tg_t′ + Σ_{j=1}^4 (1−j/5)Σ_{t=j+1}^N(g_tg_{t−j}′+g_{t−j}g_t′)](D′D)^−1`。样本 131 月，设计秩 8，残差自由度 123。协方差按原口径无小样本乘数，检验使用标准正态尾部。95% 区间为 `12(α̂ ± Φ^−1(.975)·SE)`。系数、残差、HAC 标准误、协方差、p 值及 R² 用项目 QR 实现、直接三明治矩阵和 Statsmodels 核对。结果小数保存在 `results/FINAL_FORMAL_ALPHA.csv`、`FINAL_FORMAL_BETAS.csv`、`HAC_COVARIANCE.csv`。

