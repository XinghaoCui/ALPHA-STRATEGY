# Paired blocks and null validation

For each length L, draw IID starting indices uniformly from 0 to 131−L using NumPy PCG64 seeded with 20261204. Draw ceil(131/L) blocks with replacement per replication and keep the first 131 indices. The same indices select PB, Reg T, FF6 and AP10_B jointly. Each draw is refit with an intercept. The two strategy estimates are paired.

Null data are constructed before any resampling as y0 = X beta_hat + residual_hat = y − alpha_hat, with X containing the seven factors and beta_hat from unrestricted OLS. This imposes zero full-sample intercept while retaining ordered (X, residual_hat) joint blocks, rather than drawing independent residuals or imposing a fixed design on bootstrap paths. The null draw's regression intercept equals alpha_star − alpha_hat; the HAC(4) SE is unchanged by this constant translation. Use the right tail of its studentized distribution at observed HAC(4) t, with (exceedances + 1)/(valid draws + 1). Also report raw-intercept null p and optional bootstrap-t interval. Noncircular sampling can reweight endpoints. No additional centering or selection is performed.

Deterministic synthetic test used serially dependent factors and errors, projected errors, and injected 0.4% / 0.2% monthly intercepts. Explicitly null-recentered Statsmodels fits reproduced all 128 draws for both capitals, max absolute null-alpha difference 1.01e-17. Real-data tests independently refit 20 draws for each block length and both outcomes with Statsmodels. Largest real null-alpha difference 5.5e-18. Every sampled index set was checked for length, range and consecutive within-block dates.

Positive estimate frequency is descriptive. The separate null distribution provides the test.
