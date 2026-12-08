# Phase II Stage 2 — Alpha stability

Completed 2026-12-08. **Gate PASS.** Primary bootstrap and rolling calculations passed independent verification. Supplementary Reg T and PB beta diagnostics also completed.

## Verified facts

The aggregate sample contains exactly 131 unique realized months from February 2015 through December 2025. Every PB, Reg T, FF6 and AP10_B observation is finite and uses decimal returns. Frozen aggregate fingerprints match Stage 1. The Canonical L10 benchmark freeze SHA-256 is `42d175e7dc770757a8b438bfe18b740fe5bb4612e0fc75352a110e9bbab44107`. Both P03 `excess_total` streams exactly match the frozen archive, and ledger `total_net − rf` agrees to numerical tolerance. No further RF deduction entered the regressions. Stage 1's PARTIAL PASS pertains to standalone leg alignment, outside this aggregate analysis. [Input manifest](../00_input_audit/STAGE2_INPUT_MANIFEST.json) · [Exact input paths and hashes](../00_input_audit/INPUT_HASH_AUDIT.csv) · [Sample audit](../00_input_audit/SAMPLE_ALIGNMENT_AUDIT.csv)

## Assumptions and methods

M3 fits a constant, six official FF6 factors and the frozen AP10_B MVE on each net-excess outcome. Arithmetic annualization multiplies the monthly intercept and its standard error by 12. Synchronized, noncircular moving blocks sample the same rows for both capital specifications and every factor. The 12-month block length is primary, with 6 and 18 as sensitivity, using 2,000 draws per length and seed 20261204. A distinct zero-alpha data construction retains unrestricted slopes and ordered factor-residual pairs. The one-sided null test uses the HAC(4) studentized right tail with finite Monte Carlo adjustment. The rolling estimates use 60 months and the protocol's 1% annual threshold. [Bootstrap method and validation](../01_bootstrap/BOOTSTRAP_METHOD_VALIDATION.md)

## Statistical results

The archived PB M3 annualized intercept is 3.49570445%, with HAC(4) SE 0.72137127 percentage points, t = 4.84591581, two-sided p = 1.26029e-6, 95% CI [2.08184274%, 4.90956616%] and R² = 0.42738295. Reg T's archived annualized intercept is 2.92935026%. The primary PB percentile bootstrap interval is [1.9018%, 4.6902%]. The separate one-sided null p is 0.0009995 (one exceedance). Reg T's primary interval is [1.3311%, 4.1615%] with p = 0.0019990 (three exceedances). Across all six rows, the lower percentile bounds exceed 1%, the largest null p is 0.0019990, and all 2,000 draws per row succeeded. Statsmodels verified the explicit null on 128 synthetic draws and 20 empirical draws per block length for both capitals. [Bootstrap report](../01_bootstrap/BOOTSTRAP_REPORT.md) · [Full statistics](../01_bootstrap/BOOTSTRAP_RESULTS.csv) · [Draw distributions](../01_bootstrap/BOOTSTRAP_ALPHA_DISTRIBUTIONS.csv)

All 72 rolling windows for each capital were verified with Statsmodels and exceeded 1%. PB ranged from 2.910% to 4.171%, Reg T from 2.146% to 3.713%. The underlying sample is shared, with adjacent windows sharing 59 of 60 months. [Rolling report](../02_rolling_alpha/ROLLING_ALPHA_REPORT.md) · [All windows](../02_rolling_alpha/ROLLING_60M_ALPHA.csv) · [Chart](../02_rolling_alpha/ROLLING_60M_ALPHA.png)

For PB, SMB (negative), HML (positive), RMW (positive) and CMA (negative) have individual two-sided HAC(4) p-values below 0.05. MKT−RF, MOM and AP_MVE have p-values above 0.05. The AP coefficient is −0.010447 in archived M2 and +0.047481 conditional on FF6 in M3 (p = 0.5957). The FF6 omitted-variable term is −0.057928 and reproduces the marginal coefficient. FF6 explains 98.61% of AP10_B time-series variance, with AP–market correlation 0.963. Statsmodels independently verified the seven coefficients and full HAC covariance. [Beta interpretation](../03_factor_beta/BETA_INTERPRETATION.md) · [Coefficient and inference table](../03_factor_beta/FACTOR_BETA_HAC.csv)

## Economic interpretation

Results support positive and economically meaningful historical net alpha under the frozen joint benchmark. The weakest observed PB 60-month window still averaged 2.910% annualized after joint factor adjustment. The exact full-sample intercept attribution puts 57.7% of PB's signed intercept and 45.7% of gross absolute calendar-year contributions in its three strongest years (2021, 2016, 2018). Reg T is more concentrated on this measure at 66.3% signed and 49.8% gross absolute. Contributions are uneven, with negatives in 2015 and 2020, but positive rolling estimates persist across widely separated endpoints. This is descriptive evidence against alpha depending entirely on a narrow episode. There is no registered cutoff for excessive concentration. [Year contributions](../02_rolling_alpha/FULL_SAMPLE_ALPHA_YEAR_CONTRIBUTIONS.csv) · [Final interpretation](FINAL_ALPHA_STABILITY_INTERPRETATION.md)

## Unresolved issues

All observations come from one historical sample. Shared observations, few effective blocks and sparse tail hits limit precision, and finite moving blocks can reweight endpoints. Inference conditions on P03, the benchmark, factor selection, frozen historical cost accounting and available factor inputs. It does not measure performance under future regimes or adjust for upstream strategy design and selection. Strong AP overlap with FF6 limits standalone inference about its conditional sensitivity. Leg-level attribution and certification remain outside the aggregate gate.

## Reproduction and disposition

Recorded module wall time and peak working set were 0.062 s / 150.6 MiB for audit, 5.566 s / 169.5 MiB for bootstrap, 5.991 s / 180.4 MiB for rolling and 0.092 s / 151.5 MiB for beta. Timers start after Python imports. A plot-only layout revision used the saved intercepts. Outputs live in the new versioned directory. No later stage was started. Review the aggregate gate and its limitations before authorizing further work. [Reproduction commands](REPRODUCIBILITY.md) · [Self-contained handoff](CHATGPT_HANDOFF.md)
