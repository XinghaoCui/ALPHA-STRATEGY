# ChatGPT handoff — AP-tree Phase II Stage 2 alpha stability

## Decision and scope

**PASS, completed 2026-12-08.** Frozen five-leg P03 showed statistically credible and economically meaningful historical net alpha in aggregate against the independently frozen Canonical L10 AP10_B benchmark jointly with FF6. Primary PB annualized full-sample alpha is 3.4957%. Its registered 12-month bootstrap percentile CI is [1.9018%, 4.6902%], and its separate null-imposed one-sided p is 0.0009995. All 72 rolling 60-month PB estimates exceeded 1% annualized. Reg T provides a consistent secondary check. The evidence is historical and conditional on the frozen design. Stage 2 stopped for review.

## Verified facts and exact inputs

Project root is `C:/Users/Han/Projects/ALPHA-APTREE`. Paths below are relative to that root.

| Role | Frozen or verified path |
|---|---|
| Benchmark freeze | `results/aptree_alpha_20261204/phase_04_10_l10/run_002/BENCHMARK_FREEZE_MANIFEST.json` |
| AP10_B realized returns | `results/aptree_alpha_20261204/phase_04_10_l10/run_002/FROZEN_AP_TEST_SERIES.csv` |
| FF6 and RF provenance | `results/aptree_alpha_20261204/phase_01_04/run_001/ff6_monthly.csv` |
| PB ledger | `results/fiveleg_improvement_20261201/p03_pb/p03_ledger_monthly.csv` |
| Reg T ledger | `results/fiveleg_improvement_20261201/p03_regt/p03_ledger_monthly.csv` |
| Frozen aggregate return archive | `results/aptree_alpha_20261204/phase_01_04/run_001/frozen_strategy_monthly.csv` |
| Prior formal inference | `results/aptree_alpha_20261204/phase_04_10_l10/run_002/FORMAL_ALPHA.csv` and `FORMAL_BETAS.csv` in that directory |
| Stage 1 audit | `research/aptree_alpha/phase_ii_inference/stage1_alignment_gate/run_001/` |
| Stage 2 output | `research/aptree_alpha/phase_ii_inference/stage2_alpha_stability/run_001/` |

The manifest hash is `42d175e7dc770757a8b438bfe18b740fe5bb4612e0fc75352a110e9bbab44107`. All Stage 1 frozen aggregate SHA-256 values matched. All series have the identical 131 unique realized-month keys for 2015-02 through 2025-12, zero missing regression values, and decimal units. The PB and Reg T ledger `excess_total` values were exact matches to the frozen aggregate archive. Ledger `total_net − rf` also reconciled to within 1e-12. M3 uses these existing net excess returns directly, plus MKT−RF, SMB, HML, RMW, CMA, MOM and AP10_B. Stage 1's partial gate for leg-level certification remains separate from the verified aggregate sample. [Hash audit](../00_input_audit/INPUT_HASH_AUDIT.csv) · [Month and RF audit](../00_input_audit/SAMPLE_ALIGNMENT_AUDIT.csv)

## Statistical results

The benchmark model is monthly OLS with an intercept. Annualization is arithmetic (12 × monthly alpha). The archived reference for PB is monthly alpha 0.2913087%, annual alpha 3.49570445%, annual HAC(4) SE 0.72137127 percentage points, t = 4.84591581, two-sided p = 1.26029e-6, 95% CI [2.08184274%, 4.90956616%] and R² = 0.42738295. The corresponding archived annual Reg T alpha is 2.92935026%, t = 4.05062370 and R² = 0.43049576.

| Capital | Block | Mean alpha | Median | SD (pp) | P5 | P95 | 95% percentile CI | Null t hits | One-sided null p | 95% bootstrap-t CI |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| PB | 12 | 3.3578% | 3.3744% | 0.6909 | 2.1993% | 4.4847% | [1.9018%, 4.6902%] | 1 | 0.0009995 | [2.0702%, 5.2792%] |
| Reg T | 12 | 2.7940% | 2.8091% | 0.7237 | 1.5741% | 3.9620% | [1.3311%, 4.1615%] | 3 | 0.0019990 | [1.4496%, 4.6686%] |
| PB | 6 | 3.2294% | 3.2247% | 0.7113 | 2.0362% | 4.3811% | [1.7773%, 4.5769%] | 0 | 0.0004998 | [2.3256%, 5.2910%] |
| Reg T | 6 | 2.6608% | 2.6625% | 0.7237 | 1.4465% | 3.8175% | [1.1886%, 4.0237%] | 0 | 0.0004998 | [1.7573%, 4.7335%] |
| PB | 18 | 3.4685% | 3.4844% | 0.6092 | 2.4641% | 4.4785% | [2.2949%, 4.6442%] | 0 | 0.0004998 | [2.0054%, 4.8135%] |
| Reg T | 18 | 2.9050% | 2.9394% | 0.6655 | 1.7511% | 3.9711% | [1.4984%, 4.1455%] | 2 | 0.0014993 | [1.3492%, 4.3880%] |

P50 is the median. Each row had 2,000 successful, finite, positive unrestricted estimates and zero failures. The positive estimate share is descriptive. The raw, unstudentized separate null test was at the Monte Carlo floor (1/2001) in all rows. Use the studentized null p for the reported inference. [Bootstrap statistics](../01_bootstrap/BOOTSTRAP_RESULTS.csv) · [Bootstrap validation](../01_bootstrap/BOOTSTRAP_METHOD_VALIDATION.md)

| 60-month rolling alpha | Windows | Mean | Median | P10 | P90 | Minimum, end month | Maximum, end month | Positive | Above 1% | Longest negative streak |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| PB | 72 | 3.518% | 3.479% | 3.144% | 3.832% | 2.910%, 2025-04 | 4.171%, 2023-02 | 100% | 100% | 0 |
| Reg T | 72 | 3.013% | 3.082% | 2.474% | 3.425% | 2.146%, 2025-04 | 3.713%, 2023-02 | 100% | 100% | 0 |

Windows end from January 2020 through December 2025. All intercepts agree with independent Statsmodels fits. Adjacent windows overlap by 59 months, so the sequence is descriptive. [Window estimates](../02_rolling_alpha/ROLLING_60M_ALPHA.csv) · [Chart](../02_rolling_alpha/ROLLING_60M_ALPHA.png)

| PB M3 loading | Beta | HAC(4) SE | t | Two-sided p | 95% CI |
|---|---:|---:|---:|---:|---|
| MKT−RF | −0.04919 | 0.08381 | −0.587 | 0.5573 | [−0.21346, 0.11508] |
| SMB | −0.09027 | 0.03695 | −2.443 | 0.01458 | [−0.16270, −0.01784] |
| HML | +0.10045 | 0.01927 | +5.212 | 1.867e-7 | [0.06268, 0.13822] |
| RMW | +0.17618 | 0.03841 | +4.587 | 4.498e-6 | [0.10090, 0.25147] |
| CMA | −0.07400 | 0.03211 | −2.305 | 0.02118 | [−0.13693, −0.01107] |
| MOM | −0.02788 | 0.01940 | −1.437 | 0.1508 | [−0.06590, 0.01015] |
| AP10_B MVE | +0.04748 | 0.08949 | +0.531 | 0.5957 | [−0.12792, 0.22288] |

SMB, HML, RMW and CMA are meaningful at individual unadjusted 5% significance. A one-percentage-point higher AP10_B is associated with a 0.0475 percentage-point higher PB return conditional on FF6, with substantial uncertainty. The archived AP-only beta is −0.010447. The correlated FF6 exposures contribute −0.057928 to the marginal slope, fully explaining the change from the joint AP slope +0.047481. FF6 explains 98.61% of AP10_B variance. AP correlations are 0.963 with MKT−RF, 0.505 with SMB, 0.153 with HML, −0.099 with RMW, −0.104 with CMA and −0.402 with MOM. This overlap and the wide AP confidence interval limit economic inference from the sign. [Beta evidence](../03_factor_beta/BETA_INTERPRETATION.md)

## Assumptions and independent verification

Noncircular moving blocks sample contiguous rows with replacement and truncate to 131. Within each block length, a common index matrix is applied to both outcomes and all factors. Each length reinitializes NumPy PCG64 with seed 20261204. The null outcome is constructed by subtracting the full-sample OLS intercept from each historical outcome. This imposes zero intercept while retaining factors, slopes and fitted residuals. Refitting paired blocks yields a null intercept equivalent to the unrestricted draw intercept minus the original intercept. The standardized statistic uses draw-specific Bartlett HAC(4) SE with no small sample correction, consistent with the frozen convention. The right-tail p is (1 + hits)/(1 + valid draws). Statsmodels explicitly refit 128 deterministic synthetic null draws and 20 real-data draws per block length, each for both capitals. Maximum absolute monthly null intercept differences were 1.01e-17 and 5.5e-18 respectively. Index continuity, length and support were checked for all draws. The seven PB betas and full HAC matrix matched independent Statsmodels calculations.

## Economic interpretation and concentration

The percentile and studentized intervals sit above zero and the 1% economic threshold for all registered lengths. The one-sided zero-alpha tests agree across lengths. All rolling windows cleared 1%, though the path varied. Exact full-sample Frisch–Waugh–Lovell attribution grouped the intercept contribution by realized calendar year using the same factor design. The three largest positive contributors (2021, 2016, 2018) account for 57.7% of signed PB alpha and 45.7% of gross absolute year contributions. The same years account for 66.3% signed and 49.8% gross absolute for Reg T. The strongest PB contribution, 2021, is 0.795 percentage points of the 3.496% total. Contributions are uneven, but taken together with rolling persistence the evidence favors broadly recurring historical alpha over a single-episode explanation. This descriptive attribution did not use a formal excessive-concentration cutoff. [Calendar-year attribution](../02_rolling_alpha/FULL_SAMPLE_ALPHA_YEAR_CONTRIBUTIONS.csv)

## Unresolved issues and review boundary

The sample is finite and shared by both specifications. The moving-block procedure approximates dependence and can reweight endpoints. Small tail-hit counts imply coarse p-value resolution, especially at the 1/2001 floor. Bootstrap intervals are conditional on the selected P03 and frozen benchmark and do not account for upstream strategy or methodology selection. Realized net returns inherit historical ledger cost assumptions. Regime change, future turnover or trading costs, AP10_B versus FF6 identification and standalone leg certification remain open. This historical analysis supplies no prospective validation. Stage 2 touched only its new output directory, used the existing interpreter with OPENBLAS_NUM_THREADS=1, and stopped after the authorized modules. [Phase report](PHASE_REPORT.md) · [Reproduction commands](REPRODUCIBILITY.md) · [Final interpretation](FINAL_ALPHA_STABILITY_INTERPRETATION.md)
