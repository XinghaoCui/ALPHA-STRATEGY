# Phase II Stage 1 — PARTIAL PASS

The aggregate evidence is ready for a separately authorized monthly stability stage. Five natural-month standalone trade returns can be aligned to the actual frozen PB and Reg T formation dates, and an existing combined-trading bridge reproduces both whole-portfolio accounts. Execution-endpoint economics and exact standalone fully capitalized net excess returns by leg remain unresolved. This is not a HOLD on the frozen monthly aggregate inputs.

## Verified aggregate inputs

The benchmark freeze SHA-256 is 42d175e7dc770757a8b438bfe18b740fe5bb4612e0fc75352a110e9bbab44107. Frozen factor series, formal alpha, both P03 ledgers/configs, the archived FF6 and strategy series, and both official French inputs match their prior available hashes. Formal beta is fingerprinted without inventing a prior recorded SHA; all seven primary coefficients independently match. Codes distinguish reference-hash matches from newly observed fingerprints.

PB, Reg T, AP10_B and FF6/RF have the same unique 131 realized months from 2015-02 to 2025-12 and no missing values in modeled fields. All use decimal units. The strategy input is P03 excess_total, already total_net less ledger RF. FF6 regressors are the official monthly excess/spread factors, and AP10_B is a frozen monthly MVE excess factor. Official French RF differs from ledger RF by up to 0.0010101342 decimal, or 10.10 bp. It was tracked for audit and not used to re-deduct RF. The solver alignment is by realized month. The factor label AP_MVE in FORMAL_BETAS.csv is AP10_B's regression-column name.

Only PB/AP10_B/M3 HAC lag 4 was independently recomputed with Statsmodels using the existing data and the existing intercept/normal-tail convention. Annualized arithmetic alpha is 3.49570445%, monthly alpha 0.29130870%, annualized NW SE 0.72137127%, t 4.84591581, one-sided p 6.30145e−7, two-sided p 1.26029e−6, annual 95% CI [2.08184274%,4.90956616%], R² 0.42738295. All stored primary metrics and slopes agree at numerical tolerance. No other model was fitted in this audit.

## Provenance and five-leg alignment

Production sources are exp_combo_methods.build_legs(books=True), holdings_ledger.target_book/combined_net, and results/fiveleg_improvement_20261201/p03_capital_ledger.py. Local reconciliation.csv records 263 Core, 298 Small, 309 WQ40Q, 300 NeissQ and 191 IPCA standalone natural-month trade returns. All five have finite values on all 131 frozen formation dates from 2015-01-30 through 2025-11-28. Dates correspond to the exact formation-date row in P03; the ledger supplies the realized calendar month. This is a documented ledger conversion, not a blind one-month return shift.

Core is the volatility-scaled composite with market hedge, next close. Small is the overnight reversal sleeve, next open. Quarterly WQ40Q and NeissQ keep carry holdings between executions, next close. Production IPCA loads ipca_full_ols_holdings_20100101.csv, next close, then obtains natural-month trade P&L from the holding book. Targets have unique date/PERMNO keys and all 131 formations are present. Saved replay returns agree with the local standalone reconciliation to max 3.06e−16. Existing IV allocation has all 131 dates, sums to one and matches the saved A2 IV_ROLL to max 1.0e−15. Core leverage is available in the replay, from 0.220289 to 1.207481 on these months. Other legs have target/order notionals, rather than separate published scalar leverage series. These are standalone **trade-net** returns, after their book trading costs and carry, before whole-portfolio financing, margin, cash interest, borrow and roll. They are not each allocated PB or Reg T excess returns.

Standalone IPCA p02 ipca_fixed_returns.csv is the different fixed-RF reconnect experiment. It covers 130 common months and differs from the production IPCA trade-net column by as much as 0.02705759 decimal (270.58 bp). It cannot substitute for the actual production sleeve. The phase6.2 IPCA-specific exposure/holding match covers 99.05% of absolute IPCA leg-side weight in the known replay. This supports monthly alignment and confirms the target/clock link, with a residual unmatched factor-exposure mapping.

## Monthly reconciliation and zero certified endpoint windows

P03 uses combined_net, not sum(weight × standalone trade net). Shared open/close order netting, old-position drift/carry and internal/external trading cost change that identity. The naive weighted sum differs from actual trading P&L in 131 of 131 months, up to 0.00099026 decimal (9.90 bp). Add the **archived** trade reconciliation bridge, then calculate the capital aggregate with recorded cash/proceeds/short-margin/futures-margin interest less financing/borrow/unborrowable/basis-roll costs (and separate violation spread only when present). Total return and excess return close for PB within 2.36e−16 and 2.07e−16, for Reg T within 2.10e−16 and 3.07e−16 decimal. PB external archived monthly replay net matches within 1.01e−16. Reg T is verified through the common archived trading bridge and its own recorded capital terms. NAV uses a cumulative product, with maxima 1.09e−14 PB and 5.56e−15 Reg T. Strategy outcome alphas are therefore not additive sums of standalone leg alphas, and this check creates no missing or inferred standalones.

The exact 0-window source is ALPHA-STRATEGY/results/portfolio_ipca_alpha/phase6_2_replay_20261208/run_002/07_common_window_returns.parquet and its signed-off Phase 6.2 report. It uses **L18 A-K5 Restricted IPCA execution-to-execution windows**, a different clock and factor from this AP10_B M3 audit. For 130 windows the monthly PB capital terms are known, but no authorized rule assigns the combined cash, financing, borrow, margin or roll accrual to the session-level start and end NAVs. The December 2025 window has no frozen L18 IPCA factor or endpoints. The existing file explicitly sets both NAV endpoints and window returns missing, with window_validity false. Natural-month replay anchors pass for all 131. This is economic clock/ledger completeness, not merely a formation-vs-realized label mismatch or missing December AP factor.

## Decision and reproduction

PARTIAL PASS reflects verified aggregate 131 months and auditable monthly leg records, with genuinely unresolved executable endpoint returns, some unmatched L18 exposure and no unique per-leg capital allocation of shared costs. Recommend using only the frozen aggregate monthly inputs for the next separately authorized stability stage. Defer leg-alpha attribution at execution endpoints unless the whole-capital timing/accounting and missing L18 factor are approved and validated. No next phase, bootstrap, Euler pricing, new regression specification or optimization was started.

From C:/Users/Han/Projects/ALPHA-APTREE, read-only with respect to all input sources:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
& 'C:/Users/Han/Projects/ALPHA-STRATEGY/.venv_ipca/Scripts/python.exe' -B research/aptree_alpha/phase_ii_inference/stage1_alignment_gate/run_001/audit_stage1.py
```

01 lists exact paths, expected and observed SHA; 02 records sample and M3 checks; 03 inventories all legs and source implementations; 04 lists all 655 leg-months with weights, clocks and L18 mapping; 05 contains 262 PB/Reg T monthly account bridges. This command writes only the audit outputs in its run folder.
