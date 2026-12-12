# Five-leg rolling execution replay preregistration (2026-12-12)

## Question and baseline

Test whether the five-leg account should consolidate stock positions across its open and close execution clocks before trading, and quantify partial-fill impact under a frozen dollar-volume cap. Reuse the IBES6 five-leg V0 weights (H8), single P03 PB total-capital ledger, C1 historical-cap borrow tiers, RF daily series, and 10 bp one-way cost. Evaluate V0 and the already adopted V10 monthly 90% V0 / 10% market blend on the common 130 realized months, 2015-02..2025-11. These dates are repeatedly used development history, not a fresh OOS sample.

The prior order audit grouped by `(execution_clock, PERMNO)`. It establishes netting inside an execution clock only. This study explicitly measures opposite orders across clocks. Source inspection confirms the existing books use actual next-session execution prices (`next_open` / `next_close`); the frozen monthly H8/P03 adoption series remains a separate reference for reconciling the daily fill path and compounding.

## Frozen arms

All nine execution arms below are evaluated as V0 and the already adopted V10 monthly blend. The primary challenger is `common_close_5pct_100m`; the separate-clock cap arm is its execution-policy control. Unless specified otherwise, use $100m initial capital and the existing C1/PB assumptions.

1. `production_clocks_unlimited`: separate next-session open/close fills, no volume cap.
2. `production_clocks_5pct_100m`: separate next-session fills, capped at 5% of lagged 20-session median dollar volume per PERMNO per trading day.
3. `common_close_unlimited_100m`: one account-level stock target summed across all five sleeves and both clocks, executed at next-session close, with full fills.
4. `common_close_1pct_100m`: common-close fills capped at 1% ADV.
5. `common_close_2_5pct_100m`: common-close fills capped at 2.5% ADV.
6. `common_close_5pct_100m`: common-close fills capped at 5% ADV (primary challenger).
7. `common_close_10pct_100m`: common-close fills capped at 10% ADV.
8. `common_close_5pct_10m`: common-close fills capped at 5% ADV with $10m initial capital.
9. `common_close_5pct_1bn`: common-close fills capped at 5% ADV with $1bn initial capital.

The 1% ADV arm is a prespecified sensitivity alongside the 2.5%, 5%, and 10% grid. Common-close moves the former open-clock stock target to the close; report its result as a combined netting-and-execution-clock change.

Pending orders remain in the position ledger and are retried daily. A new formation replaces the old desired target. Missing / zero ADV or missing execution prices permit no fill. Do not fabricate fills for delisted names. Orders at open consume that PERMNO's daily participation budget before its close order. No price impact beyond the same 10 bp turnover fee. Do not select parameters based on these results.

## Daily accounting

Use CRSP `tot_ret` for stock total returns and the FF daily `mktrf` for the existing index-futures hedge; credit/cost daily RF and daily-scaled P03 borrow, financing, margin and basis terms. Split close-to-close stock return around adjusted open where available and assign any residual needed to reconcile exactly to `tot_ret` to the intraday segment. Orders use actual execution-clock prices; the $ADV input is `abs(prc) * vol` in dollars, with a 20 prior-session median and at least 10 observations, excluding the current session. Apply 5% once per stock across open and close fills on a date. Rates are annual PB/C1 assumptions converted to 252 trading days. Report this as a daily application of P03's registered capital mechanics; separately reconcile it against frozen monthly V0, and do not describe small daily-versus-monthly compounding differences as alpha.

For each arm, save daily account returns, monthly compounded total returns, RF and market returns, realized average and peak gross/net stock exposure, hedge exposure, filled notional, fees, wait days, unfilled / superseded target notional and margin status. Report RF-excess Sharpe, net CAGR, CAGR minus RF, MDD, turnover and cost; show V0 and V10. Estimate paired circular 12-month block intervals (2,000 draws, seed 20261212) for same-execution-policy arms and common-close cap versus common-close no-cap. Keep separate-clock versus common-close comparisons explicitly labeled as a combined netting-and-clock change.

## Gates and workflow

Rebuild the adopted portfolio and its monthly orders once in one shared CRSP process. Reconcile weights, dates, RF, source baseline rows, order identities, and no-cap timing arms before interpreting the cap challenger. Preserve the previous study outputs. Code must receive independent subagent review; fix any verified P0/P1 and obtain reviewer confirmation before targeted lightweight tests and the single high-memory full run. After the run, use a separate standard-library / NumPy audit that reads only saved daily and monthly outputs to recompute monthly returns, all primary metrics and paired intervals. Save its result and reconcile all 130 months. Do not store licensed row-level CRSP in the study directory.

## Pre-run amendment (2026-12-12)

A source-level review and independent code review identified accounting defects before any replay was run. The implementation is amended as follows; no parameter was selected from results and no data output has been generated:

- The nine code arms now match the frozen list above. The source monthly H8/P03 adoption series remains a separate reference; its gap versus daily actual fills is reported as timing plus daily-compounding reconciliation.
- The old target remains active through the formation-date close. Its final close order is attempted with that date's remaining ADV budget before the new target replaces any residual.
- P03 charges are split across two half-day ledger calls, so each call uses one half of the 1/252 daily annual-rate charge. Daily `mktrf` is split into two geometric half-session returns, preserving the exact daily compound return. Future hedge orders are netted as one account instrument and trade only when a new hedge target is installed; the hedge then drifts with the market return between target updates.
- Stock P&L, account exposure, and borrow fees net holdings by PERMNO across execution-clock buckets. Cross-clock orders themselves remain separate in the production-clock arm and net only in the common-close arm.
- Missing execution prices never create fills. Missing CRSP `tot_ret` is treated as a zero mark return, consistent with the legacy holdings helper; such positions remain in the account until a later executable target or the sample ends. The daily output records residual inventory so this limitation is visible.
- The independent saved-output audit now checks all summary metrics, daily event reconstruction, exposure summaries, V10 blends, P03 margin gates, order-netting decomposition, and paired block intervals. The drawdown calculation uses the initial NAV as an explicit peak observation.

These changes correct implementation defects and specify executable timing; they do not alter the frozen 5% ADV main specification, the registered ADV/AUM sensitivities, sample, or cost assumptions.


## Post-run accounting amendment (2026-12-12; before corrected replay)

The first audited diagnostic replay showed that missing post-delisting prices could leave a material frozen exit inventory in the daily ledger. The first run and its independent audit are preserved under `attempt_1_zero_fill/`; it is not the primary result. A bounded CRSP read over traded PERMNOs found 2,430 dated `delret` events in 2015-01..2025-11, each with a finite same-date `tot_ret`. The corrected replay will apply the registered `tot_ret` through the event date, prohibit a same-close order fill for that PERMNO, then settle the net position to cash without an extra trade or fee. Before settlement, each event's net PERMNO value and account NAV are saved; the independent audit reconstructs normalized settlement amounts, verifies every `(date, PERMNO)` against a frozen event-key digest, and confirms zero same-close fills/fees against daily diagnostics. A formation-date target cannot re-enter a name that delists that same date. Other missing-price names remain unfilled and visible in residual diagnostics. The nine frozen arms, ADV/AUM grid, windows, costs, bootstrap and metrics are unchanged; this is an accounting correction, not parameter selection. Independent review and focused tests are required again before the corrected single-process replay.
