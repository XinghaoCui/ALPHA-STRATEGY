# Review record

Two independent reviewers covered the order/capacity and event/IPCA paths. The production order boundary already groups each sleeve's target and prior marked position by execution session and security. This work captures that parent order directly, and no execution-core code was changed.

Pre-run changes after review:

- Order results reconcile cost, long-short P&L and turnover directly to the frozen adoption CSV. ADV uses float64 arithmetic; exits with missing ADV appear in the unfilled-dollar ranking rather than disappearing from the priced participation ranking.
- Insider matching uses decision-close net intended positions and freezes the pair before checking the execution price. Eligible source duplicates are processed from the first available record forward. Session, release and revision data are date-level; the source may not retain earlier overwritten vintages.
- The K6 guard projects around raw K9 targets and uses prior marketable holdings marked only through formation. The identity replay and challenger both use C1 and P03, and the identity replay gates precisely aligned total returns, costs and exposures.
- The separate saved-data audit requires all three branches by default. It uses only generated monthly tables and the frozen baseline CSV, and recomputes the paired IPCA intervals without importing the trading code.

Lightweight support: eight unittest cases passed (four order/capacity/borrow, four IPCA) and seven availability-dedup doctest examples passed. A test-only dependency on pytest was removed after the first discovery run because the production Python 3.14 environment did not provide it. The IPCA test index was aligned with the diagnostic schema. The single shared-panel run started only after the targeted code review and these checks.
