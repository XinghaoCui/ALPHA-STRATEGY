# Window-layer experiment code review

Date: 2026-12-05

Reviewers:

- `review_warmup_fix_a`
- `review_warmup_fix_b`

Decision: approved.

- P0 findings: 0
- P1 findings: 0
- P2 findings after follow-up: 0
- Reviewed gate inputs: 36
- Frozen experiment: Core internal windows 36/24/18/12 months, five-leg outer windows 36/24/18/12 months, and re-estimation intervals 3/6/12 months.

Two independent reviewers rechecked the complete reviewed dependency closure and the final warmup-audit repair. The main 48-path replay retains strict full-window requirements, while only the registered warmup-invariance probe may use the shorter history that production uses before the formal period.

The repaired audit replica uses `min(k, outer_window)` only when that warmup probe explicitly enables partial pre-formal history, rejects fewer than two observations and any missing leg return, and matches production across all 4 outer windows × 5 registered warmups. From month 60 onward every probe is required to match the warmup-60 reference exactly. The source-float32 gate, Core propagation, outer-risk/Core-risk separation, PB accounting and all other previously reviewed checks remain unchanged. The 36 registered source/protocol hashes in `code_review.json` bind this approval to the reviewed files.
