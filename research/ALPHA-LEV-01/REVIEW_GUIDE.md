# GPT Review Package | Suggested review sequence

1. Check the two capital denominators using results/reference.csv. Futures enter gross and risk, never cash assets. Compare the 1× formation book with R1 and identify timing and fee differences.
2. Use review.py for numerical checks. Review results/paired.csv and block_length.csv before interpreting the 1.5× premium. The primary pair was chosen before this run. P5 and the additional hard-name and size screens are exploratory.
3. Start with A100_L1_H5, A100_L1.5_H5, A100_L2_H5, P5_A50_L1.25_H5 and ewma100. Verify that the completion denominator changes under projection. Challenge any inference from hypothetical post-breach wealth.
4. Inspect exit_check.csv and valid_recall.csv. Reconcile earlier settlement, absent D and the valid-volume alternative. Shortfall counts are conditional on adversarial selection. Never convert them into empirical recall probabilities.
5. Review the price-only, margin-only and joint evidence in shock_grid.csv. Assess whether marked collateral, settlement reserve, assumed bridge credit and execution volumes could make the scenario optimistic or conservative. Verify that full-period matched leverage never enters actual dynamic decisions.
6. Separate arithmetic return from CAGR, the production model from pricing factors, and research reproducibility from suitability. Flag any contrary evidence using the file, account, month and field. No order, external upload, new data entitlement or strategy change is authorized.

The smaller archive omits licensed tapes, full path NPZ files, tool caches, vector figure sources, large stress-path details and typesetting inputs. The study scripts are included for inspection. Only review.py is intended to run directly from that archive.
