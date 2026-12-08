# IPCA Alpha

IPCA Alpha uses instrumented principal component analysis to estimate characteristic-driven risk loadings and latent factors. Its restricted model constrains the characteristic-alpha term to zero. The unrestricted model adds a constant factor to estimate that term. The stock-level inference and the later five-leg portfolio time-series alpha analysis use different response variables and hypotheses.

## Archive layout

- [Archive index](README_CN.md) links the Chinese report, data lineage, validation records, and methodology.
- [Model specification](20_ipca_mathematical_model.md), [estimation and identification](21_estimation_and_identification.md), and [portfolio methodology](24_portfolio_alpha_methodology.md) describe the model and evaluation.
- `source_snapshot/` preserves the exact historical code and directory structure indexed by `source_manifest.json`.
- `scripts/` contains hash and numerical verification, report rendering, and historical execution entry points.
- `figures/`, `logs/`, and the archive’s evidence tables document the historical validation and delivery.

## Reproduction and validation

Use an isolated Windows Python 3.11 environment for historical reproduction. The [environment notes](environment_reproduction.md), [package inventory](requirements_lock.txt), and [environment snapshot](environment_snapshot.txt) record the original environment. Compare installed versions with the Phase 3 manifest before historical verification.

For a fresh environment, install IPCA 0.6.7, NumPy, pandas, SciPy, statsmodels, scikit-learn, Numba, Joblib, and progressbar for estimation and numerical validation. Add PyArrow and DuckDB for historical panel construction, Matplotlib for figures, and ReportLab for `scripts/render_report_pdf.py`. The frozen inventory omits ReportLab. Resolve and record fresh dependency versions separately from the historical inventory.

Use the [frozen manual](reproduction_manual_cn.md) to review `scripts/verify_all.ps1` and `scripts/reproduce_all.ps1`. The verification entry point invokes `verify_archive.py --full-hashes` and checks external frozen inputs and outputs, archived source digests, portfolio reconciliation, and selected numerical results. The historical runner defaults to verification and printing execution plans; historical model estimation requires an explicit switch.

These entry points resolve dependencies using the original archive placement and frozen paths. Running them from the relocated GitHub archive requires the historical layout or a separately validated adapter. Licensed panels, original data roots, and external frozen evidence must be supplied by an authorized researcher. The archived warnings on historical Gate D and complete holdings holdout remain part of the validation record.
