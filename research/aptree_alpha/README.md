# APT Alpha

APT Alpha evaluates the historical net alpha of a frozen five-leg strategy against Fama–French factors and an asset-pricing-tree benchmark. The canonical L10 tree uses security characteristics to construct sorted node portfolios and builds the AP10_B benchmark used in the formal inference. The analysis includes factor exposures, HAC inference, bootstrap and rolling-alpha checks, and a reconciliation of sleeve returns and capital accounting.

## Archive layout

- Root Python modules cover input audits, features, hierarchy and node construction, panel caches, benchmark scoring, historical comparisons, and production pilots.
- [Phase II inference](phase_ii_inference/) contains the alignment gate and the alpha stability work.
- [Phase II closure and Phase III readiness](phase_ii_closure_phase_iii_readiness/) contains attribution, reconciliation, and readiness evidence.
- [Final delivery](final_research_delivery/run_001/README.md) contains the paper, code, frozen source archive, results, figures, provenance, and validation records.

## Reproduction

For historical reproduction, use an isolated Windows environment with CPython 3.11.9. See the [environment manifest](final_research_delivery/run_001/reproducibility/ENVIRONMENT_MANIFEST.txt) for historic versions of NumPy, pandas, SciPy, statsmodels, PyArrow, Numba, and Matplotlib. The historical key and PDF audit scripts also import DuckDB and pypdf. Original report rendering used Microsoft YaHei, headless Edge, and Poppler.

Start with the [data access requirements](final_research_delivery/run_001/reproducibility/DATA_ACCESS_REQUIREMENTS.md) and the [frozen reproduction guide](final_research_delivery/run_001/reproducibility/REPRODUCTION_GUIDE.md). In an authorized historical checkout with the inputs arranged as documented, run the original PowerShell entry point with a new output directory:

```powershell
& 'research/aptree_alpha/final_research_delivery/run_001/reproducibility/REPRODUCE_ALL.ps1' -ProjectRoot <project-root> -Python <python-executable> -Level 1 -OutputRoot <new-output-directory>
```

Replace the placeholders before executing. Level 1 recomputes statistics from frozen strategy, factor, ledger, and comparison inputs. Level 2 also requires the frozen test panels and `-DataRoot`. Level 3 rebuilds from authorized CRSP and Compustat data, daily factor inputs, and frozen delisting evidence. The published materials support inspection of the methods and historical evidence. Full reproduction requires separate access to the documented inputs and preservation of their expected hashes.
