"""Render the baseline estimates and synthetic node depth diagnostics."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

out=Path("results/aptree_alpha_20261204/phase_01_04/run_001")
x=pd.read_csv(out/"alpha_regressions.csv").query("lag == 4")
x=x.assign(label=x.capital.str.upper()+" / "+x.model)
fig,ax=plt.subplots(figsize=(8,4))
ax.errorbar(100*x.annual_alpha,x.label,
            xerr=[100*(x.annual_alpha-x.annual_ci_low),
                                        100*(x.annual_ci_high-x.annual_alpha)],fmt="o")
ax.axvline(0,color="gray",linewidth=.8)
ax.set(xlabel="Annualized arithmetic net alpha (%)",title="P03 CAPM (M0) and FF6 (M1) | 2015-02 to 2025-12")
ax.text(.02,.02,"131 realized months · 95% HAC confidence intervals, lag 4",
        transform=ax.transAxes)
fig.tight_layout()
fig.savefig(out/"baseline_alpha.png",dpi=160)
plt.close(fig)
x=pd.read_csv(out/"factor_loadings.csv").query("lag == 4 and model == 'M1'")
fig,ax=plt.subplots(figsize=(8,4))
x.pivot(index="factor",columns="capital",values="beta").plot.bar(ax=ax)
ax.set(title="P03 excess returns vs official monthly FF6 | 2015-02 to 2025-12",
       ylabel="Loading (return per unit factor return)",xlabel="")
fig.tight_layout()
fig.savefig(out/"factor_exposures.png",dpi=160)
plt.close(fig)

