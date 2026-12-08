"""Independent inference verification and aggregate decision evidence."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from canonical_real_validation import OUT
from baseline import MONTHS, FACTORS

BASE=Path("results/aptree_alpha_20261204")
BASELINE=BASE/"phase_01_04/run_001"

def month_csv(path):
    x=pd.read_csv(path,index_col="realized_month")
    x.index=pd.PeriodIndex(x.index,freq="M")
    assert x.index.equals(MONTHS)
    return x

def sha(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data,"sha256").hexdigest()

def main():
    freeze=json.loads((OUT/"BENCHMARK_FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    ff=month_csv(BASELINE/"ff6_monthly.csv")
    strategies=month_csv(BASELINE/"frozen_strategy_monthly.csv")
    ap=month_csv(OUT/"FROZEN_AP_TEST_SERIES.csv")
    fits=pd.read_csv(OUT/"FORMAL_ALPHA.csv")
    max_err=0.
    assert len(fits)==len(freeze["models"])*2*2*3
    for row in fits.itertuples():
        y=strategies["pb_excess_total" if row.capital=="PB" else "regt_excess_total"]
        x=ap[[row.benchmark]]
        if row.model=="FF6_plus_AP":
            x=ff[FACTORS].join(x)
        linear=sm.OLS(y,sm.add_constant(x)).fit(
                   cov_type="HAC",cov_kwds={"maxlags":row.lag,"use_correction":False})
        a=linear.params.iloc[0]
        se=linear.bse.iloc[0]
        actual=np.array([row.alpha_monthly,row.alpha_annual,row.nw_se_monthly,row.nw_se_annual,
                 row.t,row.p_one_sided_positive,row.p_two_sided,row.ci95_annual_low,
                 row.ci95_annual_high,row.r_squared])
        reference=np.array([a,12*a,se,12*se,linear.tvalues.iloc[0],norm.sf(linear.tvalues.iloc[0]),
                     linear.pvalues.iloc[0],*(12*linear.conf_int().iloc[0]),linear.rsquared])
        np.testing.assert_allclose(actual,reference,rtol=1e-9,atol=1e-11)
        max_err=max(max_err,float(np.max(abs(actual-reference))))
    coverage=pd.read_csv(OUT/"TEST_COVERAGE_DIAGNOSTICS.csv")
    diagnostics=coverage.groupby("benchmark").agg(node_months=("breach","size"),breaches=("breach","sum"),
                 max_excluded_weight=("excluded_weight","max"),min_members=("stocks","min"))
    diagnostics.to_csv(OUT/"TEST_COVERAGE_SUMMARY.csv")
    proof=dict(rows=len(fits),max_absolute_independent_difference=max_err,
               historical_inputs={p.name:sha(p) for p in [BASELINE/"ff6_monthly.csv",
                               BASELINE/"frozen_strategy_monthly.csv"]},
               benchmark_freeze=sha(OUT/"BENCHMARK_FREEZE_MANIFEST.json"),
               alpha_sha256=sha(OUT/"FORMAL_ALPHA.csv"))
    (OUT/"INDEPENDENT_FORMAL_CHECK.json").write_text(json.dumps(proof,indent=2),encoding="utf-8")
    print(json.dumps(proof,indent=2))
    print(fits.query("lag==4").to_string(index=False))
    print(diagnostics.to_string())

if __name__=="__main__":
    main()
