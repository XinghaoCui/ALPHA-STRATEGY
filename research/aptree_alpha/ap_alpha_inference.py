"""Pure AP-tree alpha inference on supplied, already-frozen monthly series."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from baseline import FACTORS, MONTHS, regression

def alpha_table(returns, factors, ap_returns):
    """Returns columns PB and RegT must already be excess returns in decimals."""
    inputs=[returns, factors, ap_returns]
    if any(not item.index.equals(MONTHS) for item in inputs):
        raise ValueError("Expected the same 131 locked realized calendar months")
    if any(not np.isfinite(item.to_numpy(float)).all() for item in inputs):
        raise ValueError("Inference inputs must be finite")
    ff=factors.loc[:,FACTORS]
    rows=[]
    betas=[]
    for spec, ap in ap_returns.items():
        benchmark=pd.DataFrame({"AP_MVE":ap})
        models={"AP_only":benchmark,"FF6_plus_AP":ff.join(benchmark)}
        for capital in ("PB","RegT"):
            for model, x in models.items():
                for lag in (4,3,5):
                    fit=regression(returns[capital],x,lag)
                    alpha=float(fit["coef"][0])
                    se=float(fit["se"][0])
                    half_width=norm.ppf(.975)*se
                    rows.append(dict(benchmark=spec,capital=capital,model=model,lag=lag,
                        n=fit["n"],alpha_monthly=alpha,alpha_annual=12*alpha,
                        nw_se_monthly=se,nw_se_annual=12*se,t=float(fit["t"][0]),
                        p_one_sided_positive=float(fit["p_one"][0]),
                        p_two_sided=float(fit["p_two"][0]),
                        ci95_annual_low=12*(alpha-half_width),ci95_annual_high=12*(alpha+half_width),
                        r_squared=fit["r2"],adjusted_r_squared=fit["adj_r2"]))
                    betas.extend(dict(benchmark=spec,capital=capital,model=model,lag=lag,
                                      factor=name,beta=float(beta))
                                 for name,beta in zip(x.columns,fit["coef"][1:]))
    return pd.DataFrame(rows),pd.DataFrame(betas)

def synthetic_check():
    import statsmodels.api as sm
    rng=np.random.default_rng(20261208)
    ff=pd.DataFrame(rng.normal(0,.04,(len(MONTHS),6)),index=MONTHS,columns=FACTORS)
    f=pd.DataFrame({"synthetic":rng.normal(0,.035,len(MONTHS))},index=MONTHS)
    noise=rng.normal(0,.01,len(MONTHS))
    y=.001+.3*ff.iloc[:,0]+.6*f.synthetic+noise
    p03=pd.DataFrame({"PB":y,"RegT":y-.0005},index=MONTHS)
    out,beta=alpha_table(p03,ff,f)
    x=sm.add_constant(ff.join(f.rename(columns={"synthetic":"AP_MVE"})))
    reference=sm.OLS(y,x).fit(cov_type="HAC",cov_kwds={"maxlags":4,"use_correction":False})
    row=out.query("capital=='PB' and model=='FF6_plus_AP' and lag==4").iloc[0]
    np.testing.assert_allclose([row.alpha_monthly,row.nw_se_monthly,row.t,row.p_two_sided,row.r_squared],
                [reference.params["const"],reference.bse["const"],reference.tvalues["const"],
                 reference.pvalues["const"],reference.rsquared],atol=1e-13,rtol=1e-11)
    assert len(out)==12 and len(beta)==48
    try:
        alpha_table(p03.iloc[:-1],ff,f)
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched sample accepted")
    print("PASS: synthetic AP-only/joint output, Newey-West OLS statsmodels parity and locked calendar guard")

if __name__=="__main__":
    synthetic_check()
