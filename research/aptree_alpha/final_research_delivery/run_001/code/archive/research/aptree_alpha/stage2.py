"""Frozen P03 Stage 2 inference. Run input, bootstrap, rolling, beta sequentially."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

OUTPUT=Path(__file__).resolve().parent
ROOT=Path.cwd()
BASE=ROOT/"results/aptree_alpha_20261204"
RUN=BASE/"phase_04_10_l10/run_002"
REF=BASE/"phase_01_04/run_001"
STAGE1=OUTPUT.parents[1]/"stage1_alignment_gate/run_001"
sys.path.insert(0,str(OUTPUT.parents[2]))
from baseline import FACTORS, MONTHS, blocks, regression
from phase46b_keys import resources

FREEZE="42d175e7dc770757a8b438bfe18b740fe5bb4612e0fc75352a110e9bbab44107"
N=len(MONTHS)
SEED=20261204
REPS=2000
CAPITALS=("PB","Reg T")
LEDGERS={name:ROOT/"results/fiveleg_improvement_20261201"/dir_/"p03_ledger_monthly.csv"
         for name,dir_ in zip(CAPITALS,("p03_pb","p03_regt"))}

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def write(path,text):
    with path.open("x",encoding="utf-8") as stream:
        stream.write(text)

def out(relative):
    p=OUTPUT/relative
    p.parent.mkdir(parents=True,exist_ok=True)
    return p

def save_frame(relative,table):
    with out(relative).open("x",encoding="utf-8",newline="") as stream:
        table.to_csv(stream,index=False)

def monthly(path):
    x=pd.read_csv(path)
    x.index=pd.PeriodIndex(x.realized_month.astype(str).str[:7],freq="M")
    if not x.index.is_unique or not x.index.equals(MONTHS):
        raise ValueError(f"Wrong locked realized month keys: {path}")
    return x

def load_input(audit=False):
    if ROOT.name!="ALPHA-APTREE":
        raise ValueError("Incorrect project root")
    summary=json.loads((STAGE1/"AUDIT_SUMMARY.json").read_text(encoding="utf-8"))
    assert summary["gate"]=="PARTIAL PASS"
    gate=pd.read_csv(STAGE1/"02_PORTFOLIO_ALIGNMENT_AUDIT.csv")
    scope=gate[gate.input.isin(["pb","regt","AP10_B","FF6 and official RF"])]
    assert len(scope)==4 and scope.months.eq(N).all() and scope.missing.eq(0).all() and scope.duplicates.eq(0).all()
    scope=gate[gate.input.str.contains("reproduction")]
    assert len(scope)==10 and scope.abs_difference.max()<1e-12
    recorded=pd.read_csv(STAGE1/"01_INPUT_HASH_AUDIT.csv")
    recorded=recorded[recorded.group.eq("Frozen aggregate")]
    hashes={}
    for row in recorded.itertuples():
        path=Path(row.path)
        actual=sha(path)
        if actual!=row.sha256 or (pd.notna(row.expected) and actual!=row.expected):
            raise ValueError(f"Stage 1 aggregate fingerprint drift: {path}")
        hashes[row.path]=actual
    path=RUN/"BENCHMARK_FREEZE_MANIFEST.json"
    if sha(path)!=FREEZE:
        raise ValueError("Benchmark freeze mismatch")
    ap=monthly(RUN/"FROZEN_AP_TEST_SERIES.csv")
    ff=monthly(REF/"ff6_monthly.csv")
    p03=monthly(REF/"frozen_strategy_monthly.csv")
    aligned=ff[FACTORS].join(ap["AP10_B"].rename("AP_MVE"))
    audit_rows=[]
    for cap,ledger in LEDGERS.items():
        data=monthly(ledger)
        archive=p03[("pb" if cap=="PB" else "regt")+"_excess_total"]
        np.testing.assert_allclose(data.excess_total,data.total_net-data.rf,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(data.excess_total,archive)
        aligned[cap]=data.excess_total
        audit_rows.append(dict(series=cap,rf_convention="already net excess",source=str(ledger)))
    for name,p in [(f,REF/"ff6_monthly.csv") for f in FACTORS]+[("AP_MVE",RUN/"FROZEN_AP_TEST_SERIES.csv")]:
        audit_rows.append(dict(series=name,rf_convention="frozen factor",source=str(p)))
    if not np.isfinite(aligned).all().all():
        raise ValueError("Missing regression input")
    selected=aligned[[*CAPITALS,*FACTORS,"AP_MVE"]]
    provenance={str(STAGE1/name):sha(STAGE1/name) for name in
                ("AUDIT_SUMMARY.json","01_INPUT_HASH_AUDIT.csv","02_PORTFOLIO_ALIGNMENT_AUDIT.csv")}
    if audit:
        save_frame("00_input_audit/INPUT_HASH_AUDIT.csv",
            pd.DataFrame([dict(path=path,sha256=h,status="stage1_hash_match") for path,h in hashes.items()]
                 +[dict(path=path,sha256=h,status="stage1_artifact_verified") for path,h in provenance.items()]))
        save_frame("00_input_audit/SAMPLE_ALIGNMENT_AUDIT.csv",
                   pd.DataFrame(audit_rows).assign(months=N,duplicate_months=0,missing=0,
                     first=str(MONTHS[0]),last=str(MONTHS[-1]),units="decimal"))
        write(out("00_input_audit/STAGE2_INPUT_MANIFEST.json"),json.dumps(
             dict(freeze_sha256=FREEZE,months=MONTHS.astype(str).tolist(),columns=selected.columns.tolist(),
                  stage1_gate=summary["gate"],rf_subtracted_again=False,aggregate_hashes=hashes,
                  prior_audit=provenance,python=sys.executable,
                  versions=dict(numpy=np.__version__,pandas=pd.__version__,statsmodels=sm.__version__)),indent=2))
    else:
        manifest=json.loads(out("00_input_audit/STAGE2_INPUT_MANIFEST.json").read_text(encoding="utf-8"))
        assert hashes==manifest["aggregate_hashes"] and provenance==manifest["prior_audit"]
    return selected,summary["reproduced"]

def estimate(sample):
    """One shared factor matrix for both outcomes."""
    x=sample[:,2:]
    return [regression(sample[:,i],x,4) for i in range(2)]

def independent(sample):
    X=sm.add_constant(sample[:,2:],has_constant="add")
    return [sm.OLS(sample[:,i],X).fit(cov_type="HAC",
                        cov_kwds={"maxlags":4,"use_correction":False}) for i in range(2)]

def draw_stats(sample,indices,alpha):
    estimates=np.full((len(indices),2),np.nan)
    se=np.full_like(estimates,np.nan)
    for j,idx in enumerate(indices):
        draw=sample[idx]
        try:
            fits=estimate(draw)
        except (ValueError,np.linalg.LinAlgError):
            continue
        estimates[j]=[fit["coef"][0] for fit in fits]
        se[j]=[fit["se"][0] for fit in fits]
    # y0 = y - full-sample alpha; re-evaluation explicitly checked on test draws.
    # With intercept present, the constant translation leaves slopes and SE unchanged.
    null=estimates-alpha
    pivots=np.divide(null,se,out=np.full_like(null,np.nan),where=(se>0)&np.isfinite(se))
    return estimates,null,se,pivots

def validate_synthetic():
    rng=np.random.default_rng(37)
    x=rng.normal(0,.03,(N,7))
    e=rng.normal(0,.008,N)
    for t in range(1,N):
        e[t]+=.55*e[t-1]
        x[t]+=.2*x[t-1]
    design=np.column_stack([np.ones(N),x])
    e-=design@np.linalg.lstsq(design,e,rcond=None)[0]
    null_y=x@np.linspace(.12,.34,7)+e
    data=np.column_stack([null_y+.004,null_y+.002,x])
    fits=estimate(data)
    alpha=np.array([f["coef"][0] for f in fits])
    np.testing.assert_allclose(alpha,[.004,.002],atol=1e-13)
    idx=blocks(N,12,128,SEED)
    estimates,null,se,pivots=draw_stats(data,idx,alpha)
    zero=data.copy()
    zero[:,:2]-=alpha
    np.testing.assert_allclose([f["coef"][0] for f in estimate(zero)],[0,0],atol=1e-13)
    largest=0.
    for j in range(len(idx)):
        check=independent(zero[idx[j]])
        reference=np.array([r.params[0] for r in check])
        stderr=np.array([r.bse[0] for r in check])
        np.testing.assert_allclose(null[j],reference,atol=1e-13)
        np.testing.assert_allclose(se[j],stderr,atol=1e-13)
        largest=max(largest,float(np.max(abs(null[j]-reference))))
    assert np.all(np.isfinite(pivots)) and np.isfinite(estimates).all()
    return largest

def bootstrap_stage(table,ref):
    sample=table.to_numpy()
    syn=validate_synthetic()
    fits=estimate(sample)
    alpha=np.array([fit["coef"][0] for fit in fits])
    observed_se=np.array([fit["se"][0] for fit in fits])
    np.testing.assert_allclose(12*alpha[0],ref["alpha_annual"],atol=1e-12)
    np.testing.assert_allclose(observed_se[0],ref["nw_se_monthly"],atol=1e-12)
    summaries=[]
    draws=[]
    independent_error=0.
    for length in (12,6,18):
        idx=blocks(N,length,REPS,SEED)
        assert idx.shape==(REPS,N) and idx.min()>=0 and idx.max()<N
        internal=np.arange(1,N)%length!=0
        assert np.all(np.diff(idx,axis=1)[:,internal]==1)
        est,null,se,piv=draw_stats(sample,idx,alpha)
        # Independent Statsmodels refits of raw and explicitly null-imposed rows.
        null_matrix=sample.copy()
        null_matrix[:,:2]-=alpha
        for i in np.linspace(0,REPS-1,20,dtype=int):
            for j,(raw,zero) in enumerate(zip(independent(sample[idx[i]]),independent(null_matrix[idx[i]]))):
                np.testing.assert_allclose([est[i,j],null[i,j],se[i,j]],
                                           [raw.params[0],zero.params[0],zero.bse[0]],atol=1e-12,rtol=1e-9)
                independent_error=max(independent_error,abs(null[i,j]-zero.params[0]))
        for j,cap in enumerate(CAPITALS):
            annual=12*est[:,j]
            valid=np.isfinite(annual)
            usable=annual[valid]
            count=len(usable)
            mean=float(np.mean(usable))
            q=np.percentile(usable,[2.5,5,50,95,97.5])
            good=np.isfinite(piv[:,j])
            t0=alpha[j]/observed_se[j]
            hits=int(np.sum(piv[good,j]>=t0))
            nhit=int(np.sum(null[valid,j]>=alpha[j]))
            student_q=np.percentile(piv[good,j],[2.5,97.5])
            summaries.append(dict(capital=cap,block_months=length,replications=REPS,successful=count,
                failed_or_singular=REPS-count,success_rate=count/REPS,mean_annual_alpha=mean,
                median_annual_alpha=q[2],bootstrap_sd_annual_alpha=usable.std(ddof=1),
                percentile_95_low=q[0],p05=q[1],p50=q[2],p95=q[3],percentile_95_high=q[4],
                fraction_positive=(usable>0).mean(),observed_t=t0,null_t_successful=int(good.sum()),
                null_t_exceedances=hits,null_one_sided_t_p=(hits+1)/(good.sum()+1),
                null_one_sided_raw_p=(nhit+1)/(count+1),
                studentized_95_low=12*(alpha[j]-student_q[1]*observed_se[j]),
                studentized_95_high=12*(alpha[j]-student_q[0]*observed_se[j])))
            draws.extend(dict(capital=cap,block_months=length,replicate=k+1,alpha_annual=a,
                              null_alpha_annual=12*na,hac4_se_annual=12*b,null_t=c)
                         for k,(a,na,b,c) in enumerate(zip(annual,null[:,j],se[:,j],piv[:,j])))
    result=pd.DataFrame(summaries)
    save_frame("01_bootstrap/BOOTSTRAP_RESULTS.csv",result)
    save_frame("01_bootstrap/BOOTSTRAP_ALPHA_DISTRIBUTIONS.csv",pd.DataFrame(draws))
    write(out("01_bootstrap/BOOTSTRAP_METHOD_VALIDATION.md"),f"""# Paired blocks and null validation

For each length L, draw IID starting indices uniformly from 0 to 131−L using NumPy PCG64 seeded with 20261204. Draw ceil(131/L) blocks with replacement per replication and keep the first 131 indices. The same indices select PB, Reg T, FF6 and AP10_B jointly. Each draw is refit with an intercept. The two strategy estimates are paired.

Null data are constructed before any resampling as y0 = X beta_hat + residual_hat = y − alpha_hat, with X containing the seven factors and beta_hat from unrestricted OLS. This imposes zero full-sample intercept while retaining ordered (X, residual_hat) joint blocks, rather than drawing independent residuals or imposing a fixed design on bootstrap paths. The null draw's regression intercept equals alpha_star − alpha_hat; the HAC(4) SE is unchanged by this constant translation. Use the right tail of its studentized distribution at observed HAC(4) t, with (exceedances + 1)/(valid draws + 1). Also report raw-intercept null p and optional bootstrap-t interval. Noncircular sampling can reweight endpoints. No additional centering or selection is performed.

Deterministic synthetic test used serially dependent factors and errors, projected errors, and injected 0.4% / 0.2% monthly intercepts. Explicitly null-recentered Statsmodels fits reproduced all 128 draws for both capitals, max absolute null-alpha difference {syn:.3g}. Real-data tests independently refit 20 draws for each block length and both outcomes with Statsmodels. Largest real null-alpha difference {independent_error:.3g}. Every sampled index set was checked for length, range and consecutive within-block dates.

Positive estimate frequency is descriptive. The separate null distribution provides the test.
""")
    lines=["# Bootstrap report","",
        "All outputs are conditional on the frozen portfolio, factor and estimation design. Percentile intervals use paired moving blocks. The right-tail p comes from the null-imposed studentized test.","",
        "| Capital | Block | Valid | Mean annual alpha | Percentile 95% CI | Positive draws | Null p | Studentized 95% CI |",
        "|---|---:|---:|---:|---|---:|---:|---|"]
    for r in result.itertuples():
        lines.append(f"| {r.capital} | {r.block_months} | {r.successful} | {r.mean_annual_alpha:.4%} | [{r.percentile_95_low:.4%}, {r.percentile_95_high:.4%}] | {r.fraction_positive:.2%} | {r.null_one_sided_t_p:.6g} | [{r.studentized_95_low:.4%}, {r.studentized_95_high:.4%}] |")
    write(out("01_bootstrap/BOOTSTRAP_REPORT.md"),"\n".join(lines)+"\n")

def rolling_stage(table):
    rows=[]
    stats=[]
    for cap in CAPITALS:
        y=table[cap].to_numpy()
        x=sm.add_constant(table.iloc[:,2:].to_numpy(),has_constant="add")
        windows=[]
        for start in range(N-60+1):
            stop=start+60
            X=x[start:stop]
            Y=y[start:stop]
            coef,_,rank,_=np.linalg.lstsq(X,Y,rcond=None)
            assert rank==X.shape[1]
            a=float(coef[0])
            # Fit coefficients only. Do not compute rolling window significance.
            reference=sm.OLS(Y,X).fit()
            np.testing.assert_allclose(a,reference.params[0],atol=1e-12)
            windows.append(12*a)
            rows.append(dict(capital=cap,start_month=str(MONTHS[start]),end_month=str(MONTHS[stop-1]),
                             months=60,monthly_alpha=a,annual_alpha=12*a))
        z=np.asarray(windows)
        negative=longest=0
        for value in z:
            negative=negative+1 if value<0 else 0
            longest=max(longest,negative)
        stats.append(dict(capital=cap,windows=len(z),mean=z.mean(),median=np.median(z),
                 p10=np.percentile(z,10),p90=np.percentile(z,90),minimum=z.min(),maximum=z.max(),
                 fraction_positive=(z>0).mean(),fraction_above_1pct=(z>.01).mean(),
                 longest_negative_streak=longest,
                 minimum_end_month=str(MONTHS[59+z.argmin()]),maximum_end_month=str(MONTHS[59+z.argmax()])))
    curve=pd.DataFrame(rows)
    summary=pd.DataFrame(stats)
    save_frame("02_rolling_alpha/ROLLING_60M_ALPHA.csv",curve)
    save_frame("02_rolling_alpha/ROLLING_ALPHA_SUMMARY.csv",summary)
    # Exact full-sample OLS intercept attribution by calendar year. No new model.
    factors=table.iloc[:,2:].to_numpy()
    ones=np.ones(N)
    direction=ones-factors@np.linalg.lstsq(factors,ones,rcond=None)[0]
    w=direction/(direction@ones)
    contributions=pd.DataFrame({cap:12*w*table[cap].to_numpy() for cap in CAPITALS},index=MONTHS)
    annual=contributions.groupby(contributions.index.year).sum().rename_axis("calendar_year").reset_index()
    save_frame("02_rolling_alpha/FULL_SAMPLE_ALPHA_YEAR_CONTRIBUTIONS.csv",annual)
    lines=["# 60-month rolling alpha","","The 72 windows per capital overlap. These are descriptive arithmetic annualized intercepts. No window significance tests were calculated. All intercepts were independently verified with Statsmodels.",""]
    for r in summary.itertuples():
        year=annual[["calendar_year",r.capital]].sort_values(r.capital,ascending=False)
        strongest=year.head(3)[r.capital].sum()
        lines.append(f"- **{r.capital}**. Median {r.median:.3%}, 10th–90th percentile {r.p10:.3%} to {r.p90:.3%}, min {r.minimum:.3%} (ending {r.minimum_end_month}), max {r.maximum:.3%} (ending {r.maximum_end_month}). {r.fraction_positive:.2%} positive, {r.fraction_above_1pct:.2%} above 1%, longest negative streak {r.longest_negative_streak}.")
        lines.append(f"- **{r.capital} concentration**. Largest three positive calendar-year contributions ({', '.join(map(str,year.head(3).calendar_year))}) account for {strongest/year[r.capital].sum():.1%} of the signed full-sample intercept and {strongest/np.abs(year[r.capital]).sum():.1%} of gross absolute yearly contribution. This is an exact FWL attribution under one fixed full-sample design, not a set of subperiod alpha regressions.")
    write(out("02_rolling_alpha/ROLLING_ALPHA_REPORT.md"),"\n".join(lines)+"\n")
    plot_rolling(curve)

def plot_rolling(curve):
    os.environ["MPLCONFIGDIR"]=str(OUTPUT/"02_rolling_alpha/.matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick
    fig,ax=plt.subplots(figsize=(10.6,5.0))
    fig.patch.set_facecolor("#fbfcfe")
    ax.set_facecolor("#fbfcfe")
    for cap,color in zip(CAPITALS,["#124381","#c15a2c"]):
        g=curve[curve.capital.eq(cap)]
        ax.plot(pd.PeriodIndex(g.end_month,freq="M").to_timestamp("M"),g.annual_alpha,
                color=color,lw=2.3,label=cap)
    ax.axhline(0,color="#59636f",lw=1,label="Zero alpha")
    ax.axhline(.01,color="#468466",ls="--",lw=1.4,label="1% economic threshold")
    ax.set(xlabel="Rolling window ending month",ylabel="Annualized arithmetic alpha")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1,decimals=1))
    ax.grid(axis="y",alpha=.19)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False,ncols=2)
    fig.subplots_adjust(left=.095,right=.975,top=.81,bottom=.13)
    fig.text(.095,.94,"Frozen five-leg P03 | 60-month rolling alpha",
             fontsize=16,weight="semibold",color="#182538")
    fig.text(.095,.88,"FF6 + frozen AP10_B · 72 overlapping, descriptive estimates per capital",
             fontsize=10,color="#515968")
    fig.savefig(out("02_rolling_alpha/ROLLING_60M_ALPHA.png"),dpi=175)
    plt.close(fig)

def beta_stage(table):
    y=table.PB
    x=table.iloc[:,2:]
    primary=regression(y,x,4)
    reference=sm.OLS(y,sm.add_constant(x,has_constant="add")).fit(cov_type="HAC",
                                cov_kwds={"maxlags":4,"use_correction":False})
    prior=pd.read_csv(RUN/"FORMAL_BETAS.csv")
    def archived(model):
        return prior.query("benchmark=='AP10_B' and capital=='PB' and lag==4 and model==@model").set_index("factor").beta
    np.testing.assert_allclose(primary["coef"],reference.params,atol=1e-12,rtol=1e-10)
    np.testing.assert_allclose(primary["se"],reference.bse,atol=1e-12,rtol=1e-10)
    np.testing.assert_allclose(primary["coef"][1:],archived("FF6_plus_AP").reindex(x.columns),
                               atol=1e-12,rtol=1e-10)
    # Independent sandwich in original design coordinates for the full covariance.
    design=sm.add_constant(x,has_constant="add").to_numpy()
    scores=design*np.asarray(reference.resid)[:,None]
    meat=scores.T@scores
    for lag in (1,2,3,4):
        k=scores[lag:].T@scores[:-lag]
        meat+=(1-lag/5)*(k+k.T)
    bread=np.linalg.solve(design.T@design,np.eye(design.shape[1]))
    np.testing.assert_allclose(bread@meat@bread,reference.cov_params(),atol=1e-13,rtol=1e-9)
    b=reference.params.iloc[1:]
    se=reference.bse.iloc[1:]
    z=norm.ppf(.975)
    result=pd.DataFrame(dict(factor=x.columns,beta=b.to_numpy(),hac4_se=se.to_numpy(),
                  t=reference.tvalues.iloc[1:].to_numpy(),two_sided_p=reference.pvalues.iloc[1:].to_numpy(),
                  ci95_low=(b-z*se).to_numpy(),ci95_high=(b+z*se).to_numpy()))
    save_frame("03_factor_beta/FACTOR_BETA_HAC.csv",result)
    ap=x.AP_MVE
    ff=x[FACTORS]
    design_ff=np.column_stack([np.ones(N),ff])
    # Omitted-variable identity for the marginal AP slope, no new response model.
    ap_centered=ap-ap.mean()
    coefficients=archived("FF6_plus_AP").reindex(FACTORS)
    effect=ff.sub(ff.mean()).multiply(coefficients,axis=1).sum(axis=1)
    shift=float((effect@ap_centered)/(ap_centered@ap_centered))
    joint=b.AP_MVE
    marginal=archived("AP_only").loc["AP_MVE"]
    np.testing.assert_allclose(joint+shift,marginal,atol=1e-12,rtol=0)
    ap_on_ff_resid=ap.to_numpy()-design_ff@np.linalg.lstsq(design_ff,ap,rcond=None)[0]
    factor_r2=1-np.var(ap_on_ff_resid)/np.var(ap)
    corr=ff.corrwith(ap)
    significant=result[result.two_sided_p.lt(.05)]
    write(out("03_factor_beta/BETA_INTERPRETATION.md"),f"""# Factor exposures under PB/AP10_B/M3

The seven coefficients agree with the archived M3, and the Bartlett HAC matrix and coefficient standard errors agree independently with Statsmodels. Individual two-sided 5% significance (unadjusted): {', '.join(significant.factor) if len(significant) else 'none'}.

The AP exposure is an empirical linear sensitivity to the independently frozen AP MVE factor, scaling with the factor's units. A 1 percentage-point higher AP factor is associated with a {joint:.5f} percentage-point higher PB net excess return conditional on the same FF6. Its uncertainty is reported in the coefficient table. It is not an allocation weight or a causal attribution.

The archived marginal M2 AP coefficient was {marginal:.6f}; the M3 conditional value is {joint:.6f}. The omitted-variable contribution from correlated FF6 exposures is {shift:.6f}, and joint + contribution reproduces the marginal sign and magnitude. AP's regression on the existing six factors gives R² {factor_r2:.4f}; correlations with AP are {', '.join(f'{k} {v:.3f}' for k,v in corr.items())}. This is factor correlation evidence, not additional P03 hypothesis testing. The sign reversal alone does not establish economically or statistically strong AP exposure.
""")

def main():
    stage=sys.argv[1]
    started=time.perf_counter()
    available,_=resources()
    table,reference=load_input(audit=stage=="audit")
    if stage=="bootstrap":
        bootstrap_stage(table,reference)
    elif stage=="rolling":
        rolling_stage(table)
    elif stage=="beta":
        beta_stage(table)
    elif stage!="audit":
        raise ValueError(stage)
    write(out(f"reports/{stage}_resources.json"),json.dumps(dict(wall_seconds=time.perf_counter()-started,
          available_ram_bytes=available,process_peak_working_set_bytes=resources()[1]),indent=2))

if __name__=="__main__":
    main()
