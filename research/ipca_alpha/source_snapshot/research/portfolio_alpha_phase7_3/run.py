"""Independent reproduction, leave-out factors, and 50-draw first-stage pilot."""
from pathlib import Path
import hashlib
import json
import sys
import time

import duckdb
from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes, subspace_angles
from scipy.stats import norm
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf
from threadpoolctl import threadpool_limits


ROOT=Path(r"C:\Users\Han\Projects\ALPHA-STRATEGY")
RES=ROOT/"results"
P72=RES/"portfolio_alpha_phase7_2_20261208/run_003"
P62=RES/"portfolio_ipca_alpha/phase6_2_replay_20261208/run_002"
P71=RES/"portfolio_ipca_alpha/phase7_1_specification_20261208/run_002"
OLD=RES/"fiveleg_improvement_20261201"
RUNS=RES/"portfolio_alpha_phase7_3_20261208"
SEEDS=(0,101,202)
MONTHS=pd.period_range("2015-02","2025-11",freq="M")
TRAIN=pd.period_range("2001-08","2015-01",freq="M")
SOURCE=ROOT/"research/ipca_alpha"


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p,v):
    with p.open("x",encoding="utf8") as f:
        json.dump(v,f,indent=2,ensure_ascii=False)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def verify(hashes):
    for p,h in hashes.items():
        if sha(p)!=h:
            raise RuntimeError(f"Frozen hash mismatch: {p}")


def moments(z,r):
    n=len(r)
    return z.T@r/n,z.T@z/n,n


def solve(q,w,g):
    return np.linalg.solve(g.T@w@g,g.T@q)


def fit_reg(y,f,kind,k):
    X=np.column_stack([np.ones(len(y)),f])
    beta,*_=np.linalg.lstsq(X,y,rcond=None)
    assert np.linalg.matrix_rank(X)==X.shape[1] and len(y)==130
    u=y-X@beta
    XX=np.linalg.inv(X.T@X)
    S=X*u[:,None]
    ref=sm.OLS(y,X).fit()
    np.testing.assert_allclose(beta,ref.params,rtol=1e-11,atol=1e-13)
    terms=["alpha",*[f"F{i}" for i in range(1,k+1)]]
    rows, cov_rows=[],[]
    for n in (4,6,12):
        d=S.T@S
        for j in range(1,n+1):
            t=S[j:].T@S[:-j]
            d+=(1-j/(n+1))*(t+t.T)
        cov=XX@d@XX
        nw=ref.get_robustcov_results(cov_type="HAC",maxlags=n,use_correction=False,use_t=False)
        np.testing.assert_allclose(cov,nw.cov_params(),rtol=1e-10,atol=1e-13)
        for j,m in enumerate(terms):
            se=float(np.sqrt(cov[j,j]))
            z=float(beta[j]/se)
            lower,upper=beta[j]+np.array([-1,1])*norm.ppf(.975)*se
            rows.append(dict(kind=kind,K=k,lag=n,term=m,n=len(y),estimate=beta[j],se=se,t=z,p=2*norm.sf(abs(z)),
                             ci_low=lower,ci_high=upper,r2=ref.rsquared,annualized_alpha=12*beta[j] if j==0 else np.nan,
                             annualized_se=12*se if j==0 else np.nan,
                             annualized_ci_low=12*lower if j==0 else np.nan,annualized_ci_high=12*upper if j==0 else np.nan))
            cov_rows.extend(dict(kind=kind,K=k,lag=n,left=m,right=p,covariance=cov[j,l]) for l,p in enumerate(terms))
    diag=dict(kind=kind,K=k,rmse=np.sqrt(np.mean(u*u)),r2=ref.rsquared,
              resid_acf1=np.corrcoef(u[1:],u[:-1])[0,1],
              ljungbox12_p=acorr_ljungbox(u,lags=[12],return_df=True).lb_pvalue.iloc[0],
              design_condition=np.linalg.cond(X),residual_acf1_biased=acf(u,nlags=1,fft=False)[1])
    return pd.DataFrame(rows),pd.DataFrame(cov_rows),diag,u


def draw(rep,L,train,evaluation,y,baseline_g,baseline_f):
    if str(SOURCE) not in sys.path:
        sys.path.insert(0,str(SOURCE))
    from l18_core import fit, diagnostics, coefficients, sse
    now=time.perf_counter()
    rng=np.random.default_rng(np.random.SeedSequence([20261208,73,L,rep]))
    def block(n):
        starts=rng.integers(n,size=(n+L-1)//L)
        return ((starts[:,None]+np.arange(L))%n).ravel()[:n]
    it,ie=block(162),block(130)
    tq,tw,tn,ty=train
    eq,ew=evaluation
    q,w,n,yy=tq[:,it],tw[:,:,it],tn[it],ty[it].sum()
    row=dict(replication=rep,block=L,training_index=json.dumps(it.tolist()),
             evaluation_index=json.dumps(ie.tolist()),accepted=False,converged_starts=0,
             identified_starts=0)
    traces=[]
    candidates=[]
    for seed in SEEDS:
        try:
            r=fit(q,w,n,5,False,seed=seed,tol=1e-8,max_iter=2000)
            d=diagnostics(r)
            ok=bool(d["factor_ordered"] and d["factor_means_positive"] and
                    max(d["beta_orth_error"],d["factor_offdiag"],d["ident_fitted_error"])<=1e-7)
            loss=float(sse(q,w,n,coefficients(r),yy))
            traces.append(dict(seed=seed,converged=bool(r["converged"]),identified=ok,
                               objective=loss,gap=r["gap"],iterations=r["iterations"]))
            row["converged_starts"]+=int(r["converged"])
            row["identified_starts"]+=int(ok)
            if r["converged"] and ok and np.isfinite(loss):
                candidates.append((loss,seed,r))
        except Exception as exc:
            traces.append(dict(seed=seed,error=repr(exc)))
    if candidates:
        _,seed,r=min(candidates,key=lambda x:x[:2])
        g=r["G"]
        f=np.vstack([solve(q_t,w_t,g) for q_t,w_t in zip(eq,ew)])
        design=np.column_stack([np.ones(130),f[ie]])
        if np.linalg.matrix_rank(design)==6:
            b=np.linalg.lstsq(design,y[ie],rcond=None)[0]
            rotation=orthogonal_procrustes(g,baseline_g)[0]
            row.update(accepted=True,selected_seed=seed,alpha=b[0],annualized=12*b[0],
                       gamma_max_angle_deg=np.rad2deg(subspace_angles(g,baseline_g)).max(),
                       gamma_rotation_aligned_rms=np.sqrt(np.mean((g@rotation-baseline_g)**2)),
                       factor_rotation_aligned_rms=np.sqrt(np.mean((f@rotation-baseline_f)**2)),
                       identified_coeff_rms=np.sqrt(np.mean((f@g.T-baseline_f@baseline_g.T)**2)))
    row.update(start_traces=json.dumps(traces),seconds=time.perf_counter()-now)
    return row


def main():
    assert Path.cwd().resolve()==ROOT and sys.dont_write_bytecode
    assert Path(sys.prefix).resolve()==ROOT/".venv_ipca"
    m=load(P72/"reproducibility_manifest.json")
    spec=load(P72/"ipca_model_specification.json")
    source=load(P72/"input_manifest.json")
    hashes=source["frozen_sha256"]
    hashes.update({str(P72/x["path"]):x["sha256"] for x in m["outputs"]})
    hashes.update({str(P72/"reproducibility_manifest.json"):sha(P72/"reproducibility_manifest.json")})
    for p in (P71/"02_ipca_strategy_leg_dependency_audit.md",ROOT/"research/portfolio_alpha_phase7_2/run.py",
              ROOT/"ipca_full.py",ROOT/"ipca_kselect.py",ROOT/"ipca_portfolio.py",
              RES/"ipca_full_gamma_20100101.csv",RES/"ipca_full_factorstats_20100101.csv",RES/"ipca_full_meta_20100101.csv"):
        hashes.setdefault(str(p),sha(p))
    verify(hashes)
    assert spec["training_months"]==162 and spec["common_eval"]==130 and source["historical_gate_D"]=="FAIL"
    RUNS.mkdir(exist_ok=True)
    for i in range(1,1000):
        out=RUNS/f"run_{i:03}"
        try:
            out.mkdir()
            break
        except FileExistsError:
            continue
    save(out/"input_hashes.json",hashes)
    print(out,flush=True)

    p=pd.read_csv(OLD/"p03_pb/p03_ledger_monthly.csv")
    p["month"]=pd.to_datetime(p.realized_month,format="mixed").dt.to_period("M")
    p=p.set_index("month",verify_integrity=True)
    c=pd.read_csv(P72/"trading_pnl_C_monthly.csv",index_col="month")
    c.index=pd.PeriodIndex(c.index,freq="M")
    bridge=p[["excess_total","rf","total_net","ls_net"]].join(c[["stock_pnl","hedge_pnl","carry_after_end","hedge_carry",
                                                               "transaction_cost","trading_pnl_ratio"]])
    plus=["cash_interest","proceeds_interest","short_margin_interest","futures_margin_interest"]
    minus=["financing_cost","borrow_fee","unborrowable_cost","futures_basis_roll_cost"]
    assert not p[plus+minus].isna().any().any()
    bridge[plus]=p[plus]
    bridge[minus]= -p[minus]
    bridge["subtract_RF_B_once"]=-p.rf
    bridge["B_minus_C"]=bridge.excess_total-bridge.trading_pnl_ratio
    bridge["component_sum"]=bridge[plus+minus+["subtract_RF_B_once"]].sum(axis=1)
    bridge["difference"]=bridge.B_minus_C-bridge.component_sum
    np.testing.assert_allclose(bridge.excess_total,bridge.total_net-bridge.rf,atol=1e-12,rtol=0)
    np.testing.assert_allclose(bridge.trading_pnl_ratio,bridge.stock_pnl+bridge.hedge_pnl-bridge.transaction_cost,atol=1e-12,rtol=0)
    np.testing.assert_allclose(bridge.difference,0,atol=1e-12,rtol=0)
    bridge["regression_sample"]=bridge.index.isin(MONTHS)
    bridge.to_csv(out/"phase73_accounting_bridge.csv")
    means=bridge.loc[MONTHS,plus+minus+["subtract_RF_B_once","B_minus_C"]].mean()*10000
    means.rename("mean_bp_month").to_csv(out/"phase73_accounting_means.csv")
    y=bridge.loc[MONTHS,"excess_total"].to_numpy()
    y_C=bridge.loc[MONTHS,"trading_pnl_ratio"].to_numpy()
    names=spec["instruments"]
    assert len(names)==19
    labels=pd.read_parquet(P72/"natural_month_label_audit.parquet",
                            columns=["permno","formation_date","natural_excess","return_month_end","status"])
    eligible=labels.loc[labels.natural_excess.notna()].copy()
    del labels
    eligible["month"]=eligible.return_month_end.dt.to_period("M")
    assert set(eligible.status)=={"FULL_SESSION_PATH","SAME_MONTH_VERIFIED_TERMINATION"}
    a=pd.read_parquet(source["panel_a"],columns=["permno","formation_date",*names])
    a=eligible.merge(a,on=["permno","formation_date"],validate="one_to_one").sort_values(["month","permno"])
    assert len(a)==783206
    samples={}
    for month,f in a.groupby("month"):
        samples[month]=(f[names].to_numpy(float),f.natural_excess.to_numpy(float),
                        f.permno.to_numpy(int),f.status.eq("SAME_MONTH_VERIFIED_TERMINATION").to_numpy())
    monthly={m: moments(samples[m][0],samples[m][1]) for m in [*TRAIN,*MONTHS]}
    stored=pd.read_csv(P72/"ipca_factor_returns.csv")
    out_tests, all_cov, all_diag, residuals=[],[],[],[]
    gs, factors={},{}
    for k in (5,6):
        with np.load(P72/f"natural_month_K{k}_restricted_training_fit.npz",allow_pickle=False) as fit:
            g=fit["G"]
        gs[k]=g
        f=np.vstack([np.linalg.lstsq(samples[m][0]@g,samples[m][1],rcond=None)[0] for m in MONTHS])
        factors[k]=f
        piv=stored[stored.K.eq(k)].pivot(index="month",columns="factor",values="return_decimal")
        assert list(piv.index)==MONTHS.astype(str).tolist()
        np.testing.assert_allclose(f,piv,rtol=1e-11,atol=1e-12)
        for branch,v,saved in (("B_net_capital",y,"portfolio_alpha_B.csv"),
                               ("C_trading_only",y_C,"trading_pnl_C_sensitivity.csv")):
            rows,cov,diag,u=fit_reg(v,f,branch,k)
            former=pd.read_csv(P72/saved).query("K==@k").set_index(["lag","term"]).sort_index()
            cur=rows.set_index(["lag","term"]).sort_index()
            fields=["estimate","se","t","p","ci_low","ci_high","r2","annualized_alpha","annualized_se",
                    "annualized_ci_low","annualized_ci_high"]
            np.testing.assert_allclose(cur[fields],former[fields],rtol=1e-9,atol=1e-12,equal_nan=True)
            old_diag=pd.read_csv(P72/"portfolio_alpha_B_diagnostics.csv").query("K==@k and branch==@branch").iloc[0]
            for key in ("rmse","r2","resid_acf1","ljungbox12_p","design_condition"):
                np.testing.assert_allclose(diag[key],old_diag[key],rtol=1e-9,atol=1e-12)
            old_u=pd.read_csv(P72/"regression_residuals.csv").query("K==@k and branch==@branch")
            assert old_u.month.tolist()==MONTHS.astype(str).tolist()
            np.testing.assert_allclose(u,old_u.residual,rtol=1e-10,atol=1e-12)
            residuals.append(pd.DataFrame(dict(month=MONTHS.astype(str),kind=branch,K=k,residual=u)))
            out_tests.append(rows.assign(max_factor_difference=np.max(np.abs(f-piv.to_numpy()))))
            all_cov.append(cov)
            all_diag.append(diag)
    baseline=pd.concat(out_tests,ignore_index=True)
    baseline.to_csv(out/"phase73_baseline_reproduction.csv",index=False)
    pd.concat(residuals).to_csv(out/"phase73_baseline_residuals.csv",index=False)
    print("Baseline reproduced",flush=True)

    w=pd.read_csv(P62/"replayed_capital_weights.csv")
    assert w[["core","small","wq40Q","neissQ","ipca"]].gt(0).all().all()
    assert w.formation_date.tolist()==p.formation_date.tolist()
    scale=pd.read_csv(P62/"core_scaling_and_hedge.csv",index_col=0)
    assert scale.loc[w.formation_date,"leverage"].gt(0).all()
    con=duckdb.connect(config={"threads":4,"memory_limit":"2GB","temp_directory":str(out/"scratch")})
    path=str(P62/"marked_positions_component_books.parquet")
    held=con.execute("""
      WITH h AS (
       SELECT DISTINCT leg,permno,date_trunc('month',session_start) AS m1,
        date_trunc('month',session_end) AS m2,close_mark_dollars<>0 AS carried
       FROM read_parquet(?)
       WHERE book_formation_date>=DATE '2015-01-30' AND opening_dollars<>0
      )
      SELECT DISTINCT leg,permno,month FROM (
       SELECT leg,permno,m1 AS month FROM h
       UNION ALL SELECT leg,permno,m2 FROM h WHERE carried AND m2<>m1
      ) q WHERE month BETWEEN DATE '2015-02-01' AND DATE '2025-11-01'
      ORDER BY month,leg,permno
    """,[path]).df()
    con.close()
    held["month"]=pd.to_datetime(held.month).dt.to_period("M")
    assert set(held.leg)=={"core","small","wq40Q","neissQ","ipca"}
    keys={m:set(samples[m][2]) for m in MONTHS}
    non_eligible=held[["month","permno"]].drop_duplicates()
    non_eligible["eligible_factor_key"]=[v in keys[m] for m,v in zip(non_eligible.month,non_eligible.permno)]
    held=held.merge(non_eligible,on=["month","permno"],validate="many_to_one")
    held.to_csv(out/"phase73_actual_held_security_month_keys.csv",index=False)
    coverage=load(P62/"derived_status.json")
    subsets={"leave_ipca_out":held[held.leg.eq("ipca")],"leave_all_holdings_out":held}
    month_audit=[]
    base_alpha=float(baseline.query("kind=='B_net_capital' and K==5 and term=='alpha' and lag==4").estimate.iloc[0])
    for kind in ("leave_ipca_out","leave_all_holdings_out","sample_eligibility_sensitivity"):
        arr=[];audit=[]
        groups={m:set(g.permno) for m,g in subsets[kind].groupby("month")} if kind in subsets else {}
        for t,m in enumerate(MONTHS):
            z,r,ids,term=samples[m]
            held_ids=groups.get(m,set())
            users=np.isin(ids,list(held_ids))
            keep=(~users) if kind in subsets else ~term
            g=gs[5]
            n=int(keep.sum())
            design=z[keep]@g
            rank=np.linalg.matrix_rank(design) if n else 0
            cond=float(np.linalg.cond(design)) if n else np.nan
            v=np.full(5,np.nan)
            state="RANK_DEFICIENT"
            if rank==5:
                q,w,_=moments(z[keep],r[keep])
                candidate=solve(q,w,g)
                check=np.linalg.lstsq(design,r[keep],rcond=None)[0]
                if np.allclose(candidate,check,rtol=1e-11,atol=1e-12):
                    v=candidate
                    state="IDENTIFIED"
                else:
                    state="NUMERICAL_PARITY_FAILURE"
            arr.append(v)
            d=dict(kind=kind,month=str(m),eligible_before=len(r),eligible_after=n,
                   removed_observations=int((~keep).sum()),identified_actual_permnos=len(held_ids),
                   identified_without_eligible_key=len(held_ids)-int(users.sum()),verified_terminations=int(term.sum()),
                   design_rank=rank,design_condition=cond,factor_status=state)
            for j,(a,b) in enumerate(zip(v,factors[5][t]),1):
                d[f"baseline_F{j}"]=b
                d[f"counterfactual_F{j}"]=a
                d[f"delta_F{j}"]=a-b
            audit.append(d)
        f=np.vstack(arr)
        if np.isfinite(f).all():
            rows,cov,diag,u=fit_reg(y,f,kind,5)
            rows["difference_from_baseline_alpha"]=rows.estimate.where(rows.term.eq("alpha"))-base_alpha
            rows.to_csv(out/f"phase73_{kind}.csv",index=False)
            all_cov.append(cov)
            all_diag.append(diag)
        elif kind in subsets:
            pd.DataFrame(audit).assign(regression_status="BLOCKED_INCOMPLETE_FACTOR_CLOCK").to_csv(
                out/f"phase73_{kind}.csv",index=False)
        else:
            raise RuntimeError("Strict eligibility sensitivity did not preserve a full factor clock")
        month_audit.extend(audit)
    pd.DataFrame(month_audit).to_csv(out/"phase73_monthly_factor_differences.csv",index=False)
    pd.concat(all_cov).to_csv(out/"phase73_hac_covariance.csv",index=False)
    pd.DataFrame(all_diag).to_csv(out/"phase73_residual_diagnostics.csv",index=False)
    save(out/"coverage.json",coverage)
    print("Leave-out and eligibility checks completed",flush=True)
    training=(np.stack([monthly[m][0] for m in TRAIN],axis=1),
              np.stack([monthly[m][1] for m in TRAIN],axis=2),np.array([monthly[m][2] for m in TRAIN],dtype=float),
              np.array([samples[m][1]@samples[m][1] for m in TRAIN]))
    evaluation=(np.stack([monthly[m][0] for m in MONTHS]),np.stack([monthly[m][1] for m in MONTHS]))
    with parallel_config(backend="loky",n_jobs=12,inner_max_num_threads=1,temp_folder=str(out/"pilot_tmp")):
        begin=time.perf_counter()
        with Parallel() as pool:
            rows=pool(delayed(draw)(i,(6,12,24)[i%3],training,evaluation,y,gs[5],factors[5]) for i in range(50))
        runtime=time.perf_counter()-begin
    pd.DataFrame(rows).to_csv(out/"phase73_bootstrap_pilot.csv",index=False)
    save(out/"pilot_runtime.json",dict(workers=12,seconds=runtime,replications=50,allocation={"6":17,"12":17,"24":16}))
    verify(hashes)
    print("Pilot complete",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
