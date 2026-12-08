"""Independent mathematical checks and reuse of synchronized L12 draws."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from bootstrap import collect,index,run_draw
from common import COMP,MONTHS,OLD,P72,ROOT,check_run,frozen,ledger,load,samples,save,sha,vector_data,verify

def direct_ols(x,y):
    # Pivoted QR from scipy, independently of the primary NumPy QR implementation.
    q,r,p=linalg.qr(x,mode="economic",pivoting=True)
    assert np.linalg.matrix_rank(r)==x.shape[1]
    v=linalg.solve_triangular(r,q.T@y)
    b=np.empty_like(v)
    b[p]=v
    return b

def hac(x,u,lag):
    n,k=x.shape
    M=np.zeros((k,k))
    for t in range(n):
        score=x[t]*u[t]
        M+=np.outer(score,score)
        for s in range(max(0,t-lag),t):
            previous=x[s]*u[s]
            cross=np.outer(score,previous)
            M+=(1-(t-s)/(lag+1))*(cross+cross.T)
    z=linalg.solve(x.T@x,np.eye(k),assume_a="pos")
    return z@M@z

def check(rows,item,value,limit,evidence):
    rows.append(dict(check=item,status="PASS" if abs(value)<=limit else "BLOCKED",
                     error=float(value),tolerance=limit,evidence=evidence))
    if abs(value)>limit:
        raise AssertionError((item,value,limit))

def array_error(a,b):
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))

def protect_small_p(d):
    """Represent very small normal-tail probabilities without binary64 underflow."""
    for phase in ("phase7_5","phase7_6"):
        for p in (d/phase).glob("*.csv"):
            with p.open(encoding="utf8",newline="") as stream:
                reader=csv.DictReader(stream)
                if not all(k in reader.fieldnames for k in ("p","t")):
                    continue
                fields=reader.fieldnames
                rows=list(reader)
            changed=False
            for row in rows:
                if not row["p"] or float(row["p"])!=0:
                    continue
                logp=float((np.log(2)+norm.logsf(abs(float(row["t"]))))/np.log(10))
                def decimal_scientific(value):
                    e=int(np.floor(value))
                    return f"{10**(value-e):.14f}e{e:+d}"
                row["p"]=decimal_scientific(logp)
                if row.get("p_holm_components") and float(row["p_holm_components"])==0:
                    # Other five components have ordinary probabilities.
                    peers=[r for r in rows if r["lag"]==row["lag"] and r["component"] in COMP and r is not row]
                    assert len(peers)==5 and all(float(r["p"])>0 for r in peers)
                    row["p_holm_components"]=decimal_scientific(logp+np.log10(6))
                changed=True
            if changed:
                tmp=p.with_suffix(".tmp")
                with tmp.open("x",encoding="utf8",newline="") as stream:
                    writer=csv.DictWriter(stream,fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                tmp.replace(p)

def main(d):
    h=check_run(d)
    verify(h)
    p4,p5,p6,v=[d/key for key in ("phase7_4","phase7_5","phase7_6","validation")]
    y,f,g=frozen()
    X=np.column_stack([np.ones(130),f])
    beta=direct_ols(X,y)
    u=y-X@beta
    calc,acct,replays=[],[],[]
    prior=pd.read_csv(P72/"portfolio_alpha_B.csv").query("K==5 and term=='alpha'")
    for r in prior.itertuples():
        stderr=np.sqrt(hac(X,u,r.lag)[0,0])
        q=norm.isf(.025)
        check(calc,f"baseline_HAC{r.lag}",array_error(
            [beta[0],stderr,beta[0]/stderr,2*norm.sf(abs(beta[0]/stderr)),beta[0]-q*stderr,beta[0]+q*stderr,
             12*beta[0],12*(beta[0]-q*stderr),12*(beta[0]+q*stderr),1-u@u/((y-y.mean())@(y-y.mean()))],
            [r.estimate,r.se,r.t,r.p,r.ci_low,r.ci_high,r.annualized_alpha,r.annualized_ci_low,r.annualized_ci_high,r.r2]),
              1e-10,str(P72/"portfolio_alpha_B.csv"))
    c=pd.read_parquet(p5/"five_leg_monthly_contribution_ledger.parquet")
    target=ledger()
    assert c.index.tolist()==target.index.astype(str).tolist()
    gain,loss=["cash_interest","proceeds_interest","short_margin_interest","futures_margin_interest"],[
        "financing_cost","borrow_fee","unborrowable_cost","futures_basis_roll_cost"]
    shared=target[gain].sum(axis=1)-target[loss].sum(axis=1)-target.rf
    shared=shared.to_numpy()+c.shared_trading.to_numpy()
    check(acct,"Shared independently from original ledger",array_error(shared,c.shared),1e-10,"P03 PB and 6.2 orders")
    check(acct,"Trading plus listed capital terms minus RF once",array_error(c.trading_c+shared-c.shared_trading,c.nm_b),1e-10,"P03 plus 6.2")
    check(acct,"sum of legs and Shared every month",array_error(c[COMP].sum(axis=1),target.excess_total),1e-10,"five_leg_monthly_contribution_ledger.parquet")
    check(acct,"five-leg source agrees with frozen approved index",array_error(c.loc[MONTHS.astype(str)].nm_b,y),1e-12,"P03")
    cv=c.loc[MONTHS.astype(str),COMP].to_numpy()
    coeff=direct_ols(X,cv)
    U=cv-X@coeff
    check(acct,"component coefficients add",array_error(coeff.sum(axis=1),beta),1e-12,"leg_alpha_attribution.csv")
    check(acct,"component residuals add",array_error(U.sum(axis=1),u),1e-12,"leg_residuals.csv")
    resid_cov=pd.read_csv(p5/"leg_residual_covariance.csv",index_col=0).loc[COMP,COMP]
    check(acct,"residual variance reconstructed",abs(resid_cov.to_numpy().sum()-np.var(u,ddof=1)),1e-14,"leg_residual_covariance.csv")
    alpha_cov=pd.read_csv(p5/"leg_alpha_covariance.csv")
    for lag,a in alpha_cov.groupby("lag"):
        check(acct,f"portfolio HAC variance reconstructed L{lag}",abs(a.covariance.sum()-hac(X,u,lag)[0,0]),1e-14,"leg_alpha_covariance.csv")
    paired=pd.read_csv(p5/"paired_alpha_difference.csv")
    cmp=pd.read_csv(p5/"four_vs_five_leg_comparison.csv")
    ex=pd.read_csv(ROOT/"results/ipca_portfolio_evaluation/frozen_mapping_20261208/p02_ex_ipca_return_control.csv")
    assert ex.realized_month.str[:7].tolist()==MONTHS.astype(str).tolist()
    check(acct,"P02 dates/common paired coefficients",array_error(direct_ols(X,y-ex.excess_total.to_numpy())[0],paired.alpha),1e-12,"paired_alpha_difference.csv")
    roll=pd.read_csv(p6/"rolling_alpha_36m.csv")
    rleg=pd.read_csv(p6/"rolling_leg_attribution.csv")
    assert len(roll)==95
    check(acct,"rolling alpha additivity",array_error(rleg.groupby("end").alpha.sum().loc[roll.end],roll.alpha),1e-12,"rolling_*.csv")
    pd.DataFrame(acct).to_csv(v/"accounting_identity_checks.csv",index=False)

    train,ev=vector_data(samples())
    for i,m in enumerate(MONTHS):
        q,w=ev[0][i],ev[1][i]
        z=linalg.cho_solve(linalg.cho_factor(g.T@w@g),g.T@q)
        check(calc,f"baseline_factor_{m}",array_error(z,f[i]),1e-12,"frozen training Gamma and monthly moments")
    if (p4/"bootstrap_replications.parquet").exists():
        allrows=collect(p4)
        assigned=pd.read_csv(p4/"bootstrap_seed_manifest.csv")
        assert len(allrows)==len(assigned) and not assigned.duplicated(["L","draw"]).any()
        bootstrap_rows=[]
        pvals=pd.read_csv(p4/"bootstrap_pvalues.csv")
        ci=pd.read_csv(p4/"bootstrap_confidence_intervals.csv")
        l12_alpha=[]
        old_se=float(np.sqrt(hac(X,u,4)[0,0]))
        for L in (6,12,24):
            group=[r for r in allrows if r[0]["L"]==L]
            accepted=[r for r in group if r[0]["accepted"]]
            assert len(accepted)==2000
            for r,bg,bf,it,ie in group:
                e,aa,bb=index(L,r["draw"])
                assert r["entropy"]==e and np.array_equal(it,aa) and np.array_equal(ie,bb)
                assert r["starts"] and {c["seed"] for c in r["starts"]}=={0,101,202}
            for r,bg,bf,it,ie in [accepted[0],accepted[-1]]:
                a,G,F,_,_=run_draw(L,r["draw"],train,ev,y,legacy=True)
                assert a["accepted"]
                check(replays,f"L{L}/{r['draw']}: native ALS Alpha",abs(a["alpha"]-r["alpha"]),1e-10,"checkpoint/reference ALS")
                check(replays,f"L{L}/{r['draw']}: factor coefficients",array_error(F@G.T,bf@bg.T),1e-8,"checkpoint/reference ALS")
                xx=np.column_stack([np.ones(130),bf[ie]])
                yy=y[ie]
                uu=yy-xx@direct_ols(xx,yy)
                check(replays,f"L{L}/{r['draw']}: paired HAC SE",abs(np.sqrt(hac(xx,uu,4)[0,0])-r["se"]),1e-12,"checkpoint/independent HAC")
            a=np.array([r[0]["alpha"] for r in accepted])
            se=np.array([r[0]["se"] for r in accepted])
            t=(a-beta[0])/se
            delta=a-beta[0]
            t0=beta[0]/old_se
            masks={"centered_two_sided":np.abs(delta)>=abs(beta[0]),"studentized_two_sided":np.abs(t)>=abs(t0),
                   "centered_positive":delta>=beta[0],"studentized_positive":t>=t0}
            for method,mask in masks.items():
                prior_row=pvals[(pvals.L==L)&(pvals.method==method)].iloc[0]
                # Check the tails with the exact recorded observed statistic where roundoff could affect a tie.
                expected=(1+mask.sum())/(len(mask)+1)
                check(replays,f"L{L}: {method} empirical count",abs(expected-prior_row.corrected_p),1e-15,"bootstrap_pvalues.csv")
            aq=np.quantile(a,[.025,.975])
            qs={"percentile":aq,"basic":2*beta[0]-aq[::-1],
                "bootstrap_t":beta[0]-old_se*np.quantile(t,[.975,.025])}
            for method,x in qs.items():
                qrow=ci[(ci.L==L)&(ci.method==method)].iloc[0]
                check(replays,f"L{L}: {method} interval",array_error(x,[qrow.lo,qrow.hi]),1e-12,"bootstrap_confidence_intervals.csv")
            if L==12:
                for r,bg,bf,it,ie in accepted:
                    x=np.column_stack([np.ones(130),bf[ie]])
                    coeffs=direct_ols(x,cv[ie])
                    a=coeffs[0]
                    l12_alpha.append(a)
                    bootstrap_rows.append(dict(draw=r["draw"],portfolio_alpha=r["alpha"],alpha_sum=float(a.sum()),
                                               additivity_error=float(a.sum()-r["alpha"]),
                                               **{k:float(v) for k,v in zip(COMP,a)}))
        components=np.vstack(l12_alpha)
        b=pd.DataFrame(bootstrap_rows)
        check(acct,"L12 per-replication component alpha addition",float(b.additivity_error.abs().max()),1e-12,"leg_bootstrap_replications.parquet")
        b.to_parquet(p5/"leg_bootstrap_replications.parquet",index=False)
        cov=np.cov(components,rowvar=False)
        check(acct,"L12 alpha covariance adds to portfolio bootstrap variance",abs(cov.sum()-b.portfolio_alpha.var(ddof=1)),1e-14,"leg_bootstrap_covariance.csv")
        pd.DataFrame(cov,index=COMP,columns=COMP).to_csv(p5/"leg_bootstrap_covariance.csv")
        rank=np.argsort(np.argsort(-components,axis=1),axis=1)+1
        inference=[]
        for j,k in enumerate(COMP):
            a=components[:,j]
            lo,hi=np.quantile(a,[.025,.975])
            inference.append(dict(component=k,B=len(a),observed_alpha=coeff[0,j],mean=a.mean(),std=a.std(ddof=1),
                                  percentile_lo=lo,percentile_hi=hi,basic_lo=2*coeff[0,j]-hi,basic_hi=2*coeff[0,j]-lo,
                                  rank_first_share=np.mean(rank[:,j]==1),median_rank=np.median(rank[:,j])))
        pd.DataFrame(inference).to_csv(p5/"leg_bootstrap_inference.csv",index=False)
    else:
        replays.append({"check":"Formal bootstrap unavailable","status":"BLOCKED","error":None,"tolerance":None,"evidence":"phase7_4"})
    protect_small_p(d)
    pd.DataFrame(acct).to_csv(v/"accounting_identity_checks.csv",index=False)
    pd.DataFrame(calc).to_csv(v/"independent_math_checks.csv",index=False)
    pd.DataFrame(replays).to_csv(v/"bootstrap_replay_checks.csv",index=False)
    verify(h)
    save(v/"research_isolation_check.json",dict(status="PASS",verified_frozen_inputs=len(h),root=str(ROOT),
         historical_gate_D="FAIL",conditional_research_release=True,production_modifications=False))
    print("Independent mathematics, bootstrap replay and accounting verified",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    arg=p.parse_args()
    with threadpool_limits(limits=1):
        main(arg.run.resolve())
