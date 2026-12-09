from pathlib import Path
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.linalg import subspace_angles
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import duckdb

OUT = Path(os.environ["IPCA_STAGE_OUTPUT"])
sys.path.insert(0, str(Path.cwd() / "research/ipca_alpha/phase7_4_to_7_6"))
from common import MONTHS, P62, P73, OUT as OLD_OUT, LEGS, frozen, samples, ledger, ols
from stability import close_exposure

SHARES = np.array([0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
PRIMARY = {5, 10, 20, 50}

def identify(b, r, trace):
    s = np.linalg.svd(b, compute_uv=False)
    rank = np.linalg.matrix_rank(b) if len(b) else 0
    cond = s[0]/s[-1] if len(s)==b.shape[1] and s[-1]>0 else np.inf
    coverage = np.sum(b*b)/trace
    ok = len(b)>=10*b.shape[1] and rank==b.shape[1] and cond<=1000 and coverage>=.05
    values = np.linalg.lstsq(b,r,rcond=None)[0] if ok else np.full(b.shape[1], np.nan)
    return values, dict(n=len(b),rank=rank,cond=cond,trace_ratio=coverage,singular_values=json.dumps(s.tolist()),identified=ok)

def stats(y, f, label, clock=None):
    x,b,u,h = ols(y,f)
    score = (x@h[:,0])*u
    variance = score@score
    if clock is None:
        clock = np.arange(len(y))
    at = dict(zip(clock,score))
    for lag in range(1,5):
        variance += 2*(1-lag/5)*sum(v*at.get(t-lag,0.) for t,v in at.items())
    se = np.sqrt(max(0,variance))
    return dict(spec=label,n=len(y),alpha=b[0],alpha_bp=b[0]*1e4,annualized_alpha=b[0]*12,
                se=se,t=b[0]/se,p=2*norm.sf(abs(b[0]/se)),ci_low=b[0]-1.959964*se,ci_high=b[0]+1.959964*se,
                r2=1-u@u/np.sum((y-y.mean())**2),residual_std=u.std(ddof=1))

def draws(n,count=2000):
    rng = np.random.default_rng(2026120908)
    starts = rng.integers(n,size=(count,(n+11)//12))
    return ((starts[:,:,None]+np.arange(12))%n).reshape(count,-1)[:,:n]

def alpha(y,f):
    return np.linalg.lstsq(np.column_stack([np.ones(len(y)),f]),y,rcond=None)[0][0]

def allocations():
    w=pd.read_csv(P62/"replayed_capital_weights.csv",parse_dates=["formation_date"])
    scale=pd.read_csv(P62/"core_scaling_and_hedge.csv",index_col=0,parse_dates=True)
    w["core"]*=w.formation_date.map(scale.leverage)
    return w.melt(id_vars="formation_date",value_vars=LEGS,var_name="leg",value_name="scale")

def fifth_exposure():
    con=duckdb.connect(config={"threads":3})
    con.register("w",allocations())
    exp=con.execute("""
        SELECT date_trunc('month',session_start) AS month, permno,
               sum(abs(close_mark_dollars*scale)) AS exposure
        FROM read_parquet(?) p JOIN w ON book_formation_date=formation_date AND p.leg=w.leg
        WHERE p.leg='ipca' AND close_mark_dollars*scale<>0
        GROUP BY 1,2
    """,[str(P62/"marked_positions_component_books.parquet")]).df()
    exp["month"]=exp.month.dt.to_period("M")
    return exp

def main():
    y,f,g=frozen()
    panels=samples()
    hold=pd.read_csv(P73/"phase73_actual_held_security_month_keys.csv")
    hold["month"]=pd.PeriodIndex(hold.month,freq="M")
    ranges={"A_ipca":(hold[hold.leg.eq("ipca")],fifth_exposure()),"B_p03":(hold,close_exposure(OUT))}
    diagnostics=[]
    factors={}
    results=[]
    for scope,(held,exposure) in ranges.items():
        path=[]
        exposure_by={m:h for m,h in exposure.groupby("month")}
        held_by={m:set(z.permno) for m,z in held.groupby("month")}
        for i,m in enumerate(MONTHS):
            z,r,ids=panels[m]
            b=z@g
            trace=np.sum(b*b)
            available=exposure_by[m]
            ranked=available[available.permno.isin(held_by[m].intersection(ids))]
            ranked=ranked.sort_values(["exposure","permno"],ascending=[False,True])
            cs=ranked.exposure.cumsum().to_numpy()
            assert len(cs)>0 and cs[-1]>0
            month_factors=[]
            for target in SHARES:
                count=0 if target==0 else len(cs) if target==100 else np.searchsorted(cs,target*cs[-1]/100)+1
                keep=~np.isin(ids,ranked.permno.iloc[:count])
                v,diag=identify(b[keep],r[keep],trace)
                month_factors.append(v)
                diagnostics.append(dict(scope=scope,month=str(m),target_pct=target,full_n=len(ids),
                    candidate_n=len(ranked),removed=count,deleted_security_share=count/len(ids),
                    section_retained=keep.mean(),eligible_exposure=cs[-1],scope_exposure=available.exposure.sum(),
                    actual_deleted_share=cs[count-1]/cs[-1] if count else 0,**diag,
                    **{f"F{j+1}":x for j,x in enumerate(v)}))
            np.testing.assert_allclose(month_factors[0],f[i],rtol=1e-10,atol=1e-12)
            path.append(month_factors)
        for target,v in zip(SHARES,np.asarray(path).transpose(1,0,2)):
            key=(scope,target)
            factors[key]=v
            mask=np.isfinite(v).all(axis=1)
            row=dict(scope=scope,target_pct=target,identified_months=int(mask.sum()),
                     status="IDENTIFIED" if mask.sum()>=104 else "NOT IDENTIFIED")
            if mask.sum()>=104:
                row.update(stats(y[mask],v[mask],scope,np.flatnonzero(mask)))
                row["matched_baseline_alpha_bp"]=stats(y[mask],f[mask],"baseline",np.flatnonzero(mask))["alpha_bp"]
                row["largest_factor_space_angle_deg"]=np.rad2deg(subspace_angles(f[mask],v[mask])).max()
                row["means"]=json.dumps(v[mask].mean(axis=0).tolist())
                row["stds"]=json.dumps(v[mask].std(axis=0,ddof=1).tolist())
                row["factor_correlation"]=json.dumps(np.corrcoef(v[mask].T).tolist())
                row["coordinate_correlation_to_original"]=json.dumps(np.diag(np.corrcoef(f[mask].T,v[mask].T)[:5,5:]).tolist())
            results.append(row)
        print("completed", scope, flush=True)
    di=pd.DataFrame(diagnostics)
    di.to_csv(OUT/"FACTOR_IDENTIFICATION_DIAGNOSTICS.csv",index=False)
    di.iloc[:,:12].join(di[["trace_ratio","identified"]]).to_csv(OUT/"MONTHLY_COVERAGE_DIAGNOSTICS.csv",index=False)
    result=pd.DataFrame(results)
    result.to_csv(OUT/"EXTENDED_EXCLUSION_RESULTS.csv",index=False)
    hist=pd.read_csv(OLD_OUT/"run_001/phase7_6/partial_holdout_sensitivity.csv").query("lag == 4")
    compare=result.query("scope == 'B_p03' and target_pct in [5,10,20]").merge(
        hist.assign(target_pct=(hist.target*100).astype(int))[["target_pct","alpha_bp"]],on="target_pct",suffixes=("","_history"))
    compare["delta_bp"]=compare.alpha_bp-compare.alpha_bp_history
    assert len(compare)==3
    np.testing.assert_allclose(compare.delta_bp,0,atol=1e-5 if os.getenv("IPCA_REBUILT_ANALYSIS") else 1e-8)
    compare.to_csv(OUT/"ORIGINAL_SENSITIVITY_REPLICATION.csv",index=False)
    valid=[(row.scope,row.target_pct) for row in result.itertuples() if row.status=="IDENTIFIED"]
    common=np.logical_and.reduce([np.isfinite(factors[k]).all(axis=1) for k in valid])
    common_rows=[]
    for key in valid:
        if common.sum()<104:
            break
        i=np.flatnonzero(common)
        common_rows.append(dict(scope=key[0],target_pct=key[1],**stats(y[i],factors[key][i],str(key),i),
                                matched_baseline_alpha_bp=stats(y[i],f[i],"baseline",i)["alpha_bp"],
                                months=" ".join(MONTHS[i].astype(str))))
    pd.DataFrame(common_rows or [dict(status="NOT IDENTIFIED",n=common.sum())]).to_csv(OUT/"MATCHED_SAMPLE_COMPARISON.csv",index=False)
    infer=[]
    for key,v in factors.items():
        if key[1] not in PRIMARY:
            continue
        if not np.isfinite(v).all():
            infer.append(dict(scope=key[0],target_pct=key[1],status="BLOCKED_INCOMPLETE_CLOCK"))
            continue
        point=alpha(y,v)-alpha(y,f)
        diff=np.array([alpha(y[i],v[i])-alpha(y[i],f[i]) for i in draws(len(y))])
        lo,hi=np.quantile(diff,[.025,.975])
        p=(1+np.sum(np.abs(diff-point)>=abs(point)))/(1+len(diff))
        infer.append(dict(scope=key[0],target_pct=key[1],status="ESTIMATED",delta_bp=point*1e4,
                          ci_low_bp=lo*1e4,ci_high_bp=hi*1e4,p=p,draws=len(diff)))
    infer=pd.DataFrame(infer)
    good=infer.p.notna()
    infer.loc[good,"p_holm"]=multipletests(infer.p.fillna(1),method="holm")[1][good]
    infer.to_csv(OUT/"EXCLUSION_BOOTSTRAP_RESULTS.csv",index=False)
    fig,ax=plt.subplots()
    for scope,h in result.groupby("scope"):
        ax.plot(h.target_pct,h.alpha_bp,"o-",label=scope)
        ax.fill_between(h.target_pct,h.ci_low*1e4,h.ci_high*1e4,alpha=.17)
    ax.axhline(0,c="black",lw=.6)
    ax.set(xlabel="Target exposure deleted (%)",ylabel="Alpha (bp/month)")
    ax.legend()
    fig.savefig(OUT/"OVERLAP_ALPHA_SENSITIVITY.png",dpi=150,bbox_inches="tight")
    plt.close(fig)
    fig,axes=plt.subplots(2,1,sharex=True)
    for scope,h in result.groupby("scope"):
        axes[0].plot(h.target_pct,h.identified_months,"o-",label=scope)
        m=di[di.scope.eq(scope)].groupby("target_pct").trace_ratio.median()
        axes[1].plot(m.index,m.values,"o-",label=scope)
    axes[0].axhline(104,c="gray",ls="--")
    axes[1].axhline(.05,c="gray",ls="--")
    axes[0].set_ylabel("Identified months")
    axes[1].set(xlabel="Target exposure deleted (%)",ylabel="Median trace retained")
    axes[0].legend()
    fig.savefig(OUT/"COVERAGE_IDENTIFICATION_CURVE.png",dpi=150,bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()


