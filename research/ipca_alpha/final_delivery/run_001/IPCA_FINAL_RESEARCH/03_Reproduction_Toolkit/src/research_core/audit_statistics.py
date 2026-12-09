"""Independent statistical checks of the frozen formal distributions."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from common import MONTHS
from reproduce import HIST, P8

def run(a,y,f,require,hac):
    output=[]
    def record(check,observed,expected,tol=1e-10):
        np.testing.assert_allclose(observed,expected,rtol=0,atol=tol,err_msg=check)
        output.append(dict(check=check,max_abs_error=np.max(np.abs(np.asarray(observed)-expected)),atol=tol,status="PASS"))
    def read(rel):
        return pd.read_csv(require(a,rel))
    base=hac(y,f,4)[2]
    src=HIST/"phase7_4"
    rep=pd.read_parquet(require(a,src/"bootstrap_replications.parquet"))
    saved=read(src/"bootstrap_pvalues.csv")
    intervals=read(src/"bootstrap_confidence_intervals.csv")
    for length,grp in rep.groupby("L"):
        assert grp.accepted.all() and set(grp.draw)==set(range(2000))
        centered=grp.alpha-base["alpha"]
        stud=centered/grp.se
        for metric,values,cut in [("centered_two_sided",centered,base["alpha"]),("studentized_two_sided",stud,base["t"])]:
            hit=(abs(values)>=abs(cut)).sum()
            truth=saved[(saved.L==length)&saved.method.eq(metric)].iloc[0]
            record(f"L{length} {metric}",[hit,(hit+1)/2001],[truth.exceed_count,truth.corrected_p])
        pct=np.quantile(grp.alpha,[.025,.975])
        for name,x in {"percentile":pct,"basic":2*base["alpha"]-pct[::-1],
                       "bootstrap_t":base["alpha"]-base["se"]*np.quantile(stud,[.975,.025])}.items():
            row=intervals[intervals.L.eq(length)&intervals.method.eq(name)].iloc[0]
            record(f"L{length} {name}",x,[row.lo,row.hi])
    rolling=read(HIST/"phase7_6/rolling_alpha_36m.csv")
    record("rolling 95 monthly alpha",np.array([hac(y[i:i+36],f[i:i+36],4)[2]["alpha"] for i in range(95)]),rolling.alpha)
    sub=read(HIST/"phase7_6/subperiod_alpha.csv")
    for idx,(lo,hi) in enumerate([(0,59),(59,95),(95,130)]):
        record(f"P{idx+1}",hac(y[lo:hi],f[lo:hi],4)[2]["alpha"],sub.iloc[idx].alpha)
    c=pd.read_parquet(require(a,HIST/"phase7_5/five_leg_monthly_contribution_ledger.parquet")).loc[MONTHS.astype(str)]
    cols=["core","small","wq40Q","neissQ","ipca","shared"]
    record("capital component identities",c[cols].sum(axis=1).to_numpy(),y)
    cr=read(HIST/"phase7_5/leg_alpha_attribution.csv").query("lag==4").set_index("component")
    for component in cols:
        record(f"{component} contribution",hac(c[component].to_numpy(),f,4)[2]["alpha"],cr.loc[component,"alpha"])
    diag=read(P8/"FACTOR_IDENTIFICATION_DIAGNOSTICS.csv")
    result=read(P8/"EXTENDED_EXCLUSION_RESULTS.csv")
    for it in result.itertuples():
        h=diag[diag.scope.eq(it.scope)&diag.target_pct.eq(it.target_pct)]
        assert len(h)==130
        if it.target_pct==100:
            record(f"{it.scope} complete exclusion usable months",int(h.identified.sum()),0)
        else:
            s=hac(y,h[[f"F{i}" for i in range(1,6)]].to_numpy(),4)[2]
            record(f"{it.scope} {it.target_pct} alpha and HAC",np.array([s["alpha"],s["se"],s["p"]]),
                   np.array([it.alpha,it.se,it.p]))
    tests=read(P8/"EXCLUSION_BOOTSTRAP_RESULTS.csv")
    record("Holm eight tests",multipletests(tests.p,method="holm")[1],tests.p_holm)
    folded=read(P8/"FOLD_RETURN_RECONCILIATION.csv")
    record("stock to portfolio bridge",folded.gap_to_total.to_numpy(),0)
    record("mark PnL to frozen stock bridge",folded.stock_gap.to_numpy(),0)
    assignment=read(P8/"FOLD_ASSIGNMENT_MANIFEST.csv")
    assert not assignment.permno.duplicated().any()
    assert assignment.groupby("component").fold2.nunique().eq(1).all()
    assert assignment.groupby("component").fold5.nunique().eq(1).all()
    import hashlib
    for nfold in (2,5):
        expected=[int.from_bytes(hashlib.sha256(f"2026120908|{g}".encode()).digest()[:8],"big")%nfold for g in assignment.component]
        record(f"issuer split {nfold}",np.asarray(expected),assignment[f"fold{nfold}"].to_numpy(),0)
        for spec in ("CF1","CF2") if nfold==2 else ("CF1",):
            cfr=read(P8/f"{spec}_RESULTS.csv")
            d=read(P8/"FOLD_EVALUATION_DIAGNOSTICS.csv")
            fs=d[d.spec.eq(spec)&d.folds.eq(nfold)]
            assert fs.identified.all()
            stock=folded[folded.folds.eq(nfold)]
            baseline=0.
            influence=[]
            for j in range(nfold):
                g=fs[fs.fold.eq(j)].sort_values("month")
                sr=stock[stock[f"fold{nfold}"].eq(j)].sort_values("month").stock_pnl.to_numpy()
                subdesign=g[[f"aligned_F{i}" for i in range(1,6)]].to_numpy()
                val=hac(sr,subdesign,4)[2]
                record(f"{spec} {nfold} fold {j} intercept",val["alpha"],
                    cfr[cfr.folds.eq(nfold)&cfr.fold.eq(str(j))].alpha.iloc[0])
                design=np.column_stack([np.ones(130),subdesign])
                proj=np.linalg.pinv(design)
                influence.append(proj[0]*(sr-design@(proj@sr)))
                baseline+=val["alpha"]
            r=cfr[cfr.folds.eq(nfold)&cfr.fold.eq("sum")].iloc[0]
            record(f"{spec} {nfold} aggregated intercept",baseline,r.alpha)
            score=np.sum(influence,axis=0)
            se=np.sqrt(score@score+2*sum((1-l/5)*score[l:]@score[:-l] for l in range(1,5)))
            record(f"{spec} {nfold} synchronous HAC",se,r.se)
    boots=read(P8/"DECEMBER_BOOTSTRAP_DRAWS.csv")
    dec=read(P8/"DECEMBER_BOOTSTRAP_INFERENCE.csv")
    ext=read(P8/"DECEMBER_2025_HISTORY_EXTENSION.csv").query("K==5").iloc[0]
    for b,group in boots.groupby("L"):
        ref=dec[dec.L.eq(b)].iloc[0]
        assert len(group)==2000 and group.i.nunique()==2000
        d=group.alpha-ext.alpha
        record(f"December L{b} corrected p",(1+sum(abs(d)>=abs(ext.alpha)))/2001,ref.p)
        record(f"December L{b} studentized p",(1+sum(abs(d/group.se)>=abs(ext.t)))/2001,ref.p_studentized)
    # Independent additivity and reference procedures above are re-computations.
    pd.DataFrame(output).to_csv(a.output/"STATISTICAL_RESULT_VALIDATION.csv",index=False)
    print("Independent numerical checks",len(output),flush=True)
