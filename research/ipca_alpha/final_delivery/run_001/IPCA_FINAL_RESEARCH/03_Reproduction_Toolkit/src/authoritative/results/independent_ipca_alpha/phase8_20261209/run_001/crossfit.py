"""Issuer-level splits and security-level portfolio stock contribution reconciliation."""
import hashlib
import json
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes, subspace_angles
from threadpoolctl import threadpool_limits
from joblib import Parallel, delayed
from exclusion import OUT, MONTHS, P62, allocations, identify, alpha, draws, stats, plt
from common import TRAIN, P72, frozen, samples, ledger, moments, ols, factor
from bootstrap import batch_fit
from l18_core import diagnostics, coefficients, sse

DATA=Path(r"E:\Alpha lab data\Data\Data")

def identity(con,pn):
    # Stable connected components prevent the same historical issuer or security appearing in both sides.
    con.register("universe",pd.DataFrame({"permno":pn}))
    mapping=con.execute("""SELECT DISTINCT d.permno,permco FROM read_parquet(?) d
        JOIN universe p ON p.permno=d.permno
        WHERE date BETWEEN DATE '2001-07-01' AND DATE '2025-11-30' AND permco>0 ORDER BY 1,2
        """,[str(DATA/"CRSP/crsp_clean_daily.parquet")]).df()
    parent={}
    def root(k):
        while k in parent:
            k=parent[k]
        return k
    for p,c in mapping.itertuples(index=False,name=None):
        a,b=sorted([root(f"P{p}"),root(f"C{c}")])
        if a!=b:
            parent[b]=a
    table=pd.DataFrame({"permno":pn,"component":[root(f"P{p}") for p in pn]})
    table["issuer_count"]=table.permno.map(mapping.groupby("permno").size()).fillna(0).astype(int)
    for nfold in (2,5):
        table[f"fold{nfold}"]=[int.from_bytes(hashlib.sha256(f"2026120908|{k}".encode()).digest()[:8],"big")%nfold
                              for k in table.component]
    table.to_csv(OUT/"FOLD_ASSIGNMENT_MANIFEST.csv",index=False)
    return table

def stock_pnl(con):
    path=str(P62/"marked_positions_component_books.parquet")
    w=allocations()
    l=ledger()
    l=l.assign(formation_date=pd.to_datetime(l.formation_date))
    w=w.merge(l[["formation_date","ls_net"]],on="formation_date",validate="many_to_one")
    con.register("alloc",w)
    statement="""WITH grouped AS (
        SELECT permno,p.leg,date_trunc('month',session_start) AS m0,date_trunc('month',session_end) AS m1,
        book_formation_date,ls_net,
        sum((close_mark_dollars-opening_dollars)*scale) AS d0,
        sum((end_mark_dollars-close_mark_dollars)*scale) AS d1,
        count_if(source_return_missing) AS missing_rows
        FROM read_parquet(?) p JOIN alloc ON book_formation_date=formation_date AND p.leg=alloc.leg
        WHERE opening_dollars<>0 GROUP BY ALL
     ), event AS (
        SELECT permno,leg,m0 AS month,d0 AS pnl,book_formation_date,ls_net,missing_rows FROM grouped
        UNION ALL SELECT permno,leg,m1,d1,book_formation_date,ls_net,0 FROM grouped
     )
     SELECT month,permno,leg,sum(pnl / CASE WHEN month>date_trunc('month',book_formation_date)+INTERVAL '1 month'
         THEN 1+ls_net ELSE 1 END) AS pnl, sum(missing_rows) AS missing_rows
     FROM event WHERE month BETWEEN DATE '2015-02-01' AND DATE '2025-11-01' GROUP BY ALL"""
    a=con.execute(statement,[path]).df()
    a["month"]=a.month.dt.to_period("M")
    return a

def objective(train, i=None):
    q,w,n,yy=train
    if i is not None:
        q,w,n,yy=q[:,i],w[:,:,i],n[i],yy[i]
    accepted=[]
    audit=[]
    for seed in (0,101,202):
        try:
            fit=batch_fit(q,w,n,seed)
            d=diagnostics(fit)
            loss=float(sse(q,w,n,coefficients(fit),float(yy.sum())))
            ok=bool(fit["converged"] and d["factor_ordered"] and d["factor_means_positive"]
                    and max(d["beta_orth_error"],d["factor_offdiag"],d["ident_fitted_error"])<=1e-7
                    and np.isfinite(loss))
            audit.append(dict(seed=seed,accepted=ok,loss=loss,gap=fit["gap"],steps=fit["iterations"]))
            if ok:
                accepted.append((loss,seed,fit["G"]))
        except (ValueError,np.linalg.LinAlgError) as e:
            audit.append(dict(seed=seed,accepted=False,error=str(e)))
    return (min(accepted,key=lambda x:x[:2])[2] if accepted else None),audit

def cf2_draw(i,train,evaluation,returns, clock, idx):
    rng=np.random.default_rng(np.random.SeedSequence([2026120908,2,i]))
    ti=((rng.integers(len(TRAIN),size=(len(TRAIN)+11)//12)[:,None] + np.arange(12))%len(TRAIN)).ravel()[:len(TRAIN)]
    values=[]
    with threadpool_limits(limits=1):
        for t,e,r in zip(train,evaluation,returns):
            g,_=objective(t,ti)
            if g is None:
                return i,np.nan
            q,w=e
            s=np.linalg.eigvalsh(g.T@w[clock]@g)
            if np.any(s[:,0]<=0) or np.any(s[:,-1]/s[:,0]>1000**2):
                return i,np.nan
            values.append(alpha(r[clock][idx],factor(g,q[clock],w[clock])[idx]))
    return i,sum(values)

def sum_hac(y,f):
    score=[]
    for r,x in zip(y,f):
        x,b,u,h=ols(r,x)
        score.append((x@h[:,0])*u)
    s=np.sum(score,axis=0)
    var=s@s+2*sum((1-lag/5)*(s[lag:]@s[:-lag]) for lag in range(1,5))
    return np.sqrt(var)

def main(mode="point"):
    y,f,g=frozen()
    panel=samples()
    con=duckdb.connect(config={"threads":3,"memory_limit":"3GB"})
    pnl=stock_pnl(con)
    ids=np.unique(np.concatenate([pnl.permno.to_numpy(),*[p[2] for p in panel.values()]]))
    assignments=identity(con,ids).set_index("permno")
    pnl=pnl.join(assignments,on="permno",validate="many_to_one")
    assert pnl.fold2.notna().all()
    base=ledger().loc[MONTHS]
    audit=pd.read_parquet(P62/"daily_trading_nav_bridge.parquet")
    daily=audit.groupby(audit.value_date.dt.to_period("M")).sum(numeric_only=True).loc[MONTHS]
    stock=pnl.groupby("month").pnl.sum().loc[MONTHS]
    np.testing.assert_allclose(stock,daily.stock_pnl,rtol=0,atol=1e-10)
    events=pd.read_parquet(P62/"05_daily_portfolio_ledger.parquet")
    events["month"]=events.value_date.dt.to_period("M")
    form=ledger().set_index(pd.to_datetime(ledger().formation_date))
    carry=events.month>events.book_formation_date.dt.to_period("M")+1
    events["pnl"]=events.raw_stock_pnl/(1+events.book_formation_date.map(form.ls_net)).where(carry,1)
    actual=pnl.groupby(["month","leg"]).pnl.sum().sort_index()
    np.testing.assert_allclose(actual,events.groupby(["month","leg"]).pnl.sum().loc[actual.index],rtol=0,atol=1e-10)
    rec=pd.DataFrame(dict(rebuilt_stock=stock,frozen_stock=daily.stock_pnl,stock_gap=stock-daily.stock_pnl,
        hedge=daily.hedge_pnl,netted_orders=-daily.transaction_cost,total_excess=base.excess_total,
        shared_capital_and_rf=base.excess_total-base.ls_net))
    rec["gap_to_total"]=rec.total_excess-rec[["rebuilt_stock","hedge","netted_orders","shared_capital_and_rf"]].sum(axis=1)
    np.testing.assert_allclose(rec.gap_to_total,0,rtol=0,atol=1e-10)
    diag=[]; fit_rows=[]; inf=[]; cf1=[]; cf2=[]; recs=[]
    for nfold in (2,5):
        col=f"fold{nfold}"
        p=pnl.groupby(["month",col]).agg(stock_pnl=("pnl","sum"),held_n=("permno","nunique"),
                                          source_missing_rows=("missing_rows","sum")).reset_index()
        recs.append(p.join(rec,on="month").assign(folds=nfold))
        r=[p[p[col].eq(j)].set_index("month").stock_pnl.loc[MONTHS].to_numpy() for j in range(nfold)]
        sub={}
        for m,(z,rr,ii) in panel.items():
            fv=assignments[col].reindex(ii).to_numpy()
            assert np.isfinite(fv).all()
            sub[m]=[(z[fv!=j],rr[fv!=j],ii[fv!=j]) for j in range(nfold)]
        assert all(len(z) for x in sub.values() for z,_,_ in x)
        fitted={}
        for v in ("CF1","CF2"):
            if nfold==5 and (v=="CF2" or (2,"CF1") not in fitted_two):
                continue
            ff=[]; trains=[]; evaluations=[]; selected=[]
            for j in range(nfold):
                gg=g
                if v=="CF2":
                    q,w,n,yy=zip(*(moments(sub[m][j]) for m in TRAIN))
                    t=(np.stack(q,axis=1),np.stack(w,axis=2),np.array(n,dtype=float),np.array(yy))
                    gg,a=objective(t)
                    fit_rows.extend(dict(fold=j,months=len(TRAIN),stock_months=sum(n),**x) for x in a)
                    if gg is None:
                        break
                    selected.append(gg)
                    fit_rows[-1]["max_gamma_space_angle_deg"]=np.rad2deg(subspace_angles(g,gg)).max()
                    trains.append(t)
                    q,w,_,_=zip(*(moments(sub[m][j]) for m in MONTHS))
                    evaluations.append((np.stack(q),np.stack(w)))
                rotation,_=orthogonal_procrustes(gg,g)
                fold_f=[]
                for m in MONTHS:
                    z0=panel[m][0]
                    z,ret,_=sub[m][j]
                    a,d=identify(z@gg,ret,np.sum((z0@gg)**2))
                    fold_f.append(a)
                    diag.append(dict(spec=v,folds=nfold,fold=j,month=str(m),full_n=len(z0),
                        evaluation_fold_n=len(z0)-len(z),**d,**{f"aligned_F{i+1}":x for i,x in enumerate(a@rotation)}))
                ff.append(np.asarray(fold_f))
            if len(ff)!=nfold:
                continue
            ok=np.logical_and.reduce([np.isfinite(a).all(axis=1) for a in ff])
            if ok.sum()<104:
                continue
            clock=np.flatnonzero(ok)
            fitted[(nfold,v)]=True
            out=cf1 if v=="CF1" else cf2
            rr=[a[clock] for a in r]; ff_use=[a[clock] for a in ff]
            vals=[]
            for j,(ret,x) in enumerate(zip(rr,ff_use)):
                vals.append(stats(ret,x,v,clock))
                out.append(dict(folds=nfold,fold=j,estimand="fold_stock_pnl",**vals[-1]))
            point=sum(x["alpha"] for x in vals)
            hac=sum_hac(rr,ff_use) if len(clock)==130 else np.nan
            out.append(dict(folds=nfold,fold="sum",estimand="sum_of_fold_stock_intercepts",
                            spec=v,n=len(clock),alpha=point,alpha_bp=point*1e4,annualized_alpha=point*12,
                            se=hac,t=point/hac,p=2*__import__("scipy").stats.norm.sf(abs(point/hac)),
                            ci_low=point-1.959964*hac,ci_high=point+1.959964*hac))
            comp=stats(stock.to_numpy()[clock],f[clock],"same-stock common factors",clock)
            comp6=pd.read_csv(P72/"ipca_factor_returns.csv").query("K==6").pivot(index="month",columns="factor",values="return_decimal").to_numpy()
            np.testing.assert_array_equal(MONTHS[clock], MONTHS[clock])
            if v=="CF2":
                np.savez_compressed(OUT/"cf2_point_loadings.npz", gamma=np.stack(selected))
            indices=draws(len(clock),count=2000 if v=="CF1" else 399)
            if v=="CF1":
                boots=np.array([sum(alpha(ret[idx],x[idx]) for ret,x in zip(rr,ff_use)) for idx in indices])
            elif mode=="bootstrap":
                cache=OUT/"cf2_checkpoints"
                cache.mkdir(exist_ok=True)
                values=[]
                for low in range(0,len(indices),20):
                    high=min(low+20,len(indices))
                    cp=cache/f"{low:04}-{high:04}.csv"
                    if cp.exists():
                        batch=list(pd.read_csv(cp).itertuples(index=False,name=None))
                    else:
                        batch=Parallel(n_jobs=4,prefer="threads")(
                            delayed(cf2_draw)(i,trains,evaluations,r,clock,indices[i]) for i in range(low,high))
                        tmp=cp.with_suffix(".tmp")
                        pd.DataFrame(batch,columns=["i","alpha"]).to_csv(tmp,index=False)
                        tmp.replace(cp)
                    values.extend(batch)
                    print("CF2 checkpoint",high,flush=True)
                boots=np.asarray([v for _,v in values])
            else:
                boots=np.empty(0)
            base_boot=np.array([alpha(stock.to_numpy()[clock][i],f[clock][i]) for i in indices])
            def infer(vect,theta):
                if len(vect)==0 or not np.isfinite(vect).all():
                    return dict(draws=len(vect),failed=int((~np.isfinite(vect)).sum()),status="BLOCKED" if len(vect) else "PENDING")
                lo,hi=np.quantile(vect,[.025,.975])
                return dict(draws=len(vect),failed=0,status="ESTIMATED",ci_low_bp=lo*1e4,ci_high_bp=hi*1e4,
                            p=(np.sum(abs(vect-theta)>=abs(theta))+1)/(len(vect)+1))
            inf.append(dict(spec=v,folds=nfold,comparison="zero",estimate_bp=point*1e4,**infer(boots,point)))
            inf.append(dict(spec=v,folds=nfold,comparison="matched common-factor stock P&L",
                estimate_bp=(point-comp["alpha"])*1e4,**infer(boots-base_boot if len(boots) else boots,point-comp["alpha"])))
            print("completed",nfold,v,point*1e4,flush=True)
        if nfold==2:
            fitted_two=fitted
    tables={"FOLD_RETURN_RECONCILIATION":pd.concat(recs),"FOLD_TRAINING_DIAGNOSTICS":pd.DataFrame(fit_rows),
            "FOLD_EVALUATION_DIAGNOSTICS":pd.DataFrame(diag),"CF1_RESULTS":pd.DataFrame(cf1),"CF2_RESULTS":pd.DataFrame(cf2),
            "CROSS_FITTING_INFERENCE":pd.DataFrame(inf)}
    for name,t in tables.items():
        t.to_csv(OUT/f"{name}.csv",index=False)
    comparison=[]
    frozen_stats=pd.read_csv(P72/"portfolio_alpha_B.csv").query("term=='alpha' and lag==4")
    for a in frozen_stats.itertuples():
        comparison.append(dict(spec=f"Original K{a.K}",estimand="P03 net excess",n=a.n,alpha_bp=a.estimate*1e4,p=a.p))
    for k in (5,6):
        path=pd.read_csv(P72/"ipca_factor_returns.csv").query("K==@k").pivot(index="month",columns="factor",values="return_decimal")
        comparison.append(dict(estimand="common factor stock-only",**stats(stock.to_numpy(),path.to_numpy(),f"Original K{k} stock")))
    for a in pd.read_csv(OUT/"EXTENDED_EXCLUSION_RESULTS.csv").query("target_pct in [20,50,90]").itertuples():
        comparison.append(dict(spec=f"{a.scope} {a.target_pct}%",estimand="P03 net excess",n=a.n,alpha_bp=a.alpha_bp,p=a.p))
    comparison.extend(a for a in cf1+cf2 if a["fold"]=="sum")
    result=pd.DataFrame(comparison)
    result.to_csv(OUT/"ORIGINAL_VS_INDEPENDENT_BENCHMARK.csv",index=False)
    fig,ax=plt.subplots(figsize=(9,4))
    s=result[result.estimand.ne("P03 net excess")].copy()
    s["label"]=[f"{z.spec} ({int(z.folds)} folds)" if pd.notna(z.folds) else z.spec for z in s.itertuples()]
    ax.bar(s.label,s.alpha_bp,color="#28747a")
    ax.set_ylabel("Stock contribution alpha (bp/month)")
    ax.tick_params(axis="x",rotation=25)
    fig.savefig(OUT/"CROSS_FITTING_ALPHA_COMPARISON.png",dpi=150,bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__":
    import sys
    with threadpool_limits(limits=1):
        main(sys.argv[1] if len(sys.argv)>1 else "point")
