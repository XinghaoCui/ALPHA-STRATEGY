"""Portable entry points for IPCA frozen statistical reproduction and re-estimation."""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import sys
import time

T=Path(__file__).resolve().parents[1]
D=T.parent
SOURCE=T/"src/research_core"
BASE=Path("results/independent_ipca_alpha")
LABEL=Path("results/portfolio_alpha_phase7_2_20261208/run_003/natural_month_label_audit.parquet")
PANEL=BASE/"phase2_5_missing_data/final_return_eligibility_20261204"
LEDGER=Path("results/fiveleg_improvement_20261201/p03_pb/p03_ledger_monthly.csv")
P8=BASE/"phase8_20261209/run_001"
HIST=BASE/"phase7_4_to_7_6_20261208/run_001"

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def emit(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf8")

def env():
    assert sys.version_info[:3]==(3,11,9),sys.version
    for line in (T/"environment/requirements.lock.txt").read_text().splitlines():
        if "==" in line:
            k,v=line.split("==")
            assert md.version(k)==v,(k,md.version(k),v)
    print(sys.version.split()[0],"exact locked dependency versions verified",flush=True)

def require(a, rel, data=False):
    root=a.data_root if data else a.evidence_root
    p=(root/rel).resolve()
    assert p.is_relative_to(root) and p.is_file(),p
    registry=a.data_hashes if data else a.input_hashes
    key=Path(rel).as_posix()
    assert key in registry,("unsigned input",key)
    fingerprint=sha(p)
    assert fingerprint==registry[key],("SHA256 mismatch",p)
    a.verified[key]=fingerprint
    return p

def response(a):
    import pandas as pd
    p=pd.read_csv(require(a,LEDGER))
    p["month"]=pd.to_datetime(p.realized_month,format="mixed").dt.to_period("M")
    p=p.set_index("month",verify_integrity=True).sort_index()
    return p

def positions(a,rebuild_labels=False):
    import numpy as np
    import pandas as pd
    from common import MONTHS,TRAIN
    from l18_core import NAMES
    pt=require(a,PANEL/"M1_candidate_A.parquet")
    panel=pd.read_parquet(pt,columns=["formation_date","permno","accounting_available_at",*NAMES])
    if a.rebuilt_features is not None:
        root=a.rebuilt_features.resolve(strict=True)
        receipt=json.loads((root/"receipt.json").read_text(encoding="utf8"))
        assert receipt["rows"]==len(panel) and receipt["passes"]==25
        parts=[]
        for year in range(2001,2026):
            stage=json.loads((root/f"{year}.json").read_text(encoding="utf8"))
            path=root/f"{year}.parquet"
            assert stage["status"]=="PASS" and sha(path)==stage["sha256"]
            a.verified[f"rebuilt_features/{year}"]=stage["sha256"]
            parts.append(pd.read_parquet(path,columns=panel.columns.tolist()))
        candidate=pd.concat(parts,ignore_index=True)
        assert len(candidate)==len(panel)
        panel=candidate
    if rebuild_labels:
        from natural_month import labels
        raw=require(a,Path("CRSP/crsp_clean_daily.parquet"),True)
        ff=pd.read_parquet(require(a,Path("CRSP/ff_factors_daily.parquet"),True),columns=["date","rf"]).sort_values("date")
        ev=require(a,Path("Supplement_data_IPCA/crsp_stkdelists_allpermno_2000_2025.csv"),True)
        stage=a.output/"clean_daily_to_labels"
        stage.mkdir(exist_ok=True)
        p03=response(a).reset_index()
        cohorts=[]
        keep=["formation_date","permno","natural_excess","return_month_end","status"]
        for year,sub in panel.groupby(panel.formation_date.dt.year,sort=True):
            if a.replayed_labels is not None:
                home=a.replayed_labels.resolve(strict=True)
                receipt=json.loads((home/"receipt.json").read_text(encoding="utf8"))
                assert receipt["status_parity"] and receipt["keys"]==len(panel)
                source=home/str(year)/"natural_month_label_audit.parquet"
                a.verified[f"replayed_labels/{year}"]=sha(source)
                frame=pd.read_parquet(source)
            else:
                part=stage/str(year)
                part.mkdir()
                frame,_=labels(part,sub,ff,p03,raw,ev)
            cohorts.append(frame[keep].copy())
            print("clean labels",year,len(frame),flush=True)
        lab=pd.concat(cohorts,ignore_index=True)
        ref=pd.read_parquet(require(a,LABEL),columns=lab.columns.tolist())
        key=["formation_date","permno"]
        p0=lab.sort_values(key).reset_index(drop=True)
        p1=ref.sort_values(key).reset_index(drop=True)
        assert p0[key+["status"]].equals(p1[key+["status"]])
        np.testing.assert_allclose(p0.natural_excess,p1.natural_excess,atol=1e-12,rtol=0,equal_nan=True)
        emit(stage/"receipt.json",dict(keys=len(p0),status_parity=True,training_traits="rebuilt Phase 9 panel" if a.rebuilt_features else "frozen Panel A",method="clean daily return rebuild"))
    else:
        lab=pd.read_parquet(require(a,LABEL),columns=["formation_date","permno","natural_excess","return_month_end"])
    m=lab.dropna(subset="natural_excess").merge(panel,on=["formation_date","permno"],validate="one_to_one")
    m["m"]=m.return_month_end.dt.to_period("M")
    assert (m.formation_date.dt.to_period("M")+1==m.m).all()
    assert len(m)==783206 and not m.accounting_available_at.gt(m.formation_date).any()
    assert np.isfinite(m[[*NAMES,"natural_excess"]]).all().all()
    samples={k:(g[NAMES].to_numpy(float),g.natural_excess.to_numpy(float),g.permno.to_numpy())
             for k,g in m.groupby("m",sort=True)}
    assert list(samples)==list(TRAIN)+list(MONTHS)
    return samples

def independent_hac(y,f,lag):
    import numpy as np
    import statsmodels.api as sm
    from scipy.stats import norm
    x=np.column_stack([np.ones(len(y)),f])
    assert np.isfinite(x).all() and np.isfinite(y).all()
    q,r=np.linalg.qr(x)
    assert np.linalg.matrix_rank(r)==x.shape[1]
    a=np.linalg.solve(r,q.T)
    beta=a@y
    resid=y-x@beta
    distance=np.abs(np.arange(len(y))[:,None]-np.arange(len(y)))
    kernel=np.maximum(1-distance/(lag+1),0)
    cov=(a*resid)@kernel@(a*resid).T
    result=sm.OLS(y,x).fit(cov_type="HAC",cov_kwds={"maxlags":lag,"use_correction":False},use_t=False)
    np.testing.assert_allclose(cov,result.cov_params(),rtol=1e-9,atol=1e-12)
    se=np.sqrt(cov.diagonal())
    return beta,cov,dict(alpha=beta[0],se=se[0],t=beta[0]/se[0],p=2*norm.sf(abs(beta[0]/se[0])),
        ci_low=beta[0]-norm.ppf(.975)*se[0],ci_high=beta[0]+norm.ppf(.975)*se[0],
        r2=1-resid@resid/np.sum((y-y.mean())**2),annualized_alpha=12*beta[0])

def model(a,s,reestimate,legacy=True):
    import numpy as np
    import pandas as pd
    from common import MONTHS, vector_data, factor
    from l18_core import fit, sse, diagnostics, coefficients
    from estimate_panel_ipca import estimate
    y=response(a).loc[MONTHS].excess_total.to_numpy()
    train,evaluation=vector_data(s)
    ops=[]
    result=[]
    coeff=[]
    for k in (5,6):
        if reestimate:
            candidates=[]
            for seed in (0,101,202):
                trial=fit(*train[:3],k,False,seed=seed,tol=1e-8,max_iter=2000)
                checks=diagnostics(trial)
                loss=sse(*train[:3],coefficients(trial),train[3].sum())
                accepted=(trial["converged"] and checks["factor_ordered"] and checks["factor_means_positive"]
                          and max(checks["beta_orth_error"],checks["factor_offdiag"],checks["ident_fitted_error"])<=1e-7)
                ops.append(dict(panel="natural A",K=k,kind="restricted",seed=seed,accepted=accepted,SSE=loss,gap=trial["gap"]))
                if accepted:
                    candidates.append((loss,seed,trial))
            best=min(candidates,key=lambda x:x[:2])[2]
            np.savez_compressed(a.output/f"reestimated_natural_K{k}.npz",**best)
            g=best["G"]
        else:
            p=require(a,LABEL.parent/f"natural_month_K{k}_restricted_training_fit.npz")
            with np.load(p,allow_pickle=False) as fit0:
                g=fit0["G"]
        f=np.vstack([np.linalg.lstsq(s[m][0]@g,s[m][1],rcond=None)[0] for m in MONTHS])
        np.testing.assert_allclose(f,factor(g,*evaluation),atol=1e-12,rtol=1e-10)
        np.save(a.output/f"realized_K{k}.npy",f)
        for lag in (4,6,12):
            b,c,stat=independent_hac(y,f,lag)
            result.append(dict(K=k,lag=lag,n=len(y),**stat))
            for i,bi in enumerate(b):
                for j in range(len(b)):
                    coeff.append(dict(K=k,lag=lag,left=i,right=j,left_beta=bi,covariance=c[i,j]))
        if k==5:
            primary=g,f
    if reestimate and legacy:
        for panel in ("A","B"):
            legacy_panel=pd.read_parquet(require(a,PANEL/f"M1_candidate_{panel}.parquet"))
            legacy_panel=legacy_panel[legacy_panel.label_available].sort_values(["formation_date","permno"]).copy()
            for k in (5,6):
                fits,starts,_=estimate(legacy_panel,k,["restricted","unrestricted"],[0,101,202],1e-8,2000)
                for mode,d in fits.items():
                    np.savez_compressed(a.output/f"reestimated_legacy_{panel}_K{k}_{mode}.npz",**d)
                    print("estimated",panel,k,mode,flush=True)
                for x in starts:
                    ops.append(dict(panel=panel,K=k,**x))
    out=pd.DataFrame(result)
    out.to_csv(a.output/"HAC_INDEPENDENT_VALIDATION.csv",index=False)
    pd.DataFrame(coeff).to_csv(a.output/"HAC_FULL_COVARIANCE.csv",index=False)
    pd.DataFrame(ops).to_csv(a.output/"model_starts.csv",index=False)
    ref=pd.read_csv(require(a,LABEL.parent/"portfolio_alpha_B.csv")).query("term=='alpha'").sort_values(["K","lag"])
    np.testing.assert_allclose(out.sort_values(["K","lag"]).alpha,ref.estimate,atol=1e-9,rtol=0)
    return train,evaluation,y,primary

def bootstrap(a,train,evaluation,y,primary):
    import numpy as np
    import pandas as pd
    from bootstrap import stage,collect,results,resource
    import bootstrap as b
    b.WORKERS=a.workers
    if resource()["available_ram_bytes"]<3*1024**3:
        raise RuntimeError("Less than 3 GiB RAM available for Bootstrap")
    path=a.output/"bootstrap"
    path.mkdir(exist_ok=True)
    signature=dict(bootstrap_module=sha(SOURCE/"bootstrap.py"),solver=sha(SOURCE/"l18_core.py"),
                   math_helpers=sha(SOURCE/"common.py"),
                   numerical_inputs=hashlib.sha256(b"".join(np.ascontiguousarray(x).tobytes() for x in [*train,*evaluation,y])).hexdigest(),
                   inputs=dict(a.verified),seeds=[0,101,202],counts=[2000]*3,block_lengths=[6,12,24])
    mark=path/"checkpoint_contract.json"
    if mark.exists():
        assert json.loads(mark.read_text(encoding="utf8"))==signature,"incompatible checkpoint"
    else:
        emit(mark,signature)
    stage(path,train,evaluation,y)
    rows=collect(path)
    g,f=primary
    stat=independent_hac(y,f,4)[2]
    results(path,rows,stat["alpha"],stat["se"],g,f)
    rep=pd.read_parquet(path/"bootstrap_replications.parquet")
    assert len(rep)==6000 and rep.accepted.all() and not rep.duplicated(["L","draw"]).any()
    emit(path/"receipt.json",dict(actual_gamma_refits=len(rep),values_read_from_old_fit=False,signature=signature))

def ledger_check(a):
    import pandas as pd
    import numpy as np
    p=response(a)
    ff=pd.read_parquet(require(a,Path("CRSP/ff_factors_daily.parquet"),True),columns=["date","rf"])
    rf=(1+ff.rf).groupby(ff.date.dt.to_period("M")).prod()-1
    np.testing.assert_allclose(rf.loc[p.index],p.rf,atol=1e-12,rtol=0)
    income=p[["cash_interest","proceeds_interest","short_margin_interest","futures_margin_interest"]].sum(axis=1)
    cost=p[["financing_cost","borrow_fee","unborrowable_cost","futures_basis_roll_cost"]].sum(axis=1)
    cap=p.ls_net+income-cost
    np.testing.assert_allclose(cap,p.total_net,atol=1e-12,rtol=0)
    np.testing.assert_allclose(cap-p.rf,p.excess_total,atol=1e-12,rtol=0)
    np.testing.assert_allclose(np.cumprod(1+cap),p.nav_total,atol=1e-10,rtol=0)
    emit(a.output/"capital_receipt.json",dict(rows=len(p),stock_signal_cold_start=False,rf_max_gap=float((rf-p.rf).abs().max())))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["validate_environment","validate_data","smoke_test","verify_results",
       "reproduce_statistics","reproduce_models","reproduce_full","reproduce_p03","run_all_tests","resume","generate_report","reestimate_bootstrap","reproduce_labels"])
    p.add_argument("--evidence-root",type=Path)
    p.add_argument("--data-root",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--rebuilt-features",type=Path)
    p.add_argument("--replayed-labels",type=Path)
    a=p.parse_args()
    env()
    if a.command=="validate_environment":
        return
    if a.output is None:
        p.error("--output is required")
    a.output=a.output.resolve()
    if a.output.exists() and any(a.output.iterdir()) and a.command!="resume":
        p.error("output must be empty")
    if a.workers<1:
        p.error("workers must be positive")
    if a.command not in {"smoke_test","run_all_tests","generate_report"}:
        if not a.evidence_root or not a.data_root:
            p.error("--evidence-root and --data-root are required")
        a.evidence_root=a.evidence_root.resolve(strict=True)
        a.data_root=a.data_root.resolve(strict=True)
        if a.output.is_relative_to(a.data_root) or (
            a.output.is_relative_to(a.evidence_root) and not a.output.is_relative_to(D.parent)):
            p.error("output overlaps protected inputs")
    a.output.mkdir(parents=True,exist_ok=True)
    os.environ["IPCA_EVIDENCE_ROOT"]=str(a.evidence_root or D)
    os.environ["IPCA_DATA_ROOT"]=str(a.data_root or D)
    os.environ["NUMBA_CACHE_DIR"]=str(a.output/"cache")
    os.environ["MPLCONFIGDIR"]=str(a.output/"mpl")
    sys.path.insert(0,str(SOURCE))
    from threadpoolctl import threadpool_limits
    manifest=json.loads((D/"09_Project_Manifest/BASELINE_INPUT_HASH_MANIFEST.json").read_text(encoding="utf8"))
    a.data_hashes={Path(r["relative_path"]).as_posix():r["sha256"] for r in manifest["files"] if r["scope"]=="data"}
    a.input_hashes={Path(r["relative_path"]).as_posix():r["sha256"] for r in manifest["files"] if r["scope"]!="data"}
    a.verified={}
    started=time.monotonic()
    with threadpool_limits(limits=1):
        if a.command=="validate_data":
            for rel in a.data_hashes:
                require(a,Path(rel),True)
        elif a.command in {"smoke_test","run_all_tests"}:
            sys.path.insert(0,str(T/"tests"))
            from test_core import run
            run(a.output)
        elif a.command=="generate_report":
            sys.path.insert(0,str(T/"scripts"))
            from render_paper import generate
            generate(D,a.output)
        elif a.command=="reproduce_labels":
            positions(a,True)
        elif a.command=="reproduce_p03":
            ledger_check(a)
        else:
            rebuild=a.command=="reproduce_full" or (a.command=="resume" and a.rebuilt_features is not None)
            if rebuild and a.rebuilt_features is None:
                p.error("reproduce_full requires the verified clean rebuild_features.py shards")
            reestimate=a.command in {"reproduce_models","reproduce_full","resume","reestimate_bootstrap"}
            s=positions(a,rebuild)
            train,evaluation,y,primary=model(a,s,reestimate,legacy=a.command=="reproduce_models")
            ledger_check(a)
            if a.command in {"reproduce_full","resume","reestimate_bootstrap"}:
                bootstrap(a,train,evaluation,y,primary)
            if a.command in {"verify_results","reproduce_statistics"}:
                from audit_statistics import run
                run(a,y,primary[1],require,independent_hac)
    emit(a.output/"execution_receipt.json",dict(command=a.command,seconds=time.monotonic()-started,python=sys.executable,
         code=sha(Path(__file__)),verified=a.verified,argv=sys.argv[1:]))

if __name__=="__main__":
    main()




