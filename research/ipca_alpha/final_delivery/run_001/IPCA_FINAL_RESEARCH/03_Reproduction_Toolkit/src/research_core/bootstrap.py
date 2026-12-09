"""Two-stage circular blocks with immutable batch checkpoints."""
import argparse
import ctypes
import os
from pathlib import Path
import shutil
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes, subspace_angles
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from common import P72,P73,check_run,factor,frozen,hac_cross,load,ols,samples,save,summary,vector_data,verify
from l18_core import AuditedIPCA,coefficients,diagnostics,fit,gamma_solve,identify,sse

TARGET=2000
SEEDS=(0,101,202)
BLOCKS=(6,12,24)
WORKERS=12

class BatchRestricted(AuditedIPCA):
    def _ALS_fit_portfolio(self,G,Q,W,N,PSF=None,**kw):
        assert PSF is None
        F=factor(G,Q.T,W.transpose(2,0,1)).T
        g,f,e=identify(gamma_solve(F,Q,W,N,None),F,5)
        self.steps+=1
        self.ident_error=max(self.ident_error,e)
        return g,f

def batch_fit(Q,W,N,seed):
    m=BatchRestricted(n_factors=5,intercept=False,alpha=0.,n_jobs=1,max_iter=2000,iter_tol=1e-8)
    m.n_factors_eff=5
    m.PSFcase=False
    m.metad={"T":Q.shape[1]}
    m.steps=0
    m.ident_error=0.
    initial=(np.linalg.svd(Q,full_matrices=False)[0][:,:5] if seed==0 else
             np.linalg.qr(np.random.default_rng(seed).normal(size=(19,5)))[0])
    G,F=m._fit_ipca(Q=Q,W=W,val_obs=N,PSF=None,Gamma=initial,quiet=True)
    g,f=m._ALS_fit_portfolio(G,Q,W,N)
    gap=max(np.abs(g-G).max(),np.abs(f-F).max())
    return dict(G=G,F=F,iterations=m.steps-1,gap=float(gap),converged=bool(gap<=2e-8),ident_error=m.ident_error)

def index(L,i,pilot=False):
    entropy=[20261208,73 if pilot else 7401,L,i]
    rng=np.random.default_rng(np.random.SeedSequence(entropy))
    def draw(n):
        starts=rng.integers(n,size=(n+L-1)//L)
        return ((starts[:,None]+np.arange(L))%n).ravel()[:n]
    return entropy,draw(162),draw(130)

def run_draw(L,i,train,evaluation,y,pilot=False,legacy=False):
    entropy,it,ie=index(L,i,pilot)
    tq,tw,tn,yy=train
    Q,W,N=tq[:,it],tw[:,:,it],tn[it]
    Y=float(yy[it].sum())
    traces=[]
    row=dict(L=L,draw=i,entropy=entropy,accepted=False,starts=traces)
    for method in (["reference"] if legacy or pilot else ["batch","reference"]):
        candidates=[]
        for seed in SEEDS:
            code=dict(seed=seed,solver=method,accepted=False)
            try:
                r=(fit(Q,W,N,5,False,seed=seed,tol=1e-8,max_iter=2000) if method=="reference"
                   else batch_fit(Q,W,N,seed))
                d=diagnostics(r)
                loss=float(sse(Q,W,N,coefficients(r),Y))
                ok=bool(r["converged"] and d["factor_ordered"] and d["factor_means_positive"] and
                    max(d["beta_orth_error"],d["factor_offdiag"],d["ident_fitted_error"])<=1e-7 and np.isfinite(loss))
                code.update(gap=r["gap"],steps=int(r["iterations"]),accepted=ok,
                            sse=loss if np.isfinite(loss) else None,**d)
                if ok:
                    candidates.append((loss,seed,r))
            except Exception as exc:
                code["error"]=repr(exc)
            traces.append(code)
        if candidates:
            try:
                _,seed,r=min(candidates,key=lambda t:t[:2])
                g=r["G"]
                f=factor(g,*evaluation)
                X,b,u,H=ols(y[ie],f[ie])
                se=float(np.sqrt(hac_cross(X,u[:,None],H,4)[0,0]))
                if not (np.isfinite(f).all() and np.isfinite(b[0]) and np.isfinite(se) and se>0):
                    raise ValueError("Invalid factor or HAC(4)")
                row.update(accepted=True,alpha=float(b[0]),se=se,seed=seed,chosen_solver=method)
                return row,g,f,it,ie
            except Exception as exc:
                row["evaluation_error"]=repr(exc)
    return row,np.full((19,5),np.nan),np.full((130,5),np.nan),it,ie

def batch_path(out,L,lo):
    return out/"checkpoints"/f"L{L}"/f"{lo:05}.npz"

def store(path,records):
    import json
    r,g,f,it,ie=zip(*records)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tmp=path.with_suffix(".tmp")
    with tmp.open("xb") as stream:
        np.savez_compressed(stream,meta=json.dumps(r,allow_nan=False),G=np.stack(g),F=np.stack(f),
                            train=np.stack(it),evaluation=np.stack(ie))
    assert not path.exists()
    tmp.rename(path)

def read(path):
    import json
    with np.load(path,allow_pickle=False) as d:
        return list(zip(json.loads(d["meta"].item()),d["G"],d["F"],d["train"],d["evaluation"]))

def resource():
    class Memory(ctypes.Structure):
        _fields_=[("length",ctypes.c_ulong),("load",ctypes.c_ulong),
                  *((name,ctypes.c_ulonglong) for name in ("total","available","page","avail_page","virtual","avail_virtual","ext"))]
    memory=Memory()
    memory.length=ctypes.sizeof(memory)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
    return dict(available_ram_bytes=memory.available,total_ram_bytes=memory.total,
                free_disk_bytes=shutil.disk_usage(Path.cwd()).free,logical_cpus=os.cpu_count(),workers=WORKERS,
                blas_threads=1)

def stage(out,train,evaluation,y):
    accepted={}
    with parallel_config(backend="loky",n_jobs=WORKERS,inner_max_num_threads=1,temp_folder=str(out/"worker_tmp")):
        with Parallel() as pool:
            for L in BLOCKS:
                good=0
                lo=0
                while good<TARGET:
                    count=min(100,TARGET-good)
                    p=batch_path(out,L,lo)
                    if p.exists():
                        r=read(p)
                        assert len(r)==count and all(x[0]["draw"]==lo+j and x[0]["L"]==L for j,x in enumerate(r))
                    else:
                        r=pool(delayed(run_draw)(L,i,train,evaluation,y) for i in range(lo,lo+count))
                        store(p,r)
                    good+=sum(x[0]["accepted"] for x in r)
                    lo+=count
                    if lo>=100 and (lo-good)/lo>.10:
                        raise RuntimeError(f"L{L}: terminal failure rate above 10%; checkpoints retained")
                    if good%200==0 or good==TARGET:
                        print(f"L{L}: {good}/{TARGET} effective; {lo-good} terminal failures",flush=True)
                accepted[L]=lo
    return accepted

def collect(out):
    rows=[]
    for L in BLOCKS:
        for p in sorted((out/"checkpoints"/f"L{L}").glob("*.npz")):
            rows.extend(read(p))
    return rows

def results(out,rows,base_alpha,base_se,base_g,base_f):
    import json
    repl,starts,gs,fs,inference,intervals,summaries,seeds=[],[],[],[],[],[],[],[]
    for r,g,f,it,ie in rows:
        basic={k:v for k,v in r.items() if k not in ("starts","entropy")}
        repl.append(basic)
        starts.extend(dict(L=r["L"],draw=r["draw"],**s) for s in r["starts"])
        seeds.append(dict(L=r["L"],draw=r["draw"],accepted=r["accepted"],entropy=json.dumps(r["entropy"]),
                          training_indices=json.dumps(it.tolist()),evaluation_indices=json.dumps(ie.tolist())))
        if r["accepted"]:
            rot=orthogonal_procrustes(g,base_g)[0]
            gs.append(dict(L=r["L"],draw=r["draw"],max_angle_deg=float(np.rad2deg(subspace_angles(g,base_g)).max()),
                           rotation_aligned_rms=float(np.sqrt(np.mean((g@rot-base_g)**2)))))
            fs.append(dict(L=r["L"],draw=r["draw"],rotation_aligned_rms=float(np.sqrt(np.mean((f@rot-base_f)**2))),
                           coefficient_rms=float(np.sqrt(np.mean((f@g.T-base_f@base_g.T)**2)))))
    df=pd.DataFrame(repl)
    for L,z in df.groupby("L"):
        a=z[z.accepted]
        assert len(a)==TARGET
        B=len(a)
        fail=len(z)-B
        delta=a.alpha-base_alpha
        t=delta/a.se
        tobs=base_alpha/base_se
        values={"centered_two_sided":np.abs(delta)>=abs(base_alpha),
                "studentized_two_sided":np.abs(t)>=abs(tobs),"centered_positive":delta>=base_alpha,
                "studentized_positive":t>=tobs}
        for method,flag in values.items():
            count=int(flag.sum())
            ci=binomtest(count,B).proportion_ci(method="exact")
            inference.append(dict(L=L,method=method,exceed_count=count,B=B,corrected_p=(1+count)/(B+1),
                             empirical_p=count/B,mc_exact_low=ci.low,mc_exact_high=ci.high,
                             pressure_p=(1+count+fail)/(B+fail+1),terminal_failures=fail))
        q=a.alpha.quantile([.025,.975]).to_numpy()
        tq=t.quantile([.025,.975]).to_numpy()
        for method,(lo,hi) in {"percentile":q,"basic":2*base_alpha-q[::-1],
                               "bootstrap_t":base_alpha-base_se*tq[::-1]}.items():
            intervals.append(dict(L=L,method=method,lo=lo,hi=hi,annualized_lo=12*lo,annualized_hi=12*hi))
        ss=[i for i in starts if i["L"]==L]
        summaries.append(dict(L=L,B=B,primary=L==12,mean=a.alpha.mean(),median=a.alpha.median(),sd=a.alpha.std(ddof=1),
                              base_alpha=base_alpha,base_se=base_se,failed_optimization_starts=sum(not x["accepted"] for x in ss),
                              optimized_sample_retries=int(sum(any(s["solver"]=="reference" for s in r["starts"]) for r,*_ in rows if r["L"]==L)),
                              terminal_failures=fail,supplementary_draws=len(z)-TARGET))
    df.to_parquet(out/"bootstrap_replications.parquet",index=False)
    for name,data in (("convergence_diagnostics",starts),("bootstrap_seed_manifest",seeds),("gamma_stability",gs),
                      ("factor_stability",fs),("bootstrap_pvalues",inference),("bootstrap_confidence_intervals",intervals),
                      ("bootstrap_summary",summaries)):
        pd.DataFrame(data).to_csv(out/f"{name}.csv",index=False)
    (out/"bootstrap_factor_realizations.md").write_text(
        "Each immutable checkpoints/L*/NNNNN.npz contains per-position unrestricted-in-value realized F under its own restricted Gamma G, "
        "training indices, evaluation indices and draw metadata. Evaluation factors are stored in the original 130-month order.",encoding="utf8")

def main(d):
    h=check_run(d)
    verify(h)
    out=d/"phase7_4"
    res=resource()
    assert res["available_ram_bytes"]>=3*1024**3 and res["free_disk_bytes"]>=5*1024**3
    if not (out/"resource_check.json").exists():
        save(out/"resource_check.json",res)
    y,f,g=frozen()
    train,ev=vector_data(samples())
    np.testing.assert_allclose(factor(g,*ev),f,rtol=1e-10,atol=1e-12)
    s=summary(y,f,"NM_B")[0][0]
    old=pd.read_csv(P72/"portfolio_alpha_B.csv").query("K==5 and lag==4 and term=='alpha'").iloc[0]
    np.testing.assert_allclose([s["alpha"],s["se"],s["p"],s["r2"]],[old.estimate,old.se,old.p,old.r2],atol=1e-12,rtol=1e-10)
    p=pd.read_csv(P73/"phase73_bootstrap_pilot.csv")
    audit=[]
    import json
    for ref in (p.iloc[0],p.iloc[1],p.iloc[2]):
        r,gp,fp,it,ie=run_draw(int(ref.block),int(ref.replication),train,ev,y,pilot=True)
        np.testing.assert_array_equal(it,json.loads(ref.training_index))
        np.testing.assert_array_equal(ie,json.loads(ref.evaluation_index))
        np.testing.assert_allclose(r["alpha"],ref.alpha,atol=1e-11,rtol=1e-9)
        for seed in SEEDS:
            Q,W,N=train[0][:,it],train[1][:,:,it],train[2][it]
            a=fit(Q,W,N,5,False,seed=seed)
            b=batch_fit(Q,W,N,seed)
            err=float(np.abs(coefficients(a)-coefficients(b)).max())
            assert err<=1e-8 and a["converged"]==b["converged"]
            audit.append(dict(L=int(ref.block),replication=int(ref.replication),seed=seed,
                              fitted_coeff_error=err,alpha_error=abs(r["alpha"]-ref.alpha),status="PASS"))
    pd.DataFrame(audit).to_csv(d/"validation/bootstrap_pilot_replay_checks.csv",index=False)
    (out/"bootstrap_design_audit.md").write_text(
        "# 正式设计\n\n三种块长分别训练 162 个月与配对评价 130 个月。两个序列分别抽样为独立性近似，循环边界是设计假设。"
        "每个位置保留来源月的完整 N、Q、W 和 Q 对应收益，同月重复不去重。生产组合收益、特征变换和标签资格冻结。"
        "三起点、数值门和识别保持；批量因子方程经试点逐起点同老求解器核验。三起点均失败时在同一数据上用原求解器重试，终局失败另列。"
        "HAC(4) 学生化分母只计第二阶段条件方差，属于补充推断。先前50次试点独立于正式种子。\n",encoding="utf8")
    print("Pilot parity passed; starting formal batches",flush=True)
    stage(out,train,ev,y)
    results(out,collect(out),s["alpha"],s["se"],g,f)
    verify(h)
    print("Formal inference complete",flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("run",type=Path)
    a=ap.parse_args()
    with threadpool_limits(limits=1):
        main(a.run.resolve())

