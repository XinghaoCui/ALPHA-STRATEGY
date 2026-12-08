"""Sequential production hierarchy for fully checkpointed Canonical L10."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from numba import njit

from canonical_nodes import CACHE, GROUP_INDEX, SCHEMAS, LOCAL, CANONICAL
from canonical_hierarchy import estimate_hierarchy, PRETEST
import canonical_hierarchy
from canonical_real_validation import OUT
from pilot import moments

@njit
def fit_kkt(cov,mu,penalty):
    w=np.zeros(len(mu))
    gradient=-mu.copy()
    for _ in range(5000):
        for j in range(len(mu)):
            partial=w[j]*cov[j,j]-gradient[j]
            candidate=np.sign(partial)*max(abs(partial)-penalty,0)/cov[j,j]
            change=candidate-w[j]
            if change!=0:
                w[j]=candidate
                gradient+=cov[:,j]*change
        true_gradient=cov@w-mu
        error=0.
        for j in range(len(mu)):
            if w[j]!=0:
                viol=abs(true_gradient[j]+penalty*np.sign(w[j]))
            else:
                viol=max(abs(true_gradient[j])-penalty,0)
            error=max(error,viol)
        if error<1e-10:
            return w,error
    return w,np.inf

def compiled_prune(train,validation,k,grid=((.001,0.),(.003,.25))):
    best=None
    for ridge,shift in grid:
        mu,target,cov=moments(train,ridge,shift)
        for penalty in np.linspace(.02,.95,26)*max(abs(target)):
            w,error=fit_kkt(np.ascontiguousarray(cov),target,penalty)
            n=int(np.count_nonzero(w))
            if not np.isfinite(error) or not n:
                continue
            y=validation@w
            vol=y.std(ddof=1)
            if not vol:
                continue
            sharpe=float(y.mean()/vol)
            order=abs(n-k),-sharpe,error
            if best is None or order<best[0]:
                best=order,w,mu,ridge,shift,penalty,n
    if best is None:
        raise ValueError("No converged identified SDF candidate")
    order,w,mu,ridge,shift,penalty,n=best
    sdf=1-(train-mu)@w
    assert abs(sdf.mean()-1)<1e-12
    return w,dict(target=k, selected=n, validation_sharpe=-order[1], kkt=order[2],
                  ridge=ridge, shift=shift, penalty=penalty, training_sdf_mean=float(sdf.mean()),
                  covariance_rank=int(np.linalg.matrix_rank(np.cov(train,rowvar=False))))

def read_cache():
    files=[CACHE/f"{month}.npz" for month in PRETEST]
    if not all(p.is_file() for p in files):
        raise ValueError("Incomplete pre-test node cache")
    matrix_file=CACHE/"pretest_cube.npy"
    if not matrix_file.exists():
        tmp=matrix_file.with_suffix(".tmp")
        with np.load(files[0],allow_pickle=False) as first:
            shape=first["matrix"].shape
        cube=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.float64,shape=(len(files),*shape))
        for j,file in enumerate(files):
            with np.load(file,allow_pickle=False) as saved:
                if str(saved["month"])!=str(PRETEST[j]):
                    raise ValueError("Node checkpoint calendar mismatch")
                cube[j]=saved["matrix"]
        cube.flush()
        del cube
        tmp.replace(matrix_file)
    return np.load(matrix_file,mmap_mode="r",allow_pickle=False)

def fit_stage():
    started=time.perf_counter()
    cube=read_cache()
    coverage=[]
    for i,idx in enumerate(GROUP_INDEX):
        slice_=cube[:,idx,:]
        eligible=canonical_hierarchy.eligible(slice_[:,:,3],slice_[:,:,0],slice_[:,:,1])
        coverage.append(dict(cross_section=f"XS{i+1:02d}",feature_2=CANONICAL[SCHEMAS[i][1]],
                             feature_3=CANONICAL[SCHEMAS[i][2]],eligible=int(eligible.sum())))
    screened=pd.DataFrame(coverage)
    screened.to_csv(OUT/"CANONICAL_PRETEST_SCREEN.csv",index=False)
    failed=screened.loc[screened.eligible.lt(2)]
    if len(failed):
        raise ValueError("Insufficient production nodes: "+failed.to_json(orient="records"))
    canonical_hierarchy.pruning=compiled_prune
    for spec,col in [("B",3),("C_minus30",5),("C_minus100",4),("C_zero",6),("C_plus100",7)]:
        file=OUT/f"HIERARCHY_{spec}.json"
        if file.exists():
            continue
        def subspaces():
            for i,idx in enumerate(GROUP_INDEX):
                cohort=cube[:,idx,:]
                print(spec,"XS",i+1,"screening and pruning",flush=True)
                yield dict(index=PRETEST,features=[CANONICAL[f] for f in SCHEMAS[i]],
                           paths=LOCAL,counts=cohort[:,:,0],missing=cohort[:,:,1],values=cohort[:,:,col])
        models,first=estimate_hierarchy(subspaces())
        data=dict(specification=spec,models=models,first_stage=first,
                  elapsed_seconds=time.perf_counter()-started)
        file.write_text(json.dumps(data,indent=2),encoding="utf-8")
        print("COMPLETE",spec,flush=True)

def check():
    from daily_production_pilot import pruning
    rng=np.random.default_rng(5)
    matrix=rng.normal(.006,.035,(90,14))
    args=matrix[:60],matrix[60:],5
    a,d=pruning(*args)
    b,e=compiled_prune(*args)
    np.testing.assert_allclose(a,b,atol=1e-8)
    assert d["selected"]==e["selected"] and e["kkt"]<1e-10
    print("PASS: compiled pruning matches audited coordinate descent")

if __name__=="__main__":
    import sys
    if "--fit" in sys.argv:
        fit_stage()
    else:
        check()

