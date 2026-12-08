"""Small synthetic engineering pilot. No P03 inputs or empirical conclusions."""
import ctypes
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from baseline import blocks, euler, regression

FEATURES = ("LME","OP","Investment")

def membership(features, path):
    mask = np.ones(len(features),dtype=bool)
    for column, high in path:
        values = features[:,column]
        eligible = mask & np.isfinite(values)
        cutoff = np.median(values[eligible]) if eligible.any() else np.nan
        mask = eligible & ((values > cutoff) if high else (values <= cutoff))
    return mask

def portfolio(mask, cap, realized):
    weights = np.where(mask, cap, 0.)
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Invalid node weights")
    weights /= weights.sum()
    if not np.isfinite(realized[weights>0]).all():
        raise ValueError("Unresolved held return")
    return weights[mask] @ realized[mask]

def moments(train, ridge, shift):
    mu = train.mean(axis=0)
    robust = mu + shift*mu.mean()
    cov = np.cov(train,rowvar=False)+ridge*np.eye(train.shape[1])
    return mu, robust, cov

def solve(cov, mu, penalty):
    weights = np.zeros(len(mu))
    for _ in range(5000):
        for j in range(len(mu)):
            partial = mu[j]-cov[j]@weights+cov[j,j]*weights[j]
            weights[j] = np.sign(partial)*max(abs(partial)-penalty,0)/cov[j,j]
        gradient = cov@weights-mu
        active = weights!=0
        violation = np.where(active, abs(gradient+penalty*np.sign(weights)),
                             np.maximum(abs(gradient)-penalty,0))
        if max(violation)<1e-10:
            return weights,float(max(violation))
    raise RuntimeError("KKT tolerance not met")

def fit(train, validation):
    trials=[]
    for ridge,shift in itertools.product((.001,.003),(0.,.25)):
        mu, target, cov = moments(train,ridge,shift)
        for penalty in np.geomspace(abs(target).max()*.02,abs(target).max()*.9,18):
            weights,error=solve(cov,target,penalty)
            factor=validation@weights
            count=np.count_nonzero(weights)
            sharpe=float(factor.mean()/factor.std(ddof=1)) if count else None
            trials.append(dict(ridge=ridge,shift=shift,penalty=float(penalty),
                               count=int(count),validation_sharpe=sharpe,kkt=error))
            if count:
                yield (abs(count-10),-sharpe,len(trials)),mu,weights,trials

def main():
    started=time.perf_counter()
    out=Path("results/aptree_alpha_20261204/phase_01_04/run_001")
    rng=np.random.default_rng(20261204)
    months=pd.period_range("1985-01","2015-12",freq="M")
    features=rng.normal(size=(len(months),128,3))
    cap=np.exp(features[:,:,0])
    returns=.004+.006*features[:,:,1]+rng.normal(0,.04,cap.shape)
    paths=[()] + [tuple(zip(columns,sides)) for depth in (1,2,3)
                  for columns in itertools.permutations(range(3),depth)
                  for sides in itertools.product((False,True),repeat=depth)]
    matrices=[]
    for path in paths:
        r=[portfolio(membership(z,path),w,y)-.002 for z,w,y in zip(features,cap,returns)]
        matrices.append(np.asarray(r)/np.sqrt(2**len(path)))
    matrix=np.column_stack(matrices)
    unique=np.unique(matrix[:240].T,axis=0,return_index=True)[1]
    unique.sort()
    matrix=matrix[:,unique]
    paths=[paths[i] for i in unique]
    candidates=list(fit(matrix[:240],matrix[240:360]))
    key,mu,w,trials=min(candidates,key=lambda item:item[0])
    f=matrix@w
    sdf=1-(matrix-mu)@w
    assert abs(sdf[:240].mean()-1)<1e-12
    assert np.allclose(f,matrix@w)
    future=matrix.copy()
    future[360:]+=100
    future_fit=min(fit(future[:240],future[240:360]),key=lambda x:x[0])
    assert future_fit[0][2] == key[2]
    np.testing.assert_allclose(w,future_fit[2],rtol=1e-12,atol=1e-12)
    post=features.copy()
    post[-1]+=10
    assert np.array_equal(membership(features[0],paths[-1]),membership(post[0],paths[-1]))
    for month in range(2):
        for path in paths[1:]:
            parent=membership(features[month],path[:-1])
            left=membership(features[month],path[:-1]+((path[-1][0],False),))
            right=membership(features[month],path[:-1]+((path[-1][0],True),))
            assert not (left&right).any() and np.array_equal(left|right,parent)
    assert abs(portfolio(np.array([True,True]),np.array([1.,3.]),np.array([-.5,.1]))+.05)<1e-14
    try:
        portfolio(np.array([True]),np.array([1.]),np.array([np.nan]))
    except ValueError:
        pass
    else:
        raise AssertionError("Missing constituent return went undetected")
    fit_period=slice(0,360)
    regression_x=f[fit_period,None]
    for alpha in (0.,.003):
        y=alpha+.8*f[fit_period]
        model=regression(y,regression_x)
        assert np.allclose(model["coef"],[alpha,.8],atol=1e-12)
        assert abs((sdf[fit_period]*y).mean()-
                   (sdf[fit_period].mean()*alpha+.8*(sdf[fit_period]*f[fit_period]).mean()))<1e-12
    assert blocks(131).shape==(2000,131)
    ids=[str(path) for path in paths]
    meta=pd.DataFrame(dict(node=ids,depth=list(map(len,paths))))
    meta.to_parquet(out/"candidate_node_metadata.parquet",index=False)
    pd.DataFrame(matrix,index=months.astype(str),columns=ids).to_parquet(out/"candidate_node_returns.parquet")
    chosen=meta.loc[w!=0].assign(raw_weight=w[w!=0],train_mean=mu[w!=0])
    chosen[["node","depth"]].to_csv(out/"selected_nodes.csv",index=False)
    chosen.to_csv(out/"selected_weights.csv",index=False)
    pd.DataFrame(dict(month=months,mve=f)).to_csv(out/"ap_mve_monthly.csv",index=False)
    pd.DataFrame(dict(month=months,sdf=sdf)).to_csv(out/"ap_sdf_monthly.csv",index=False)
    pd.DataFrame(trials).to_csv(out/"trial_registry.csv",index=False)
    diagnostic=euler(sdf[360:],f[360:])
    pd.DataFrame([dict(sample="synthetic_2015",asset="pilot_mve",pricing_error=diagnostic["coef"][0],
                       hac_se=diagnostic["se"][0])]).to_csv(out/"sdf_pricing_errors.csv",index=False)
    config=dict(synthetic=True,features=FEATURES,months=len(months),stocks=128,
                depth_limit=3,candidates=len(paths),selected=int(np.count_nonzero(w)),
                train_sdf_mean=float(sdf[:240].mean()),max_kkt=max(t["kkt"] for t in trials),
                selected_trial=trials[key[2]-1])
    config["config_sha256"]=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    config["elapsed_seconds"]=time.perf_counter()-started
    counters=(ctypes.c_size_t*9)()
    counters[0]=ctypes.sizeof(counters)
    get_handle=ctypes.windll.kernel32.GetCurrentProcess
    get_handle.restype=ctypes.c_void_p
    handle=ctypes.c_void_p(get_handle())
    if ctypes.windll.psapi.GetProcessMemoryInfo(handle,ctypes.byref(counters),ctypes.sizeof(counters)):
        config["peak_working_set_bytes"]=counters[1]
    (out/"model_config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    print(json.dumps(config,indent=2))

if __name__=="__main__":
    main()



