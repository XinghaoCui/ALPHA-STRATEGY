"""Hierarchical pruning inputs and stable model identities for Canonical L10."""
from ast import literal_eval
import hashlib
import json

import numpy as np
import pandas as pd

from daily_production_pilot import pruning

PRETEST=pd.period_range("1985-01","2014-12",freq="M")
TEST=pd.period_range("2015-02","2025-12",freq="M")

def node_identity(features,path):
    path=literal_eval(path) if isinstance(path,str) else path
    return tuple((features[int(axis)],bool(side)) for axis,side in path)

def eligible(values,counts,missing):
    """Training and validation screen. Test columns never enter selection."""
    if not (values.shape==counts.shape==missing.shape):
        raise ValueError("Return/coverage shape mismatch")
    return np.isfinite(values).all(0)&(counts>=20).all(0)&(
        np.isfinite(missing)&(missing>=0)&(missing<=.02)).all(0)

def estimate_hierarchy(sources, expected_index=PRETEST, split=240, first_target=10, targets=(10,40)):
    """Yield one subspace at a time; carry only chosen node data to global stage."""
    pooled={}
    diagnostics=[]
    if not 1<split<len(expected_index)-1:
        raise ValueError("Invalid selection boundary")
    for source in sources:
        if not source["index"].equals(expected_index):
            raise ValueError("Unexpected pre-test calendar or test data in selection")
        names=[node_identity(source["features"],p) for p in source["paths"]]
        values=np.asarray(source["values"])
        valid=np.flatnonzero(eligible(values,source["counts"],source["missing"]))
        if len(valid)<2:
            raise ValueError(f"Insufficient admissible nodes in {source['features']}")
        w,stats=pruning(values[:split,valid],values[split:,valid],first_target)
        diagnostics.append(dict(features=list(source["features"]),admissible=len(valid),**stats))
        for j in valid[w!=0]:
            label=names[j]
            column=values[:,j].copy()
            if label in pooled and not np.array_equal(column,pooled[label]):
                raise ValueError(f"Conflicting exact semantic path {label}")
            pooled[label]=column
    labels=list(pooled)
    if len(labels)<2:
        raise ValueError("No meaningful global candidate pool")
    matrix=np.column_stack([pooled[label] for label in labels])
    models={}
    for target in targets:
        omega,diag=pruning(matrix[:split],matrix[split:],target)
        selected=omega!=0
        models[str(target)]=dict(paths=[labels[j] for j in np.flatnonzero(selected)],
            weights=omega[selected].tolist(),means=matrix[:split,selected].mean(0).tolist(),
            target=target,global_pool=len(labels),diagnostics=diag)
    return models,diagnostics

def score(model, node_matrix):
    """Apply immutable selected nodes. A missing component propagates."""
    if node_matrix.shape[1]!=len(model["paths"]):
        raise ValueError("Test scoring requires the frozen path order")
    w=np.asarray(model["weights"],float)
    mu=np.asarray(model["means"],float)
    return node_matrix@w,1-(node_matrix-mu)@w

def check():
    rng=np.random.default_rng(10)
    index=pd.period_range("1985-01",periods=72,freq="M")
    sources=[]
    root=rng.normal(.03,.02,len(index))
    size=rng.normal(.02,.03,len(index))
    for names in (("LME","OP","Investment"),("LME","BEME","r12_2")):
        array=np.column_stack([root,size,rng.normal(.02,.03,(len(index),3))])
        counts=np.full_like(array,40)
        missing=np.zeros_like(array)
        missing[-1,-1]=.021
        sources.append(dict(index=index,features=names,paths=[(),((0,True),),((1,False),),
                       ((2,False),),((2,True),)],values=array,counts=counts,missing=missing))
    a,d=estimate_hierarchy(sources,index,48,3,(3,5))
    assert all(row["admissible"]==4 and row["kkt"]<1e-10 for row in d)
    assert len(a)==2
    for model in a.values():
        fitted,sdf=score(model,np.array([model["means"]]))
        assert abs(sdf[0]-1)<1e-12 and np.isfinite(fitted[0])
    try:
        wrong=dict(sources[0],index=index+1)
        estimate_hierarchy([wrong],index,48,3,(3,5))
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong selection calendar passed")
    print("PASS: hierarchy, inclusive pre-test coverage screen, path pooling, KKT, SDF and calendar guard")

if __name__=="__main__":
    check()

