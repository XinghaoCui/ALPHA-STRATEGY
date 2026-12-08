"""Pre-test diagnostic at the next pre-reported coverage frontier point."""
import json
import time

import numpy as np
import pandas as pd

import historical_triplet as h
import historical_triplet_review as review

def main():
    original=h.OUT
    alt=original/"sensitivity_weight_2pct"
    alt.mkdir(exist_ok=False)
    with np.load(original/"TRAIN_VALIDATION_NODE_MATRICES.npz",allow_pickle=False) as m:
        values=m["values"]
        paths=m["paths"]
        months=m["months"]
        columns=list(m["columns"])
    h.OUT=alt
    h.CONFIG["provisional_candidate_gates"]["max_unresolved_weight"]=.02
    start=time.perf_counter()
    result=h.estimate(values)
    result.update(seconds=time.perf_counter()-start,policy="2% training/validation diagnostic only")
    (alt/"SENSITIVITY_SUMMARY.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    weights=pd.read_csv(alt/"DIAGNOSTIC_WEIGHTS.csv")
    metrics=[]
    f={}
    for spec,w in weights.groupby("spec"):
        idx=pd.Index(paths).get_indexer(w.path)
        x=values[:,idx,columns.index(spec)]
        omega=w.weight.to_numpy()
        y=x@omega
        m=1-(x-x[:240].mean(0))@omega
        assert abs(m[:240].mean()-1)<1e-12
        f[spec]=y
        metrics.extend(dict(spec=spec,month=month,partition="training" if i<240 else "validation",
                            factor=float(y[i]),sdf=float(m[i]))
                       for i,month in enumerate(months))
    pd.DataFrame(metrics).to_csv(alt/"PRETEST_DIAGNOSTIC_FACTOR.csv",index=False)
    if "B" in f:
        rows=[]
        baseline=f["B"][240:]
        for spec,y in f.items():
            y=y[240:]
            rows.append(dict(spec=spec,annual_mean=float(12*y.mean()),
                annual_vol=float(np.sqrt(12)*y.std(ddof=1)),
                correlation_to_B=float(np.corrcoef(y,baseline)[0,1]),
                annual_tracking_error_to_B=float(np.sqrt(12)*(y-baseline).std(ddof=1))))
        pd.DataFrame(rows).to_csv(alt/"VALIDATION_FACTOR_COMPARISON.csv",index=False)
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
