"""Read-only diagnostics of a completed, pre-test triplet candidate study."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT=Path("results/aptree_alpha_20261204/phase_04_09_priority/run_001")

def main():
    with np.load(OUT/"TRAIN_VALIDATION_NODE_MATRICES.npz",allow_pickle=False) as raw:
        values=raw["values"]
        paths=raw["paths"]
        months=raw["months"]
        fields=list(raw["columns"])
    assert list(months)==pd.period_range("1985-01","2014-12",freq="M").astype(str).tolist()
    cap_eligible=(values[:,:,0]>=20).all(0)
    finite=np.isfinite(values[:,:,1]).all(0)
    missing=values[:,:,1].max(0)
    table=[]
    for t in (0,.001,.005,.01,.02,.05,.10,1.):
        acceptable=cap_eligible&finite&(missing<=t)
        table.append(dict(weight_limit=t,monthly_floor=20,n=int(acceptable.sum()),
                          depth_four=int(sum(acceptable & np.array([x.count("True")+x.count("False")==4 for x in paths])))))
    pd.DataFrame(table).to_csv(OUT/"COVERAGE_SENSITIVITY_FRONTIER.csv",index=False)
    fit_path=OUT/"DIAGNOSTIC_WEIGHTS.csv"
    factors=[]
    if fit_path.exists() and fit_path.stat().st_size>2:
        weights=pd.read_csv(fit_path)
        for spec, group in weights.groupby("spec"):
            indices=pd.Index(paths).get_indexer(group.path)
            assert (indices>=0).all()
            w=group.weight.to_numpy()
            returns=values[:,indices,fields.index(spec)]
            assert np.isfinite(returns).all()
            mu=returns[:240].mean(0)
            f=returns@w
            m=1-(returns-mu)@w
            np.testing.assert_allclose(m[:240].mean(),1,atol=1e-12)
            factors.extend(dict(spec=spec,month=month,sample="train" if i<240 else "validation",
                                diagnostic_factor=float(f[i]),diagnostic_sdf=float(m[i]))
                           for i,month in enumerate(months))
    pd.DataFrame(factors,columns=["spec","month","sample","diagnostic_factor","diagnostic_sdf"]).to_csv(
        OUT/"PRETEST_DIAGNOSTIC_FACTOR.csv",index=False)
    result=json.loads((OUT/"STUDY_SUMMARY.json").read_text(encoding="utf-8"))
    assert result["months"]==360
    print("Coverage frontier and pre-test factor diagnostics verified")
    print(pd.DataFrame(table).to_string(index=False))

if __name__=="__main__":
    main()
