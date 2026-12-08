"""Post-freeze conditioning, active set and output fingerprints."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from canonical_real_validation import OUT, CANONICAL
from canonical_nodes import CACHE, LOOKUP, GROUP_INDEX
from canonical_hierarchy import eligible

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def main():
    freeze=json.loads((OUT/"BENCHMARK_FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    cube=np.load(CACHE/"pretest_cube.npy",mmap_mode="r",allow_pickle=False)
    cols={"B":3,"C_minus30":5,"C_minus100":4,"C_zero":6,"C_plus100":7}
    checks=[]
    for spec,col in cols.items():
        first=json.loads((OUT/f"HIERARCHY_{spec}.json").read_text(encoding="utf-8"))["first_stage"]
        for i,row in enumerate(first):
            nodes=cube[:,GROUP_INDEX[i],:]
            good=eligible(nodes[:,:,col],nodes[:,:,0],nodes[:,:,1])
            v=nodes[:240,good,col]
            d=np.linalg.eigvalsh(np.cov(v,rowvar=False))
            ridge=row["ridge"]
            checks.append(dict(scope="first_stage",spec=spec,id=i+1,candidates=len(d),rank=row["covariance_rank"],
                           ridge=ridge,condition_regularized=(d[-1]+ridge)/(d[0]+ridge),
                           selected=row["selected"],kkt=row["kkt"]))
    for name,model in freeze["models"].items():
        spec=name.split("_",1)[1]
        keys=[tuple((CANONICAL.index(c),side) for c,side in p) for p in model["paths"]]
        v=cube[:240,[LOOKUP[key] for key in keys],cols[spec]]
        np.testing.assert_allclose(v.mean(0),model["means"],atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose((1-(v-model["means"])@model["weights"]).mean(),1,atol=1e-12)
        d=np.linalg.eigvalsh(np.cov(v,rowvar=False))
        diag=model["diagnostics"]
        ridge=diag["ridge"]
        checks.append(dict(scope="selected_global",spec=spec,id=name,candidates=len(d),
                           rank=np.linalg.matrix_rank(np.cov(v,rowvar=False)),ridge=ridge,
                           condition_regularized=(d[-1]+ridge)/(d[0]+ridge),selected=len(d),kkt=diag["kkt"]))
    out=pd.DataFrame(checks)
    out.to_csv(OUT/"BENCHMARK_CONDITIONING.csv",index=False)
    fits=pd.read_csv(OUT/"FORMAL_ALPHA.csv")
    core=fits.query("benchmark in ['AP10_B','AP40_B'] and lag==4")
    print(core[["benchmark","capital","model","alpha_annual","nw_se_annual","t","p_one_sided_positive",
                "p_two_sided","ci95_annual_low","ci95_annual_high","r_squared"]].to_string(index=False))
    for (capital,model),g in fits.query("lag==4").groupby(["capital","model"]):
        print(capital,model,"range",g.alpha_annual.min(),g.alpha_annual.max(),
                  "max p",g.p_one_sided_positive.max(),"min lower endpoint",g.ci95_annual_low.min())
    print("all p max",fits.p_one_sided_positive.max(),"largest regularized condition",out.condition_regularized.max())
    files=["CROSS_SECTION_MANIFEST.json","BENCHMARK_FREEZE_MANIFEST.json","FROZEN_AP_TEST_SERIES.csv",
           "INDEPENDENT_FORMAL_CHECK.json","FORMAL_ALPHA.csv","TEST_COVERAGE_SUMMARY.csv","BENCHMARK_CONDITIONING.csv"]
    (OUT/"REPRODUCIBILITY_HASHES.json").write_text(json.dumps({f:sha(OUT/f) for f in files},indent=2),
                                                  encoding="utf-8")

if __name__=="__main__":
    main()
