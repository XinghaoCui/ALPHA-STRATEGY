"""Post-fit read-only-panel verification and descriptive comparison on B keys."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_phase3 import EVIDENCE, OUT, NAMES, digest, preflight, write_json

def main():
    manifest=json.loads((OUT/"reproducibility_manifest.json").read_text(encoding="utf-8"))
    for path, expected in manifest["source_fingerprints"].items():
        if digest(Path(path))!=expected:
            raise ValueError(f"Changed source: {path}")
    for path, expected in manifest["output_sha256"].items():
        if digest(OUT/path)!=expected:
            raise ValueError(f"Changed result: {path}")
    registry_path=EVIDENCE/"final_return_eligibility_registry.parquet"
    terminal=pd.read_parquet(registry_path,columns=["pending_terminal_policy_review",
                                                    "candidate_A_label_available","candidate_B_label_available"])
    matched=terminal.loc[terminal.pending_terminal_policy_review]
    if len(matched)!=2724 or not matched[["candidate_A_label_available",
                                         "candidate_B_label_available"]].all().all():
        raise ValueError("Retained terminal cohort does not match directive")
    panel=manifest["panels"]["B"]
    _,common=preflight(Path(panel["path"]),panel["sha256"],5)
    dates,ix=np.unique(common.formation_date.to_numpy(),return_inverse=True)
    y=common.excess_return.to_numpy()
    x=common[NAMES].to_numpy()
    yy=float(y@y)
    rows=[]
    for panel in ("A","B"):
        for k in (5,6):
            dest=OUT/f"{panel}-K{k}"
            with np.load(dest/"moments.npz",allow_pickle=False) as m:
                np.testing.assert_array_equal(dates,m["dates"])
            for model in ("restricted","unrestricted"):
                with np.load(dest/f"fit_K{k}_{model}.npz",allow_pickle=False) as fit:
                    g,f=fit["G"],fit["F"]
                    beta=g[:,:k]@f
                    if model=="unrestricted":
                        beta+=g[:,k,None]
                    sse=float(np.square(y-np.einsum("ij,ij->i",x,beta.T[ix])).sum())
                    if panel=="B":
                        np.testing.assert_allclose(sse,float(fit["SSE"]),atol=1e-8,rtol=1e-10)
                    rows.append(dict(panel=panel,K=k,model=model,B_common_n=len(y),
                                     SSE_on_B_keys=sse,R2_on_B_keys=1-sse/yy))
    result=OUT/"common_sample_comparison.csv"
    pd.DataFrame(rows).to_csv(result,index=False)
    write_json(OUT/"postfit_verification.json",dict(
        retained_terminal_candidates=len(matched),terminal_registry_sha256=digest(registry_path),
        source_and_output_hashes_verified=True,common_comparison_sha256=digest(result),
        verification_script_sha256=digest(Path(__file__))))
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
