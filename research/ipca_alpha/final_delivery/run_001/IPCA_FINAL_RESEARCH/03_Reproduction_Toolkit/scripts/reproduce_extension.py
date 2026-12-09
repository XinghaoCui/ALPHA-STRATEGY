"""Recreate the separately registered 131-month Phase 8 extension."""
import argparse
import json
import os
from pathlib import Path
import sys
from reproduce import D,T,SOURCE,emit,env,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for item in ("output","data-root","evidence-root","bootstrap-root"):
        p.add_argument(f"--{item}",type=Path,required=True)
    p.add_argument("--cold-run",type=Path)
    a=p.parse_args()
    env()
    out=a.output.resolve()
    assert not out.is_relative_to(a.data_root.resolve()) and (
        not out.is_relative_to(a.evidence_root.resolve()) or out.is_relative_to(D.parent))
    br=a.bootstrap_root.resolve(strict=True)
    assert json.loads((br/"receipt.json").read_text(encoding="utf8"))["actual_gamma_refits"]==6000
    out.mkdir(parents=True,exist_ok=False)
    os.environ["IPCA_STAGE_OUTPUT"]=str(out)
    os.environ["IPCA_DATA_ROOT"]=str(a.data_root.resolve())
    os.environ["IPCA_EVIDENCE_ROOT"]=str(a.evidence_root.resolve())
    os.environ["IPCA_REFIT_BOOTSTRAP"]=str(br)
    os.environ["MPLCONFIGDIR"]=str(out/"mpl")
    if a.cold_run is not None:
        assert a.cold_run.resolve() == br.parent
        os.environ["IPCA_CLEAN_NATURAL"]=str(a.cold_run.resolve())
    sys.path[:0]=[str(SOURCE),str(T/"src/authoritative")]
    from threadpoolctl import threadpool_limits
    from december import main as build
    from december_inference import main as infer
    with threadpool_limits(limits=1):
        build()
        infer()
    emit(out/"receipt.json",dict(bootstrap_refit_receipt=sha(br/"receipt.json"),new_131_month_draws=6000,
                                 original_seed_rule=True))
if __name__=="__main__":
    main()

