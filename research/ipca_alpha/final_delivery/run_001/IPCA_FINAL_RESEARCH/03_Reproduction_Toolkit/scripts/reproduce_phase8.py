"""Isolated Phase 8 replay on configured authorized evidence."""
import argparse
import os
from pathlib import Path
import sys
from reproduce import D,SOURCE,env,sha,emit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence-root",type=Path,required=True)
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--rebuilt-run",type=Path)
    p.add_argument("--rebuilt-features",type=Path)
    p.add_argument("--rebuilt-labels",type=Path)
    a=p.parse_args()
    env()
    ev,data,out=a.evidence_root.resolve(),a.data_root.resolve(),a.output.resolve()
    assert not out.is_relative_to(data) and (not out.is_relative_to(ev) or out.is_relative_to(D.parent))
    out.mkdir(parents=True,exist_ok=False)
    os.environ["IPCA_EVIDENCE_ROOT"]=str(ev)
    os.environ["IPCA_DATA_ROOT"]=str(data)
    os.environ["IPCA_STAGE_OUTPUT"]=str(out)
    os.environ["MPLCONFIGDIR"]=str(out/"mpl")
    sys.path.insert(0,str(SOURCE))
    from threadpoolctl import threadpool_limits
    if a.rebuilt_run is not None:
        import common
        import numpy as np
        import pandas as pd
        import json
        assert a.rebuilt_features and a.rebuilt_labels
        assert (a.rebuilt_run/"execution_receipt.json").is_file(), "Incomplete R3 run"
        stamp=json.loads((a.rebuilt_run/"execution_receipt.json").read_text(encoding="utf8"))["verified"]
        g=np.load(a.rebuilt_run/"reestimated_natural_K5.npz",allow_pickle=False)["G"]
        f=np.load(a.rebuilt_run/"realized_K5.npy",allow_pickle=False)
        y=common.ledger().loc[common.MONTHS].excess_total.to_numpy()
        table=[]
        spec=common.load(common.P72/"ipca_model_specification.json")
        inst=spec["instruments"]
        for year in range(2001,2026):
            features=a.rebuilt_features/f"{year}.parquet"
            labels=a.rebuilt_labels/str(year)/"natural_month_label_audit.parquet"
            assert sha(features)==stamp[f"rebuilt_features/{year}"]
            assert sha(labels)==stamp[f"replayed_labels/{year}"]
            ff=pd.read_parquet(features,columns=["formation_date","permno",*inst])
            ll=pd.read_parquet(labels,columns=["formation_date","permno","natural_excess","return_month_end"]).dropna(
                subset="natural_excess")
            table.append(ll.merge(ff,on=["formation_date","permno"],validate="one_to_one"))
        panel=pd.concat(table,ignore_index=True)
        bundle={m:(v[inst].to_numpy(float),v.natural_excess.to_numpy(float),v.permno.to_numpy(int))
                for m,v in panel.groupby(panel.return_month_end.dt.to_period("M"),sort=True)}
        common.frozen=lambda:(y,f,g)
        common.samples=lambda:bundle
        os.environ["IPCA_REBUILT_ANALYSIS"]="1"
    from exclusion import main as run_exclusion
    from crossfit import main as run_crossfit
    with threadpool_limits(limits=1):
        run_exclusion()
        run_crossfit("bootstrap")
    emit(out/"receipt.json",dict(scope="frozen same-version natural-month and P03 authorized inputs",
        cf2_fit_recomputed=True,rebuilt_input_run=str(a.rebuilt_run) if a.rebuilt_run else None,source={k:sha(SOURCE/k) for k in ("exclusion.py","crossfit.py","common.py")}))
if __name__=="__main__":
    main()

