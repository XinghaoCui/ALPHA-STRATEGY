"""Rebuild PB and Reg T capital from frozen inputs with the production kernel."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from reproduce import D,T,sha,emit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("evidence-root","data-root","output"):
        p.add_argument(f"--{arg}",required=True,type=Path)
    p.add_argument("--shared-contract",type=Path)
    a=p.parse_args()
    evidence,data,out=a.evidence_root.resolve(),a.data_root.resolve(),a.output.resolve()
    assert not out.is_relative_to(data) and (not out.is_relative_to(evidence) or out.is_relative_to(D.parent))
    out.mkdir(parents=True,exist_ok=False)
    root=T/"src/authoritative"
    sys.path[:0]=[str(root),str(root/"results/fiveleg_improvement_20261201")]
    from p03_capital_ledger import build_ledger,CapitalConfig
    reg=json.loads((D/"09_Project_Manifest/BASELINE_INPUT_HASH_MANIFEST.json").read_text(encoding="utf8"))
    names={Path(i["relative_path"]).as_posix():i["sha256"] for i in reg["files"]}
    receipts={}
    ff_rel="CRSP/ff_factors_daily.parquet"
    assert sha(data/ff_rel)==names[ff_rel]
    ff=pd.read_parquet(data/ff_rel,columns=["date","rf"])
    rf=(1+ff.rf).groupby(ff.date.dt.to_period("M")).prod()-1
    share=json.loads(a.shared_contract.read_text(encoding="utf8")) if a.shared_contract else {}
    approved=[]
    for variant in ("pb","regt"):
        location=f"results/fiveleg_improvement_20261201/p03_{variant}"
        name=f"{location}/p03_ledger_monthly.csv"
        cfg_name=f"{location}/p03_config.json"
        for file in (name,cfg_name):
            h=sha(evidence/file)
            assert h==names[file]
            match=share.get(file)==h if share else None
            if share:
                assert match
            approved.append(dict(variant=variant,logical_path=file,sha256=h,aptree_sha256=share.get(file),matches=match))
        original=pd.read_csv(evidence/name,parse_dates=["formation_date"]).set_index("formation_date")
        cfg=CapitalConfig(**json.loads((evidence/cfg_name).read_text(encoding="utf8"))["capital_config"])
        fields=["ls_net","long_notional","short_notional","futures_notional"]
        now,metrics=build_ledger(original[fields],rf,cfg)
        now_numeric=now.select_dtypes(include=[np.number])
        old_numeric=original.select_dtypes(include=[np.number])
        extra=set(now_numeric)-set(old_numeric)
        assert extra<={"violation_spread_cost"}
        if "violation_spread_cost" in extra:
            assert now.violation_spread_cost.eq(0).all() and not original.margin_violation.any()
        compare=list(old_numeric.columns)
        np.testing.assert_allclose(now[compare],original[compare],atol=1e-10,rtol=0)
        metrics["max_numerical_difference"]=float((now[compare]-original[compare]).abs().max().max())
        receipts[variant]=metrics
    pd.DataFrame(approved).to_csv(out/"SHARED_P03_SOURCE_MANIFEST.csv",index=False)
    emit(out/"capital_kernels_receipt.json",dict(source="frozen realized exposures and trading PnL",
        signals_regenerated=False,contracts=receipts))
    print(receipts,flush=True)

if __name__=="__main__":
    main()

