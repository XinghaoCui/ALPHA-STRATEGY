"""Independent research-only execution. The original Gate D remains FAIL."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

SOURCE = Path("C:/Users/Han/Projects/ALPHA-STRATEGY")
EVIDENCE = SOURCE / "results/independent_ipca_alpha/phase2_5_missing_data/final_return_eligibility_20261204"
OUT = Path("results/ipca_l18_phase3_conditional_20261204/run_001")
CODE = SOURCE / "research/ipca_alpha"
sys.path[:0] = [str(CODE), str(SOURCE)]
from estimate_panel_ipca import NAMES, estimate, preflight

AUTHORIZED = {
    "A": "bf198bdb246b8a612fb1955889f7f606e6b52f20f64954376ad2926da4c04302",
    "B": "78b02ad0a2247910c9b8d6d813a9e4b1025094aa1c341f67a252cfd4dbb6097a",
}
KEY = ["formation_date", "permno"]
LABELS = ["raw_stock_return", "excess_return", "label_available"]

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, default=str)

def verify():
    historical = json.loads((EVIDENCE/"candidate_panel_manifest.json").read_text(encoding="utf-8"))
    gate = json.loads((EVIDENCE/"final_quality_gate_summary.json").read_text(encoding="utf-8"))
    if gate["Gate_D"] != "FAIL":
        raise ValueError("Unexpected historical gate status")
    panels = {}
    for variant, target in (("A", 783228), ("B", 782971)):
        item = historical["candidates"][variant]
        path = Path(item["path"])
        stamp = digest(path)
        if stamp != AUTHORIZED[variant] or stamp != item["sha256"]:
            raise ValueError(f"Unauthorized hash on Panel {variant}: {stamp}")
        frame = pd.read_parquet(path).set_index(KEY, verify_integrity=True).sort_index()
        if len(frame) != 784100 or int(frame.label_available.sum()) != target:
            raise ValueError(f"Unexpected formation or label count in Panel {variant}")
        if not np.array_equal(frame.label_available.to_numpy(),
                              frame[["raw_stock_return","excess_return"]].notna().all(axis=1).to_numpy()):
            raise ValueError(f"Inconsistent availability in Panel {variant}")
        if not frame.loc[~frame.label_available, ["raw_stock_return","excess_return"]].isna().all().all():
            raise ValueError(f"Missing labels have populated returns in Panel {variant}")
        panels[variant] = (path, frame)
    a,b = (panels[v][1] for v in ("A","B"))
    if len(NAMES)!=19 or not a.index.equals(b.index) or not a.columns.equals(b.columns):
        raise ValueError("Frozen panel schemas or key sets differ")
    frozen = [c for c in a.columns if c not in LABELS]
    for col in frozen:
        pd.testing.assert_series_equal(a[col], b[col], check_exact=True)
    registered = pd.read_csv(EVIDENCE/"candidate_B_label_changes.csv", parse_dates=["formation_date"])
    expected = registered.set_index(KEY,verify_integrity=True).sort_index().index
    change = a[LABELS].ne(b[LABELS]) & ~(a[LABELS].isna() & b[LABELS].isna())
    if len(expected)!=257 or not a.index[change.any(axis=1)].equals(expected):
        raise ValueError("A/B differences do not equal the registered 257 keys")
    if not (a.loc[expected,"label_available"].all() and
            not b.loc[expected,"label_available"].any() and
            b.loc[expected,LABELS[:2]].isna().all().all()):
        raise ValueError("A/B label transition differs from authorization")
    print("PASS: authorized SHA256, both counts, all frozen columns and exactly 257 masked labels",flush=True)
    return {variant: {"path": str(path), "sha256":AUTHORIZED[variant],
                      "formation":len(frame), "labeled":int(frame.label_available.sum())}
            for variant, (path,frame) in panels.items()},len(frozen)

def main():
    started=time.perf_counter()
    panels,frozen_columns=verify()
    release=dict(conditional_research_release=True,research_only=True,
        user_accepts_residual_data_uncertainty=True,phase3_ready_under_conditional_release=True,
        gate_d_original_status="FAIL", panels=panels, frozen_columns_verified=frozen_columns,
        common_keys=784100, characteristics=NAMES[1:], masked_labels=257, original_missing=872,
        identification="audited-l18", seeds=[0,101,202], tol=1e-8, max_iter=2000,
        alpha_penalty=0, matrix=["A-K5","A-K6","B-K5","B-K6"],
        models=["restricted","unrestricted"],
        panel_b_previous_authorization=AUTHORIZED["B"][:-2]+"a7",
        limitations=["257 candidate labels lack complete raw-path certification",
                     "90507 has identified cross-window delisting attachment",
                     "2724 terminal candidates matched to events and clean paths without complete independent raw certification",
                     "Full delisting and parts of daily source coverage remain limited",
                     "RESTATED Compustat, historical adjusted prices and link vintages have source limitations"])
    read_only = [EVIDENCE/name for name in ("candidate_panel_manifest.json","candidate_B_label_changes.csv",
                   "final_quality_gate_summary.json","phase3_execution_config.json")]
    read_only += [CODE/"l18_core.py",CODE/"estimate_panel_ipca.py",Path(__file__)]
    release["source_fingerprints"] = {str(path):digest(path) for path in read_only}
    release["environment"] = {"python":sys.version,"executable":sys.executable,
        **{n:importlib.metadata.version(n) for n in ("numpy","pandas","pyarrow","ipca","numba","threadpoolctl")}}
    write_json(OUT/"phase3_conditional_config.json", release)
    summary, diagnostics = [], []
    for variant in ("A","B"):
        info=release["panels"][variant]
        _, labeled=preflight(Path(info["path"]),info["sha256"],5)
        for k in (5,6):
            tag=f"{variant}-K{k}"
            print(f"START {tag}",flush=True)
            fits,starts,moments=estimate(labeled,k,release["models"],release["seeds"],
                                        release["tol"],release["max_iter"])
            dest=OUT/tag
            dest.mkdir()
            np.savez_compressed(dest/"moments.npz",**moments)
            pd.DataFrame(starts).to_csv(dest/"convergence.csv",index=False)
            diagnostics.extend(dict(panel=variant,K=k,**row) for row in starts)
            for model,result in fits.items():
                np.savez_compressed(dest/f"fit_K{k}_{model}.npz",**result)
                summary.append(dict(panel=variant,K=k,model=model,n=len(labeled),
                    months=len(moments["dates"]),**{key:result[key] for key in
                      ("SSE","R2","W_alpha","converged","iterations","gap","seconds")}))
            print(f"DONE {tag}",flush=True)
    table=pd.DataFrame(summary)
    table.to_csv(OUT/"fit_summary.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/"convergence_all.csv",index=False)
    paired=table.pivot(index=["K","model"],columns="panel",values=["SSE","R2","W_alpha"])
    paired.columns=["_".join(c) for c in paired.columns]
    for name in ("SSE","R2","W_alpha"):
        paired[name+"_B_minus_A"]=paired[name+"_B"]-paired[name+"_A"]
    paired.to_csv(OUT/"panel_comparison.csv")
    release["elapsed_seconds"]=time.perf_counter()-started
    release["output_sha256"]={str(p.relative_to(OUT)):digest(p) for p in sorted(OUT.rglob("*"))
                             if p.is_file() and p.name!="run.log"}
    write_json(OUT/"reproducibility_manifest.json",release)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
