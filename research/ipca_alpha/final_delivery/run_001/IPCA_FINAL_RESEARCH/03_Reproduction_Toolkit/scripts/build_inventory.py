"""Build the Phase 9 source inventory and copy verified baseline evidence."""
from pathlib import Path
import ast, csv, hashlib, json, shutil, subprocess
import pandas as pd

D=Path(__file__).resolve().parents[2]
R=Path.cwd()
I=R/"results/independent_ipca_alpha"
A=I/"final_reproducibility_archive_20261209"
P8=I/"phase8_20261209/run_001"
P72=R/"results/portfolio_alpha_phase7_2_20261208/run_003"
T=D/"03_Reproduction_Toolkit"
AUD=D/"06_Code_Audit"
MAN=D/"09_Project_Manifest"
F=D/"05_Final_Results"
DATA=Path(r"E:\Alpha lab data\Data\Data")
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def save(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf8")

def main():
    p8manifest=json.loads((P8/"PHASE8_CODE_AND_DATA_MANIFEST.json").read_text(encoding="utf8"))
    rows=[]
    for x in p8manifest["products"]:
        p=P8/x["path"]
        assert sha(p)==x["sha256"],p
        rows.append(dict(relative_path=str(p.relative_to(R)),bytes=x["bytes"],sha256=x["sha256"],scope="Phase 8"))
    protection=json.loads((P8/"BASELINE_HASH_MANIFEST.json").read_text(encoding="utf8"))
    for x in protection["files"]:
        p=Path(x["path"])
        digest=sha(p)
        assert digest==x["sha256"],p
        rows.append(dict(relative_path=str(p.relative_to(R)),bytes=x["bytes"],sha256=digest,scope="Phase 1–7.6"))
    for x in pd.read_csv(P8/"NEW_DATA_INVENTORY.csv").itertuples():
        p=Path(x.path)
        assert sha(p)==x.sha256,p
        rows.append(dict(relative_path=x.relative_path,bytes=x.bytes,sha256=x.sha256,scope="data"))
    save(MAN/"BASELINE_INPUT_HASH_MANIFEST.json",dict(configured_project=True,
        git=subprocess.run(["git","status","--short"],capture_output=True,text=True).stderr.strip(),files=rows))
    print("verified baseline",len(rows),flush=True)
    old=pd.read_csv(A/"04_result_source_crosswalk.csv")
    idx={}
    for it in rows:
        idx.setdefault(it["sha256"],[]).append((it["scope"],it["relative_path"]))
    records=[]
    for x in old.itertuples():
        refs=idx.get(x.sha256,[])
        status=x.status
        recovered=[str(p) for s,p in refs if Path(p).name==Path(str(x.recorded_path)).name]
        records.append(dict(manifest=x.manifest,role=x.role,old_path=x.recorded_path,old_status=status,
                            recorded_hash=x.sha256,phase9_same_hash_candidates=" | ".join(recovered),
                            boundary="Formal named R1/R2 inputs validated separately" if status!="verified" else ""))
    pd.DataFrame(records).to_csv(AUD/"HISTORICAL_TO_FINAL_SOURCE_MAP.csv",index=False)
    pd.DataFrame([x for x in records if x["old_status"]!="verified"]).to_csv(AUD/"UNRESOLVED_PROVENANCE_REGISTER.csv",index=False)
    code=[]
    snap=json.loads((A/"source_manifest.json").read_text(encoding="utf8"))
    paths={x["path"]: (A/"source_snapshot"/x["path"],x["actual_usage"],x["phase"]) for x in snap if "aptree" not in x["path"].lower()}
    for p in [*R.glob("research/ipca_alpha/**/*.py"),*P8.glob("*.py"),*A.glob("scripts/*")]:
        if p.is_file() and "final_delivery" not in p.parts:
            paths[str(p.relative_to(R)).replace("\\","/")]=(p,"source present; see receipts","Phase 8" if p.parent==P8 else "historical")
    for p in (DATA/"Code").rglob("*.py"):
        paths["data_source_code/"+p.relative_to(DATA/"Code").as_posix()]=(p,"data contract; read-only","raw/clean source")
    dest=T/"src/authoritative"
    for k,(p,usage,phase) in sorted(paths.items()):
        out=dest/k
        out.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,out)
        imports=[]
        if p.suffix==".py":
            tree=ast.parse(p.read_text(encoding="utf-8-sig"))
            for n in ast.walk(tree):
                if isinstance(n,ast.Import):
                    imports.extend(a.name for a in n.names)
                if isinstance(n,ast.ImportFrom):
                    imports.append(n.module or "")
        role="validation" if any(s in p.stem.lower() for s in ("verify","validate","audit","test")) else (
            "diagnostic/pilot" if any(s in p.stem.lower() for s in ("pilot","diag","sensitivity")) else
            "production" if p.parent==R or "fiveleg_improvement_" in k or phase=="raw/clean source" else "formal or historical pipeline")
        code.append(dict(source=k,delivery_path=out.relative_to(D).as_posix(),sha256=sha(p),bytes=p.stat().st_size,
            phase=phase,category=role,recorded_usage=usage,static_imports=" | ".join(sorted(set(imports)))))
    pd.DataFrame(code).to_csv(AUD/"CODE_INVENTORY.csv",index=False)
    pd.DataFrame(code).to_csv(AUD/"SOURCE_CODE_MANIFEST.csv",index=False)
    pd.DataFrame(rows).to_csv(MAN/"AUTHORITATIVE_FILE_REGISTRY.csv",index=False)
    shutil.copyfile(A/"03_code_execution_map.csv",AUD/"ARCHIVE_PHASE1_7_EXECUTION_MAP.csv")
    data=pd.read_csv(P8/"NEW_DATA_INVENTORY.csv")
    data.to_csv(D/"04_Data_Manifest/DATA_CATALOG.csv",index=False)
    data[["relative_path","bytes","sha256","modified_utc"]].to_csv(D/"04_Data_Manifest/DATA_HASH_MANIFEST.csv",index=False)
    # Aggregates only. Stock keys, panels, checkpoint draws and trade books are authorized inputs.
    files={
       "portfolio":{P72:[ "ipca_model_specification.json","portfolio_alpha_B.csv","ipca_training_diagnostics.csv","monthly_reconciliation.csv","ipca_factor_returns.csv"]},
       "characteristic":{I/"phase4_2_block_20261208":["block_bootstrap_inference_summary.csv"],
                        I/"phase4_1_kps_20261208":["bootstrap_inference_summary.csv"],
                        I/"phase3_replication_20261204":["A_B_alpha_comparison.csv","model_fit_summary.csv"]},
       "historical":{I/"phase7_4_to_7_6_20261208/run_001/phase7_4":["bootstrap_pvalues.csv","bootstrap_confidence_intervals.csv","bootstrap_summary.csv"],
          I/"phase7_4_to_7_6_20261208/run_001/phase7_5":["leg_alpha_attribution.csv","paired_alpha_difference.csv","leg_bootstrap_inference.csv"],
          I/"phase7_4_to_7_6_20261208/run_001/phase7_6":["subperiod_alpha.csv","rolling_alpha_36m.csv"]},
       "phase8":{P8:["PHASE8_COMPLETE_RESULT_MATRIX.csv","EXTENDED_EXCLUSION_RESULTS.csv","EXCLUSION_BOOTSTRAP_RESULTS.csv",
          "ORIGINAL_SENSITIVITY_REPLICATION.csv","MATCHED_SAMPLE_COMPARISON.csv","CROSS_FITTING_INFERENCE.csv",
          "CF1_RESULTS.csv","CF2_RESULTS.csv","DECEMBER_2025_HISTORY_EXTENSION.csv","DECEMBER_BOOTSTRAP_INFERENCE.csv",
          "FOUR_VS_FIVE_LEG_MATCHED_COMPARISON.csv","SHARPE_VOLATILITY_VERIFICATION.csv","BEFORE_AFTER_MODEL_COMPARISON.csv",
          "PHASE8_FINAL_RESEARCH_REPORT_CN.md","P03_CAPITAL_VARIANCE_CONTRIBUTION.csv","GATE_D_ISSUE_REGISTER.csv"]}}
    export=[]
    for folder,roots in files.items():
        dest=F/folder
        dest.mkdir(exist_ok=True)
        for base,items in roots.items():
            for item in items:
                p=base/item
                if not p.is_file():
                    print("absent explicit source",p,flush=True)
                    continue
                shutil.copyfile(p,dest/item)
                export.append(dict(source=p.relative_to(R).as_posix(),result=(dest/item).relative_to(D).as_posix(),sha256=sha(p)))
    pd.DataFrame(export).to_csv(MAN/"PHASE8_RESULT_EVIDENCE_MAP.csv",index=False)
    print("inventory",len(code),"aggregate exports",len(export),flush=True)

if __name__=="__main__":
    main()
