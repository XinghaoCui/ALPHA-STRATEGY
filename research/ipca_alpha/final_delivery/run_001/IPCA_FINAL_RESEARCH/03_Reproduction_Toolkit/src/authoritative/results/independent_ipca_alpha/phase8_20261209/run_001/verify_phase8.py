"""Verify protected files and Phase 8 numerical and deliverable contracts."""
import json
import platform
import sys
import duckdb
import numpy as np
import pandas as pd
from PIL import Image
from inventory import OUT, DATA, ARCH, sha

def dump(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf8")

def main():
    read=lambda name:pd.read_csv(OUT/(name+".csv"))
    prior=read("BASELINE_INVENTORY")
    for p,h in zip(prior.path,prior.sha256):
        from pathlib import Path
        assert sha(Path(p))==h,p
    source=read("NEW_DATA_INVENTORY")
    assert len(source)==46
    for p,h in zip(source.path,source.sha256):
        assert sha(Path(p))==h,p
    required=[
        "BASELINE_INVENTORY.csv","BASELINE_HASH_MANIFEST.json","BASELINE_RESEARCH_STATUS.md",
        "PHASE8_MASTER_PROTOCOL.md","PHASE8_EXECUTION_PLAN.md","NEW_DATA_INVENTORY.csv",
        "NEW_VS_HISTORICAL_DATA_COMPARISON.csv","DELISTING_RECONCILIATION.csv","RETURN_ELIGIBILITY_AUDIT.csv",
        "GATE_D_ISSUE_REGISTER.csv","BEFORE_AFTER_MODEL_COMPARISON.csv","DATA_MATERIALITY_ASSESSMENT.md",
        "FINAL_GATE_D_DECISION.md","PHASE8_1_RESEARCH_REPORT.md","HOLDINGS_EXCLUSION_PROTOCOL.md",
        "ORIGINAL_SENSITIVITY_REPLICATION.csv","EXTENDED_EXCLUSION_RESULTS.csv","MONTHLY_COVERAGE_DIAGNOSTICS.csv",
        "FACTOR_IDENTIFICATION_DIAGNOSTICS.csv","MATCHED_SAMPLE_COMPARISON.csv","EXCLUSION_BOOTSTRAP_RESULTS.csv",
        "OVERLAP_ALPHA_SENSITIVITY.png","COVERAGE_IDENTIFICATION_CURVE.png","PHASE8_2_RESEARCH_REPORT.md",
        "CROSS_FITTING_RESEARCH_PROTOCOL.md","CROSS_FITTING_FEASIBILITY_REPORT.md","FOLD_ASSIGNMENT_MANIFEST.csv",
        "FOLD_TRAINING_DIAGNOSTICS.csv","FOLD_EVALUATION_DIAGNOSTICS.csv","FOLD_RETURN_RECONCILIATION.csv",
        "CF1_RESULTS.csv","CF2_RESULTS.csv","CROSS_FITTING_INFERENCE.csv","ORIGINAL_VS_INDEPENDENT_BENCHMARK.csv",
        "CROSS_FITTING_ALPHA_COMPARISON.png","PHASE8_3_RESEARCH_REPORT.md","IPCA_SLEEVE_SOURCE_CODE_MAP.csv",
        "ORIGINAL_STRATEGY_DESIGN_REVIEW.md","FOUR_VS_FIVE_LEG_MATCHED_COMPARISON.csv",
        "SHARPE_VOLATILITY_VERIFICATION.csv","IPCA_RISK_MODEL_ECONOMIC_ROLE.md","IPCA_SLEEVE_ECONOMIC_RATIONALE_REPORT.md",
        "SLEEVE_EVIDENCE_MANIFEST.csv","PHASE8_EXECUTIVE_SUMMARY.md","PHASE8_FINAL_RESEARCH_REPORT_CN.md",
        "PHASE8_COMPLETE_RESULT_MATRIX.csv","PHASE8_MODEL_ACCEPTANCE_REPORT.md","PHASE8_UNRESOLVED_ISSUES.md",
        "PHASE8_REPRODUCIBILITY_LOG.md","PHASE8_CHATGPT_HANDOFF.md"]
    for name in required:
        p=OUT/name
        assert p.is_file() and p.stat().st_size>0,p
        if name.endswith(".png"):
            with Image.open(p) as v:
                assert v.width>600 and v.height>300
                v.verify()
    a=read("RETURN_ELIGIBILITY_AUDIT")
    assert len(a)==3853 and a.candidate_B_unavailable.sum()==257 and (~a.label_available).sum()==872
    assert read("DELISTING_RECONCILIATION").timing_gap_days.tolist()==[301]
    rep=read("ORIGINAL_SENSITIVITY_REPLICATION")
    assert len(rep)==3 and rep.delta_bp.abs().max()<1e-8
    d=read("MONTHLY_COVERAGE_DIAGNOSTICS")
    assert len(d)==3120 and d.query("target_pct == 100").identified.sum()==0
    for _,g in d.sort_values("target_pct").groupby(["scope","month"]):
        assert np.all(np.diff(g.removed)>=0) and np.all(np.diff(g.trace_ratio)<=1e-10)
    m=read("MATCHED_SAMPLE_COMPARISON")
    assert len(m)==22 and m.n.eq(130).all()
    c=read("FOLD_RETURN_RECONCILIATION")
    assert c.gap_to_total.abs().max()<1e-10 and c.stock_gap.abs().max()<1e-10
    cf=read("CROSS_FITTING_INFERENCE")
    assert len(cf)==6 and cf.failed.eq(0).all() and sorted(cf.draws)==[399,399,2000,2000,2000,2000]
    assert len(read("DECEMBER_BOOTSTRAP_DRAWS"))==6000
    x=read("SHARPE_VOLATILITY_VERIFICATION").set_index("metric")
    assert x.loc["sharpe","delta_ci_low"]>0 and x.loc["vol_ann","delta_ci_high"]<0
    meta=read("RAW_DAILY_MEMBER_MANIFEST")
    for row in meta.itertuples():
        assert sha(OUT/"raw_daily_cache"/row.member)==row.sha256
    dump("FINAL_VERIFICATION.json",dict(baseline_files=len(prior),baseline_mismatches=0,data_root_files=len(source),
        data_root_mismatches=0,raw_daily_members=len(meta),raw_member_mismatches=0,checked_outputs=len(required),
        exclusion_rows=len(d),cf_bootstrap_comparisons=len(cf),git_status="not a git working tree"))
    manifest=[]
    for p in sorted(OUT.rglob("*")):
        if not p.is_file() or "raw_daily_cache" in p.parts or "scratch" in p.parts or p.name in {
            "PHASE8_CODE_AND_DATA_MANIFEST.json","verification.log"}:
            continue
        manifest.append(dict(path=p.relative_to(OUT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    dump("PHASE8_CODE_AND_DATA_MANIFEST.json",dict(protocol="Phase 8 run_001",python=sys.version,
        platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,duckdb=duckdb.__version__,
        data_root=str(DATA),input_file_inventory="NEW_DATA_INVENTORY.csv",frozen_input_manifest="BASELINE_HASH_MANIFEST.json",
        frozen_archive=str(ARCH),bulk_cache_manifest="RAW_DAILY_MEMBER_MANIFEST.csv",products=manifest))
    print("Verified",len(prior),"protected files,",len(source),"data files,",len(required),"requested artifacts",flush=True)

if __name__=="__main__":
    main()
