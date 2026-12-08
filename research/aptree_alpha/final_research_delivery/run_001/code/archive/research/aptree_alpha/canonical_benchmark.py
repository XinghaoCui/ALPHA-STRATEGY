"""Freeze an independently fitted benchmark, then score and infer on the locked calendar."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from canonical_real_validation import CANONICAL, ROOT, OUT
from canonical_hierarchy import score
from canonical_features import CANONICAL as FEATURES
from canonical_nodes import LOOKUP
from daily_production_pilot import node_values
from pilot import membership
from baseline import MONTHS, french, FACTORS
from ap_alpha_inference import alpha_table

SPEC_COLUMN={"B":2,"C_minus100":3,"C_minus30":4,"C_zero":5,"C_plus100":6}
BASE=Path("results/aptree_alpha_20261204")
FREEZE=OUT/"BENCHMARK_FREEZE_MANIFEST.json"

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def write_new(path,data):
    with path.open("x",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)

def freeze():
    models={}
    fingerprints={}
    for spec in SPEC_COLUMN:
        path=OUT/f"HIERARCHY_{spec}.json"
        data=json.loads(path.read_text(encoding="utf-8"))
        if len(data["first_stage"])!=36 or set(data["models"])!={"10","40"}:
            raise ValueError(f"Incomplete hierarchy {spec}")
        for target,model in data["models"].items():
            if model["diagnostics"]["kkt"]>=1e-10:
                raise ValueError("Unverified pruning convergence")
            if not np.isclose(model["diagnostics"]["training_sdf_mean"],1,atol=1e-12):
                raise ValueError("Unverified SDF normalization")
            models[f"AP{target}_{spec}"]=model
        fingerprints[path.name]=digest(path)
    scripts=["canonical_features.py","canonical_market_cache.py",
             "canonical_panel_cache.py","canonical_nodes_fast.py","canonical_hierarchy.py",
             "canonical_production_fit.py",Path(__file__).name]
    write_new(FREEZE,dict(frozen=True,models=models,formulas=list(FEATURES),
        pretest="1985-01 through 2014-12",training_months=240,validation_months=120,
        primary="AP10_B",robustness="AP40_B",hierarchy_sha256=fingerprints,
        sources_manifest_sha256=digest(BASE/"phase_04_06b/run_001/DATA_SOURCE_MANIFEST_V2.json"),
        source_root=str(ROOT),
        method_sha256=digest(OUT/"CANONICAL_L10_METHOD.md"),
        cross_section_manifest_sha256=digest(OUT/"CROSS_SECTION_MANIFEST.json"),
        panel_coverage_sha256=digest(OUT/"FULL_L10_PRETEST_COVERAGE.csv"),
        node_matrix_sha256=digest(Path("cache/aptree_alpha/canonical_l10_nodes_v1/pretest_cube.npy")),
        eligibility="20 names and <=2% unresolved weight in every pre-test month",
        test_policy="retain frozen paths and weights; report breaches; reject any undefined factor",
        sdf="1 - omega' (X - mu_train), where X is depth-scaled excess node return",
        code_sha256={name:digest(Path(__file__).with_name(name)) for name in scripts}))

def score_test():
    frozen=json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["frozen"] is not True:
        raise ValueError("Frozen benchmark required")
    for name,sha in frozen["code_sha256"].items():
        if digest(Path(__file__).with_name(name))!=sha:
            raise ValueError(f"Post-freeze code change: {name}")
    panel_root=Path("cache/aptree_alpha/canonical_l10_test_panels_v1")
    ff=pd.read_parquet(ROOT/"CRSP/ff_factors_daily.parquet",columns=["date","rf"])
    rf=(1+ff.rf).groupby(ff.date.dt.to_period("M")).prod()-1
    rows=[]
    diagnostics=[]
    for period in MONTHS:
        panel=pd.read_parquet(panel_root/f"{period}.parquet")
        if not panel.holding.eq(str(period)).all() or panel.permno.duplicated().any():
            raise ValueError("Invalid test formation shard")
        x=panel.loc[:,list(CANONICAL)].to_numpy()
        cap=panel.LME.to_numpy()
        ret=panel.holding_return.to_numpy()
        observed={}
        row=dict(realized_month=str(period))
        for name,model in frozen["models"].items():
            spec=name.split("_",1)[1]
            y=[]
            for definition in model["paths"]:
                path=tuple((CANONICAL.index(feature),side) for feature,side in definition)
                if path not in observed:
                    mask=membership(x,path)
                    observed[path]=int(mask.sum()),node_values(mask,cap,ret)
                count,vals=observed[path]
                value=vals[SPEC_COLUMN[spec]]
                y.append((value-rf.loc[period])/np.sqrt(2.**len(path)))
                diagnostics.append(dict(realized_month=str(period),benchmark=name,path=str(definition),
                                 stocks=count,excluded_weight=vals[0],breach=count<20 or vals[0]>.02))
            factor,sdf=score(model,np.array(y)[None,:])
            row[name]=float(factor[0])
            row["SDF_"+name]=float(sdf[0])
        rows.append(row)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/"FROZEN_AP_TEST_SERIES.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/"TEST_COVERAGE_DIAGNOSTICS.csv",index=False)
    if not np.isfinite(table.drop(columns="realized_month")).all().all():
        raise ValueError("Undefined held-out factor; stop before P03")
    write_new(OUT/"HELD_OUT_SCORING_MANIFEST.json",
              dict(months=len(table),freeze_sha256=digest(FREEZE),
                   factor_sha256=digest(OUT/"FROZEN_AP_TEST_SERIES.csv")))

def regress():
    frozen=json.loads(FREEZE.read_text(encoding="utf-8"))
    receipt=json.loads((OUT/"HELD_OUT_SCORING_MANIFEST.json").read_text(encoding="utf-8"))
    path=OUT/"FROZEN_AP_TEST_SERIES.csv"
    if receipt["freeze_sha256"]!=digest(FREEZE) or receipt["factor_sha256"]!=digest(path):
        raise ValueError("Benchmark freeze/scoring identity mismatch")
    factor=pd.read_csv(path,index_col="realized_month")
    factor.index=pd.PeriodIndex(factor.index,freq="M")
    versions=json.loads((BASE/"DATA_VERSION_MANIFEST.json").read_text(encoding="utf-8"))
    strategy={}
    for cap,info in versions["p03"].items():
        for rel,sha in info["files"].items():
            p=Path(rel)
            if digest(p)!=sha:
                raise ValueError("Frozen P03 file changed")
            if p.suffix==".csv":
                series=pd.read_csv(p,index_col="realized_month").excess_total
                series.index=pd.to_datetime(series.index).to_period("M")
                if not series.index.equals(MONTHS):
                    raise ValueError("Frozen ledger calendar mismatch")
                strategy[{"pb":"PB","regt":"RegT"}[cap]]=series
    provenance=json.loads((BASE/"phase_01_04/run_001/official_ff6_provenance.json").read_text(encoding="utf-8"))
    ff5=Path("references/aptree/F-F_Research_Data_5_Factors_2x3_CSV.zip")
    mom=Path("references/aptree/F-F_Momentum_Factor_CSV.zip")
    if digest(ff5)!=provenance["ff5_sha256"] or digest(mom)!=provenance["mom_sha256"]:
        raise ValueError("Official monthly factors changed")
    ff=french(ff5,[*FACTORS[:-1],"RF"])[0].join(french(mom,["MOM"])[0])
    results,exposures=alpha_table(pd.DataFrame(strategy),ff,factor[list(frozen["models"])])
    results.to_csv(OUT/"FORMAL_ALPHA.csv",index=False)
    exposures.to_csv(OUT/"FORMAL_BETAS.csv",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["freeze","score","regress"])
    stage=p.parse_args().stage
    {"freeze":freeze,"score":score_test,"regress":regress}[stage]()


