"""Verify fixed source evidence and freeze the completed conditional research version."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np
from run import HERE,OUT,LEDGER,DATA,D01,CACHE,DAILY
from analyze import PATHS

COMMIT="4985592a969e5454f831ebe9f8b79c21b223333a"
RISK_BLOB="e77e8747e071c61ea4fa4421877496265425994c"


def replay_check():
    differences=[]
    for spec,key in [("mih_12_15","CORE"),("ih_12_15","CORE_V2")]:
        remote=pd.read_csv(OUT/f"{key}_GITHUB_FIXED_RISK.csv",float_precision="round_trip")
        assert remote.spec.eq(spec).all() and remote["mode"].eq("fixed").all()
        assert remote.month.tolist()==pd.period_range("2015-02","2025-11",freq="M").astype(str).tolist()
        frozen=pd.read_csv(D01/"CORE_FROZEN_RISK.csv",index_col=0,parse_dates=True)
        if key=="CORE":
            original=pd.read_csv(HERE.parent/"ALPHA-OPT-03/evidence_first/CORE_INNER_36_RECONSTRUCTION.csv",
                                 index_col="formation_date",parse_dates=True)
            local=frozen.loc["2015-01":"2025-10",["sigma","beta","leverage"]].copy()
            local[["wm","wi","wh"]]=original.loc[local.index,["reconstructed_m","reconstructed_i","reconstructed_h"]].to_numpy()
        else:
            local=pd.read_csv(OUT/"CORE_V2_RISK.csv",index_col=0,parse_dates=True).assign(wm=0.)
            remote["leverage"]=(.12/remote.sigma).clip(upper=1.5)
        local=local.set_axis((local.index.to_period("M")+1).astype(str))
        archive=remote.set_index("month")
        for field in ["sigma","beta","leverage","wm","wi","wh"]:
            delta=local[field]-archive[field]
            assert delta.abs().max()<1e-12,(spec,field,delta.abs().max())
            differences.append(dict(spec=spec,field=field,months=len(delta),max_abs=delta.abs().max(),
                              source_commit=COMMIT,source_blob=RISK_BLOB))
    pd.DataFrame(differences).to_csv(HERE/"CORE_ARCHIVE_VALIDATION.csv",index=False,encoding="utf-8-sig")


def finalize_statistics():
    ev=pd.read_parquet(HERE/"SETTLEMENT_EVENTS.parquet")
    pending=ev[ev.path.eq("R0")&ev.settled_date.isna()].copy()
    pending["gross"]=pending.claim.abs()
    top=pending.nlargest(20,"gross")
    cols=["date","permno","action","reason","payment","status","payment_kind","claim","gross",
          "raw_return_available","cache_value_present","valuation_source","loan_shares"]
    cols=[c for c in cols if c in top]
    top[cols].to_csv(HERE/"L2_TOP20_UNRESOLVED.csv",index=False,encoding="utf-8-sig")
    d1=pd.read_parquet(OUT/"R1_V10_ACCOUNT_DAILY.parquet")
    d2=pd.read_parquet(OUT/"R2_V10_ACCOUNT_DAILY.parquet")
    diff=d2.buying_power-d1.buying_power
    bridges={"R2_different_collateral_sessions":int(diff.abs().gt(1e-8).sum()),
             "R2_minimum_buying_power_delta":float(diff.min()),"R2_last_buying_power_delta":float(diff.iloc[-1]),
             "R2_max_NAV_delta":float((d2.net_asset-d1.net_asset).abs().max()),
             "L2_top20_gross":float(top.gross.sum()),"L2_gross":float(pending.gross.sum()),
             "L2_top20_raw_delret_gross":float(top.loc[top.raw_return_available,"gross"].sum())}
    (HERE/"SETTLEMENT_BRIDGES.json").write_text(json.dumps(bridges,indent=2),encoding="utf-8")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def seal():
    replay_check()
    finalize_statistics()
    comparison=pd.read_csv(HERE/"SETTLEMENT_COMPARISON.csv")
    assert tuple(comparison.path)==PATHS and comparison.months.eq(130).all()
    files=[p for p in HERE.iterdir() if p.suffix in {".py",".md",".csv",".json",".parquet"}
           and p.name!="REFINE02_FREEZE_MANIFEST.json"]
    files+=list(OUT.glob("*_COMPLETE"))
    files+=[p for p in OUT.iterdir() if p.suffix in {".csv",".json",".npy",".npz",".parquet"}
            and (p.name.startswith(tuple(PATHS)) or p.name.startswith(("CIZ_","WQ_","REALIZED_","OWN_","CORE_","BUDGET_")))]
    frozen=[
        LEDGER/"run_ledger02.py",LEDGER/"ledger.py",LEDGER/"reconcile.py",LEDGER/"report_metrics.py",
        LEDGER/"artifacts/REBUILT_W5.csv",
        *[LEDGER/f"artifacts/L2_V10_ACCOUNT_{kind}.parquet" for kind in ("DAILY","ORDERS","INVENTORY","RECON")],
        *[D01/name for name in ["V10_TARGET_INSTRUCTIONS.parquet","V10_FROZEN_BUDGET.csv","CORE_FROZEN_RISK.csv",
            "Core_REBUILT_TARGETS.parquet","K9_REBUILT_TARGETS.parquet","IBES6_TARGETS.parquet","NEISSQ_TARGETS.parquet",
            "Modified_WQ40Q_SCORES.parquet","Modified_WQ40Q_TARGETS.parquet"]],
        *[CACHE/f"{name}.npy" for name in ("prc","vol","high","cfacshr","mvel1","adjclose","adjhigh","adjopen","delret","tot_ret")],
        CACHE/"keys.npz",DAILY/"flags.npy",DATA/"Raw/crsp_daily_raw/_delist.parquet",
        *[(Path(__import__("os").environ["STRATEGY"])/"results/window_layer_20261204")/f"window_layer_{name}.csv"
          for name in ["core_market_daily","signal_component_returns"]],
        *[Path(__import__("os").environ["ALPHA_RISK_SOURCE"])/name
          for name in ["fiveleg_ibes_allocation.py","results/core_v2_20261214/core_v2.json",
                        "results/core_ablation_20261214/out/lock.json"]],
    ]
    raw_dirs=DATA/"Raw/crsp_daily_raw"
    raw=[raw_dirs/f"{period}.parquet" for period in pd.period_range("2010-01","2025-11",freq="M")]
    manifest=dict(version="V10-REFINE02",state="CONDITIONAL_RESEARCH",source_commit=COMMIT,
        accounts=list(PATHS),production_pointer="unchanged",realized_months=["2015-02","2025-11"],initial_NAV_USD=1000000,
        account_cash_scenario="CIZ CASH+FPAY economic value to cash at event session plus five weekdays",
        account_loan_scenario="No broker release evidence; unresolved basis and original tier held through sample end",
        integrated_choices=dict(wq40="latest known month-end constituent pool",ibes_budget="natural 36/60/6 own risk",
            core="frozen original; ih_12_15 conditionally reconstructed challenger D",k9="DATA01 frozen corrected target",
            borrow="full fee tier for every filled short"),
        outputs={p.relative_to(HERE).as_posix():sha(p) for p in sorted(set(files))},
        frozen_dependencies={str(p):sha(p) for p in sorted(set(frozen))},
        ciz_monthly_raw_sources={str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in raw})
    (HERE/"REFINE02_FREEZE_MANIFEST.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--checks-only",action="store_true")
    if parser.parse_args().checks_only:
        replay_check()
        finalize_statistics()
    else:
        seal()
