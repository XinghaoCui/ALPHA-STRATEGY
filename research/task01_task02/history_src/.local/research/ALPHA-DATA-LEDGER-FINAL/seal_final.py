"""Verify frozen inputs and sign the completed final research outputs."""
import hashlib
import json
from run_final import HERE,PHASE2,P2,OUT,FINAL,BASELINE,D01,CACHE
from final_settlement import SOURCE,SOURCE_SHA
from run_ledger02 import BASE,DAILY,pd


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(path,obj):
    content=json.dumps(obj,indent=2,ensure_ascii=False)+"\n"
    if path.exists():
        assert path.read_text(encoding="utf-8")==content, f"Frozen output differs: {path}"
    else:
        path.write_text(content,encoding="utf-8")


def seal():
    upstream=PHASE2/"REFINE02_FREEZE_MANIFEST.json"
    previous=json.loads(upstream.read_text(encoding="utf-8"))
    official_sources=[
        PHASE2/"events.py",PHASE2/"phase2_account.py",PHASE2/"raw_market.py",PHASE2/"run.py",
        PHASE2/"analyze.py",P2/"REFINE02_V10_TARGET_INSTRUCTIONS.parquet",P2/"OWN_RISK_W5.csv",
        *[P2/f"{BASELINE}_{name}.parquet" for name in ["DAILY","INVENTORY","ORDERS","EVENTS","RECON"]],
        P2/"REFINE02_ORDER_STATS.parquet",*[P2/n for n in ["CIZ_KEYS.npz","CIZ_RET.npy","CIZ_FLAG.npy"]],
    ]
    official={p.relative_to(PHASE2).as_posix():digest(p) for p in official_sources}
    for name,sha in official.items():
        assert previous["outputs"][name]==sha,(name,sha)
    fixed_dependencies=[D01/"V10_FROZEN_BUDGET.csv",
        CACHE/"keys.npz", DAILY/"flags.npy",
        *[CACHE/f"{name}.npy" for name in ["prc","vol","cfacshr","mvel1","adjclose"]]]
    for p in fixed_dependencies:
        assert previous["frozen_dependencies"][str(p)]==digest(p),p
    assert digest(SOURCE)==SOURCE_SHA
    dependency_files=[upstream,SOURCE,BASE/"d02/calendar.csv",BASE/"d02/monthly_factors.csv",*fixed_dependencies,
        *official_sources]
    raw=OUT/f"{FINAL}_DAILY.parquet"
    daily=pd.read_parquet(raw,columns=["date","month","before","net_asset"])
    assert len(daily)==2724 and daily.month.nunique()==130 and abs(daily.before.iloc[0]-1e6)<1e-8
    assert (OUT/f"{FINAL}_COMPLETE").is_file()
    assert pd.read_csv(OUT/"FINAL_REGRESSION.csv").status.eq("PASS").all()
    summary=pd.read_csv(HERE/"FINAL_ACCOUNT_COMPARISON.csv")
    assert summary.path.tolist()==["V10-REFINE02","V10-REFINE02-FINAL","FINAL_minus_REFINE02"]
    assert abs(daily.net_asset.iloc[-1]-summary.end_nav.iloc[1])<1e-8
    interface={
        "version":"V10-REFINE02-FINAL",
        "status":"conditional_research",
        "account":str(raw),
        "simulated_inventory":str(OUT/f"{FINAL}_INVENTORY.parquet"),
        "net_parent_orders":str(OUT/f"{FINAL}_ORDERS.parquet"),
        "order_breakdown_by_sleeve_direction_and_reason":str(OUT/"FINAL_ORDER_ATTRIBUTION.parquet"),
        "settlement_and_loan_events":str(OUT/f"{FINAL}_EVENTS.parquet"),
        "daily_capital_readback":str(OUT/"DAILY_CAPITAL_RECON.parquet"),
        "daily_reconciliation":str(OUT/f"{FINAL}_RECON.parquet"),
        "pretrade_formation_signal_targets":str(P2/"REFINE02_V10_TARGET_INSTRUCTIONS.parquet"),
        "wq40_unscaled_targets":str(P2/"WQ_LATEST_TARGETS.parquet"),
        "funded_account_budgets":str(P2/"OWN_RISK_W5.csv"),
        "scaling_denominator_and_frozen_core_parameters":str(D01/"V10_FROZEN_BUDGET.csv"),
        "pretrade_signal_keys":["date","formation","leg","action","permno"],
        "order_keys":["date","permno"],
        "external_order_fields":["net_requested","net_filled","reason","ref_price","close_mark","fee","missing_target_dollars"],
        "sleeve_order_field_suffixes":["target_shares","drifted_shares","requested","internal","filled"],
        "cash_release_availability":"After the modeled close, earliest use at the next trading session.",
        "known_limits":["broker_actual_cash_settlement","stock_loan_actual_release_rate_and_locate",
                        "corporate_action_exchange_ratio_and_consideration","IBES_vintage","D04_financial_PIT"],
    }
    save(HERE/"TASK03_INTERFACE.json",interface)
    files=sorted([p for p in HERE.iterdir() if p.is_file() and p.name not in (
        "FINAL_FREEZE_MANIFEST.json","REGISTER_REQUEST.json")]+[p for p in OUT.iterdir() if p.is_file()])
    interface_extra=[P2/"WQ_LATEST_TARGETS.parquet"]
    for p in interface_extra:
        assert previous["outputs"][p.relative_to(PHASE2).as_posix()]==digest(p)
    manifest={
        "research_id":"ALPHA-DATA-LEDGER-FINAL","version":"V10-REFINE02-FINAL",
        "predecessor":"V10-REFINE02","state":"CONDITIONAL_RESEARCH","deployment":False,
        "production_pointer":"unchanged","new_complete_account_paths":1,"initial_nav_usd":1000000,
        "realized_months":["2015-02","2025-11"],"sessions":2724,
        "policy":{"pam":"Original full-tier 50/150/350bp borrow; original PB interest and margin",
             "cash":"CASH FPAY, CIZ positive amount and source/book cross-check within USD 0.01/share",
             "cash_clock":"Latest event, amount and CIZ daily date, after the trading close",
             "loan_release":"Cash payment plus five weekdays for eligible short loans, following session on exchange holidays",
             "pressure":"Frozen REFINE02 account and fixed-event through-sample diagnostic"},
        "frozen_inputs":{str(p):digest(p) for p in sorted(set(dependency_files+interface_extra))},
        "outputs":{p.relative_to(HERE).as_posix():digest(p) for p in files},
    }
    save(HERE/"FINAL_FREEZE_MANIFEST.json",manifest)
    print("Final manifest verified:",len(manifest["outputs"]), "outputs")


if __name__=="__main__":
    seal()
