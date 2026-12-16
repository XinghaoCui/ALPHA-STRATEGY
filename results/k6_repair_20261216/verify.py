"""Independently reconstruct both benchmark paths, exposures, fees, and matched inference."""
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE/"out"
sys.path.insert(0,str(ROOT))
from results.current_audit_20261216 import verify as old
from results.k6_repair_20261216 import check_daily,check_early
prior,a,v,k6 = old.prior,old.a,old.v,old.k6
need,eq,sha = a.require,a.compare,a.digest
BASE,NEW = "four_iv_k6","four_iv_k6_r1"
MATCH = "k6_same_clock"
SPECS = (BASE,NEW,MATCH)
EDGES = [(BASE,NEW),(MATCH,NEW),(BASE,MATCH)]
FILES = set(a.FILES)|{"training","raw_coverage","events","coefficients","fits","validation",
    "pre","early_intervals","coverage","risk_history","bridge","daily"}


def signature():
    doc = prior.document(OUT/"manifest.json")
    expected = {k+".csv" for k in FILES}|{"financial.json","gate.json","lifecycle.json"}
    need(set(doc["outputs"])==expected and doc["contrasts"]==[list(k) for k in EDGES],"manifest")
    for name,h in doc["outputs"].items():
        need(sha(OUT/name)==h,name)
    for path in [*HERE.glob("*.py"),HERE/"PREREG.md",HERE/"ACCOUNT_PROTOCOL.md",ROOT/"compare_strategy.py",
                 Path(prior.__file__),Path(a.__file__),Path(v.__file__),Path(old.__file__),
                 prior.erc.FF,a.FF6,old.OUT/"manifest.json",old.OUT/"audit.json"]:
        need(sha(path)==doc["sources"][path.relative_to(ROOT).as_posix()],path.name)
    need(sha(old.OUT/"manifest.json")=="aa8fd391f4ef097a969d66fa396d74e20bf3266f1a186a82a376f98a36e41af0"
         and sha(old.OUT/"audit.json")=="284627d6166b14fb0dbed8c3a6482ede81c67316b58fadd914f976646c93157b","old archive")
    return sha(OUT/"manifest.json")


def accounts(report):
    k6.check_existing(k6.HERE/"audit.json",k6.verify())
    closes,rates = v.benchmarks(report)
    legs = a.read(OUT/"legs.csv")
    risk = a.read(OUT/"risk_history.csv")
    need(np.array_equal(pd.DatetimeIndex(legs.formation_date),closes)
         and risk.month.tolist()==(a.FORM+1).astype(str).tolist()
         and tuple(risk)==("month",*k6.LEGS) and legs.pit.eq(0).all(),"risk axes")
    eq("risk",legs[list(k6.LEGS)],risk[list(k6.LEGS)])
    index = pd.MultiIndex.from_product([SPECS,list(a.BPS),a.CALENDAR],names=["spec","mode","month"])
    df,bridge,checks = (a.align(a.read(OUT/(name+".csv")),index,name) for name in ("monthly","bridge","checks"))
    prior.baseline(df,report)
    with patch.object(v,"OUT",OUT):
        v.execution_checks(index,report)
    ref = np.tile(rates,(6,1))
    eq("benchmarks",df[["rf","mkt"]],ref)
    need(df.weight_wq40Q.eq(0).all() and checks.blocked.gt(0).equals(df.unfilled_abs.gt(0))
         and bridge.bad_fills.eq(0).all() and bridge.bad_volume.eq(0).all(),"bad execution")
    v.ledger(df,ref,report)
    errors,paths = [],{}
    for (s,mode),x in df.join(bridge).groupby(level=[0,1]):
        need(pd.DatetimeIndex(x.formation_date).equals(closes[60:]),"dates")
        errors.append(old.reconcile(x,s!=BASE))
        if s!=BASE:
            fields = ["ih","ibes","neissQ","ipca" if s==NEW else MATCH]
            for i in range(0,130,6):
                hist = legs[fields].iloc[24+i:60+i]
                inv = 1/hist.std(ddof=1).to_numpy()
                block = x.iloc[i:i+6][list(k6.WEIGHTS)]
                errors.append(eq("IV36",block,np.tile(inv/inv.sum(),(len(block),1)),1e-12))
        paths[s,mode] = df.xs((s,mode),level=["spec","mode"])
    lc = prior.document(OUT/"lifecycle.json")
    for name,reference,field in [("missing",bridge,"missing_days"),("held_events",checks,"settled")]:
        detail = pd.read_parquet(ROOT/f"output/k6_repair_20261216/{name}.parquet")
        need(not detail.duplicated(["date","permno"]).any() and np.isfinite(detail.amount).all()
             and detail.date.between("2015-02-02","2025-11-28").all(),"private event keys")
        grouped = detail.amount.abs().groupby(detail.date.dt.strftime("%Y-%m"))
        rows = reference.xs((NEW,"fixed"),level=["spec","mode"])
        eq(name,grouped.size().reindex(rows.index,fill_value=0),rows[field],0.)
        if name=="missing":
            eq(name,grouped.sum().reindex(rows.index,fill_value=0.),rows.missing_notional_days,1e-11)
    need(lc["events"]==checks.xs((NEW,"fixed"),level=["spec","mode"]).settled.sum()
         and lc["missing"]==bridge.xs((NEW,"fixed"),level=["spec","mode"]).missing_days.sum()
         and lc["events"]==sum(lc["sources"].values()) and lc["end"]>=lc["over252"]>=0
         and min(lc["long"],lc["short"])>=0,"unpriced exposure")
    with patch.object(prior,"OUT",OUT),patch.object(prior,"SPECS",SPECS):
        prior.statistics(paths,[(new,ref) for ref,new in EDGES],report)
    report.update(rows=len(df),rebalances=22,bridge_max_error=max(errors),gaps=lc)


def main():
    digest = signature()
    doc = prior.document(OUT/"manifest.json")
    local = ROOT/"output/k6_repair_20261216"
    lc = prior.document(OUT/"lifecycle.json")
    for key,h in {"orders.npz":doc["local_cache_sha256"],"missing.parquet":lc["missing_hash"],
                  "held_events.parquet":lc["events_hash"]}.items():
        need(sha(local/key)==h,key)
    for key in ("orders.json","freeze.json"):
        need(sha(local/key)==doc["sources"][(local/key).relative_to(ROOT).as_posix()],key)
    frozen = prior.document(local/"freeze.json")
    orders = prior.document(local/"orders.json")
    need(all(doc["outputs"][k]==frozen["outputs"][k] for k in check_early.FILES)
         and orders["freeze"]==sha(local/"freeze.json") and orders["script"]==sha(HERE/"orders.py")
         and orders["quarter_continuations"]==126 and orders["quarter_continuation_max_order"]==0,
         "mixed early evidence or different order generator")
    for name,h in frozen["outputs"].items():
        need(sha(local/name)==h,name)
    need(doc["sources"]["old_model_cache"]=="16ed971c716886b9094926aaa98c6a6aa97f06f075a5e9d6458ad2dcc49aefa9"
         and sha(Path(tempfile.gettempdir())/"alpha-ipca6-exposure-20261215.npz")==doc["sources"]["old_model_cache"]
         and sha(local/"orders.npz")==prior.document(local/"orders.json")["target"],"model inputs")
    report = dict(manifest_hash=digest,early=check_early.check(OUT))
    accounts(report)
    daily,months = check_daily.check(OUT)
    monthly = a.read(OUT/"monthly.csv")
    for mode,group in months.groupby("mode"):
        x = monthly[(monthly.spec==NEW)&(monthly["mode"]==mode)].set_index("month").loc[group.month]
        eq("日账基准",group[["rf","mkt"]],x[["rf","mkt"]])
    report.update(daily=daily,status="PASS",scope="research_only",
                  unresolved=["settlement","loan_release","filing_vintages","ibes_link_intervals"])
    need(signature()==digest,"source changed")
    target = OUT/"audit.json"
    payload = json.dumps(report,indent=2,allow_nan=False,default=lambda x:x.item())
    if target.exists():
        need(prior.document(target)==json.loads(payload),"existing audit differs")
    else:
        with target.open("x",encoding="utf8") as f:
            f.write(payload+"\n")
    print("Verified",report["rows"],"rows and",daily["rows"],"account days",digest)


if __name__=="__main__":
    main()
