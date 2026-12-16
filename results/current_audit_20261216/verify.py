"""Read only monthly artifacts and daily benchmarks. Never import the new engine."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE/"out"
sys.path.insert(0,str(ROOT))
from results.ipca_budget_20261215 import verify as prior

k6, a, v = prior.k6, prior.a, prior.v
need, compare = a.require,a.compare
BASE = "four_iv_k6"
SPECS = (BASE,"nav","carry","aligned","labels")
EDGES = [(BASE,"aligned"),(BASE,"nav"),("nav","carry"),("carry","aligned"),("aligned","labels")]
FILES = {n+".csv" for n in (*a.FILES,"bridge","validation","training","fits")} | {"diagnostics.json"}


def signature():
    doc = prior.document(OUT/"manifest.json")
    need(doc["contrasts"]==[list(x) for x in EDGES] and set(doc["outputs"])==FILES,"manifest")
    for name,key in doc["outputs"].items():
        need(a.digest(OUT/name)==key,name)
    for path in (*HERE.glob("*.py"),HERE/"PREREG.md",prior.erc.FF,a.FF6,ROOT/"strategy_current.py",
                 Path(prior.__file__),Path(a.__file__),Path(v.__file__),Path(prior.channels.__file__),
                 prior.ARCHIVE/"validation.csv",prior.ARCHIVE/"fits.csv",prior.ARCHIVE/"coefficients.csv"):
        need(a.digest(path)==doc["sources"][path.relative_to(ROOT).as_posix()],path)
    return a.digest(OUT/"manifest.json")


def reconcile(x,full):
    den = 1+(x.v0 if full else x.ls_net)
    errors = [compare("月损益",x.ls_net,x.incoming+x.pnl-x.trade_cost),
              compare("库存守恒",x.outgoing*den,x.end),
              compare("首日守恒",x.next_due*den,x.due),
              compare("上期库存",x.previous,x.outgoing.shift(fill_value=0.)),
              compare("上期首日",x.incoming,x.next_due.shift(fill_value=0.)),
              compare("成交名义",x.held,x.gross_exposure+x.futures_notional)]
    need((x.previous.sub(x.held).abs()<=2*x.turnover+a.EPS).all(),"turnover lower bound")
    return max(errors)


def validation(report):
    train = a.read(OUT/"training.csv")
    need(pd.DatetimeIndex(train.date).to_period("M").equals(pd.period_range("2001-07","2006-11",freq="M"))
         and train.n.sum()==183127 and train["rank"].min()<=14
         and (train.valid_n+train.no_entry==train.n).all(),"training")
    fits = a.read(OUT/"fits.csv").set_index("spec",verify_integrity=True)
    grid = list(k6.GRID)
    diag = prior.document(OUT/"diagnostics.json")
    need(diag["clean_min_rank"]==train.clean_rank.min()>=13 and diag["training"]==train.n.sum()
         and diag["train_missing_close"]<=train.no_entry.sum()
         and diag["quarter_continuation_max_order"]==0 and diag["quarter_continuations"]==126
         and diag["ibes_empty"]==2 and diag["event_rows"]>0 and diag["k6_targets"]>0
         and diag["train_last_label"]=="2007-01-03","diagnostic mismatch")
    for k in grid:
        need(fits.at[k,"k"]==fits.at["labels_"+k,"k"]==int(k[1:]),"K mapping")
    need(set(fits.index)=={"four_iv",*grid,*["labels_"+k for k in grid]}
         and fits.months.eq(65).all() and fits.loc[["k06","labels_k06"],"converged"].eq(True).all()
         and fits.loc[["labels_"+k for k in grid],"n"].eq(train.valid_n.sum()).all(),"fits")
    archive = a.read(prior.ARCHIVE/"fits.csv").set_index("spec",verify_integrity=True)
    fields = ["n","months","k","securities","median","iterations","last_update","condition"]
    report["fit_error"] = compare("拟合",fits.loc[grid,fields],archive.loc[grid,fields])
    dates = pd.period_range("2007-02","2009-12",freq="M")
    variants = ["original","nav","full_rank","labels"]
    index = pd.MultiIndex.from_product([variants,grid,dates.astype(str)],names=["variant","spec","month"])
    frame = a.align(a.read(OUT/"validation.csv"),index,"validation")
    old = a.align(a.read(prior.ARCHIVE/"validation.csv"),index.droplevel(0).unique(),"original")
    cols = ["v0","trade_cost","turnover","long_notional","short_notional","ls_net","rf","unfilled_abs"]
    report["validation_error"] = compare("原验证",frame.loc["original",cols],old[cols])
    daily = pd.read_parquet(prior.erc.FF,columns=["date","rf","mkt"]).set_index("date")
    months = pd.DatetimeIndex(daily.index).to_period("M")
    closes = daily.index.to_series().groupby(months).max().loc[dates-1]
    need(np.array_equal(pd.DatetimeIndex(frame.formation_date),np.tile(closes,len(grid)*4)),
         "validation decision dates")
    compare("相同订单首月",frame.loc["original",cols].iloc[::35],frame.loc["nav",cols].iloc[::35])
    compare("验证预算",frame[a.WEIGHTS],np.tile([0.,0.,0.,0.,1.],(len(frame),1)))
    compare("验证期货",frame.futures_notional,0.)
    benchmarks = (1+daily[["rf","mkt"]]).groupby(months).prod().loc[dates].to_numpy()-1
    rates = np.tile(benchmarks,(len(grid)*len(variants),1))
    compare("验证基准",frame[["rf","mkt"]],rates)
    with patch.object(a,"CALENDAR",dates.astype(str)):
        pb = {}
        v.ledger(frame.assign(mode="fixed").set_index("mode",append=True),rates,pb)
        report["validation_pb_error"] = pb["max_pb_error"]
    rf = (1+daily.rf).groupby(months).prod().loc[dates].to_numpy()-1.
    rows, errors = [], []
    for (variant,k),x in frame.groupby(level=[0,1]):
        errors.append(reconcile(x,variant!="original"))
        compare("验证 RF",x.rf,rf)
        l,s = x.long_notional,x.short_notional
        borrow = .98*s*(x.mix_large*.005+x.mix_mid*.015+x.mix_small*.035)/12
        net = x.ls_net+(1-l+s)*rf-.005*np.maximum(0,l+.15*s-1)/12-borrow-.02*s*.02/12
        compare("验证 PB",net,x.v0)
        compare("验证交易费",x.trade_cost,.002*x.turnover)
        sr = np.sqrt(12)*(net-rf).mean()/(net-rf).std(ddof=1)
        rows.append(dict(variant=variant,k=k,sharpe=float(sr)))
    table = pd.DataFrame(rows).pivot(index="k",columns="variant",values="sharpe")
    need(table.original.idxmax()=="k06" and np.isfinite(table).all().all(),"original ranking")
    report.update(verification_grid=table.to_dict(),leaders=table.idxmax().to_dict(),
                  validation_bridge_error=max(errors),validation_rows=len(frame))


def accounts(report):
    closes,rates = v.benchmarks(report)
    legs = a.read(OUT/"legs.csv")
    months = a.FORM+1
    need(np.array_equal(pd.DatetimeIndex(legs.formation_date),closes)
         and np.isfinite(legs.drop(columns="formation_date")).all().all(),"risk calendar")
    origin = a.read(prior.REF/"risk_history.csv")
    need(origin.month.tolist()==months.astype(str).tolist(),"release calendar")
    compare("风险史",legs[list(k6.LEGS)],origin[list(k6.LEGS)])
    index = pd.MultiIndex.from_product([SPECS,list(a.BPS),a.CALENDAR],names=["spec","mode","month"])
    df = a.align(a.read(OUT/"monthly.csv"),index,"monthly")
    bridge = a.align(a.read(OUT/"bridge.csv"),index,"bridge")
    numbers = ["bad_fills","bad_targets","bad_volume","missing_days","missing_notional_days"]
    need(np.isfinite(bridge[numbers]).all().all() and (bridge[numbers]>=0).all().all()
         and bridge.bad_fills.gt(0).equals(bridge.bad_volume.gt(0))
         and bridge.missing_days.gt(0).equals(bridge.missing_notional_days.gt(0))
         and (bridge.bad_volume<=2*df.turnover+a.EPS).all(),"quote diagnostics")
    report["quote_totals_fixed"] = bridge.xs("fixed",level="mode")[numbers].groupby(level="spec").sum().to_dict()
    report["execution_evidence"] = ("FAIL_NONTRADE" if bridge.bad_fills.sum() else
                                    "MISSING_RETURNS_ZERO" if bridge.missing_days.sum() else "OK")
    need(bridge.bad_fills.sum()==0,f"nontrade fills require correction: {report['quote_totals_fixed']}")
    checks = a.align(a.read(OUT/"checks.csv"),index,"checks")
    prior.baseline(df,report)
    with patch.object(v,"OUT",OUT):
        v.execution_checks(index,report)
    need(checks.blocked.gt(0).equals(df.unfilled_abs.gt(0)),"blocked")
    compare("原始成交",checks.loc[BASE,["blocked","settled"]],
            a.align(a.read(prior.ARCHIVE/"checks.csv").query("spec=='selected'").drop(columns="spec"),
                    checks.loc[BASE].index,"counts")[["blocked","settled"]],0.)
    ref = np.tile(rates,(len(SPECS)*2,1))
    compare("基准",df[["rf","mkt"]],ref)
    v.ledger(df,ref,report)
    errors, paths = [], {}
    for (s,mode),x in df.join(bridge).groupby(level=[0,1]):
        need(pd.DatetimeIndex(x.formation_date).equals(closes[60:]),"decision clock")
        errors.append(reconcile(x,s!=BASE))
        cols = ["aligned" if s in ("aligned","labels") else "ih","ibes",
                "neissQ" if s in (BASE,"nav") else "carry","labels" if s=="labels" else "ipca"]
        for j in range(0,len(x),6):
            iv = 1/legs[cols].iloc[24+j:60+j].std(ddof=1).to_numpy()
            budget = np.insert(iv/iv.sum(),2,0.)
            w = x.iloc[j:j+6][a.WEIGHTS]
            errors.append(compare("预算",w,np.tile(budget,(len(w),1)),a.EPS))
        paths[s,mode] = x.droplevel([0,1])
    report.update(bridge_and_weight_error=max(errors),rows=len(df),rebalances=len(a.MONTHS[::6]))
    with patch.object(prior,"OUT",OUT), patch.object(prior,"SPECS",SPECS):
        prior.statistics(paths,[(new,old) for old,new in EDGES],report)
    need(report["holm_count"]==len(EDGES),"family")


def main():
    version = signature()
    report = dict(manifest_hash=version)
    k6.check_existing(k6.HERE/"audit.json",k6.verify())
    validation(report)
    accounts(report)
    need(version==signature(),"changed during audit")
    payload = json.dumps(dict(status="PASS",**report),indent=2,allow_nan=False)+"\n"
    path = OUT/"audit.json"
    if path.exists():
        need(json.loads(path.read_bytes())==json.loads(payload),"existing verification differs")
    else:
        with path.open("x",encoding="utf8") as f:
            f.write(payload)
    print(report["leaders"],report["rows"],"PASS")


if __name__=="__main__":
    main()
