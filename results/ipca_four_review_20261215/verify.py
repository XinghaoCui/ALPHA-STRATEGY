"""Independent reconciliation using saved accounts, daily factor files and archived risk history."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE/"out"
sys.path.insert(0,str(ROOT))
from results.quote_settlement_20261215 import verify as v

a, erc = v.a, v.erc
REF = HERE.parent/"quote_settlement_20261215/out"
PIN = "b561436c22b2346685b74e7a02515244a4722718b9b1bf6db1d9edb218059a92"
SPECS = ("four_iv","cash3","iv3","only_k9")
need, compare = a.require, a.compare


def fingerprint():
    manifest = json.loads((OUT/"manifest.json").read_bytes())
    need(a.digest(REF/"manifest.json")==PIN,"reference hash")
    base = json.loads((REF/"manifest.json").read_bytes())
    need(base["sources"].items()<=manifest["sources"].items(),"input lineage")
    for item in ("legs.csv","monthly.csv"):
        need(a.digest(REF/item)==base["outputs"][item],item)
    for f in (HERE/"run.py",HERE/"verify.py",HERE/"PREREG.md",ROOT/"strategy_current.py",
              ROOT/"compare_strategy.py",Path(v.__file__),Path(a.__file__),Path(erc.__file__),
              a.FF6,erc.FF):
        need(a.digest(f)==manifest["sources"][f.relative_to(ROOT).as_posix()],f.name)
    need(manifest["outputs"]=={k+".csv":a.digest(OUT/(k+".csv")) for k in (*a.FILES,"coverage")},
         "monthly output hashes")
    return a.digest(OUT/"manifest.json")


def accounts(report):
    closes,rates = v.benchmarks(report)
    legs = a.read(OUT/"legs.csv")
    need(legs.formation_date.equals(a.read(REF/"legs.csv").formation_date)
         and list(legs)==["formation_date",*a.BASE] and np.array_equal(pd.DatetimeIndex(legs.formation_date),closes),
         "190 decision dates")
    report["risk_history_error"] = compare("history",legs[list(a.BASE)],a.read(REF/"legs.csv")[list(a.BASE)])
    ids = pd.MultiIndex.from_product([SPECS,list(a.BPS),a.CALENDAR],names=["spec","mode","month"])
    df = a.align(a.read(OUT/"monthly.csv"),ids,"monthly")
    need(np.array_equal(pd.DatetimeIndex(df.formation_date),np.tile(closes[60:],8)), "calendar")
    v.execution_checks(ids,report)
    monthly_rates = np.tile(rates,(8,1))
    report["benchmark_max_error"] = compare("realized rates",df[["rf","mkt"]],monthly_rates)
    v.ledger(df,monthly_rates,report)
    original = a.read(REF/"monthly.csv")
    sub = df.loc[df.index.get_level_values(0)=="four_iv"]
    ref = a.align(original[original.spec=="four_iv"],sub.index,"reference")
    fields = sub.columns.drop("formation_date")
    report["baseline_max_error"] = compare("same four_iv",sub[fields],ref[fields],1e-11)
    paths = {k:g.droplevel(["spec","mode"]) for k,g in df.groupby(level=["spec","mode"],sort=False)}
    report["monthly_rows"] = len(df)
    support = a.read(OUT/"coverage.csv")
    need(support.formation_date.equals(legs.formation_date) and
         pd.PeriodIndex(support.month,freq="M").equals(a.FORM+1)
         and support[["gross_missing","hhi","top10"]].gt(0).all().all()
         and support[["gross_missing","hhi","top10"]].le(1).all().all(),"coverage")
    risk = []
    for j in range(0,130,6):
        x = legs[list(a.BASE)].iloc[j+24:j+60].to_numpy()
        inv = 1/x.std(axis=0,ddof=1)
        inv[2] = 0.
        w = inv/inv.sum()
        cash = w.copy()
        cash[4] = inv[4] = 0.
        for s, expected in zip(SPECS,[w,cash,inv/inv.sum(),[0.,0.,0.,0.,1.]],strict=True):
            for m in a.BPS:
                saved = paths[s,m].iloc[j:j+6][a.WEIGHTS]
                compare("budget",saved,np.tile(expected,(len(saved),1)),a.EPS)
        weighted = x*w
        z = weighted.sum(1)
        rc = erc.shares(w,np.cov(x.T))
        compare("Euler",rc,(weighted-weighted.mean(0)).T@(z-z.mean())/np.sum((z-z.mean())**2))
        for k in [0,1,3,4]:
            risk.append(dict(decision=str(a.MONTHS[j]-1),start=str(a.MONTHS[j]-36),
                             end=str(a.MONTHS[j]-1),leg=a.BASE[k],budget=w[k],share=rc[k],
                             vol=x[:,k].std(ddof=1)*np.sqrt(12)))
    report["rebalances"] = len(risk)//4
    return paths,pd.DataFrame(risk)


def paired(paths,report):
    keys = ["leg","mode","portfolio","period","spec","ref"]
    rows, deletions = [], []
    for period,window in a.PERIODS.items():
        years = a.MONTHS[window].year.to_numpy()
        samples = {b:a.draw_months(len(years),b) for b in a.BLOCKS}
        for mode in a.BPS:
            for pf in a.PORTS:
                r = {s:paths[s,mode][pf].to_numpy()[window] for s in SPECS[:3]}
                rf = paths["four_iv",mode].rf.to_numpy()[window]
                point = erc.contrasts(r,rf,slice(None))
                loo = {yr:erc.contrasts(r,rf,years!=yr) for yr in np.unique(years)}
                draws = {b:erc.contrasts(r,rf,idx) for b,idx in samples.items()}
                for edge,(ds,dc) in point.items():
                    info = dict(leg="study",mode=mode,portfolio=pf,period=period,spec=edge[0],ref=edge[1])
                    for yr,contrasts in loo.items():
                        sy,cy = contrasts[edge]
                        deletions.append(dict(**info,year=yr,ds=sy,dc=cy))
                    for b,draw in draws.items():
                        bs,bc = draw[edge]
                        (sl,cl),(su,cu) = np.percentile(draw[edge],[2.5,97.5],axis=1)
                        p = (1+np.count_nonzero(abs(bs-ds)>=abs(ds)-a.EPS))/(a.DRAWS+1)
                        ws,wc = bs>a.EPS,bc>a.EPS
                        rows.append(dict(**info,block=b,ds=ds,dc=dc,ds_lo=sl,ds_hi=su,dc_lo=cl,dc_hi=cu,
                            sh_win=ws.mean(),cagr_win=wc.mean(),both_win=(ws & wc).mean(),loo_count=len(loo),
                            loo_positive=sum(c[edge][0]>a.EPS for c in loo.values()),p=p,holm=np.nan))
    fam = [r for r in rows if (r["mode"],r["portfolio"],r["period"],r["block"])==("fixed","v10","full",12)]
    first,second = sorted(fam,key=lambda x:x["p"])
    first["holm"] = min(1.,2*first["p"])
    second["holm"] = max(first["holm"],second["p"])
    a.reconcile("pairs",rows,[*keys,"block"],report)
    a.reconcile("leave_year",deletions,[*keys,"year"],report)


def marginal(paths):
    rows = []
    for mode in a.BPS:
        for pf,scale in a.PORTS.items():
            for p,window in a.PERIODS.items():
                f,c,k = [paths[s,mode].iloc[window] for s in ("four_iv","cash3","only_k9")]
                total,base,alone = f[pf]-f.rf,c[pf]-c.rf,k.v0-k.rf
                delta = total-base
                share = delta.cov(total)/total.var()
                compare("variance bridge",share,1-base.cov(total)/total.var())
                down = base<0
                gross = 12*scale*(f.ls_net+f.trade_cost-c.ls_net-c.trade_cost).mean()
                trading = 12*scale*(c.trade_cost-f.trade_cost).mean()
                borrow = 12*scale*(c.borrow_fee-f.borrow_fee).mean()
                other = 12*scale*((f.v0-f.ls_net+f.borrow_fee)-(c.v0-c.ls_net+c.borrow_fee)).mean()
                compare("P&L bridge",gross+trading+borrow+other,12*delta.mean())
                rows.append(dict(mode=mode,portfolio=pf,period=p,annual_delta=12*delta.mean(),gross=gross,
                    trading=trading,borrow=borrow,other=other,share=share,increment_corr=base.corr(delta),
                    standalone_v0_corr=base.corr(alone),down=int(down.sum()),helped=int((delta[down]>0).sum()),
                    mean_when_down=delta[down].mean(),mean_when_up=delta[~down].mean(),
                    stand_weighted_gap=12*(delta-scale*alone*f.weight_ipca).mean()))
    return pd.DataFrame(rows)


def main():
    target = OUT/"audit.json"
    target.unlink(missing_ok=True)
    report = dict(manifest_hash=fingerprint())
    with patch.object(v,"OUT",OUT), patch.object(a,"OUT",OUT), patch.object(a,"BOOKS",dict.fromkeys(SPECS,a.BASE)), \
            patch.object(erc,"PAIRS",[(s,"four_iv") for s in SPECS[1:3]]):
        paths,risk = accounts(report)
        a.summaries(paths,report)
        paired(paths,report)
        # Older evaluator uses this key solely to read the same market and risk-free series.
        a.attribution({**paths,("base","fixed"):paths["four_iv","fixed"]},report)
        changes = marginal(paths)
    for name in ("summary","pairs","leave_year","attribution"):
        report[name+"_max_error"] = max(report.pop(name+"_max_errors").values())
    need(fingerprint()==report["manifest_hash"],"output version drift")
    risk.to_csv(OUT/"risk.csv",index=False)
    changes.to_csv(OUT/"marginal.csv",index=False)
    report["diagnostics"] = {n:a.digest(OUT/n) for n in ("risk.csv","marginal.csv")}
    result = json.dumps(dict(status="PASS",**report),indent=2,allow_nan=False)
    target.write_text(result+"\n",encoding="utf8")
    print(result)


if __name__=="__main__":
    main()
