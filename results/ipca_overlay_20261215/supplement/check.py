"""Descriptive, post hoc intervals for realized risk. Recheck both published FF6 tables."""
from pathlib import Path
import sys
import json
from math import erfc, sqrt
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(ROOT))
from results.corrected_research_20261215 import audit as a

TERMS = ["alpha","mktrf","smb","hml","rmw","cma","umd"]
STUDIES = [HERE.parents[1]/"ipca_budget_20261215",HERE.parent]


def fit(x,y,lag):
    # QR and a direct Bartlett kernel over the time axis.
    q,r = np.linalg.qr(x)
    b = np.linalg.solve(r,q.T@y)
    resid = y-x@b
    u = np.linalg.solve(r,q.T)*resid
    t = np.arange(len(x))
    kernel = np.maximum(0.,1-abs(t[:,None]-t[None,:])/(lag+1))
    se = np.sqrt(np.diag(u@kernel@u.T))
    b[0] *= 12
    se[0] *= 12
    ratio = b/se
    p = np.array([erfc(abs(v)/sqrt(2)) for v in ratio])
    return np.column_stack([b,se,ratio,p,b-1.96*se,b+1.96*se,
                             np.full(len(b),1-resid@resid/np.sum((y-y.mean())**2))])


def risk(x):
    # Monthly total returns. Include initial wealth in peak detection.
    lognav = np.cumsum(np.log1p(x),axis=-1)
    peak = np.maximum(0.,np.maximum.accumulate(lognav,axis=-1))
    return np.stack([np.std(x,axis=-1,ddof=1)*sqrt(12),np.expm1((lognav-peak).min(axis=-1))])


def study(folder, x, rows):
    out = folder/"out"
    report = folder/"scoring"
    manifest = json.loads((out/"manifest.json").read_bytes())
    source = json.loads((report/"sources.json").read_bytes())
    audit = json.loads((out/"audit.json").read_bytes())
    a.require(audit["status"]=="PASS" and audit["manifest_hash"]==a.digest(out/"manifest.json")
        and a.digest(a.FF6)==manifest["sources"][a.FF6.relative_to(ROOT).as_posix()],"inputs")
    for name in ("monthly.csv","summary.csv","pairs.csv"):
        a.require(a.digest(out/name)==manifest["outputs"][name],name)
    a.require(a.digest(report/"ff6.csv")==source["outputs"]["scoring/ff6.csv"],"ff6")
    links = manifest["contrasts"]
    specs = sorted(set(s for edge in links for s in edge))
    equity = a.read(out/"monthly.csv").set_index(["mode","spec","month"]).sort_index()
    summary = a.read(out/"summary.csv").set_index(["mode","portfolio","spec","period"])
    table = a.read(report/"ff6.csv").fillna({"ref":""})
    ix = ["mode","portfolio","role","ref","spec","lag","term"]
    ff = table.set_index(ix).sort_index()
    a.require(ff.index.is_unique and len(ff)==(len(specs)+len(links))*84 and ff.n.eq(130).all(),"grid")
    expected = ["estimate","se","t","p","lo","hi","r2"]
    errors = []
    for mode in a.BPS:
        for pf in a.PORTS:
            data = {s:equity.xs((mode,s),level=("mode","spec")) for s in specs}
            a.require(all(v.index.equals(a.CALENDAR) for v in data.values()),"calendar")
            levels = {s:(v[pf]-v.rf).to_numpy() for s,v in data.items()}
            for ref,s in [("",s) for s in specs]+links:
                y = levels[s]-levels[ref] if ref else levels[s]
                for lag in (3,4,5):
                    key = (mode,pf,"delta" if ref else "level",ref,s,lag)
                    actual = ff.xs(key,level=ix[:-1]).loc[TERMS,expected]
                    errors.append(a.compare("FF6",actual,fit(x,y,lag),1e-8))
            if pf!="v10":
                continue
            for block in a.BLOCKS:
                i = a.draw_months(130,block)
                diffs = {}
                for s,v in data.items():
                    r = v[pf].to_numpy()
                    point = risk(r)
                    a.compare("vol and MDD",point,summary.loc[(mode,pf,s,"full"),["vol","mdd"]])
                    diffs[s] = point,risk(r[i])
                for ref,s in links:
                    point = diffs[s][0]-diffs[ref][0]
                    draws = diffs[s][1]-diffs[ref][1]
                    low,high = np.quantile(draws,[.025,.975],axis=1)
                    rows.append(dict(family=folder.name,mode=mode,block=block,ref=ref,spec=s,
                        vol=point[0],vol_lo=low[0],vol_hi=high[0],mdd=point[1],mdd_lo=low[1],mdd_hi=high[1]))
    return dict(rows=len(ff),max_error=max(errors),manifest=a.digest(out/"manifest.json"),
                report=a.digest(report/"sources.json"))


if __name__=="__main__":
    daily = pd.read_parquet(a.FF6,columns=["date",*TERMS[1:]])
    factors = (1+daily[TERMS[1:]]).groupby(pd.DatetimeIndex(daily.date).to_period("M")).prod()-1
    x = np.column_stack([np.ones(130),factors.loc[a.MONTHS].to_numpy()])
    rows = []
    report = {folder.name:study(folder,x,rows) for folder in STUDIES}
    a.require(len(rows)==144,"risk grid")
    table = HERE/"risk_intervals.csv"
    pd.DataFrame(rows).to_csv(table,index=False)
    report.update(status="PASS",risk_sha256=a.digest(table),code_sha256=a.digest(Path(__file__)))
    (HERE/"verification.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report)
