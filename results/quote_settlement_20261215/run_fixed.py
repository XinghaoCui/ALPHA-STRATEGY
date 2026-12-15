"""Rebuild net filled accounts with the original target generation and scoring rules."""
import gc
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE/"out"
sys.path.insert(0, str(ROOT))
from results.four_no_wq_20261215 import run as old
from results.quote_settlement_20261215 import execution as ex
import numpy as np
import pandas as pd

e, prev, need, sha = old.engine, old.prev, old.require, old.digest
p03 = e.M.c1.p03


def inputs():
    src, legs = e.inputs()
    archived = old.HERE/"out/manifest.json"
    need(sha(archived) == "788de56b5027551fb31b5afb42d83fd8e49dc084968a75973a99c5a5b51c936c",
         "unexpected historical replay")
    ref = json.loads(archived.read_bytes())
    need(src.items() <= ref["sources"].items(), "inherited inputs changed")
    for f in (old.HERE/"run.py", old.HERE/"verify.py", ROOT/"fiveleg_ibes_allocation.py"):
        need(ref["sources"][f.relative_to(ROOT).as_posix()] == sha(f), "source changed")
    src.update(ref["sources"])
    for f in (archived, HERE/"PREREG.md", HERE/"execution.py", HERE/"run_fixed.py", HERE/"verify.py"):
        src[f.relative_to(ROOT).as_posix()] = sha(f)
    return src, legs


def build(legs):
    ec = e.ab.ecm
    raw = ec.prepare(None,None,top_univ=3000)
    cols = raw.close.columns[raw.univ.any(axis=0)]
    d = ec.FactorData(raw.close[cols],raw.ret[cols],raw.mcap[cols],
                      raw.dollarvol[cols],raw.ff,raw.rebal,raw.univ[cols])
    del raw
    gc.collect()
    need(d.close.shape==(6539,10663) and d.ret.columns.equals(cols) and
         d.ret.index.equals(d.close.index), "invalid panel")
    ix = legs.index
    # Rebuild the approved signal targets, ignoring all archived end values in the fill model.
    books = e.holdings(d, legs)
    for name, hist in prev.frozen(ix[:60]).items():
        books[name].update(hist)
    # The only permitted absent targets are IBES's first two pre-signal months.
    for t in ix[:2]:
        need(legs.loc[t,"ibes"] == 0., "unexpected initial IBES history")
        blank = pd.Series(dtype=float)
        books["ibes"].setdefault(t, e.ab.Month(0.,blank,blank,0.,0.,0.,"next_close"))
    targets = np.stack([e.Panel(ix, cols, books[name]).target for name in e.SOURCES],axis=1)
    del books
    gc.collect()
    events = ex.event_panel(d, ROOT/"Data/crsp_clean_daily.parquet")
    e.log("Events read:", int(events.sum()))
    # Audit claims from the archived order books against the actual execution panel.
    for key, session in [(87771,"2015-02-02"),(77173,"2015-04-27")]:
        e.log("Event", key, session, bool(events[d.ret.index.get_loc(session),cols.get_loc(key)]))
    i = d.close.index.get_loc(ix[60])+1
    valid = np.isfinite(d.close.iloc[i]) & (d.close.iloc[i]>0)
    e.log("Opening net issuance targets without quote:", int(((targets[60,3,:-1]!=0)&~valid.to_numpy()).sum()))
    periods = list(ex.periods(d,ix,events,targets))
    return d, targets, periods


def unit_history(dates, targets, periods):
    old_stocks = np.zeros_like(targets[0])
    carry = np.zeros(5)
    rows = []
    for order, window in zip(targets,periods,strict=True):
        _, old_stocks, carry, ls, _, _ = window.advance(order, old_stocks, carry, .001, True)
        rows.append(ls)
    return pd.DataFrame(rows,index=dates,columns=e.SOURCES)


def account(t, w, pos, ls, volume, rate, mix, rf, market, cfg):
    x = pos[:-1]
    long, short = np.maximum(x,0.).sum(), np.maximum(-x,0.).sum()
    tier = np.bincount(mix, weights=np.maximum(-x,0.), minlength=3)
    tier = tier/short if short else np.array([1.,0.,0.])
    buckets = dict(zip(["large","mid","small"],tier))
    p = p03.ledger_month(ls,long,short,abs(pos[-1]),rf,cfg,short_mix=buckets)
    net = p.pop("total_net")
    need(not p["margin_violation"] and 1+net>0., "margin or bankruptcy")
    p.update(formation_date=t,month=str(t.to_period("M")+1),v0=net,v10=.9*net+.1*market,
             mkt=market,turnover=volume*.5,trade_cost=rate*volume,
             mix_large=tier[0],mix_mid=tier[1],mix_small=tier[2],lev=1.)
    p.update(dict(zip(prev.WEIGHTS,w,strict=True)))
    return p

def replay(d, targets, periods, legs):
    dates = legs.index[60:]
    base, four = old.weights(legs)
    cash = base.copy()
    cash[:,2] = 0.
    need((four[:,2]==0).all() and np.allclose(four.sum(1),1.,atol=1e-12,rtol=0.),"WQ budget")
    alloc = np.stack([base,four,cash]*2)
    keys = [(m,s) for m in prev.MODES for s in old.ALL]
    need(prev.MODES==("fixed","stress") and old.ALL==("base","four_iv","drop_wq"), "order")
    rates = np.repeat([.001,.002],3)
    last = np.zeros((len(keys),targets.shape[-1]))
    carry = np.zeros(len(keys))
    cfg, tier = e.M.c1.load_cap_configs()["PB"], e.tiers(d,dates)
    rf, market = [e.M.p01.rf_monthly(x.astype(float)) for x in (d.ff.rf,d.ff.mkt)]
    rows, checks = [], []
    for j,t in enumerate(dates):
        m = t.to_period("M")+1
        desired = alloc[:,j] @ targets[j+60]
        held, end, later, ls, volume, detail = periods[j+60].advance(desired,last,carry,rates,True)
        if j==1:
            k = d.close.columns.get_loc(77488)
            e.log("77488: valid close, previous held, inventory unchanged",
                  bool(periods[j+60].valid[k]), bool(last[0,k]), bool(last[0,k]==held[0,k]))
        for i,(mode,spec) in enumerate(keys):
            p = account(t,alloc[i,j],held[i],ls[i],volume[i],rates[i],tier[j],
                        float(rf.loc[m]),float(market.loc[m]),cfg)
            p.update(mode=mode,spec=spec,unfilled_abs=np.abs(desired[i]-held[i]).sum())
            rows.append(p)
            checks.append(dict(mode=mode,spec=spec,month=str(m),**{k:v[i] for k,v in detail.items()}))
        last,carry = end,later
    return pd.DataFrame(rows), pd.DataFrame(checks)


def main(out):
    sources, ref = inputs()
    e.log("Building common targets")
    d,targets,windows = build(ref)
    legs = unit_history(ref.index,targets,windows)
    e.log("Corrected sleeve histories",len(legs))
    monthly, checks = replay(d,targets,windows,legs)
    del d,targets,windows
    gc.collect()
    stats,pairs,deleted = old.summarize(monthly,out)
    for name,frame in dict(legs=legs.reset_index(),monthly=monthly,checks=checks,
                           summary=stats,pairs=pairs,leave_year=deleted).items():
        frame.to_csv(out/(name+".csv"),index=False)
    outputs = {p.name:sha(p) for p in sorted(out.glob("*.csv"))}
    need(len(outputs)==7, "missing reports")
    (out/"manifest.json").write_text(json.dumps(dict(sources=sources,outputs=outputs),indent=2),
                                     encoding="utf8")
    out.rename(OUT)
    e.log("Saved for independent verification")


if __name__=="__main__":
    if sys.argv[1:]==["--test"]:
        ex.test()
        print("Missing price, long/short settlements, NAV, carry and resumption: PASS")
    else:
        need(len(sys.argv)==1 and not OUT.exists(),"output already present or invalid arguments")
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            dest = Path(tmp)/"stage"
            dest.mkdir()
            main(dest)
