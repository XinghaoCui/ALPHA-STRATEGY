"""K6 control and fixed, nested accounting corrections; never overwrite an archive."""
import gc
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE / "out"
sys.path.insert(0, str(ROOT))
from results.ipca_budget_20261215 import run as b
from results.ipca_overlay_20261215 import run as overlay
from results.current_audit_20261216 import signals

ch, q, e, need, sha = b.ch, b.q, b.e, b.need, b.sha
BASE = "four_iv_k6"
SPECS = (BASE, "nav", "carry", "aligned", "labels")
EDGES = [(BASE, "aligned"), (BASE, "nav"), ("nav", "carry"), ("carry", "aligned"), ("aligned","labels")]


def step(window, desired, old, carry, rates, full, account):
    """Dollar invariants use previous capital = 1, month-end BEFORE next fill."""
    held, end, later, ls, vol, checks = window.advance(desired, old, carry, rates, True)
    rows = [account(i, h, r, v) for i, (h, r, v) in enumerate(zip(held, ls, vol, strict=True))]
    net = np.array([x["v0"] for x in rows])
    den = 1 + np.where(full, net, ls)
    need((den > 0).all(), "capital")
    # Unwind Window.advance's trading-only normalization on both queues.
    end *= ((1 + ls) / den)[:, None]
    later *= (1 + ls) / den
    for i, row in enumerate(rows):
        row.update(unfilled_abs=np.abs(desired[i]-held[i]).sum())
    gross = np.abs(held * window.drift).sum(axis=1)
    due = held @ window.carry
    bridge = dict(incoming=carry, pnl=held @ window.current, end=gross, due=due,
                  outgoing=np.abs(end).sum(axis=1), next_due=later,
                  previous=np.abs(old).sum(axis=1), held=np.abs(held).sum(axis=1))
    np.testing.assert_allclose(end*den[:,None], held*window.drift, rtol=0, atol=1e-12)
    np.testing.assert_allclose(later*den, due, rtol=0, atol=1e-12)
    return rows, end, later, checks, bridge


def validate(d, dates, out, base, report):
    from results.ipca_channels_20261215 import model
    me = b.dl.crsp_monthend_me(decisions=d.rebal)
    with patch.object(model.ch, "crsp_monthend_me", side_effect=lambda decisions: me.copy()):
        z, train, names, known, old, info, log = model.build(d, dates, b.prior.TARGETS)
    del me, old
    need(info == json.loads((ch.OUT/"financial.json").read_bytes()), "financial audit")
    ix = d.close.index.get_indexer(train.t) + 1
    p = d.close.columns.get_indexer(train.permno)
    need(min(p)>=0 and min(ix)>0, "training axes")
    price = d.close.to_numpy()[ix,p]
    report.update(training=len(train), train_missing_close=int((~np.isfinite(price)|(price<=0)).sum()),
                  train_last_label=str(known.loc[train.t].max().date()))
    beta = model.fm_ols_b(train, names)
    archive = pd.read_csv(ch.OUT/"coefficients.csv").query("spec == 'selected'")
    np.testing.assert_allclose(archive[names], np.tile(beta,(16,1)), atol=1e-12, rtol=0)
    risks = {f"k{k:02}": model.risk(train,names,d.close.columns,k,f"k{k:02}",log) for k in range(1,14)}
    need(log[6]["converged"] and log[6]["spec"]=="k06", "K6 convergence")
    rank = min(np.linalg.matrix_rank(g[names].to_numpy(float)) for _,g in train.groupby("t"))
    need(rank==13, "identification")
    from results.current_audit_20261216.training import inspect
    clean, beta_full = inspect(d,train,names,out)
    clean_rank = min(np.linalg.matrix_rank(g[names].to_numpy(float)) for _,g in clean.groupby("t"))
    need(clean_rank>=13,f"clean rank {clean_rank}; stop before fitting unidentifiable directions")
    report["clean_min_rank"] = int(clean_rank)
    beta_clean = model.fm_ols_b(clean,names)
    updated = {tag:model.risk(clean,names,d.close.columns,int(tag[1:]),"labels_"+tag,log) for tag in risks}
    need(log[19]["spec"]=="labels_k06" and log[19]["converged"],"repaired K6 convergence")
    pd.DataFrame(log).to_csv(out/"fits.csv",index=False)
    val = pd.date_range("2007-01-01","2009-11-30",freq="ME").to_period("M")
    vd = d.rebal[d.rebal.to_period("M").isin(val)]
    need(vd.to_period("M").equals(val) and known.loc[vd].max()==pd.Timestamp("2010-01-04")
         and known.loc[vd].max()<dates[0], "validation clock")
    rf, market, tier, cfg = ch.account_data(d, vd)
    def orders(t, models, coefficient=beta):
        g = z.loc[z.t==t]
        loc = d.close.columns.get_indexer(g.permno)
        need(len(g)>0 and loc.min()>=0, "membership")
        a = np.zeros((len(models), len(d.close.columns)+1))
        for j, r in enumerate(models):
            a[j,loc] = model.weights(g[names].to_numpy(float),coefficient,r,loc)
        return a
    records = []
    keys = [(variant,k) for variant in ("original","nav","full_rank","labels") for k in risks]
    last, carry = np.zeros((len(keys),base.shape[-1])), np.zeros(len(keys))
    for j,(t,window) in enumerate(zip(vd,ch.validation_windows(d,vd),strict=True)):
        m = t.to_period("M")+1
        def book(i,h,r,v):
            return q.account(t,[0,0,0,0,1],h,r,v,.001,tier[j],float(rf.loc[m]),float(market.loc[m]),cfg)
        original = orders(t,risks.values())
        requested = np.vstack((original, original, orders(t,risks.values(),beta_full),
                               orders(t,updated.values(),beta_clean)))
        rows,last,carry,_,bridge = step(window,requested,last,carry,.001,np.arange(len(keys))>=13,book)
        for i,(variant,k) in enumerate(keys):
            records.append(dict(**rows[i],spec=k,variant=variant,**{s:x[i] for s,x in bridge.items()}))
    frame = pd.DataFrame(records)
    frame.to_csv(out/"validation.csv",index=False)
    raw = np.stack([orders(t,[risks["k06"]])[0] for t in dates])
    from ipca_portfolio import tangency_ls
    digest = json.loads((b.OUT/"manifest.json").read_bytes())["local_cache_sha256"]
    if b.CACHE.exists():
        need(sha(b.CACHE)==digest=="16ed971c716886b9094926aaa98c6a6aa97f06f075a5e9d6458ad2dcc49aefa9","cache")
        with np.load(b.CACHE,allow_pickle=False) as c:
            np.testing.assert_array_equal(c["dates"],dates.asi8)
            np.testing.assert_array_equal(c["cols"],d.close.columns)
            mu,B,D,pos = (c[key] for key in ("mu","B","d","p"))
            compare = np.zeros_like(raw)
            for i,sl in enumerate(np.split(np.arange(len(pos)),np.cumsum(c["sizes"])[:-1])):
                p = pos[sl]
                compare[i,p] = tangency_ls(mu[sl],B[sl],c["cov"],D[p])
            np.testing.assert_allclose(raw,compare,rtol=0,atol=1e-11)
            report["cache_max_error"] = float(np.max(abs(raw-compare)))
    report["k6_targets"] = int(np.count_nonzero(raw))
    report["k6_fallback_mean"] = float(np.abs(raw[60:,:-1][:,risks["k06"].fallback]).sum(1).mean())
    return raw,np.stack([orders(t,[updated["k06"]],beta_clean)[0] for t in dates])


def budgets(legs):
    h = legs[list(b.official.SOURCES)].copy()
    h.index = h.index.to_period("M")+1
    return np.insert(b.official.sleeve_weights(h.iloc[:-1]).to_numpy(),2,0.,axis=1)


def replay(d, dates, panels, weights, windows):
    keys = [(m,s) for m in ("fixed","stress") for s in SPECS]
    rates = np.repeat([.001,.002],len(SPECS))
    last, carry = np.zeros((len(keys),panels[0].shape[-1])), np.zeros(len(keys))
    rf,market,tier,cfg = ch.account_data(d,dates[60:])
    records, checks, bridges = [], [], []
    for j, t in enumerate(dates[60:]):
        m = t.to_period("M")+1
        window = windows[j+60]
        w = np.stack([x[j] for x in weights])
        target = np.stack([a @ x[j+60] for a,x in zip(w,panels,strict=True)])
        # Replacing pre-masked orders with raw ones changes only rejected orders.
        np.testing.assert_allclose(target[0,window.valid],target[1,window.valid],atol=1e-11,rtol=0)
        def book(i,h,r,v):
            return q.account(t,w[i%len(SPECS)],h,r,v,rates[i],tier[j],float(rf.loc[m]),float(market.loc[m]),cfg)
        desired = np.tile(target,(2,1))
        held = np.where(window.valid,desired,last)[:,:-1]
        trades = np.abs(held-last[:,:-1])
        bad = trades[:,window.bad]
        # The last session belongs to next month. Exclude final Dec-25 boundary.
        missing = np.zeros(len(keys),int)
        value = np.zeros(len(keys))
        pos = held.copy()
        stop = len(window.returns)-int(j==len(dates)-61)
        for day in range(stop):
            mask = window.missing[day]
            missing += (pos[:,mask]!=0).sum(axis=1)
            value += np.abs(pos[:,mask]).sum(axis=1)
            pos *= 1+window.returns[day,:-1]
            pos[:,window.events[day,:-1]] = 0.
        rows,last,carry,check,bridge = step(window,desired,last,carry,rates,
                                           np.array([s!=BASE for _,s in keys]),book)
        bridge.update(bad_fills=(bad>0).sum(1),bad_volume=bad.sum(1),
                      bad_targets=(desired[:,:-1][:,window.bad]!=0).sum(1),
                      missing_days=missing,missing_notional_days=value)
        for i,(mode,s) in enumerate(keys):
            key = dict(mode=mode,spec=s,month=str(m))
            records.append(dict(**rows[i],mode=mode,spec=s))
            checks.append(dict(**key,**{k:v[i] for k,v in check.items()}))
            bridges.append(dict(**key,**{k:v[i] for k,v in bridge.items()}))
    return tuple(pd.DataFrame(x) for x in (records,checks,bridges))


def main(out):
    src, ref, inherited = b.sources(HERE)
    for path in [overlay.HERE/"run.py", b.HERE/"publish.py", b.HERE/"verify.py",
                 ch.HERE/"publish.py", ROOT/"portfolio_multifactor_strategy.py",
                 ROOT/"_legacy/_legacy/V2/Compustat/raw/comp_funda.parquet",
                 *[ch.OUT/n for n in ("validation.csv","grid.csv","legs.csv","checks.csv")]]:
        src[path.relative_to(ROOT).as_posix()] = sha(path)
    e.log("Loading one CRSP execution panel")
    import hashlib
    cache_id = hashlib.sha256(json.dumps(inherited,sort_keys=True).encode()).hexdigest()
    cache = Path(tempfile.gettempdir())/("alpha-four-"+cache_id+".npy")
    if cache.exists() and cache.with_suffix(".sha256").exists():
        d, base, windows = ch.shared(ref,inherited)
    else:
        d, base, windows = q.build(ref)
    dates = ref.index
    report = {}
    e.log("Rebuilding financial inputs, OLS and validation grid")
    raw,rebuilt = validate(d,dates,out,base,report)
    gc.collect()
    close = d.close.iloc[d.close.index.get_indexer(dates)+1].to_numpy()
    base[:,4,:] = raw
    base[:,4,:-1] *= (np.isfinite(close)&(close>0))
    legs = q.unit_history(dates,base,windows)
    np.testing.assert_allclose(legs[list(b.official.SOURCES)],b.official.risk_history(),rtol=0,atol=1e-11)
    e.log("Verifying M/I/H, IBES, quarterly selection and execution")
    clean = base.copy()
    clean[:,4] = raw
    core, quarterly = signals.rebuild(d, dates, clean, windows, report)
    for j,window in enumerate(windows):
        np.testing.assert_allclose(clean[j][:,window.valid],base[j][:,window.valid],atol=1e-11,rtol=0)
    extended = clean.copy()
    extended[:,3] = quarterly
    aligned = extended.copy()
    aligned[:,0] = core
    for name, panel, leg in (("carry",extended,"neissQ"),("aligned",aligned,"ih")):
        result = q.unit_history(dates,panel,windows)
        legs[name] = result[leg]
        np.testing.assert_allclose(result.ipca,legs.ipca,atol=1e-11,rtol=0)
        np.testing.assert_allclose(result.ibes,legs.ibes,atol=1e-11,rtol=0)
        if name=="aligned":
            np.testing.assert_allclose(result.neissQ,legs["carry"],atol=1e-11,rtol=0)
    w = budgets(legs)
    carry = legs.assign(neissQ=legs["carry"])
    fixed = carry.assign(ih=legs["aligned"])
    labels = aligned.copy()
    labels[:,4] = rebuilt
    legs["labels"] = q.unit_history(dates,labels,windows).ipca
    alloc = [w,w,budgets(carry),budgets(fixed),budgets(fixed.assign(ipca=legs["labels"]))]
    monthly, checks, bridge = replay(d,dates,[base,clean,extended,aligned,labels],alloc,windows)
    ch.save(out,"diagnostics",report)
    del d,windows,base,extended,clean,aligned,labels
    gc.collect()
    e.log("Net accounts saved; computing registered pairs")
    b.finish(out,OUT,monthly,dict(legs=legs.reset_index(),checks=checks,bridge=bridge),
             src,None,SPECS,EDGES)


def test():
    q.ex.test()
    w = q.ex.Window(np.array([True]),np.array([[.1],[.2]]),np.zeros((2,1),bool))
    rows,end,carry,_,_ = step(w,np.ones((2,1)),np.zeros((2,1)),np.zeros(2),
                              0.,np.array([False,True]),lambda i,h,r,v: dict(v0=r-.05))
    np.testing.assert_allclose(end[:,0],[1.2,1.32/1.05])
    np.testing.assert_allclose(carry,[.2,.22/1.05])
    signals.test()
    print("PASS: NAV, boundary, eligibility, quarterly drift and event tests")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1:]==["--test"]:
            test()
        else:
            need(len(sys.argv)==1 and not OUT.exists(),"archive exists or wrong arguments")
            with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                stage = Path(tmp)/"stage"
                stage.mkdir()
                main(stage)
