"""Compare a dedicated IPCA6 account with a common stock risk layer."""
import gc
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE/"out"
sys.path.insert(0,str(ROOT))
from results.ipca_budget_20261215 import run as b
from results.ipca_overlay_20261215 import risk
from exp_combo_methods import rolling_alloc
from ipca_portfolio import tangency_ls
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd

BASE, q, e, sha, need = b.BASE, b.q, b.e, b.sha, b.need
SPECS = (BASE,"three_raw","three_diag","three_full","four_raw","four_diag","four_full")
EDGES = [(BASE,s) for s in SPECS[1:]] + [
    ("three_raw","three_full"), ("four_raw","four_full"),
    ("three_diag","three_full"), ("four_diag","four_full"),
    ("three_raw","four_raw"), ("three_full","four_full")]


def frozen():
    manifest, audit = b.OUT/"manifest.json", b.OUT/"audit.json"
    m, a = [json.loads(p.read_bytes()) for p in (manifest,audit)]
    need(a["status"]=="PASS" and a["manifest_hash"]==sha(manifest),"capital study not verified")
    report = json.loads((b.HERE/"scoring/sources.json").read_bytes())
    need(report["manifest"]==sha(manifest) and report["audit"]==sha(audit)
         and report["publisher"]==sha(b.HERE/"publish.py")
         and report["publisher_at_replay"]==m["sources"]["results/ipca_budget_20261215/publish.py"],
         "capital report version mismatch")
    src, ref, inherited = b.sources(HERE)
    for key, digest in m["sources"].items():
        if key=="results/ipca_budget_20261215/publish.py":
            src[key] = sha(ROOT/key)
            continue
        if key not in src:
            src[key] = sha(ROOT/key)
        need(src[key]==digest,key)
    for path in (b.HERE.parent/"k6_adoption_20261215/verify.py",b.HERE/"scoring/sources.json"):
        src[path.relative_to(ROOT).as_posix()] = sha(path)
    for path in (manifest,audit,b.OUT/"legs.csv",b.OUT/"monthly.csv",b.OUT/"checks.csv"):
        src[path.relative_to(ROOT).as_posix()] = sha(path)
        if path.suffix==".csv":
            need(sha(path)==m["outputs"][path.name],path.name)
    return src,ref,inherited,m["local_cache_sha256"]


def inputs(d,dates,base,periods,key):
    if not b.CACHE.exists():
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            b.rebuild(d,base,dates,Path(tmp))
    need(sha(b.CACHE)==key,"wrong local K6 cache")
    with np.load(b.CACHE,allow_pickle=False) as data:
        cache = SimpleNamespace(**dict(data))
    np.testing.assert_array_equal(cache.dates,dates.asi8)
    np.testing.assert_array_equal(cache.cols,d.close.columns)
    need(cache.cov.shape==(6,6) and len(cache.sizes)==len(dates)
         and cache.sizes.sum()==len(cache.mu)==len(cache.p)==len(cache.B),"cache dimensions")
    k6 = np.zeros_like(base[:,4])
    ols = np.zeros_like(k6)
    groups = []
    L = np.linalg.cholesky(cache.cov)
    for j,sl in enumerate(np.split(np.arange(len(cache.p)),np.cumsum(cache.sizes)[:-1])):
        p, B, mu = cache.p[sl],cache.B[sl],cache.mu[sl]
        need(np.unique(p).size==len(p) and min(p)>=0 and max(p)<len(cache.cols),"stock keys")
        k6[j,p] = tangency_ls(mu,B,cache.cov,cache.d[p])
        ols[j,p] = mu/np.abs(mu).sum()
        groups.append((p,B@L))
    np.testing.assert_allclose(np.abs(ols).sum(1),1.,rtol=0,atol=1e-12)
    price = d.close.iloc[d.close.index.get_indexer(dates)+1].to_numpy()
    valid = np.isfinite(price)&(price>0)
    base[:,4,:] = k6
    base[:,4,:-1] *= valid
    # Stock-only OLS has no price-based cross-sectional rescaling.
    legs = q.unit_history(dates,base,periods)
    ref = pd.read_csv(b.OUT/"legs.csv",float_precision="round_trip")
    need(pd.DatetimeIndex(ref.formation_date).equals(dates),"calendar")
    np.testing.assert_allclose(legs,ref[list(legs)],atol=1e-12,rtol=0)
    old = np.zeros_like(ols[:1])
    carry = np.zeros(1)
    history = []
    for w,window in zip(ols,periods,strict=True):
        _,old,carry,ls,_,_ = window.advance(w[None,:],old,carry,.001,True)
        history.append(ls[0])
    legs["ols"] = history
    return legs,ols,groups,cache.d,cache.fallback


def decisions(d,dates,base,periods):
    # Recover original pre-fill signals. Next-close masks belong to fills only.
    proxy = np.zeros_like(base[:,:4,:-1])
    cols = d.close.columns
    def put(j,k,w):
        p = cols.get_indexer(w.index)
        need(len(p)>0 and min(p)>=0 and w.index.is_unique,"proxy keys")
        proxy[j,k,p] = w.to_numpy(float)
    u = e.u
    z,hist = e.ab.signals(d)
    scores = e.ab.composite(z,e.ab.trailing_mix(hist,"ih","iv36",d.rebal[:-1]),"ih",False)
    core = u.targets(d,"core",scores.reindex(d.rebal),1,10,"equal",{})
    from results.four_sleeves_20261214.books import proxy as daily_proxy
    vol = e.ab.ecm.realized_vol(daily_proxy(SimpleNamespace(d=d),core,"both"),dates,126)
    scale = (.12/vol).clip(upper=1.5).where(vol.notna(),1.)
    for j,t in enumerate(dates):
        put(j,0,core[t]*scale.loc[t])
    del z, hist, scores, core
    rev = e.bt.prev.revision
    scores = next(x for k,_,_,x in rev.variants(d,rev.load(d)) if k=="base")
    ibes = u.targets(d,"ibes",scores,1,20,"equal",{})
    for j,t in enumerate(dates[2:],2):
        put(j,1,ibes[t])
    del ibes, scores
    gc.collect()
    scores = next(u.issuance(d,u.shares(d)))[3]
    issuance = u.targets(d,"neissQ",scores,3,10,"equal",{})
    del scores
    gc.collect()
    for j in range(60,len(dates)):
        t = dates[j]
        if t.month%3==0:
            put(j,3,issuance[t])
        else:
            # The previous quarterly book is drifted through this decision
            # close only. The next execution day is excluded from all inputs.
            window = periods[j-1]
            r = window.current[:-1]
            stock = base[j-1,3,:-1]
            x = stock*(1+r)
            x[window.events[:-1,:-1].any(axis=0)] = 0.
            proxy[j,3] = x/(1+stock@r)
    for j in range(60,len(dates)):
        t = dates[j]
        for k in ([0,1,3] if t.month%3==0 else [0,1]):
            valid = periods[j].valid[:-1]
            np.testing.assert_allclose(proxy[j,k,valid],base[j,k,:-1][valid],rtol=0,atol=1e-10)
    return proxy


def budgets(legs):
    def iv(extra):
        pnl = legs[["ih","ibes","neissQ",*extra]]
        w = rolling_alloc(pnl,"iv",warmup=60,reest=6,vol_win=36).iloc[60:].to_numpy()
        if not extra:
            w = np.column_stack((w,np.zeros(len(w))))
        return np.insert(w,2,0.,axis=1)
    w = np.stack([iv(["ipca"])]+[iv([])]*3+[iv(["ols"])]*3)
    np.testing.assert_allclose(w.sum(2),1.,atol=1e-12,rtol=0)
    need((w>=0).all() and not w[:,:,2].any(),"allocation")
    return w


def replay(d,base,periods,legs,ols,groups,var,fallback,proxy):
    dates = legs.index[60:]
    weights = budgets(legs)
    keys = [(m,s) for m in ("fixed","stress") for s in SPECS]
    rates = np.repeat([.001,.002],len(SPECS))
    last = np.zeros((len(keys),base.shape[-1]))
    carry = np.zeros(len(keys))
    rf,market,tier,cfg = b.ch.account_data(d,dates)
    rows,checks,diag = [],[],[]
    for i,t in enumerate(dates):
        j,m = i+60,t.to_period("M")+1
        w = weights[:,i]
        desired = [w[0]@base[j]]
        for a in (1,4):
            start = w[a,:4]@proxy[j]+w[a,4]*ols[j,:-1]
            order = w[a,:4]@base[j,:4]+w[a,4]*ols[j]
            gap = np.abs(order[:-1]-start).sum()
            for spec in SPECS[a:a+3]:
                delta,detail = risk.tilt(start,*groups[j],var,fallback,spec.split("_")[1])
                trade = order.copy()
                trade[:-1] += delta
                desired.append(trade)
                diag.append(dict(spec=spec,month=str(m),proxy_gap=gap,
                                 gross_target=np.abs(trade[:-1]).sum(),**detail))
        orders = np.tile(np.stack(desired),(2,1))
        held,last,carry,ls,vol,detail = periods[j].advance(orders,last,carry,rates,True)
        for k,(mode,s) in enumerate(keys):
            budget = w[k%len(SPECS)]
            row = q.account(t,budget,held[k],ls[k],vol[k],rates[k],tier[i],
                            float(rf.loc[m]),float(market.loc[m]),cfg)
            rows.append(dict(**row,spec=s,mode=mode,weight_ols=budget[4] if s in SPECS[4:] else 0.,
                             unfilled_abs=np.abs(orders[k]-held[k]).sum()))
            checks.append(dict(spec=s,mode=mode,month=str(m),**{n:v[k] for n,v in detail.items()}))
    return pd.DataFrame(rows),pd.DataFrame(checks),pd.DataFrame(diag)


def main(out):
    src,ref,inherited,key = frozen()
    e.log("Restoring audited K6 exposures and execution panel")
    d,base,periods = b.ch.shared(ref,inherited)
    legs,ols,groups,var,fallback = inputs(d,ref.index,base,periods,key)
    e.log("Reconstructing decision-close weights without fill information")
    proxy = decisions(d,ref.index,base,periods)
    e.log("Replaying three and four sleeves with two risk treatments and controls")
    monthly,checks,diag = replay(d,base,periods,legs,ols,groups,var,fallback,proxy)
    del d,base,periods,proxy,groups,ols
    gc.collect()
    b.finish(out,OUT,monthly,dict(legs=legs.reset_index(),checks=checks,overlay=diag),
             src,key,SPECS,EDGES)


def test():
    risk.test()
    legs = pd.DataFrame(np.random.default_rng(12).normal(0,.01,(80,6)),
                        columns=[*e.SOURCES,"ols"])
    w = budgets(legs)
    legs.loc[60:,"ols"] *= 50
    y = budgets(legs)
    np.testing.assert_array_equal(w[:4],y[:4])
    np.testing.assert_array_equal(w[:,:6],y[:,:6])
    need(y[-1,6,-1]<w[-1,6,-1],"OLS risk")
    legs["ipca"] *= 100
    np.testing.assert_allclose(y[1:],budgets(legs)[1:],atol=0,rtol=0)
    print("Allocation clock and isolation test passed")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1:]==["--test"]:
            test()
        else:
            need(len(sys.argv)==1 and not OUT.exists(), "arguments or archive")
            main(Path(tempfile.mkdtemp(prefix="stage_",dir=HERE)))
