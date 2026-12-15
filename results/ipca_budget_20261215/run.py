"""Full K6 accounts with policy-only changes in the top-level allocation."""
import gc
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE/"out"
sys.path.insert(0, str(ROOT))
from results.ipca_channels_20261215 import run as ch
from exp_combo_methods import erc_weights
import data_loader as dl
import strategy_current as official
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

q, e, prior, model, sha, need = ch.q, ch.e, ch.prior, ch.model, ch.sha, ch.need
BASE = "four_iv_k6"
SPECS = (BASE, "cap50", "cap40", "cap60", "half_nav", "cash50", "match50",
         "power00", "power25", "power50", "power75", "blend50", "erc36")
EDGES = [(BASE, s) for s in SPECS[1:]]
CACHE = Path(tempfile.gettempdir())/"alpha-ipca6-exposure-20261215.npz"


def capped(w, limit):
    need(1/len(w) <= limit <= 1 and min(w)>0, "cap infeasible")
    free = np.ones(len(w), bool)
    z = np.zeros_like(w)
    while free.any():
        z[free] = (1-z[~free].sum()) * w[free] / w[free].sum()
        bind = free & (z>limit)
        if not bind.any():
            break
        free[bind] = False
        z[bind] = limit
    np.testing.assert_allclose(z.sum(), 1., rtol=0, atol=1e-12)
    return z


def policies(iv, cov):
    need(np.linalg.eigvalsh(cov).min()>0, "nonpositive covariance")
    cap = capped(iv, .5)
    cash = iv.copy()
    cash[-1] = min(.5, iv[-1])
    scale = min(1., np.sqrt((iv@cov@iv)/(cap@cov@cap)))
    erc = erc_weights(cov)
    np.testing.assert_allclose(erc*(cov@erc)/(erc@cov@erc), .25, atol=1e-6, rtol=0)
    power = [iv**a/(iv**a).sum() for a in (0., .25, .50, .75)]
    w = np.stack([iv, cap, capped(iv,.4), capped(iv,.6), capped(iv,5/9), cash, scale*cap,
                  *power, (iv+.25)/2, erc])
    need(w.shape==(len(SPECS),4) and (w>0).all() and w.sum(1).max()<1+1e-12, "budget")
    return w


def allocate(legs, base):
    history = legs[list(official.SOURCES)].copy()
    history.index = history.index.to_period("M")+1
    weights = official.sleeve_weights(history.iloc[:-1])
    need(weights.index.equals(history.index[60:]-1) and tuple(weights)==official.LEGS, "clock")
    allocations, diagnostics = [], []
    for i, m in enumerate(history.index[60:]):
        j = i+60
        if i%6==0:
            cov = history.iloc[j-36:j].cov().to_numpy()*12
            w = policies(weights.iloc[i].to_numpy(), cov)
            var = (w*(w@cov)).sum(1)
            rc = w*(w@cov)/var[:,None]
        np.testing.assert_allclose(weights.iloc[i],w[0],rtol=0,atol=1e-12)
        alloc = np.insert(w,2,0.,axis=1)
        allocations.append(alloc)
        stocks = base[j,:,:-1]
        before = alloc @ np.abs(stocks).sum(1)
        after = np.abs(alloc@stocks).sum(1)
        for k, spec in enumerate(SPECS):
            diagnostics.append(dict(spec=spec,month=str(m),**dict(zip(official.LEGS,w[k])),
                reserve=max(0.,1.-w[k].sum()),**{"rc_"+s:v for s,v in zip(official.LEGS,rc[k])},
                vol=np.sqrt(var[k]),gross_before=before[k],gross_after=after[k]))
    return np.stack(allocations,axis=1), pd.DataFrame(diagnostics)


def sources(here):
    inherited, ref = q.inputs()
    arc = q.OUT/"manifest.json"
    need(sha(arc)==prior.PIN and inherited==json.loads(arc.read_bytes())["sources"],"upstream")
    manifest = ch.OUT/"manifest.json"
    audit = ch.OUT/"audit.json"
    need(sha(manifest)=="e1774be0a4abfb56464868af511a97deae7f4834e815d4bb990b01fff44f0f62"
         and sha(audit)=="7ae43181e71a90c8ca6ec611402ddd2ba41b72f5c7110e03ca44eb71452c5a67"
         and official.BASELINE==BASE and official.IPCA_K==6, "K6 archive")
    old = json.loads(manifest.read_bytes())
    src = inherited.copy()
    for key, digest in old["sources"].items():
        if key not in src and key not in ("strategy_current.py","compare_strategy.py"):
            need(sha(ROOT/key)==digest, key)
            src[key] = digest
    for name in ("financial.json","fits.csv","coefficients.csv"):
        need(sha(ch.OUT/name)==old["outputs"][name],name)
    for path in [manifest,audit,*(ch.OUT/s for s in ("financial.json","fits.csv","coefficients.csv")),
                 ROOT/"strategy_current.py",ROOT/"compare_strategy.py",official.OUT.parent/"audit.json",
                 *[official.OUT/s for s in ("decision.json","current_monthly.csv","stress_monthly.csv","risk_history.csv")],
                 here/"PREREG.md",*sorted(here.glob("*.py")),HERE/"run.py"]:
        src[path.relative_to(ROOT).as_posix()] = sha(path)
    return src,ref,inherited


def rebuild(d, base, dates, out):
    cols = d.close.columns
    me = dl.crsp_monthend_me(decisions=d.rebal)
    with patch.object(model.ch, "crsp_monthend_me", side_effect=lambda decisions:me.copy()):
        z, train, names, _, old, info, log = model.build(d, dates, prior.TARGETS)
    del me, old
    ch.save(out, "financial", info)
    need(json.loads((out/"financial.json").read_bytes())==json.loads((ch.OUT/"financial.json").read_bytes()),
         "financial inputs changed")
    risk = model.risk(train,names,cols,6,"k06",log)
    beta = model.fm_ols_b(train,names)
    ref = pd.read_csv(ch.OUT/"coefficients.csv").query("spec=='selected'")
    need(len(ref)==16 and log[-1]["converged"],"OLS or K6")
    np.testing.assert_allclose(ref[names],np.tile(beta,(len(ref),1)),rtol=0,atol=1e-12)
    fit = pd.DataFrame(log)
    saved = pd.read_csv(ch.OUT/"fits.csv").set_index("spec")
    for field in ("median","iterations","last_update","condition","k","n","months","securities"):
        np.testing.assert_allclose(fit[field],saved.loc[fit.spec,field],atol=1e-12,rtol=0)
    fit.to_csv(out/"fits.csv",index=False)
    # Keep only formation inputs for the follow-up, locally. No returns in this file.
    groups = z[z.t.isin(dates)].groupby("t")
    need(groups.ngroups==len(dates),"missing exposures")
    positions, exposures, scores, sizes = [], [], [], []
    base[:,4,:] = 0.
    for j,(t,g) in enumerate(groups):
        p = cols.get_indexer(g.permno)
        need(t==dates[j] and min(p)>=0,"membership")
        x = g[names].to_numpy(float)
        base[j,4,p] = model.weights(x,beta,risk,p)
        exposures.append(x@risk.gamma)
        scores.append(x@beta)
        positions.append(p)
        sizes.append(len(p))
    price = d.close.iloc[d.close.index.get_indexer(dates)+1].to_numpy()
    base[:,4,:-1] *= np.isfinite(price)&(price>0)
    with tempfile.NamedTemporaryFile(dir=CACHE.parent, suffix=".npz", delete=False) as tmp:
        np.savez(tmp, dates=dates.asi8, cols=cols.to_numpy(dtype=np.int64),
                 p=np.concatenate(positions), B=np.vstack(exposures), mu=np.concatenate(scores),
                 sizes=sizes, cov=risk.cov, d=risk.d, fallback=risk.fallback)
    Path(tmp.name).replace(CACHE)
    return sha(CACHE)


def summarize(monthly, out, specs, edges):
    stats,pairs,deleted = [],[],[]
    seen = set()
    for old, new in edges:
        with patch.object(q.old,"ALL",(old,new)):
            tab,p,y = q.old.summarize(monthly[monthly.spec.isin([old,new])],out)
        stats.append(tab[~tab.spec.isin(seen)])
        seen.update([old,new])
        pairs.append(p)
        deleted.append(y)
    e.ab.attribution(monthly,out)
    paired = pd.concat(pairs,ignore_index=True)
    family = (paired["mode"].eq("fixed") & paired.portfolio.eq("v10")
              & paired.period.eq("full") & paired.block.eq(12))
    need(seen==set(specs) and family.sum()==len(edges),"Holm family")
    paired.loc[family,"holm"] = ch.bt.metrics._holm(paired.loc[family,"p"].to_numpy())
    return pd.concat(stats,ignore_index=True),paired,pd.concat(deleted,ignore_index=True)


def finish(out, dest, monthly, tables, src, cache, specs, edges):
    for name,frame in dict(monthly=monthly,**tables).items():
        frame.to_csv(out/(name+".csv"),index=False)
    stats, pairs, deleted = summarize(monthly, out, specs, edges)
    for name,frame in dict(summary=stats,pairs=pairs,leave_year=deleted).items():
        frame.to_csv(out/(name+".csv"),index=False)
    outputs = {p.name:sha(p) for p in sorted(out.iterdir())}
    ch.save(out, "manifest", dict(sources=src,outputs=outputs,contrasts=edges,local_cache_sha256=cache))
    out.rename(dest)
    e.log("Saved for independent verification")


def main(out):
    src, ref, inherited = sources(HERE)
    e.log("Shared K6 input panel")
    d, base, periods = ch.shared(ref, inherited)
    e.log("Reconstructing selected K6 and cross-checking K9 archive")
    cache = rebuild(d,base,ref.index,out)
    gc.collect()
    legs = q.unit_history(ref.index,base,periods)
    frozen = official.risk_history()
    need((legs.index.to_period("M")+1).equals(frozen.index),"month labels")
    np.testing.assert_allclose(legs[list(official.SOURCES)],frozen,rtol=0,atol=1e-12)
    alloc, budget = allocate(legs,base)
    e.log("Replaying both costs for 13 capital policies")
    with patch.object(prior,"SPECS",SPECS), patch.object(prior,"budgets",return_value=alloc):
        monthly, checks = prior.replay(d,base,periods,legs)
    del d, base, periods
    gc.collect()
    e.log("Paired inference")
    finish(out,OUT,monthly,dict(legs=legs.reset_index(),budget=budget,checks=checks),
           src,cache,SPECS,EDGES)


def test():
    q.ex.test()
    np.testing.assert_allclose(capped(np.array([.85,.11,.03,.01]),.4),[.4,.4,.15,.05])
    x = pd.DataFrame(np.random.default_rng(41).normal(0,.02,(80,5)),columns=e.SOURCES,
                     index=pd.date_range("2010-01-31",periods=80,freq="ME"))
    x.ipca *= .12
    t = np.zeros((len(x),5,4))
    w, b = allocate(x,t)
    x["pit"] *= 100
    np.testing.assert_array_equal(w,allocate(x,t)[0])
    x.loc[x.index[60]:,"ipca"] *= 10
    fresh,_ = allocate(x,t)
    np.testing.assert_array_equal(w[:,:6],fresh[:,:6])
    need(w[0,6,4]>fresh[0,6,4] and not w[:,:,2].any(), "timing")
    need((w[1,:,-1]<=.5).all() and np.all(w[5].sum(1)<1), "caps")
    v = b.pivot(index="month", columns="spec",values="vol")
    np.testing.assert_allclose(v.match50,np.minimum(v.cap50,v[BASE]))
    print("Timing, budgets, risk targeting, blocked orders and events passed")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1:]==["--test"]:
            test()
        else:
            need(len(sys.argv)==1 and not OUT.exists(), "arguments or existing results")
            main(Path(tempfile.mkdtemp(prefix="stage_",dir=HERE)))
