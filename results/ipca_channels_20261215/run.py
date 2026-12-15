"""Run after independent review, from the project root. Account data are aggregated."""
import gc
import json
from pathlib import Path
import sys
from unittest.mock import patch
HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE/"out"
sys.path.insert(0,str(ROOT))
from results.ipca_four_review_20261215 import run as prior
from results.ipca_channels_20261215 import model
from results.ipca_channels_20261215.model import SPECS,EDGES,need
import pandas as pd
import numpy as np
import pyarrow.dataset as ds
from threadpoolctl import threadpool_limits
q,e,bt,sha = prior.q,prior.e,prior.bt,prior.sha


def save(out,name,obj):
    (out/(name+".json")).write_text(json.dumps(obj,ensure_ascii=False,indent=2,
        allow_nan=False,default=lambda v:v.item()),encoding="utf8")


def validation_windows(d,dates):
    # The archived event loader starts in December 2009. Extend it for the
    # validation alone; don't use the stock book's quarterly sleeve mutation.
    days,cols = d.close.axes
    events = ds.dataset(str(ROOT/"Data/crsp_clean_daily.parquet"),format="parquet").to_table(
        columns=["date","permno","tot_ret","delret"],filter=ds.field("delret").is_valid()).to_pandas()
    events = events[events.delret.notna() & events.permno.isin(cols)].copy()
    events["date"] = pd.to_datetime(events.date)
    events = events[events.date.between(days[0],"2010-01-04")]
    rows,p = days.get_indexer(events.date),cols.get_indexer(events.permno)
    need(min(rows)>=0 and min(p)>=0 and (events.date.dt.year==2007).any()
         and not events.duplicated(["date","permno"]).any(),"validation events")
    actual = d.ret.to_numpy()[rows,p]
    need(actual.dtype==np.float32 and np.isfinite(actual).all(),"validation event precision")
    np.testing.assert_array_equal(actual,events.tot_ret.to_numpy(dtype=np.float32))
    flags = np.zeros((days.get_loc("2010-01-04")+1,len(cols)),bool)
    flags[rows,p] = True
    prices = d.close.to_numpy()
    suspended = np.zeros(len(cols),bool)
    prev = 0
    for t in dates:
        start = days.get_loc(t)+1
        stop = days.get_loc(d.rebal[d.rebal.get_loc(t)+1])+1
        for i in range(prev,start):
            suspended &= ~(np.isfinite(prices[i]) & (prices[i]>0))
            suspended |= flags[i]
        prev = start
        valid = np.isfinite(prices[start]) & (prices[start]>0) & ~flags[start] & ~suspended
        idx = slice(start+1,stop+1)
        returns = ((1.+d.ret.iloc[idx].fillna(0.).to_numpy())-1.).astype(float)
        need(np.isfinite(returns).all() and returns.min()>=-1,"validation returns")
        yield q.ex.Window(np.r_[valid,True],np.column_stack([returns,np.zeros(len(returns))]),
                          np.column_stack([flags[idx],np.zeros(len(returns),bool)]))


def account_data(d,dates):
    rf,mkt = [e.M.p01.rf_monthly(x.astype(float)) for x in (d.ff.rf,d.ff.mkt)]
    return rf,mkt,e.tiers(d,dates),e.M.c1.load_cap_configs()["PB"]


def standalone(d,dates,known,periods,orders,labels):
    last = np.zeros((len(labels),len(d.close.columns)+1))
    carry = np.zeros(len(labels))
    rf,mkt,tier,cfg = account_data(d,dates)
    w = np.array([0.,0.,0.,0.,1.])
    for j,(t,window,target) in enumerate(zip(dates,periods,orders,strict=True)):
        m = t.to_period("M")+1
        held,last,carry,ls,vol,check = window.advance(target,last,carry,.001,True)
        for i,label in enumerate(labels):
            row = q.account(t,w,held[i],ls[i],vol[i],.001,tier[j],float(rf.loc[m]),float(mkt.loc[m]),cfg)
            yield dict(**row,spec=label,date=t,settled=known.loc[t],
                       unfilled_abs=np.abs(target[i]-held[i]).sum(),
                       **{("settled_count" if k=="settled" else k):v[i] for k,v in check.items()})


def diagnostics(frame,ref):
    tab = frame.pivot(index="date",columns="spec",values="v0")
    rf = frame.groupby("date").rf.first()
    e0 = tab.sub(rf,axis=0)
    need(np.isfinite(e0).all().all(),"common sample")
    def sr(x):
        return np.sqrt(12)*x.mean(axis=-2)/x.std(axis=-2,ddof=1)
    x = e0.to_numpy()
    base = list(tab).index(ref)
    result = pd.DataFrame(dict(spec=tab.columns,sharpe=sr(x),delta=sr(x)-sr(x)[base],
                               cagr=np.expm1(12*np.log1p(tab).mean()).values))
    n = len(x)
    rng = np.random.default_rng(20261215)
    for block in [6,12]:
        starts = rng.integers(n,size=(5000,(n+block-1)//block,1))
        ix = (starts+np.arange(block)).reshape(5000,-1)[:,:n]%n
        sample = sr(x[ix])
        result[[f"lo{block}",f"hi{block}"]] = np.quantile(
            sample-sample[:,[base]],[.025,.975],axis=0).T
        result[f"wins{block}"] = np.bincount(sample.argmax(1),minlength=x.shape[1])/len(ix)
    for yr in tab.index.year.unique():
        result[f"omit{yr}"] = sr(x[tab.index.year!=yr])
    return result


def select(d,z,names,known,risks,beta,out):
    val = z[z.t.between("2007-01-01","2009-11-30")].copy()
    dates = pd.DatetimeIndex(sorted(val.t.unique()))
    need(dates.to_period("M").equals(pd.period_range("2007-01","2009-11",freq="M"))
         and known.loc[dates].max()==pd.Timestamp("2010-01-04"),"validation boundary")
    cols = d.close.columns
    extra = {}
    for tag in list(risks):
        if tag.startswith("long_"):
            extra[tag] = risks.pop(tag)
    joint = {**risks,**extra}
    def orders():
        for t,g in val.groupby("t"):
            p = cols.get_indexer(g.permno)
            need(min(p)>=0,"validation keys")
            x = g[names].to_numpy(float)
            target = np.zeros((len(joint),len(cols)+1))
            for i,r in enumerate(joint.values()):
                target[i,p] = model.weights(x,beta,r,p)
            yield target
    accounts = pd.DataFrame(standalone(d,dates,known,validation_windows(d,dates),orders(),list(joint)))
    accounts[accounts.spec.isin(extra)].to_csv(out/"tolerance.csv",index=False)
    frame = accounts[accounts.spec.isin(risks)]
    frame.to_csv(out/"validation.csv",index=False)
    grid = diagnostics(frame,"k09")
    grid.to_csv(out/"grid.csv",index=False)
    winner = grid.loc[grid.sharpe.idxmax(),"spec"]
    save(out,"selection",dict(winner=winner,validation_sha256=sha(out/"validation.csv"),
         grid_sha256=sha(out/"grid.csv"),last_settlement="2010-01-04"))
    print("Sealed K choice",winner,flush=True)
    return winner


def budgets(legs):
    values = []
    for s in SPECS:
        h = legs[list(prior.current.SOURCES)].copy()
        if s!="four_iv":
            h["ipca"] = legs[s]
        h.index = h.index.to_period("M")+1
        w = prior.current.sleeve_weights(h.iloc[:-1])
        need(w.index.equals(h.index[60:]-1),"budget alignment")
        w.insert(2,"pit",0.)
        values.append(w.to_numpy())
    return np.stack(values)


def replay(d,targets,periods,legs,plans):
    dates = legs.index[60:]
    w = budgets(legs)
    keys = [(m,s) for m in ("fixed","stress") for s in SPECS]
    rates = np.repeat([.001,.002],len(SPECS))
    last = np.zeros((len(keys),targets.shape[-1]))
    carry = np.zeros(len(keys))
    rf,mkt,tier,cfg = account_data(d,dates)
    rows,checks = [],[]
    for j,t in enumerate(dates):
        m = t.to_period("M")+1
        new = w[:,j,:4]@targets[j+60,:4]+w[:,j,4,None]*plans[j+60]
        desired = np.tile(new,(2,1))
        held,last,carry,ls,vol,detail = periods[j+60].advance(desired,last,carry,rates,True)
        for i,(mode,s) in enumerate(keys):
            row = q.account(t,w[i%len(SPECS),j],held[i],ls[i],vol[i],rates[i],
                            tier[j],float(rf.loc[m]),float(mkt.loc[m]),cfg)
            rows.append(dict(**row,mode=mode,spec=s,unfilled_abs=np.abs(desired[i]-held[i]).sum()))
            checks.append(dict(mode=mode,spec=s,month=str(m),**{k:v[i] for k,v in detail.items()}))
    return pd.DataFrame(rows),pd.DataFrame(checks)


def summarize(monthly,out):
    stats,pairs,removed = [],[],[]
    for a,b in EDGES:
        subset = (a,b,"dynamic" if a=="four_iv" else "four_iv")
        with patch.object(q.old,"ALL",subset):
            tab,p,y = q.old.summarize(monthly[monthly.spec.isin(subset)],out)
        stats.append(tab[tab.spec.isin([a,b] if not stats else [b])])
        pairs.append(p)
        removed.append(y)
    e.ab.attribution(monthly,out)
    paired = pd.concat(pairs,ignore_index=True)
    family = paired["mode"].eq("fixed") & paired.portfolio.eq("v10") & paired.period.eq("full") & paired.block.eq(12)
    need(family.sum()==len(EDGES),"Holm family")
    paired.loc[family,"holm"] = bt.metrics._holm(paired.loc[family,"p"].to_numpy())
    return pd.concat(stats,ignore_index=True),paired,pd.concat(removed,ignore_index=True)


def main(out):
    src,ref = q.inputs()
    archive = q.OUT/"manifest.json"
    need(sha(archive)==prior.PIN and src==json.loads(archive.read_bytes())["sources"],"pinned inputs")
    need(sha(prior.TARGETS)=="57b8507ae8e36621766aa8ae3a03da1a82e625ec8d391a175dc551b0a6a125d2","archive")
    upstream = src.copy()
    for path in [archive,prior.TARGETS,Path(prior.__file__),HERE/"PREREG.md",*sorted(HERE.glob("*.py")),
                 ROOT/"Data/Compustat/clean/comp_funda.parquet",ROOT/"Data/Compustat/link.parquet",
                 *(ROOT/(f+".py") for f in ("ipca_full","ipca_kselect","ipca_portfolio","strategy_current",
                                           "compare_strategy","characteristics","factor_eval","walkforward_protocol"))]:
        src[path.relative_to(ROOT).as_posix()] = sha(path)
    e.log("Shared four-sleeve formation and settlement panel")
    d,base,periods = shared(ref,upstream)
    dates,cols = ref.index,d.close.columns
    e.log("Rebuilding full K9 and financial inputs")
    import data_loader as dl
    me = dl.crsp_monthend_me(decisions=d.rebal)
    with patch.object(model.ch,"crsp_monthend_me",side_effect=lambda decisions:me.copy()):
        z,train,names,known,old,info,log = model.build(d,dates,prior.TARGETS)
    del me
    save(out,"financial",info)
    save(out,"groups",model.GROUPS)
    risks,betas = model.fit_set(train,names,cols,log)
    pd.DataFrame(log).to_csv(out/"fits.csv",index=False)
    longer = {}
    extra_log = []
    for row in log:
        tag = row["spec"]
        if tag in risks and not row["converged"]:
            longer["long_"+tag] = model.risk(train,names,cols,row["k"],"long_"+tag,extra_log,1000)
    pd.DataFrame(extra_log).to_csv(out/"tolerance_fits.csv",index=False)
    winner = select(d,z,names,known,{**risks,**longer},betas["financial"],out)
    plans,coverage,coefs = model.targets(z,names,known,cols,dates,old,risks,betas,winner)
    del z,train,old
    gc.collect()
    price = d.close.iloc[d.close.index.get_indexer(dates)+1].to_numpy()
    mask = ~np.isfinite(price)|(price<=0)
    coverage["quote_masked_gross"] = np.einsum("ijk,ik->ij",np.abs(plans[:,1:,:-1]),mask).ravel()
    plans[:,:,:-1] *= (np.isfinite(price)&(price>0))[:,None,:]
    np.testing.assert_allclose(plans[:,0],base[:,4],rtol=0,atol=1e-9)
    plans[:,0] = base[:,4]
    rows = standalone(d,dates,known,periods,plans,SPECS)
    first = pd.DataFrame([next(rows) for _ in range(58*len(SPECS))])
    need(first.settled.max()==pd.Timestamp("2014-12-01"),"pre-2015 check")
    first.to_csv(out/"pre.csv",index=False)
    diagnostics(first,"financial").to_csv(out/"pre_summary.csv",index=False)
    save(out,"freeze",{p.name:sha(p) for p in sorted(out.iterdir())})
    e.log("Sealed pre-2015 accounts")
    full = pd.concat([first,pd.DataFrame(rows)],ignore_index=True)
    legs = q.unit_history(dates,base,periods)
    unit = full.pivot(index="date",columns="spec",values="ls_net").loc[dates]
    np.testing.assert_allclose(unit.four_iv,legs.ipca,rtol=0,atol=1e-12)
    legs[list(SPECS[1:])] = unit[list(SPECS[1:])]
    monthly,checks = replay(d,base,periods,legs,plans)
    del d,base,periods,plans
    gc.collect()
    e.log("Joint accounts complete, paired inference")
    for name,frame in dict(legs=legs.reset_index(),monthly=monthly,checks=checks,standalone=full,
                           coverage=coverage,coefficients=coefs).items():
        frame.to_csv(out/(name+".csv"),index=False)
    finish(out,monthly,src)


def finish(out,monthly,src):
    stats,pairs,deleted = summarize(monthly,out)
    for name,frame in dict(summary=stats,pairs=pairs,leave_year=deleted).items():
        frame.to_csv(out/(name+".csv"),index=False)
    outputs = {p.name:sha(p) for p in sorted(out.iterdir())}
    save(out,"manifest",dict(sources=src,outputs=outputs,contrasts=EDGES))
    out.rename(OUT)
    print("Saved for independent review")


def shared(ref,src):
    # Cache only the upstream, already settled target matrices, locally and immutably.
    import hashlib
    import tempfile
    key = hashlib.sha256(json.dumps(src,sort_keys=True).encode()).hexdigest()
    cache = Path(tempfile.gettempdir())/("alpha-four-"+key+".npy")
    stamp = cache.with_suffix(".sha256")
    if not stamp.exists():
        d,base,periods = q.build(ref)
        np.save(cache,base,allow_pickle=False)
        stamp.write_text(sha(cache),encoding="ascii")
        return d,base,periods
    need(sha(cache)==stamp.read_text(encoding="ascii"),"cache")
    raw = e.ab.ecm.prepare(None,None,top_univ=3000)
    cols = raw.close.columns[raw.univ.any(axis=0)]
    d = e.ab.ecm.FactorData(raw.close[cols],raw.ret[cols],raw.mcap[cols],raw.dollarvol[cols],
                            raw.ff,raw.rebal,raw.univ[cols])
    del raw
    gc.collect()
    base = np.load(cache,allow_pickle=False)
    flags = q.ex.event_panel(d,ROOT/"Data/crsp_clean_daily.parquet")
    return d,base,list(q.ex.periods(d,ref.index,flags,base))


def test():
    prior.test()
    x = np.random.default_rng(11).normal(size=(90,3))
    x[0:69,1] = np.nan
    r = model.Risk(None,None,np.full(3,.06),np.zeros(3,bool),.01)
    idx = np.arange(80)
    var,ok = model.dynamic(x,idx,r,np.arange(3))
    need(ok.tolist()==[True,False,True] and var[1]==.06,"insufficient fallback")
    x[80:] = 1e6
    x[:20] = 1e6
    np.testing.assert_array_equal(var,model.dynamic(x,idx,r,np.arange(3))[0])
    np.testing.assert_allclose(var[0],(60*x[20:80,0].var(ddof=1)+.24)/84)
    print("D window and settlement mutation passed")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1:]==["--test"]:
            test()
        else:
            need(len(sys.argv)==1 and not OUT.exists(),"arguments or archive")
            import tempfile
            stage = Path(tempfile.mkdtemp(prefix="stage_",dir=HERE))
            main(stage)
