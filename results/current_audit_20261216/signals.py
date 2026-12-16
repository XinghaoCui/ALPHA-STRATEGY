"""Reconstruct decisions; a continuation is a stock quantity, never a new ranking."""
import gc
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from results.ipca_budget_20261215 import run as b

q, e, need, ec = b.q, b.e, b.need, b.e.ab.ecm


def full_windows(d, dates, report):
    # Include the entire Core risk warmup, beyond the historical Dec-09 event loader.
    days,cols = d.close.axes
    match = ds.dataset(str(b.ROOT/"Data/crsp_clean_daily.parquet"),format="parquet")
    raw = match.to_table(columns=["date","permno","delret","ret","tot_ret"],
                         filter=ds.field("delret").is_valid()).to_pandas().dropna(subset=["delret"])
    events = raw[raw.permno.isin(cols)]
    i,j = days.get_indexer(events.date),cols.get_indexer(events.permno)
    need(min(i)>=0 and min(j)>=0 and not events.duplicated(["date","permno"]).any(),"events")
    np.testing.assert_array_equal(d.ret.to_numpy()[i,j],events.tot_ret.to_numpy(np.float32))
    calc = (1+events.ret.fillna(0.))*(1+events.delret)-1
    report["event_formula_error"] = float(np.max(abs(events.tot_ret-calc)))
    report["event_rows"] = len(events)
    flags = np.zeros(d.close.shape,bool)
    flags[i,j] = True
    # Verify execution-day prices against the native CIZ flags on actual source rows.
    pos = days.get_indexer(dates)+1
    fills = days[pos]
    quotes = match.to_table(columns=["date","permno","prcflg","adjclose","vol","exchcd"],
                            filter=ds.field("date").isin(fills.to_numpy())).to_pandas()
    quotes = quotes[quotes.permno.isin(cols) & quotes.exchcd.isin([1,2,3])]
    x,y = fills.get_indexer(quotes.date),cols.get_indexer(quotes.permno)
    need(min(x)>=0 and min(y)>=0 and not quotes.duplicated(["date","permno"]).any(),"quote keys")
    tradable = np.zeros((len(dates),len(cols)),bool)
    tradable[x,y] = (quotes.prcflg.eq("TR") & quotes.vol.gt(0)).fillna(False)
    px = d.close.iloc[pos].to_numpy()
    bad = np.isfinite(px)&(px>0)&~tradable
    report["bad_positive_close"] = int(bad.sum())
    report["ba_positive_close"] = int((quotes.prcflg.eq("BA") & quotes.adjclose.gt(0)).sum())
    report["off_exchange_rows"] = int(match.count_rows(filter=~ds.field("exchcd").isin([1,2,3])))
    # Chronological suspension state, no restrictions from events after the fill.
    suspended = np.zeros(len(cols),bool)
    last = 0
    for t,start in zip(dates,pos,strict=True):
        stop = days.get_loc(d.rebal[d.rebal.get_loc(t)+1])+1
        prices = d.close.to_numpy()
        for k in range(last,start):
            suspended &= ~(np.isfinite(prices[k]) & (prices[k]>0))
            suspended |= flags[k]
        last = start
        valid = (prices[start]>0)&np.isfinite(prices[start])&~flags[start]&~suspended
        sl = slice(start+1,stop+1)
        r = ((1.+d.ret.iloc[sl].fillna(0.).to_numpy())-1.).astype(float)
        window = q.ex.Window(valid,r,flags[sl])
        window.bad = bad[dates.get_loc(t)]
        yield window


def matrix(d,dates,targets):
    values = np.zeros((len(dates),len(d.close.columns)))
    for i,t in enumerate(dates):
        if t in targets:
            p = targets[t]
            ix = d.close.columns.get_indexer(p.index)
            need((ix>=0).all() and p.index.is_unique,"target keys")
            values[i,ix] = p.to_numpy()
    need(np.isfinite(values).all(),"target values")
    return values


def gross_path(d,dates,orders,windows):
    # Day one belongs to the previous book. Trading-day P&L and beta are
    # measured in units of the same prior calendar close capital.
    old = np.zeros((1,orders.shape[1]))
    carry = np.zeros(1)
    daily = pd.Series(np.nan,index=d.close.index)
    gross = []
    for t,order,w in zip(dates,orders,windows,strict=True):
        held,old,later,ls,_,_ = w.advance(order[None,:],old,carry,0.,True)
        pos = held[0].copy()
        pnl = [carry[0]]
        for r,dead in zip(w.returns[:-1],w.events[:-1],strict=True):
            pnl.append(pos@r)
            pos *= 1+r
            pos[dead] = 0.
        start = daily.index.get_loc(t)+1
        nav = 1+np.cumsum(pnl)
        need(abs(nav[-1]-1-ls[0])<1e-11 and min(nav)>0,"intramonth bridge")
        daily.iloc[start:start+len(pnl)] = pnl/np.r_[1.,nav[:-1]]
        gross.append(ls[0])
        carry = later
    return pd.Series(gross,index=dates),daily.dropna()


def quarter(t, target, old):
    # At a non-selection fill the target is the actual old unit quantity.
    # Its mark has changed, but no trade or adjustment based on future NAV occurs.
    return target if t.month%3==0 else old[0].copy()


def quarter_path(d,dates,windows,target,report):
    start = dates.get_loc(pd.Timestamp("2009-12-31"))
    old = np.zeros((1,target.shape[1]))
    carry = np.zeros(1)
    out, changes = [], []
    for j in range(start,len(dates)):
        t,w = dates[j], windows[j]
        if j==start+1:
            # As in production the IV history starts flat in Jan-2010, using
            # the prior quarter's surviving quantities as its initial order.
            seed = old[0].copy()
            old.fill(0.)
            carry.fill(0.)
        want = seed if j==start+1 else quarter(t,target[j],old)
        _,old,carry,_,vol,_ = w.advance(want[None],old,carry,.001,True)
        if j>start:
            out.append(want)
        if j>start+1 and t.month%3:
            changes.append(vol[0])
    report["quarter_continuation_max_order"] = float(max(changes))
    report["quarter_continuations"] = len(changes)
    need(max(changes)==0,"quarter traded before reset")
    return np.column_stack([out,np.zeros(len(out))])


def rebuild(d,dates,clean,outer,report):
    axis = d.rebal[:-2]
    need(axis[-len(dates):].equals(dates),"decision dates")
    raw = ec.load_crsp(columns=["permno","date","adjopen","adjhigh"],float32=True)
    def panel(name):
        return raw.pivot(index="date",columns="permno",values=name).reindex_like(d.close)
    inp = ec.build_intra_mom(d,panel("adjopen"),d.close)
    highs = panel("adjhigh").to_numpy()
    del raw
    high = pd.DataFrame(np.nan,index=d.rebal,columns=d.close.columns)
    for j,t in enumerate(d.rebal):
        k = d.close.index.get_loc(t)
        if k>=251:
            p = np.where(d.univ.iloc[j])[0]
            high.iloc[j,p] = d.close.to_numpy()[k,p]/np.nanmax(highs[k-251:k+1][:,p],axis=0)
    del highs
    z,hist = e.ab.signals(d)
    for key,x in zip("mih",(ec.raw_momentum(d),inp,high),strict=True):
        value = ec.zscore_frame(x,d.univ)
        np.testing.assert_allclose(z[key],value,rtol=0,atol=1e-11,equal_nan=True)
        report["score_"+key] = int(value.notna().sum().sum())
    del inp,high
    original = b.official.core_scores({k:v.loc[dates] for k,v in z.items()},hist)[0]
    targets = ec._targets(d,original,dates,"equal")
    original = matrix(d,dates,targets)
    # Restore omitted names using the independently reconstructed scale.
    old_scores = e.ab.composite(z,e.ab.trailing_mix(hist,"ih","iv36",d.rebal[:-1]),"ih",False)
    from results.four_sleeves_20261214.books import proxy
    from types import SimpleNamespace
    vanilla = e.u.targets(d,"core",old_scores.reindex(d.rebal),1,10,"equal",{})
    vol = ec.realized_vol(proxy(SimpleNamespace(d=d),vanilla,"both"),dates,126)
    clean[:,0,:-1] = original*(.12/vol).clip(upper=1.5).to_numpy()[:,None]
    del old_scores,vanilla
    e.log("Rebuilding IBES6 and net issuance")
    rev = e.bt.prev.revision
    scores = next(s for key,_,_,s in rev.variants(d,rev.load(d)) if key=="base")
    clean[:,1,:-1] = matrix(d,dates,e.u.targets(d,"ibes",scores,1,20,"equal",{}))
    report["ibes_empty"] = int((np.abs(clean[:,1]).sum(1)==0).sum())
    del scores
    gc.collect()
    issue = next(e.u.issuance(d,e.u.shares(d)))[3]
    selection = matrix(d,axis,e.u.targets(d,"neissQ",issue,3,10,"equal",{}))
    del issue
    reset = dates.month%3==0
    valid = np.stack([x.valid[:-1] for x in outer])
    np.testing.assert_allclose(clean[reset,3,:-1][valid[reset]],
                               selection[-len(dates):][reset][valid[reset]],atol=1e-11,rtol=0)
    clean[reset,3,:-1] = selection[-len(dates):][reset]
    windows = list(full_windows(d,axis,report))
    for t,a,c in zip(dates,windows[-len(dates):],outer,strict=True):
        np.testing.assert_array_equal(a.valid,c.valid[:-1])
        np.testing.assert_array_equal(a.events,c.events[:,:-1])
        c.bad = a.bad
        k = d.close.index.get_loc(t)+2
        c.missing = d.ret.iloc[k:k+len(c.returns)].isna().to_numpy()
    quarterly = quarter_path(d,axis,windows,selection,report)
    report["seasonal_target_l1"] = float(np.abs(quarterly[~reset]-clean[~reset,3]).sum(1).mean())
    gross = {}
    for key in "ih":
        orders = matrix(d,axis,ec._targets(d,z[key],axis,"equal"))
        gross[key] = gross_path(d,axis,orders,windows)[0]
    history = pd.DataFrame(gross)
    ix = axis[axis.year>=2004]
    scores,mix = b.official.core_scores({k:x.loc[ix] for k,x in z.items()},history)
    orders = matrix(d,axis,ec._targets(d,scores,ix,"equal"))
    monthly,daily = gross_path(d,axis,orders,windows)
    beta = ec.hedge_series(monthly,d,36)[1].loc[dates]
    sigma = ec.realized_vol(daily,dates,126)
    scale = (.12/sigma).clip(upper=1.5)
    core = np.column_stack([orders[-len(dates):]*scale.to_numpy()[:,None],-beta*scale])
    need(np.isfinite(core).all() and mix.loc[dates,"m"].eq(0).all(),"risk availability")
    report["core_scale_change_max"] = float((scale-(.12/vol).clip(upper=1.5)).abs().max())
    report["core_equity_l1"] = float(np.abs(core[:,:-1]-clean[:,0,:-1]).sum(1).mean())
    report["core_hedge_l1"] = float(np.abs(core[:,-1]-clean[:,0,-1]).mean())
    return core,quarterly


def test():
    w = q.ex.Window(np.array([True,True]),np.array([[.05,-.2],[.12,.45]]),np.zeros((2,2),bool))
    target = np.array([[1.,-1.]])
    _,old,carry,_,_,_ = w.advance(target,np.zeros_like(target),np.zeros(1),0.,True)
    np.testing.assert_allclose(old[0],[1.05*1.12/1.25,-.8*1.45/1.25])
    order = quarter(pd.Timestamp("2015-02-27"),np.zeros(2),old)
    _,_,_,_,vol,_ = w.advance(order[None],old,carry,.001,True)
    need(vol[0]==0 and not quarter(pd.Timestamp("2015-03-31"),np.zeros(2),old).any(),"quarter")
