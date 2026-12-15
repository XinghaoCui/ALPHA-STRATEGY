"""A next-close portfolio fill model shared by unit sleeves and net portfolios."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
import pyarrow.dataset as ds


def need(value, message):
    if not value:
        raise ValueError(message)


def event_panel(d, src):
    # Read only the CRSP event rows. Check that the return already includes settlement.
    events = ds.dataset(str(src), format="parquet").to_table(
        columns=["date","permno","tot_ret","delret"], filter=ds.field("delret").is_valid()).to_pandas()
    events = events[events.delret.notna() & events.permno.isin(d.close.columns)]
    events = events[pd.to_datetime(events.date) >= pd.Timestamp("2009-12-01")]
    rows = d.ret.index.get_indexer(pd.to_datetime(events.date))
    cols = d.ret.columns.get_indexer(events.permno)
    need(len(rows)>0 and rows.min()>=0 and cols.min()>=0 and
         not events.duplicated(["date","permno"]).any(), "delisting keys")
    value = d.ret.to_numpy(copy=False)[rows,cols]
    need(np.isfinite(value).all() and np.allclose(value, events.tot_ret, rtol=0, atol=1e-7),
         "missing or inconsistent delisting return")
    flag = np.zeros(d.ret.shape, bool)
    flag[rows,cols] = True
    return flag


@dataclass
class Window:
    valid: np.ndarray
    returns: np.ndarray
    events: np.ndarray

    def __post_init__(self):
        # Row zero is the session AFTER the execution close. The final row is
        # next month's first session, owed to the old holders before their next fill.
        need(self.events.shape == self.returns.shape and len(self.returns) >= 2 and
             len(self.valid) == self.returns.shape[1], "holding period")
        past = np.maximum.accumulate(self.events, axis=0)
        gross = np.cumprod(1+self.returns, axis=0, dtype=float)
        before = np.vstack((np.ones(len(self.valid)), np.where(past[:-1], 0., gross[:-1])))
        changes = before*self.returns
        self.current = changes[:-1].sum(axis=0)
        self.carry = changes[-1]
        self.drift = np.where(past[-1], 0., gross[-1])
        self.ends = past[-1]

    def advance(self, target, old, carry, rate, verify):
        blocked = (target != old) & ~self.valid
        held = np.where(self.valid, target, old)
        trades = held-old
        volume = np.abs(trades).sum(axis=1)
        fee = np.asarray(rate)*volume
        cash_pnl = (held*self.current).sum(axis=1)
        later = (held*self.carry).sum(axis=1)
        end = held*self.drift
        ls = carry+cash_pnl-fee
        need(np.isfinite(ls).all() and (ls > -1).all(), "insolvent account")
        checks = dict(blocked=blocked.sum(axis=1), settled=((held!=0)&self.ends).sum(axis=1),
                      blocked_trade=np.abs(trades[:,~self.valid]).sum(axis=1),
                      settled_inventory=np.abs(end[:,self.ends]).sum(axis=1))
        need(not checks["blocked_trade"].any() and not checks["settled_inventory"].any(),
             "unexpected fill or inventory")
        if verify:
            # Direct day-by-day P&L, independent of precomputed compounded changes.
            position = old.copy()
            position[:,self.valid] = target[:,self.valid]
            gross = np.where(self.valid, np.abs(target-old), 0.).sum(axis=1)
            baseline = carry-gross*np.asarray(rate)
            for j, (r, retired) in enumerate(zip(self.returns, self.events)):
                flow = (position*r).sum(axis=1)
                position *= 1+r
                position[:,retired] = 0.
                if j < len(self.returns)-1:
                    baseline += flow
                    need((1+baseline>0).all(), "intramonth insolvency")
            err = np.maximum.reduce([np.abs(baseline-ls), np.abs(flow-later),
                                    np.abs(volume-gross), np.abs(position-end).max(axis=1)])
            need((err<=1e-10).all(), "daily replay drift")
            checks["max_abs"] = err
        return held, end/(1+ls[:,None]), later/(1+ls), ls, volume, checks

def periods(d, dates, events, targets):
    # Modify the reference quarterly targets only after a termination, until next selection.
    index = d.close.index
    dead = np.zeros(len(d.close.columns), dtype=bool)
    suspended = dead.copy()
    prior = index.searchsorted(pd.Timestamp("2009-12-01"))
    prices = d.close.to_numpy(copy=False)
    for i,t in enumerate(dates):
        start = index.get_loc(t)+1
        stop = index.get_loc(d.rebal[d.rebal.get_loc(t)+1])+1
        need(stop<len(index) and start<stop, "unavailable execution boundary")
        if t.month%3==0 or i==0:
            last_select = t if t.month%3==0 else d.rebal[d.rebal.get_loc(t)-t.month%3]
            dead = events[index.get_loc(last_select):start+1].any(axis=0)
        else:
            dead |= events[last_start+1:start+1].any(axis=0)
        last_start = start
        targets[i,2:4,:-1][:,dead] = 0.
        close = d.close.iloc[start].to_numpy()
        valid = np.isfinite(close) & (close>0) & ~events[start]
        # Require a post-event quote observed by formation before any fresh entry.
        for day in range(prior, start):
            suspended &= ~(np.isfinite(prices[day]) & (prices[day]>0))
            suspended |= events[day]
        prior = start
        valid &= ~suspended
        ret = d.ret.iloc[start+1:stop+1].fillna(0.).to_numpy()
        ret = ((1.+ret)-1.).astype(float)
        fut = d.ff.mktrf.reindex(index[start+1:stop+1]).to_numpy(float)
        all_r = np.column_stack((ret, fut))
        need(np.isfinite(all_r).all() and (all_r>=-1.).all(), "invalid daily return")
        flags = np.column_stack((events[start+1:stop+1], np.zeros(len(ret),bool)))
        yield Window(np.r_[valid, True], all_r, flags)


def test():
    # Four stocks: missing old quote, blocked entry, delisting mid-period,
    # and a short delisting at the following execution close.
    valid = np.array([False,False,True,True])
    r = np.array([[.02,.03,-.4,.1],[.01,.2,.8,-.25]])
    e = np.array([[0,0,1,0],[0,0,0,1]],bool)
    w = Window(valid, r, e)
    old, desired = np.array([[.2,0.,0.,0.]]), np.array([[0.,.3,.4,-.2]])
    held, end, carry, ls, volume, chk = w.advance(desired, old, np.zeros(1), .001, True)
    np.testing.assert_allclose(held, [[.2,0.,.4,-.2]])
    np.testing.assert_allclose(volume, [.6])
    np.testing.assert_allclose(ls, [.004-.16-.02-.0006])
    np.testing.assert_allclose(end*(1+ls[0]), [[.2*1.02*1.01,0.,0.,0.]])
    np.testing.assert_allclose(carry*(1+ls[0]), [.2*1.02*.01+.2*1.1*.25])
    need(chk["settled"][0]==2 and chk["blocked"][0]==2, "event count")
    next_w = Window(np.ones(4,bool), np.zeros_like(r), np.zeros_like(e))
    _, left, _, change, turnover, _ = next_w.advance(np.zeros_like(old), end, carry, .001, True)
    np.testing.assert_allclose(turnover,end[:,0])
    np.testing.assert_allclose(change,carry-.001*turnover)
    need(not left.any(), "failed to close after resumption")
