"""python -B test_capacity.py MAIN_ROOT"""
import unittest
from types import SimpleNamespace
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from baseline import same,monthly,aggregate
from order_screen import capture,screen,price,make_orders,CLOSE,same_dates
from limited_session import execute
ROOT=Path(sys.argv.pop(1)).resolve()
sys.path.insert(0,str(ROOT))
from holdings_ledger import Month,combined_net

DATES=pd.to_datetime(['2015-01-30','2015-02-27'])
def book(x,end=None,clock=CLOSE):
    return Month(0.,pd.Series(x,dtype=float),pd.Series(x if end is None else end,dtype=float),execution_clock=clock)
def sample():
    return pd.DataFrame(dict(signed=[.01,-.01],adv=[100000.,200000.],sig=[.02,.02],hs=[.0002,.0002],
                             next_mark=[True,True]))
def replay(books,weights):
    return capture(combined_net,books,pd.DataFrame(weights,index=DATES[:len(next(iter(weights.values())))]))
class Capacity(unittest.TestCase):
    def test_date_precision(self):
        self.assertTrue(same_dates(DATES.as_unit('us'),DATES.as_unit('ns')))
        self.assertFalse(same_dates(DATES,DATES+pd.Timedelta(days=1)))
    def test_full_exit(self):
        m,o=replay({'a':dict(zip(DATES,[book({1:.01}),book({2:.01})]))},{'a':[1.,1.]})
        x=o[DATES[1]]
        same(x.loc[(CLOSE,1)],-.01/(1-.01*.001))
        same(x.loc[(CLOSE,2)],.01)
        self.assertGreater(m.cost.iloc[1],.00001999)
    def test_drift(self):
        _,o=replay({'a':dict(zip(DATES,[book({1:.2},{1:.21}),book({1:.2})]))},{'a':[1.,1.]})
        same(o[DATES[1]].iloc[0],.2-.21/(1-.0002))
    def test_net_same_clock_only(self):
        for clock,n in [(CLOSE,0),('next_open',2)]:
            _,o=replay({'a':{DATES[0]:book({1:.01})},'b':{DATES[0]:book({1:-.01},clock=clock)}},{'a':[.5],'b':[.5]})
            self.assertEqual(len(o[DATES[0]]),n)
    def test_nonzero_internal_rejected(self):
        b=book({1:.01});b.internal_turnover=.01
        with self.assertRaises(ValueError):replay({'a':{DATES[0]:b}},{'a':[1.]})
    def test_split_futures_and_check_dates(self):
        days=pd.bdate_range('2020-01-01',periods=64)
        df=pd.DataFrame({1:[5.]*64,2:[10.]*64},index=days)
        ctx=SimpleNamespace(close=df,mcap=df*100,dollarvol=df*1000,ret=df/200)
        raw=df.copy();raw.iloc[-1,0]=-5.
        _,orders=replay({'x':{DATES[0]:book({1:.02,2:-.01,'index_future':-.1})}},{'x':[1.]})
        a,f=make_orders(days[-2],orders[DATES[0]],ctx,raw)
        same(f,-.1);self.assertEqual(len(a),2)
        self.assertFalse(a.set_index('permno').loc[1,'next_mark'])
        self.assertTrue((a.execution_date==days[-1]).all())
        same(a.adv,[5000.,10000.])
    def test_budget_and_no_double_charge(self):
        r=screen(sample(),.02,1e6)
        same(r['flat10'],.04*.001)
        same(r['sqrt05'],.02*.0002+.02*.0001+.01*.01*(np.sqrt(.1)+np.sqrt(.05)))
        same(r['bridge20'],.04*.001+.002*.01*(np.sqrt(.1)+np.sqrt(.05)))
        same(screen(sample(),.02,9e5)['stock_usd'],18000.)
    def test_pressure_clip_never_reduces_cost(self):
        x=screen(sample(),0,1e6,.1,.1)
        y=screen(sample(),0,1e6,1.,.1)
        same(x['close_shortfall_usd'],17000.)
        same(y['close_shortfall_usd'],0.)
        same(x['sqrt05'],y['sqrt05'])
    def test_missing_adv_and_halt(self):
        a=sample();a.loc[0,'adv']=np.nan;a.loc[1,'next_mark']=False
        r=screen(a,0,1e6)
        same(r['missing_adv_usd'],10000.)
        same(r['close_shortfall_usd'],20000.)
        same(r['invalid_mark_usd'],10000.)
    def test_frozen_months(self):
        v=monthly(ROOT); a=aggregate(ROOT)
        self.assertEqual(len(a),130)
        same(price(v,v.trade_cost,.1,0)[0],v.v10)
        same(price(v,v.trade_cost,0,0)[0],v.net)
        same(price(v,v.trade_cost,.1,1)[0][0],v.v10.iloc[0]-.10/1e4)
        same(a.stock_abs_v0.mean(),.55354855,1e-6)
        self.assertEqual(int(a.quarter_end_signal.sum()),43)
    def test_partial_halt_reversal_and_next_session(self):
        series=lambda x:pd.Series(x,dtype=float)
        old=series({1:100,2:10,3:-40});goal=series({3:10})
        px=series({1:10,2:20,3:10});vol=series({1:3000,2:5000,3:2000})
        ok=pd.Series({1:True,2:False,3:True})
        a=execute(old,goal,px,vol,ok,.1,10)
        same(a.after,[70,10,-20]);same(a.residual,[-70,-10,30])
        same(a.cash_change.sum(),100-.5)
        b=execute(a.after,goal,px,vol*10,ok|True,.1)
        same(b.after,[0,0,10]);same(b.residual,[0,0,0])
    def test_no_trade_no_pnl_on_unfilled_new(self):
        empty=pd.Series(dtype=float);goal=pd.Series({1:20.})
        a=execute(empty,goal,empty,empty,pd.Series(dtype=bool),.1)
        same(a.executed,[0]);same(a.after,[0]);same(a.cash_change,[0]);same(a.residual,[20])
    def test_unsold_pnl(self):
        h=pd.Series({1:100.});p=pd.Series({1:10.})
        x=execute(h,pd.Series(dtype=float),p,p*0,pd.Series({1:False}),.1)
        same(x.after.dot(p*.5-p),-500.)
if __name__=='__main__':unittest.main(verbosity=2)
