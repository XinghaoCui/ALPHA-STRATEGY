import os,ctypes as ct
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
D=R/'d02'
names='start flow active market_rebudget interest financing borrow roll hedge_gain market_gain market_turn hedge_turn market_cost hedge_cost missed delist_cash delists requested orders flagged excess blocked expired turnover filled delay_amount spread impact violations error margin stock_gain ending unpriced missing_returns delisted_order unfilled long short cash'.split()
dailycols='equity cash long short market future stock_gain hedge_gain market_gain interest financing borrow roll fee tool error margin'.split()
logcols='m t i goal before price volume cap fill residual spread impact reason adv base'.split()
dll=ct.CDLL(str(R/'engine.dll'))
fn=dll.run
fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*10+[ct.c_int,ct.c_void_p]
fn.restype=ct.c_int
def call(data,cfg,logsize=0):
    q,x,mo,h,f=data;t,n,_=q.shape;m=len(h)
    assert q.shape==(t,n,5) and x.shape==(m,n,10) and mo.shape==(t,) and f.shape==(t,3) and len(cfg)==13
    o=np.zeros((m,40));st=np.zeros(4);b=np.zeros((n,3));log=np.empty((logsize,15));dy=np.zeros((t,17))
    arrays=[q,x,mo,h,f,np.array(cfg,float),o,st,b,log,dy]
    for a,typ in zip(arrays,[np.float32,float,np.int32]+[float]*8):
        assert a.flags.c_contiguous and a.dtype==typ
    args=[a.ctypes.data for a in arrays]
    if not logsize:args[9]=None
    k=fn(n,t,m,*args[:10],logsize,args[10])
    if k<0:raise ValueError((k,cfg))
    return pd.DataFrame(o,columns=names),st,b,pd.DataFrame(log[:k],columns=logcols),pd.DataFrame(dy,columns=dailycols)
def load():
    assert (D/'ready').exists()
    a=np.load(D/'keys.npz')
    return (np.load(D/'quotes.npy','r'),np.load(D/'params.npy','r'),a['months'].astype('i4'),np.ascontiguousarray(a['hedge']),np.ascontiguousarray(a['ff'])),a
def metrics(r,fac):
    y=r-fac.rf.values
    X=np.column_stack([np.ones(len(y)),fac.iloc[:,:6].values])
    inv=np.linalg.pinv(X)
    beta=inv@y
    scores=inv[0]*(y-X@beta)
    d=dict(alpha=beta[0]*12)
    for lag in [3,4,5]:
        s=scores@scores+2*sum((1-k/(lag+1))*(scores[k:]@scores[:-k]) for k in range(1,lag+1))
        d['t'+str(lag)]=beta[0]/np.sqrt(s);d['se'+str(lag)]=np.sqrt(s)*12
    wealth=np.r_[1.,np.cumprod(1+r)]
    return dict(sharpe=np.sqrt(12)*y.mean()/y.std(ddof=1),cagr=wealth[-1]**(12/len(r))-1,mdd=(wealth/np.maximum.accumulate(wealth)-1).min(),**d)
def config(A=1e6,mix=0,share=.1,cap=.1,window=1,reset=0,Y=.5,spread=1,borrow=1,pit=1,style=0,mbp=1,penalty=1):
    return [A,mix,share*cap,window,reset,Y,spread,borrow,pit,style,mbp,penalty,cap]
def test():
    import unittest
    class Tests(unittest.TestCase):
        def sim(self,p,goal,mo=None,split=None,vol=None,delist=None,block=False,hedge=None,**kw):
            n=len(p);mo=np.array(range(n) if mo is None else mo,'i4')
            s=len(goal)
            q=np.zeros((n,1,5),'f4');a=np.zeros((s,1,10))
            q[:,0,0]=p;q[:,0,1]=1 if split is None else split
            q[:,0,3]=1e7 if vol is None else vol
            q[:,0,2]=np.array(p)*q[:,0,1]/np.r_[100.,p[:-1]]-1
            if delist:q[-1,0,4]=1
            left=np.r_[100.,np.array(p)[np.flatnonzero(np.diff(mo))]]
            a[:,0,0]=left;a[:,0,1]=goal;a[:,0,4:8]=[0,.0002,1e7,.02];a[:,0,9]=block
            return call((q,a,mo,np.zeros(s) if hedge is None else np.array(hedge,float),np.zeros((n,3))),config(A=1000,**kw),50)
        def test_hold(self):
            o,_,_,l,d=self.sim([100,110,121],[1.],mo=[0,0,0],style=1)
            self.assertAlmostEqual(d.equity.iat[-1],1210,4);self.assertEqual(len(l),1)
        def test_exit_flip(self):
            o,_,_,l,d=self.sim([100]*3,[1,-1,0],style=1)
            np.testing.assert_allclose(l['fill'],[10,-20,10])
        def test_split(self):
            o,_,_,l,d=self.sim([100,50],[1,1],split=[1,2],style=1)
            self.assertEqual(len(l),1);self.assertEqual(d.equity.iloc[-1],1000)
        def test_halt_resume(self):
            o,_,_,l,d=self.sim([100,110,121],[1],mo=[0]*3,vol=[0,1e6,1e6],window=3,style=1)
            self.assertAlmostEqual(o.financing.iat[0],100*.005/252,10)
            self.assertAlmostEqual(d.equity.iloc[-1],1110-100*.005/252,4);self.assertEqual(l.reason.iat[0],2)
        def test_no_fill(self):
            o,_,_,l,d=self.sim([100,110],[1],mo=[0,0],vol=[0,1e6])
            self.assertEqual(d.equity.iat[-1],1000);self.assertEqual(o.unfilled.iat[0],1000)
        def test_delist(self):
            o,_,_,l,d=self.sim([100,50],[1],mo=[0,0],delist=True,style=1)
            self.assertEqual(o.delist_cash.iat[0],500);self.assertEqual(d.cash.iat[-1],500)
        def test_cross_month_and_no_order(self):
            o,_,_,l,d=self.sim([100]*3,[1,1,0],style=1)
            self.assertEqual(o.orders.iat[1],0);self.assertEqual(len(l),2)
        def test_futures_market(self):
            o,_,_,l,d=self.sim([100]*2,[0,0],mix=.1,hedge=[-.1,0])
            self.assertEqual(o.hedge_turn.sum(),180);self.assertEqual(o.market_turn.iloc[0],100)
            self.assertAlmostEqual(o.market_turn.iloc[1],.0019,6)
        def test_no_borrow(self):
            o,_,_,l,d=self.sim([100],[-1],block=True);self.assertEqual(o.filled.iat[0],0)
        def test_no_limit(self):
            a=self.sim([100,110],[.1,0])[0]
            b=self.sim([100,110],[.1,0],share=-1)[0]
            np.testing.assert_allclose(a.ending,b.ending)
            self.assertAlmostEqual(a.spread.iloc[0],.02)
        def test_cap(self):
            o,_,_,l,d=self.sim([100],[1],vol=[500])
            self.assertEqual(o.filled.iat[0],50);self.assertEqual(o.unfilled.iat[0],950)
        def test_clocks(self):
            orders=pd.Series([1.,-1.],index=pd.MultiIndex.from_tuples([('open',1),('close',1)]))
            self.assertEqual(orders.groupby(level=[0,1]).sum().abs().sum(),2)
    assert unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful()
if __name__=='__main__':test()
