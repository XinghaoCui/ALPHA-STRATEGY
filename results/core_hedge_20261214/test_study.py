"""Synthetic checks only. No market files."""
import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
import study as h
from balance import matched


class TestHedge(unittest.TestCase):
    def test_rolling_near_tie(self):
        x=np.sin(np.arange(60))*.01
        np.testing.assert_equal(h.rolling_win(np.stack([x,x+1e-16,x+.001])), [0.,0.,1.])

    def test_matched_sides(self):
        w=pd.Series({1:.6,2:.4,3:-.2,4:-.4,5:-.4})
        groups=pd.Series({1:7,2:8,3:7,4:8,5:9})
        v,a=matched(w,groups)
        self.assertAlmostEqual(a["retained"],.6)
        self.assertAlmostEqual(v[1],1/3)
        self.assertAlmostEqual(v[4],-2/3)
        self.assertNotIn(5,v)
        with self.assertRaises(ValueError):
            matched(w,pd.Series({1:1,2:1,3:2,4:2,5:2}))

    def test_beta_has_no_execution_lookahead(self):
        dates = pd.bdate_range("2003-01-02", periods=130)
        x = np.sin(np.arange(130))*.01
        rf = np.cos(np.arange(130))*.001
        ret = pd.DataFrame({1:rf+1.5*x+.001, 2:rf+.5*x-.002, 3:rf+3*x},index=dates)
        ret.iloc[:70,2] = np.nan
        ff = pd.DataFrame(dict(mktrf=x,rf=rf),index=dates)
        data = SimpleNamespace(ret=ret,ff=ff)
        w = pd.Series({1:-1.,2:.6,3:.4})
        t=dates[125]
        result=h.holding_beta(data,t,w)
        self.assertAlmostEqual(result["hold"],-1.)
        self.assertAlmostEqual(result["long_coverage"],.6)
        ret.iloc[126:] = 100.
        self.assertEqual(h.holding_beta(data,t,w),result)
        ret.loc[:,1]=np.nan
        with self.assertRaises(ValueError):
            h.holding_beta(data,t,w)

    def test_training_lock(self):
        ids=[s+"_"+k for s in h.SIGNALS for k in h.HEDGES]
        frame=pd.MultiIndex.from_product([ids,h.TRAIN], names=["spec","month"]).to_frame(index=False)
        frame["mode"]="core"
        frame["v0"]=np.tile(np.sin(np.arange(60))*.01,len(ids))
        frame["rf"]=.002
        frame.loc[frame.spec=="ih_hold","v0"] += .04
        self.assertEqual(h.choose(frame),{"mih":"mih_12_15","ih":"ih_hold"})
        for wrong in ("2010-01","2015-01"):
            invalid=frame.copy()
            invalid.loc[0,"month"]=wrong
            with self.assertRaises(ValueError):
                h.choose(invalid)

    def test_market_beta_timing(self):
        t=pd.date_range("2000-01-31", periods=51, freq="ME")
        mk=np.sin(np.arange(51))*.02
        ff=pd.DataFrame(dict(mktrf=mk,smb=0.,hml=0.,rf=.001),index=t)
        d=SimpleNamespace(ret=ff, rebal=t, ff=ff)
        gross=pd.Series(-.4*mk[1:]+.002,index=t[:-1])
        for window in (12,24,36):
            _, beta=h.E.hedge_series(gross,d,window)
            np.testing.assert_allclose(beta.iloc[window:],-.4)
            shock=gross.copy()
            shock.iloc[40] += .4
            _, alternative=h.E.hedge_series(shock,d,window)
            pd.testing.assert_series_equal(beta.iloc[:41],alternative.iloc[:41])
            self.assertNotAlmostEqual(beta.iloc[41],alternative.iloc[41])

    def test_paired_reference(self):
        rng=np.random.default_rng(31)
        r=rng.normal(.005,.03,(3,130))
        r[2]=r[0]
        rf=rng.uniform(0,.005,130)
        ids=pd.Index(["ih_12_15","ih_hold","ih_flat"])
        q=h.paired("fixed",ids,"V10","full",r,rf,h.TEST)
        self.assertAlmostEqual(q.iloc[0].ds,h.sh(r[1]-rf)-h.sh(r[0]-rf))
        self.assertEqual(q.sh_win.iloc[1],0)
        self.assertTrue(pd.isna(q.p.iloc[1]) and np.isfinite(q.p.iloc[0]))


if __name__=="__main__":
    unittest.main(verbosity=2)
