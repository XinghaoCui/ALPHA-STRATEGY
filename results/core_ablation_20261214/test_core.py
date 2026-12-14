"""Small artificial histories. Never load CRSP, evaluation returns or real signal histories."""
import unittest
import numpy as np
import pandas as pd
import c1_capital_efficient as c1
from design import BASE, TRAIN, choose, registry, multipliers, composite, trailing_mix
from holdings_ledger import Month, combined_net
from engine import Panel, batch, scale_core_only


class ResearchChecks(unittest.TestCase):
    def training(self):
        reg=registry()
        spec=reg.loc[reg.family=="grid","spec"]
        frame=pd.MultiIndex.from_product([spec,TRAIN],names=["spec","month"]).to_frame(index=False)
        frame["mode"]="core"
        frame["rf"]=.001
        frame["v0"]=.001+np.tile(np.sin(np.arange(60))*.01,len(spec))
        return reg,frame

    def test_no_evaluation_rows(self):
        reg,frame=self.training()
        for stamp in ("2010-01","2015-01"):
            wrong=frame.copy()
            wrong.loc[0,"month"]=stamp
            with self.assertRaisesRegex(ValueError,"training dates"):
                choose(wrong,reg)

    def test_guard_vs_one_lucky_year(self):
        reg,frame=self.training()
        self.assertEqual(set(choose(frame,reg)[0].values()),{BASE})
        frame.loc[frame.spec.eq("mi_12_15") & frame.month.str.startswith("2007"),"v0"]+=.03
        choices,_=choose(frame,reg)
        self.assertEqual(choices["signal"],"mi_12_15")
        self.assertEqual(choices["primary"],BASE)

    def test_guard_allows_persistent_improvement(self):
        reg,frame=self.training()
        frame.loc[frame.spec.eq("m_12_15"),"v0"]+=.01
        self.assertEqual(choose(frame,reg)[0]["primary"],"m_12_15")

    def test_anchor_and_neutral_missing(self):
        z={key:pd.DataFrame([row]) for key,row in
           dict(m=[1.,np.nan,-1.,1.],i=[np.nan,1.,2.,2.],h=[1.,2.,np.nan,3.]).items()}
        w=pd.DataFrame([[.3,.3,.4]],columns=list("mih"))
        np.testing.assert_allclose(composite(z,w,"mih",False).values,[[.7,np.nan,.3,2.1]])
        np.testing.assert_allclose(composite(z,w,"i",False).values,[[np.nan,np.nan,.6,.6]])
        np.testing.assert_allclose(composite(z,w,"m",True).values,[[np.nan,np.nan,np.nan,.3]])

    def test_weight_cutoff(self):
        dates=pd.date_range("2001-01-31",periods=62,freq="ME")
        f=pd.DataFrame(np.random.default_rng(13).normal(size=(62,3)),index=dates,columns=list("mih"))
        for signals in ("mih","ih"):
            before=trailing_mix(f,signals,"iv36",dates)
            changed=f.copy()
            changed.iloc[-2,1]=100.
            after=trailing_mix(changed,signals,"iv36",dates)
            pd.testing.assert_frame_equal(before.iloc[:-1],after.iloc[:-1])
            self.assertGreater(abs(after.i.iloc[-1]-before.i.iloc[-1]),.01)

    def test_risk_caps(self):
        s=[.06,.08,.24]
        lev,hits=multipliers(s,.12,1.5)
        np.testing.assert_allclose(lev,[1.5,1.5,.5])
        np.testing.assert_array_equal(hits,[True,False,False])
        np.testing.assert_allclose(multipliers(s,.12,0)[0],[2,1.5,.5])
        np.testing.assert_allclose(multipliers(s,0,0)[0],1.)
        with self.assertRaises(ValueError):
            multipliers([0.],.12,1.5)

    def test_ledger_netting_drift_and_boundary(self):
        dates=pd.date_range("2005-01-31",periods=2,freq="ME")
        def book(sign, gross, carry):
            return {t:Month(gross if j==0 else 0.,pd.Series({1:sign,2:-sign}),
                       pd.Series({1:sign*1.1,2:-sign*.9}),0.,0.,carry if j==0 else 0.,"next_close")
                    for j,t in enumerate(dates)}
        books={"core":book(1.,.2,.04),"ibes":book(-1.,-.2,-.04)}
        panels=[Panel(dates,[1,2],p) for p in books.values()]
        weights=pd.DataFrame([[.4,.2],[.5,.5]],index=dates,columns=books.keys())
        rf=pd.Series(.001,index=dates.to_period("M")+1)
        risk={"spec":["synthetic"],"lev":np.ones((1,2))}
        for mode,rate in (("fixed",.001),("stress",.002)):
            frame=batch(dates,panels,weights.to_numpy()[None],risk,np.array([[1,2],[1,2]]),
                        rf,rf,c1.load_cap_configs()["PB"],mode)
            first=.2*.16-rate*.4
            np.testing.assert_allclose(frame.ls_net,[first,(.008-rate*.4)/(1+first)])
            np.testing.assert_allclose(frame.turnover,[.2,.2/(1+first)])
            self.assertAlmostEqual(frame.borrow_fee.iloc[0],.2*.98*.035/12)
            self.assertAlmostEqual(frame.v0.iloc[1],frame.ls_net.iloc[1]+.001)
        trial=scale_core_only(panels[0],np.array([[.4,.5]]))[0]
        ref=combined_net({"core":books["core"]},weights[["core"]])
        np.testing.assert_allclose(trial,ref)
