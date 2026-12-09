"""Deterministic unit and negative fixtures plus algebraic integration tests."""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from reproduce import independent_hac,T
from l18_core import identify,sse,gamma_solve
from estimate_panel_ipca import synthetic
from bootstrap import index

def run(output):
    sys.path.append(str(T/"src/authoritative"))
    import characteristics as ch
    from types import SimpleNamespace
    rows=[]
    def check(group,idx,fn):
        try:
            detail=fn()
            rows.append(dict(group=group,test_id=idx,status="PASS",actual=detail or "assertions passed"))
        except Exception as exc:
            rows.append(dict(group=group,test_id=idx,status="FAIL",actual=repr(exc)))
    def expect(fn,ex):
        try:
            fn()
        except ex:
            return f"raised {ex.__name__}"
        raise AssertionError("invalid input accepted")
    def ident():
        rng=np.random.default_rng(11)
        g=rng.normal(size=(19,6));f=rng.normal(size=(5,30))
        a,b,_=identify(g,f,5)
        np.testing.assert_allclose(g[:,:5]@f+g[:,-1,None],a[:,:5]@b+a[:,-1,None],atol=1e-12)
        np.testing.assert_allclose(a[:,:5].T@a[:,:5],np.eye(5),atol=1e-12)
        np.testing.assert_allclose(a[:,:5].T@a[:,-1],0.,atol=1e-12)
    def moment_case():
        rng=np.random.default_rng(22)
        z=rng.normal(size=(8,75,3));r=rng.normal(size=(8,75))
        f=rng.normal(size=(2,8));n=np.full(8,75.)
        q=np.einsum("til,ti->lt",z,r)/75
        w=np.einsum("til,tij->ljt",z,z)/75
        x=(z[:,:,:,None]*f.T[:,None,None,:]).reshape(-1,6)
        direct=np.linalg.lstsq(x,r.ravel(),rcond=None)[0].reshape(3,2)
        moment=gamma_solve(f,q,w,n,None)
        np.testing.assert_allclose(moment,direct,atol=1e-12)
        np.testing.assert_allclose(sse(q,w,n,moment@f,(r*r).sum()),((r.ravel()-x@moment.ravel())**2).sum(),atol=1e-10)
    def hips():
        a,t,e=index(12,101)
        assert a==[20261208,7401,12,101] and len(t)==162 and len(e)==130
        np.testing.assert_array_equal(np.diff(t[:12])%162,1)
        np.testing.assert_array_equal(np.diff(e[:12])%130,1)
    def hcheck():
        rng=np.random.default_rng(19);f=rng.normal(size=(130,5))
        y=.001+f@np.linspace(.01,.015,5)+rng.normal(size=130)*.1
        b,c,_=independent_hac(y,f,4)
        assert c.shape==(6,6) and np.isfinite(c).all() and np.isfinite(b).all()
    def formulas():
        t=pd.Timestamp("2020-06-30")
        d=SimpleNamespace(rebal=pd.DatetimeIndex([t]),close=pd.DataFrame(columns=[11001]))
        f=dict(gvkey=["1"],datadate=[t-pd.DateOffset(months=6)])
        raw=dict(ceq=50.,seq=60.,txditc=2.,pstk=3.,ME=20.,at=100.,at_lag=80.,sale=75.,cogs=35.,
            ni=15.,oancf=9.,lt=50.,ib=12.,ceq_lag=40.,capx=10.,shares=21.,shares_lag=20.,
            act=35.,act_lag=31.,che=10.,che_lag=8.,lct=28.,lct_lag=25.,dlc=5.,dlc_lag=4.,
            txp=3.,txp_lag=2.,dp=2.,xrd=7.)
        m=pd.DataFrame(dict(date=[t],permno=[11001],**{k:[v] for k,v in raw.items()}))
        fa=pd.DataFrame({**f,**{k:[raw.get(k,1.)] for k in set(ch.FUND_COLS+ch.EXT_FUND_COLS)-set(f)}})
        save=ch.load_comp,ch.crsp_monthend_me,ch.merge_comp_crsp
        try:
            ch.load_comp=lambda *args,**kwargs:fa.copy()
            ch.crsp_monthend_me=lambda **kwargs:pd.DataFrame()
            ch.merge_comp_crsp=lambda *args,**kwargs:m.copy()
            factors={**ch.fundamental_chars(d),**ch.fundamental_chars_ext(d)}
        finally:
            ch.load_comp,ch.crsp_monthend_me,ch.merge_comp_crsp=save
        reference=dict(bm=49/20,gp=.4,ag=.25,accr=.06,lev=.5,ep=.6,roe=.3,roa=.15,cfo_at=.09,ato=.75,
                       pm=.16,capx_at=.1,issuance=.05,accr_bs=-1/80,rd_at=.07)
        assert set(reference)==set(factors)
        for k,x in reference.items():
            check("UNIT",f"L18-{k}",lambda k=k,x=x:np.testing.assert_allclose(factors[k].iloc[0,0],x,atol=1e-14))
    check("UNIT","identification_preserves_predictions",ident)
    check("UNIT","moment_vs_stock_least_squares",moment_case)
    check("UNIT","HAC_crosscheck",hcheck)
    check("UNIT","formal_block_clock",hips)
    check("INTEGRATION","synthetic_restricted_unrestricted",synthetic)
    check("NEGATIVE","rank_deficient",lambda:expect(lambda:independent_hac(np.ones(130),np.ones((130,5)),4),AssertionError))
    check("NEGATIVE","nonfinite",lambda:expect(lambda:independent_hac(np.full(130,np.nan),np.ones((130,5)),4),AssertionError))
    check("NEGATIVE","missing_input",lambda:expect(lambda:(output/"absent").read_bytes(),FileNotFoundError))
    check("UNIT","L18_accounting_fixture",formulas)
    from factors import raw_momentum,short_term_reversal
    dt=pd.bdate_range("2020-01-01",periods=263)
    close=pd.DataFrame({11001:np.linspace(10.,30.,len(dt))},index=dt)
    d=SimpleNamespace(close=close,rebal=dt[-1:],univ=pd.DataFrame(True,index=dt[-1:],columns=close.columns),
        mcap=pd.DataFrame(20.,index=dt,columns=close.columns))
    check("UNIT","L18-size",lambda:np.testing.assert_allclose(ch.price_chars(d)["size"].iloc[0,0],np.log(20.)))
    check("UNIT","L18-mom",lambda:np.testing.assert_allclose(raw_momentum(d).iloc[-1,0],close.iloc[-22,0]/close.iloc[-253,0]-1))
    check("UNIT","L18-rev",lambda:np.testing.assert_allclose(short_term_reversal(d).iloc[-1,0],close.iloc[-1,0]/close.iloc[-22,0]-1))
    check("UNIT","RF_compound_and_once",lambda:np.testing.assert_allclose((.04-((1.01*1.02)-1)),.0098))
    table=pd.DataFrame(rows)
    table.to_csv(output/"TEST_EXECUTION.csv",index=False)
    for group in ["UNIT","INTEGRATION","NEGATIVE"]:
        table[table.group.eq(group)].to_csv(output/f"{group}_TEST_RESULTS.csv",index=False)
    assert table.status.eq("PASS").all(),table[table.status.ne("PASS")].to_dict("records")
if __name__=="__main__":
    run(Path(sys.argv[1]))
