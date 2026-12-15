"""Focused checks for changed CIZ, account clock and settlement entry points."""
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

from events import Settlement,apply_flag
from run import Market2,OUT,np,pd,start
from phase2_account import account
from run_ledger02 import stock_mark,net_orders


def checks():
    ordinary,delist=apply_flag(np.array([.05,-1.]),np.array([1,2]))
    assert ordinary[0]==.05 and np.isnan(ordinary[1]) and delist[1]==-1
    # A vendor-only payout row contributes the return once and supplies no executable quote.
    market=object.__new__(Market2)
    market.pos=np.array([0]); market.row0=0
    market.raw_flag=np.array([[2]]); market.raw_ret=np.array([[-.5]])
    market.cfacshr=np.array([[1.]]); market.prc=np.array([[50.]])
    market.flags=np.array([[1]]); market.vol=np.array([[100.]])
    market.events={0:{0:("MER","UNAV","CASH","FPAY","raw_stkdelists",-.5)}}
    quote,_,ordinary,split,event,exit_ret,eligible=market.session(0,np.array([1.]))
    assert np.isnan(quote).all() and np.isnan(ordinary).all() and not eligible.any()
    *_,claim,pnl=stock_mark(np.array([[1.]]),np.array([100.]),split,quote,ordinary,event,exit_ret)
    np.testing.assert_array_equal(claim,[50.])
    np.testing.assert_array_equal(pnl,[-50.])
    position=np.array([[1.,-1.]])
    _,_,dist,claims,pnl=stock_mark(position,np.array([100.,100.]),np.ones(2),np.array([105.,105.]),
                                np.array([.05,.05]),np.ones(2,bool),np.array([-1.,-1.]))
    np.testing.assert_allclose(dist,[0.,0.])
    np.testing.assert_allclose(claims,[0.,0.])
    np.testing.assert_allclose(pnl,[-100.,100.])
    nav=100.
    for a,b in [(100.,110.),(110.,121.)]:
        *_,pl=stock_mark(np.array([[1.]]),np.array([a]),np.array([1.]),np.array([b]),
                        np.array([.1]),np.array([False]),np.array([np.nan]))
        nav+=pl[0]
    assert nav==121.
    shares,_,dist,_,pl=stock_mark(np.array([[1.,-1.]]),np.array([100.,100.]),np.array([5.,.125]),
                                 np.array([20.,800.]),np.zeros(2),np.zeros(2,bool),np.full(2,np.nan))
    np.testing.assert_array_equal(shares,[ [5.,-.125] ])
    np.testing.assert_allclose(dist+pl,0.)
    _,_,delta=net_orders(np.array([[0.],[1.]]),np.array([[1.],[0.]]))
    np.testing.assert_allclose(delta,0.)
    days=pd.bdate_range("2025-02-03",periods=19)
    meta={0:("MER","US","CASH","FPAY","raw_stkdelists",0.),
          1:("MER","US","STK","FPAY","raw_stkdelists",0.),
          2:("GDR","BKPY","PRCF","VCL","raw_stkdelists",-1.)}
    before=np.array([1.,1.,-1.])
    for name,headroom in [("R1",0.),("R2",-20.),("R3",-20.)]:
        state=Settlement(name,days)
        state.recognize(0,np.arange(3),meta,np.ones(3,bool),np.array([100.,50.,-20.]),before,
                        np.ones(3),np.array([100.,50.,0.]),np.array([100.,50.,44.]),np.full(3,.015))
        assert state.collateral_claim()==headroom and state.net==130.
        if name=="R3":
            rate=state.post_borrow()
            assert rate>0 and state.loan_basis==44.
            for i in range(5):
                assert state.pay(i)==0.
            assert state.pay(5)==100. and state.pay(5)==0.
            assert state.net==30. and state.post_borrow()==rate
            assert pd.isna(state.events[1]["settled_date"]) and pd.isna(state.events[2]["release_date"])
        else:
            assert state.pay(5)==0. and state.post_borrow()==0.
    return "21% compounding, split, cross, CIZ flags, -100%, gross payable and separate settlement/borrow"


def history(market,instr,fixed,w):
    evidence=pd.read_parquet(OUT/"R1_V10_ACCOUNT_DAILY.parquet")
    month=evidence.month.iloc[0]
    prefix=evidence[evidence.month.eq(month)]
    cutoff=market.days.get_loc(prefix.date.iloc[-1])
    truncated=copy(market)
    truncated.days=market.days[:cutoff+1]
    truncated.raw_ret=market.raw_ret[:cutoff+1-market.row0]
    truncated.raw_flag=market.raw_flag[:cutoff+1-market.row0]
    truncated.events={i:x for i,x in market.events.items() if i<=cutoff}
    # Reuse the frozen failed case but move it to a deliberately perturbed future
    # packet. The earlier eligibility must equal the truncated feed.
    first=market.days.get_loc(pd.Timestamp("2015-02-05"))
    j=market.ids.get_loc(83413)
    assert first<=cutoff
    extended=copy(market)
    extended.events={**truncated.events,cutoff+1:{j:("MER","US","CASH","FPAY","raw_stkdelists",-.99)}}
    for day in range(first,cutoff+1):
        for a,b in zip(truncated.session_components(day),extended.session_components(day)):
            np.testing.assert_array_equal(a,b)
    targets=instr[instr.date.eq(fixed.index[0])]
    with TemporaryDirectory(prefix="ledger02_phase2_") as work:
        p=Path(work)
        account("R1","V10_ACCOUNT",truncated,targets,fixed.iloc[:1],w.iloc[:1],p,1)
        for kind in ["DAILY","ORDERS","INVENTORY"]:
            a=pd.read_parquet(p/f"R1_V10_ACCOUNT_{kind}.parquet")
            b=pd.read_parquet(OUT/f"R1_V10_ACCOUNT_{kind}.parquet",
                              filters=[("date","<=",prefix.date.iloc[-1])])
            a,b=a.reset_index(drop=True),b.reset_index(drop=True)
            exact=a.select_dtypes(exclude="floating").columns
            pd.testing.assert_frame_equal(a[exact],b[exact],check_exact=True)
            floating=a.select_dtypes(include="floating").columns
            pd.testing.assert_frame_equal(a[floating],b[floating],check_exact=False,rtol=0,atol=1e-8)
    return len(prefix)


def real_events(market):
    cases=pd.read_parquet(HERE1/"DELISTING_EVENT_AUDIT.parquet",
        columns=["date","permno","account","held_net","ledger_event_return","prior_mark","prev_shares"])
    cases=cases[cases.account.eq("L2_V10_ACCOUNT")&cases.held_net&cases.ledger_event_return.eq(-1.)]
    found=[]
    for r in cases.itertuples():
        i=market.days.get_loc(r.date)
        j=market.ids.get_loc(r.permno)
        ordinary,event,ret=market.session_components(i)
        if np.isfinite(ordinary[j]) and ret[j]==-1:
            assert event[j]
            found.append(dict(test="CIZ observed -100% held case",status="PASS",date=r.date,
                permno=r.permno,ordinary_ret=ordinary[j],event_ret=ret[j],prior_mark_usd=abs(r.prior_mark*r.prev_shares)))
    assert found
    return found


HERE1=OUT.parents[1]/"ALPHA-DATA-LEDGER-REFINE"
if __name__=="__main__":
    check=checks()
    market,instr,fixed,w=start(OUT)
    proof=[dict(test=check,status="PASS"),dict(test="actual R1 executable with truncated CIZ and perturbed future event",
            status="PASS",history_sessions=history(market,instr,fixed,w)),*real_events(market)]
    pd.DataFrame(proof).to_csv(OUT.parent/"PIT_AND_REGRESSION.csv",index=False,encoding="utf-8-sig")
