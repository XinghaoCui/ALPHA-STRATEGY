"""No data access. Exercise the original and repaired functions."""
import numpy as np
import pandas as pd
from ledger import execute as old_stock, pb, stock_mark
from old_hedge import old
from admission import execute, tools, hedge, transfer, limits
from final_settlement import FinalSettlement
from events import apply_flag


def run():
    z=np.zeros(1)
    one=np.ones(1)
    def test(label,value,target,tol=1e-10):
        np.testing.assert_allclose(value,target,rtol=0,atol=tol)
        print('PASS',label,value,target,tol)
    def buy(c,b,p,due=0,held=0.,order=100.,ok=True):
        log={}
        filled,fees=execute(np.array([[held]]),np.array([[order]]),one,one>0 if ok else one<0,
                            c,0.,b,p,due,log)
        net=c-filled.sum()-fees.sum()
        val=filled[0]+held
        test('projection',[log['H_project'],log['Q_project']],limits(net,val,0,b,p))
        test('PB_gap',pb(net-1.15*b,val,0,z,0)[3],max(0.,-log['Q_project']))
        return filled.sum()
    x,fees=old_stock(z[None,:],100*one[None,:],one,one>0,105,0)
    test('old execute + PB',pb(120-x.sum()-fees.sum()-115,x[0],0,z,0)[3],10.1)
    f,c,fee=old(10.2,10.2,0,0,z,100,-200)
    test('old reverse PB',pb(c,z,f,z,0)[3],.1)
    test('Q',buy(120,100,0),5/.151)
    test('H',buy(105,0,100),5/.151)
    test('equal',buy(15.1,0,0),100)
    test('zero',buy(0,0,0),0)
    assert buy(15.1-1e-8,0,0)<100
    test('pay first',buy(125,100,8,8),2/.151)
    test('reduction',buy(-100,0,0,held=10,order=-15),-10)
    test('missing',buy(100,0,0,ok=False),0)
    test('transfer',transfer(10,100,5,1),4/1.0001)
    test('withdrawal',transfer(-5,-1,-1,1),-5)
    for sign in [-1,1]:
        for goal,cap,expected in [(-200,10.2,-100),(200,20.1,200),(70,10,70),(0,.1,0),
                                  (-1,.05,0),(200,0,100),(50,0,50),(200,10,100),(-1,.1,0)]:
            f=hedge(100*sign,goal*sign,cap)
            test('signed_future',f,expected*sign)
    rec={}
    m,mf,f,fee=tools(10.2,z,100,0,0,0,0,-200,rec)
    test('fee once',[fee,f,rec['H_hedge'],rec['Q_hedge']],[.2,-100.,0.,0.])
    test('shared margin',pb(10.2-fee,z,f,z,0)[1],0)
    days=pd.bdate_range('2020-01-01',periods=10)
    book=FinalSettlement('FINAL',days,{})
    book.loan_basis=100
    book.loan_rate_basis=3.5
    book.claim_neg=-5
    book.receipts[0]=[dict(claim=-5,loan_basis=100.,annual_tier=.035,loan_shares=1.,release_date=pd.NaT)]
    test('cash paid',book.pay_and_release_at_close(0),-5)
    test('no duplicate payment',book.pay_and_release_at_close(0),0)
    test('frozen after payment',buy(120,book.loan_basis,0),5/.151)
    test('through release',book.post_borrow(),3.5/252)
    book.pay_and_release_at_close(5)
    test('released',[book.post_borrow(),book.loan_basis],[0,0])
    sh,mark,dist,claim,pnl=stock_mark(one[None,:],one*20,2*one,one*np.nan,z,one<0,z)
    test('split halt',[sh.sum(),mark.sum()],[2,10])
    sh,mark,dist,claim,pnl=stock_mark(sh,mark,one,one*11,one*.1,one>0,-one)
    test('resume and total loss',[sh.sum(),dist.sum(),claim.sum(),pnl.sum()],[0,0,0,-20])
    ordinary,delist=apply_flag(np.array([.1,-1]),np.array([1,2]))
    assert np.isnan(ordinary[1]) and np.isnan(delist[0])
    test('separate Y',[ordinary[0],delist[1]],[.1,-1])
    print('SMOKE_OK')
