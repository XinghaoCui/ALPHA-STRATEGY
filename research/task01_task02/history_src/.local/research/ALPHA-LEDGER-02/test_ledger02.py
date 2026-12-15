"""Regression cases at the new stock-mark and order boundary."""
import argparse
import numpy as np
import pandas as pd
from ledger import stock_mark, net_orders, execute, pb
from run_ledger02 import HERE, csv


def tests(out):
    q=np.array([[1.]])
    no_event=np.array([False])
    nil=np.array([np.nan])
    for a,b in [(100.,110.),(110.,121.)]:
        end,mark,div,claim,pnl=stock_mark(q,np.array([a]),np.ones(1),np.array([b]),
                                         np.array([.1]),no_event,nil)
        np.testing.assert_allclose([end.item(),mark.item(),div.item(),claim.item(),pnl.item()],
                                   [1,b,0,0,b-a],atol=1e-12)
    np.testing.assert_allclose(mark.item()/100-1,.21,atol=1e-15)
    end,mark,div,claim,pnl=stock_mark(q,np.array([100.]),np.array([2.]),np.array([50.]),
                                     np.zeros(1),no_event,nil)
    np.testing.assert_array_equal([end.item(),mark.item(),div.item(),claim.item(),pnl.item()],[2,50,0,0,0])
    carry=end.copy()
    request,internal,external=net_orders(carry,end)
    assert not request.any()
    request,internal,external=net_orders(np.zeros_like(end),end)
    fill,fee=execute(end,external,mark,np.array([False]),100.,0.)
    assert not fill.any() and not fee.any()
    fill,fee=execute(end,external,mark,np.array([True]),100.,0.)
    assert fill.item()==-2 and fee.item()==.1
    # Same symbol, opposite leg orders move attribution without an external trade.
    start=np.array([[0.],[2.]])
    desired=np.array([[3.],[0.]])
    request,cross,external=net_orders(desired,start)
    assert abs(cross.sum())<1e-12 and abs(cross).sum()==4
    fill,fee=execute(start+cross,external,np.array([50.]),np.array([True]),100.,0.)
    assert fill.sum()==1 and fee.item()==.05
    # An opening order without sufficient equity is rationed before any fill charge.
    fill,fee=execute(np.zeros((1,1)),np.array([[100.]]),np.array([10.]),np.array([True]),50.,0.)
    np.testing.assert_allclose(.15*abs(fill.item()*10)+fee.item(),50.)
    end,mark,div,claim,pnl=stock_mark(q,np.array([100.]),np.ones(1),np.array([105.]),
                                     np.array([.07]),np.array([True]),np.array([-.2]))
    np.testing.assert_allclose([end.item(),div.item(),claim.item(),pnl.item()],[0,2,84,-14])
    loan,free,proceeds,shortage,interest,fin,borrow,penalty=pb(75.,np.array([100.,-80.]),10.,np.array([.005,.015]),.001)
    assert loan==18. and free==0. and proceeds==80. and shortage==0.
    np.testing.assert_allclose(interest,(75+18)*.001)

    history=csv(out/"LEG_RETURNS.csv",index_col=0,parse_dates=True)
    budget=csv(out/"REBUILT_W5.csv",index_col=0,parse_dates=True)
    realized=pd.to_datetime(history.realized_through)
    for date in budget.index[::6]:
        allowed=(history.index<date)&(realized<=date)
        expected=history.loc[allowed,["core","small","wq40Q","neissQ","ipca"]].tail(36)
        shocked=history.copy()
        shocked.loc[~allowed,"ipca"]=1e7
        pd.testing.assert_frame_equal(expected,shocked.loc[allowed,expected.columns].tail(36))
        inverse=1/expected.std()
        np.testing.assert_allclose(inverse/inverse.sum(),
            budget.loc[date,["core","ibes","wq40Q","neissQ","ipca"]].to_numpy(dtype=float),atol=1e-12,rtol=0)
    print("mark, split, exit, no quote, internal cross, collateral and settled-budget tests PASS",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default=HERE/"artifacts",type=lambda x: HERE.joinpath(x).resolve())
    args=parser.parse_args()
    tests(args.output)
