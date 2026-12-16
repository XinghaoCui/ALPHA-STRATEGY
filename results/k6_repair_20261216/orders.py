"""Rebuild the four live orders, including a separate formation mark for the share study."""
from pathlib import Path
import sys
import json
import gc
from types import SimpleNamespace
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from results.k6_repair_20261216 import prepare as p

L,need,sig,ec,e = p.LOCAL,p.need,p.sig,p.ec,p.e


def read():
    with np.load(L/"axes.npz",allow_pickle=False) as data:
        ids = pd.Index(data["cols"],name="permno")
        days = pd.DatetimeIndex(data["days"],name="date")
        axis = pd.DatetimeIndex(data["dates"],name="formation_date")
        d = SimpleNamespace(close=pd.DataFrame(data["close"],index=days,columns=ids),
            univ=pd.DataFrame(data["univ"],index=axis,columns=ids),
            mcap=pd.DataFrame(data["mcap"],index=axis,columns=ids),rebal=axis,
            ff=pd.DataFrame(data["ff"],index=days,columns=["rf","mkt","mktrf","smb","hml"]))
    tape = tuple(np.load(L/(k+".npy"),mmap_mode="r",allow_pickle=False)
                 for k in ("ordinary","terminal","events","valid"))
    r,er,event,valid = tape
    total = np.array(r)
    total[event] = (1+np.nan_to_num(r[event]))*(1+np.nan_to_num(er[event]))-1
    d.ret = pd.DataFrame(total,index=days,columns=ids)
    return d,tape


def core(d,axis,dates,windows):
    # The archived z-scores were checked against raw M, I and H in the control audit.
    z,_ = e.ab.signals(d)
    gross = {}
    for key in "ih":
        orders = sig.matrix(d,axis,ec._targets(d,z[key],axis,"equal"))
        gross[key] = sig.gross_path(d,axis,orders,windows)[0]
    ix = axis[axis.year>=2004]
    scores,mix = p.core_scores({k:v.loc[ix] for k,v in z.items()},pd.DataFrame(gross))
    targets = sig.matrix(d,axis,ec._targets(d,scores,ix,"equal"))
    monthly,daily = sig.gross_path(d,axis,targets,windows)
    beta = ec.hedge_series(monthly,d,36)[1].loc[dates]
    sigma = ec.realized_vol(daily,dates,126)
    scale = (.12/sigma).clip(upper=1.5)
    need(np.isfinite(beta).all() and (sigma>0).all() and mix.loc[dates,"m"].eq(0).all(),"Core inputs")
    return np.column_stack([targets[-len(dates):]*scale.to_numpy()[:,None],-beta*scale])


def quarter(d,axis,dates,windows,report):
    score = next(e.u.issuance(d,e.u.shares(d)))[3]
    select = sig.matrix(d,axis,e.u.targets(d,"neissQ",score,3,10,"equal",{}))
    fill = sig.quarter_path(d,axis,windows,select,report)
    # Reconstruct the pre-boundary inventory without dividing by the next return;
    # that would erase a name on a future -100% event.
    ix = axis.get_loc(dates[0])
    known = []
    old = np.zeros((1,len(d.close.columns)))
    carry = np.zeros(1)
    for j in range(ix-1,len(axis)-1):
        w = windows[j]
        target = select[j] if j==ix-1 else fill[j-ix,:-1]
        if j==ix:
            old.fill(0.)
            carry.fill(0.)
        held,old,carry,ls,_,_ = w.advance(target[None],old,carry,.001,True)
        end = held[0]*(1+w.current)/(1+ls[0])
        end[w.events[:-1].any(0)] = 0.
        if axis[j+1].month%3:
            expected = end*(1+w.returns[-1])
            expected[w.events[-1]]=0.
            np.testing.assert_allclose(expected,fill[j+1-ix,:-1],atol=1e-11,rtol=0)
            known.append(end)
        else:
            known.append(select[j+1])
    return fill,np.stack(known)


def build(d,tape,report):
    axis = d.rebal[:-2]
    dates = axis[-190:]
    windows = list(p.windows(d,axis,tape[3],tape[2]))
    panel = np.zeros((190,5,len(d.close.columns)+1))
    panel[:,4,:-1] = np.load(L/"ipca.npy",allow_pickle=False)
    e.log("Aligned Core paths and quarterly carry")
    panel[:,0] = core(d,axis,dates,windows)
    panel[:,3],formation = quarter(d,axis,dates,windows,report)
    del windows
    gc.collect()
    e.log("Restoring raw IBES6 demand before fills")
    rev = p.revision
    signals = next(rev.variants(d,rev.load(d)))
    need(signals[0]=="base","IBES specification")
    panel[:,1,:-1] = sig.matrix(d,dates,e.u.targets(d,"ibes",signals[3],1,20,"equal",{}))
    need(np.isfinite(panel).all() and not panel[:2,1].any() and
         (np.abs(panel[2:,1]).sum(1)>0).all(),"order coverage")
    return panel,formation


def main():
    source = json.loads((L/"freeze.json").read_bytes())
    for name,val in source["outputs"].items():
        need(p.sha(L/name)==val,name)
    for name,val in source["sources"].items():
        if not name.startswith("output/"):
            need(p.sha(p.ROOT/name)==val,name)
    report = {}
    d,tape = read()
    panel,known = build(d,tape,report)
    target = L/"orders.npz"
    need(not target.exists(),"orders already frozen")
    with target.open("xb") as f:
        np.savez(f,panel=panel,formation=known)
    p.ch.save(L,"orders",dict(freeze=p.sha(L/"freeze.json"),script=p.sha(Path(__file__)),
                              target=p.sha(target),**report))


if __name__=="__main__":
    need(len(sys.argv)==1,"orders.py takes no arguments")
    with threadpool_limits(limits=1):
        main()
