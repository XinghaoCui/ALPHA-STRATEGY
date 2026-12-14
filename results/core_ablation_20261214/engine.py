"""Batch the exact same-clock ledger. Only monthly next-close books without internal trades."""
from __future__ import annotations
import numpy as np
import pandas as pd
import c1_capital_efficient as c1
import p03_capital_ledger as p03
from design import require

LEGS = ["core","ibes","wq40Q","neissQ","ipca"]


class Panel:
    def __init__(self, dates, cols, book):
        self.dates = dates
        self.target = np.zeros((len(dates),len(cols)+1))
        self.end = np.zeros_like(self.target)
        lookup = {k:n for n,k in enumerate(cols)}
        lookup["index_future"] = len(cols)
        self.gross = np.zeros(len(dates))
        self.carry = np.zeros(len(dates))
        for j,t in enumerate(dates):
            m = book[t]
            require(m.execution_clock=="next_close" and m.internal_cost==0.
                    and m.internal_turnover==0., "not a monthly close book")
            for values, arr in ((m.target,self.target),(m.end_value,self.end)):
                require(values.index.is_unique,"duplicate instrument")
                pos = [lookup[k] for k in values.index]
                arr[j,pos] = values.to_numpy(float)
            self.gross[j],self.carry[j] = m.gross,m.overnight_carry
        require(all(np.isfinite(x).all() for x in
                    (self.target,self.end,self.gross,self.carry)), "nonfinite book")


def tiers(d,dates):
    rows=[]
    for t in dates:
        m = d.mcap.loc[t]
        q1,q2 = c1.size_tiers(m.where(d.univ.loc[t]))
        require(np.isfinite([q1,q2]).all(),"failed size breakpoints")
        mc=m.to_numpy(float)
        rows.append(np.where(~np.isfinite(mc)|(mc<q1),2,np.where(mc<q2,1,0)))
    return np.stack(rows)


def scale_core_only(panel, coeff, cost=.001):
    """All core histories from first common month, before any formal allocation."""
    last = np.zeros((len(coeff),panel.target.shape[1]))
    carry = np.zeros(len(coeff))
    returns = np.zeros_like(coeff)
    for j in range(len(panel.dates)):
        scale = coeff[:,j]
        active = (panel.target[j]!=0.) | (last!=0.).any(axis=0)
        turn = np.abs(scale[:,None]*panel.target[j,active]-last[:,active]).sum(axis=1)
        r = carry+scale*(panel.gross[j]-panel.carry[j])-cost*turn
        require((1+r>0).all(),"core insolvent")
        returns[:,j] = r
        last = (scale/(1+r))[:,None]*panel.end[j]
        carry = scale*panel.carry[j]/(1+r)
    return returns

def batch(dates, panels, allocation, risk, tier, rf, market, cfg, mode):
    """allocation shape [spec, month, leg]. State in units of the combined LS book."""
    count,n,k = allocation.shape
    require(k==len(panels) and n==len(dates)==len(tier) and
            np.isfinite(allocation).all() and (allocation>=0).all()
            and allocation.sum(axis=2).max()<=1+1e-10, "weights")
    offsets = [p.dates.get_indexer(dates) for p in panels]
    require(all((a>=0).all() for a in offsets),"missing month")
    rate = .002 if mode=="stress" else .001
    last = np.zeros((count,panels[0].end.shape[1]))
    carry = np.zeros(count)
    out = []
    scales = allocation.copy()
    scales[:,:,0] *= risk["lev"]
    for j,t in enumerate(dates):
        a = scales[:,j]
        rows = [pos[j] for pos in offsets]
        def vec(attr):
            return np.stack([getattr(p,attr)[i] for p,i in zip(panels,rows)])
        target, end = vec("target"),vec("end")
        gross, following = vec("gross"),vec("carry")
        now = np.einsum("ik,kj->ij",a,target)
        volume = np.abs(now-last).sum(axis=1)
        fee = rate*volume
        ls = carry+a@(gross-following)-fee
        require((1+ls>0.).all(),"insolvent LS")
        last = np.einsum("ik,kj->ij",a,end)/(1+ls[:,None])
        carry = (a@following)/(1+ls)
        short = np.maximum(-now[:,:-1],0.)
        L = np.maximum(now[:,:-1],0.).sum(axis=1)
        S = short.sum(axis=1)
        F = abs(now[:,-1])
        mix = np.stack([short[:,tier[j]==b].sum(axis=1) for b in range(3)],axis=1)
        require(np.allclose(mix.sum(axis=1),S,atol=1e-11,rtol=0),"borrow mix")
        mix = mix/np.where(S>0,S,1.)[:,None]
        mix[S==0,0] = 1.
        r = float(rf.loc[t.to_period("M")+1])
        m = float(market.loc[t.to_period("M")+1])
        for i in range(count):
            mix_i = dict(zip(("large","mid","small"),mix[i]))
            p = p03.ledger_month(ls[i],L[i],S[i],F[i],r,cfg,short_mix=mix_i)
            require(not p["margin_violation"] and 1+p["total_net"]>0. and
                    max(abs(p[kk]) for kk in ("resid_identity","resid_equity","resid_cash"))<1e-10,
                    "PB constraints")
            net = p.pop("total_net")
            p.update(formation_date=t, month=str(t.to_period("M")+1),
                     mode=mode, spec=risk["spec"][i],v0=net,
                     v10=net if mode=="core" else .9*net+.1*m, mkt=m,
                     turnover=volume[i]*.5, trade_cost=fee[i], core_weight=allocation[i,j,0],
                     mix_large=mix[i,0],mix_mid=mix[i,1],mix_small=mix[i,2],
                     core_gross=a[i,0]*(gross[0]-following[0]),
                     **{name:x[i,j] for name,x in risk.items() if name!="spec"})
            for h in range(1,len(LEGS)):
                p["weight_"+LEGS[h]]=allocation[i,j,h] if h<k else 0.
            out.append(p)
    return pd.DataFrame(out)
