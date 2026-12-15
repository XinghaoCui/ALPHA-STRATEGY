"""Reference for ONE stock session only. Not integrated into the portfolio.
Input shares already adjusted to the same split basis by the caller. Targets are
signed shares, fixed before the session. Use the full target, not a buy list.
"""
import pandas as pd
import numpy as np
from baseline import check

def execute(held,target,price,volume_usd,eligible,cap,fee_bp=0.):
    """Crossed share deltas. No order when untradable. Fractional shares.
    volume_usd must be the available base for this session (actual or scenario).
    Fee bp is flat for testing. The caller handles nonlinear pricing, borrowing,
    dividends, delistings, and margin. Do not call with missing target records.
    """
    inputs=(held,target,price,volume_usd,eligible)
    check(all(x.index.is_unique for x in inputs),'duplicate identifier')
    check(np.isfinite(held).all() and np.isfinite(target).all(),'nonfinite positions')
    check(0<cap<=1 and np.isfinite(fee_bp) and fee_bp>=0,'bad parameters')
    ids=held.index.union(target.index,sort=False)
    old=held.reindex(ids,fill_value=0.).astype(float)
    goal=target.reindex(ids,fill_value=0.).astype(float)
    px=price.reindex(ids).astype(float)
    vol=volume_usd.reindex(ids).astype(float)
    check(pd.api.types.is_bool_dtype(eligible.dtype),'eligibility must be boolean')
    ok=(eligible.reindex(ids,fill_value=False).fillna(False)&px.gt(0)&vol.gt(0)&np.isfinite(px)&np.isfinite(vol))
    wanted=goal-old
    available=(cap*vol/px.where(ok)).where(ok,0.)
    filled=np.sign(wanted)*np.minimum(wanted.abs(),available)
    # Unexecutable positions remain held. A zero fill is not a zero valuation.
    cash_trade=-filled*px.where(ok,0.)
    fee=cash_trade.abs()*fee_bp/1e4
    return pd.DataFrame(dict(before=old,target=goal,requested=wanted,executed=filled,
                             residual=wanted-filled,after=old+filled,
                             cash_change=cash_trade-fee,fees=fee,eligible=ok))
