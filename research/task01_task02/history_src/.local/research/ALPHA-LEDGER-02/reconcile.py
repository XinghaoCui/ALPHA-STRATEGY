"""Independently reconcile saved inventories, order fills and cash."""
import argparse
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from run_ledger02 import HERE, D01, csv


def verify(out, stem):
    daily=pd.read_parquet(out/f"{stem}_DAILY.parquet").set_index("date")
    inventory=pq.ParquetFile(out/f"{stem}_INVENTORY.parquet")
    legs=["core","ibes","wq40Q","neissQ","ipca"]
    summaries=[]; max_units=0.; max_legs=0.
    previous=pd.Series(dtype=float)
    last_date=None
    for batch in inventory.iter_batches(batch_size=120_000):
        part=batch.to_pandas()
        if last_date is not None:
            part=pd.concat([pending,part],ignore_index=True)
        last_date=part.date.iloc[-1]
        pending=part[part.date.eq(last_date)].copy()
        for date,d in part[part.date.ne(last_date)].groupby("date",sort=False):
            previous,summary,units,legs_error=check_day(date,d,previous,legs)
            summaries.append(summary);max_units=max(max_units,units);max_legs=max(max_legs,legs_error)
    previous,summary,units,legs_error=check_day(last_date,pending,previous,legs)
    summaries.append(summary);max_units=max(max_units,units);max_legs=max(max_legs,legs_error)
    inv=pd.DataFrame(summaries).set_index("date")
    assert inv.index.equals(daily.index)
    order=pd.read_parquet(out/f"{stem}_ORDERS.parquet")
    assert not order.duplicated(["date","permno"]).any()
    assert not order.loc[order.flag.ne(1),"net_filled"].abs().gt(1e-9).any()
    no_trade=["no_volume","missing_close","BA_quote","non_TR","delisting","missing_decision_mark"]
    assert not order.loc[order.reason.isin(no_trade),"net_filled"].abs().gt(1e-9).any()
    file=out/"REBUILT_W5.csv" if stem.startswith("L2_") else D01/"V10_FROZEN_BUDGET.csv"
    w=csv(file,index_col=0,parse_dates=True)
    for leg in ("wq40Q","neissQ"):
        carries=w.index[(w.index.month%3!=0)&(w[leg].eq(w[leg].shift())|(w.index==w.index[0]))]
        assert not order.loc[order.formation.isin(carries),leg+"_requested"].abs().gt(1e-9).any()
    for name in legs:
        delta=order[f"{name}_requested"]-(order[f"{name}_target_shares"]-order[f"{name}_drifted_shares"])
        assert delta.abs().max()<1e-10
    signed=order.net_filled*order.close_mark
    cap_fee=(order.fee-abs(signed)*.001).abs().max()
    order_fills=signed.groupby(order.date).sum().reindex(daily.index,fill_value=0)
    order_fees=order.fee.groupby(order.date).sum().reindex(daily.index,fill_value=0)
    cash_steps=(inv.distribution-order_fills-order_fees+daily.interest-daily.financing
                -daily.borrow-daily.borrow_penalty-daily.roll+daily.future_open*daily.hedge_return
                -daily.market_transfer-daily.market_fee-daily.hedge_fee)
    cash=daily.cash_open.iloc[0]+cash_steps.cumsum()
    market=(daily.market_open*(1+daily.market_return)+daily.market_transfer)
    claims=inv.claim.cumsum()
    nav=cash+inv.stock+market+claims
    ret=nav/nav.shift(fill_value=daily.before.iloc[0])-1
    ref=daily.net_asset/daily.before-1
    errors=dict(cash=float(abs(cash-daily.cash).max()),nav=float(abs(nav-daily.net_asset).max()),
                daily_return=float(abs(ret-ref).max()),shares=max_units,leg_net_shares=max_legs,
                order_fee_identity=float(cap_fee),order_inventory_fee=float(abs(order_fees-inv.fees).max()),
                cash_distribution=float(abs(inv.distribution-daily.distribution).max()),
                claim_balance=float(abs(claims-daily.claims).max()),
                worst_day=str(abs(nav-daily.net_asset).idxmax().date()))
    money=[errors[k] for k in ("cash","nav","order_fee_identity","order_inventory_fee","cash_distribution","claim_balance")]
    assert max(money)<=max(1e-6,daily.before.min()*1e-10),(stem,errors)
    assert errors["daily_return"]<=1e-10 and max(max_units,max_legs)<=1e-8,(stem,errors)
    monthly=pd.DataFrame(dict(date=daily.index,nav_error=(nav-daily.net_asset).to_numpy(),
                             cash_error=(cash-daily.cash).to_numpy(),return_error=(ret-ref).to_numpy()))
    monthly.to_parquet(out/f"{stem}_RECON.parquet",index=False)
    print(stem,errors,flush=True)
    return dict(path=stem,**errors)


def check_day(date,d,previous,legs):
    assert not d.permno.duplicated().any()
    d=d.set_index("permno")
    delta=d.end_shares-np.where(d.event,0,d.prev_shares*d.split)-d.net_fill
    leg_delta=d.end_shares-d[[name+"_shares" for name in legs]].sum(axis=1)
    continuity=0. if previous.empty else abs(
        d.prev_shares.subtract(previous,fill_value=0)).max()
    assert d.loc[d.event,"end_shares"].abs().max()<=1e-10 or not d.event.any()
    return d.end_shares,dict(date=date,stock=np.dot(d.end_shares,d.mark),fees=d.fee.sum(),
                            claim=d.claim.sum(),distribution=d.distribution.sum()),+        max(abs(delta).max(),continuity),abs(leg_delta).max()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=lambda p: HERE.joinpath(p).resolve(),default=HERE/"artifacts")
    args=parser.parse_args()
    out=args.output
    out.relative_to(HERE)
    paths=[p.name.removesuffix("_DAILY.parquet") for p in sorted(out.glob("*_DAILY.parquet"))]
    assert len(paths)==8
    pd.DataFrame([verify(out,s) for s in paths]).to_csv(out/"RECON_SUMMARY.csv",index=False)
