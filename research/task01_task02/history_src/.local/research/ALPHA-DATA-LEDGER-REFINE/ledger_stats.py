"""Read-only order and daily PB statistics from the frozen LEDGER02 accounts."""
from pathlib import Path
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LEDGER = HERE.parent/"ALPHA-LEDGER-02"
LEGS = ("core","ibes","wq40Q","neissQ","ipca")
PATHS = [("L1-4C_V0", LEDGER/"k9_marginal"),
         *[(f"{path}_{mode}", LEDGER/"artifacts") for path in ("L1F","L1","L2")
           for mode in ("V0","V10_ACCOUNT")]]


def four_sides(shares, trade):
    buy, sell = np.maximum(trade,0), np.maximum(-trade,0)
    cover = np.minimum(buy,np.maximum(-shares,0))
    close = np.minimum(sell,np.maximum(shares,0))
    return {"long_open":buy-cover,"long_sell":close,"short_open":sell-close,"short_cover":cover}


def order_stats(name,orders,account):
    price = orders.ref_price
    opening = account.groupby("month").before.first()
    month = orders.date.dt.to_period("M").astype(str)
    exec_ok = orders.reason.isin(["complete","PB_margin"])
    rawlegs = orders[[f"{l}_requested" for l in LEGS]].to_numpy()
    crosslegs = orders[[f"{l}_internal" for l in LEGS]].to_numpy()
    fills = orders[[f"{l}_filled" for l in LEGS]].to_numpy()
    prior = orders[[f"{l}_drifted_shares" for l in LEGS]].to_numpy()
    assert np.allclose(rawlegs.sum(axis=1),orders.net_requested,rtol=0,atol=1e-9)
    assert np.allclose(crosslegs.sum(axis=1),0,rtol=0,atol=1e-9)
    assert np.allclose(fills.sum(axis=1),orders.net_filled,rtol=0,atol=1e-9)
    records=[]
    for j,leg in enumerate((*LEGS,"NET")):
        aggregate=leg=="NET"
        h=prior.sum(axis=1) if aggregate else prior[:,j]
        raw=rawlegs.sum(axis=1) if aggregate else rawlegs[:,j]
        internal=np.zeros(len(orders)) if aggregate else crosslegs[:,j]
        external=raw-internal
        executed=fills.sum(axis=1) if aggregate else fills[:,j]
        stock_pre_external=h+internal
        raw_side=four_sides(h,raw)
        ext_side=four_sides(stock_pre_external,external)
        fill_side=four_sides(stock_pre_external,executed)
        cross_side=four_sides(h,internal)
        gross_parent=abs(orders.net_requested*price)+orders.missing_target_dollars
        sizes=pd.cut(gross_parent,[-1e-9,100,1000,10000,np.inf],right=False,
                     labels=["<100","100–999","1000–9999","10000+"])
        for side in raw_side:
            d=pd.DataFrame(dict(month=month,size=sizes,reason=orders.reason,side=side,leg=leg,
                raw_demand=raw_side[side]*price,internal=cross_side[side]*price,
                external=ext_side[side]*price,eligible_submitted=np.where(exec_ok,ext_side[side]*price,0),
                fill=fill_side[side]*price,unfilled=(ext_side[side]-fill_side[side])*price,
                parents=(ext_side[side]*price>1e-8).astype(int),
                actual_fill_usd=fill_side[side]*orders.close_mark,unpriced=0.))
            d=d.loc[d[["raw_demand","internal","external","fill"]].abs().sum(axis=1)>1e-8]
            records.append(d)
    more=orders.missing_target_dollars>0
    records.append(pd.DataFrame(dict(month=month[more],size="unknown",reason=orders.reason[more],
         side="unknown",leg="NET",external=orders.missing_target_dollars[more],
         unfilled=orders.missing_target_dollars[more],unpriced=orders.missing_target_dollars[more])))
    d=pd.concat(records,ignore_index=True)
    cols=["raw_demand","internal","external","eligible_submitted","fill","unfilled","parents","actual_fill_usd","unpriced"]
    result=d.groupby(["month","leg","side","size","reason"],observed=True)[cols].sum().reset_index()
    net=result[result.leg.eq("NET")].groupby("month")[["external","unfilled"]].sum().reindex(opening.index,fill_value=0)
    np.testing.assert_allclose(net,account.groupby("month")[["requested","unfilled"]].sum(),atol=1e-6,rtol=0)
    result.insert(0,"account",name)
    result["monthly_open_equity"]=result.month.map(opening)
    result["external_over_open_equity"]=result.external/result.monthly_open_equity
    # One parent can straddle two sides on a reversal. Count unique date/PERMNO once.
    unique=(gross_parent.gt(1e-8)).groupby(month).sum().reindex(opening.index,fill_value=0)
    result=pd.concat([result,pd.DataFrame(dict(account=name,month=unique.index,leg="NET",
        side="all_unique",size="all",reason="all",parents=unique.values))],ignore_index=True)
    return result


def borrow_tiers(con,path):
    query="""
      SELECT date, borrow_rate,
        sum(greatest(-prev_shares*prior_mark,0)) short_basis
      FROM read_parquet(?)
      WHERE prev_shares < 0
      GROUP BY date, borrow_rate ORDER BY date, borrow_rate
      """
    return con.execute(query,[str(path)]).df()


def long_stats(name, daily, cols):
    rows=[]
    for key in cols:
        s=daily[key]
        peak=s.abs().idxmax() if key=="future" else s.idxmax()
        rows.append(dict(account=name,row_type="summary",metric=key,mean=s.mean(),
                         median=s.median(),p95=s.quantile(.95),peak=s.loc[peak],
                         peak_date=daily.loc[peak,"date"],count=s.count()))
    long=daily.melt(id_vars=["date","month"],value_vars=cols,var_name="metric",value_name="value")
    return pd.concat([long.assign(account=name,row_type="daily"),pd.DataFrame(rows)],ignore_index=True)


def main():
    con=duckdb.connect(config={"threads":2,"memory_limit":"1500MB"})
    o=[]; exposure=[]; costs=[]
    for account,dir_ in PATHS:
        d=pd.read_parquet(dir_/f"{account}_DAILY.parquet")
        orders=pd.read_parquet(dir_/f"{account}_ORDERS.parquet")
        o.append(order_stats(account,orders,d))
        d["stock_net"]=d.long-d.short
        d["stock_gross"]=d.long+d.short
        d["restricted_cash_model"]=d.proceeds+d.short_margin+d.future_margin
        d["purchasing_margin_headroom"]=d.net_asset-d.market-d.claims.clip(lower=0)-d.required_margin
        d["incremental_long_buying_power"]=d.purchasing_margin_headroom.clip(lower=0)/.151
        d["funded_cash_before_loan"]=d.cash-d.restricted_cash_model
        d["free_cash_interest_eligible_total"]=d.cash+d.loan
        tiers=borrow_tiers(con,dir_/f"{account}_INVENTORY.parquet")
        tiers["tier_bp"]=np.rint(1e4*tiers.borrow_rate).astype(int)
        byday=tiers.pivot(index="date",columns="tier_bp",values="short_basis").reindex(d.date).fillna(0)
        for bp in (50,150,350):
            d[f"short_basis_{bp}bp"]=byday.reindex(columns=[bp],fill_value=0)[bp].to_numpy()
            d[f"borrow_{bp}bp"]=d[f"short_basis_{bp}bp"]*.98*bp/1e4/252
        d["charge_if_100pct_tier"]=sum(d[f"short_basis_{bp}bp"]*bp/1e4/252 for bp in (50,150,350))
        d["net_delta_vs_100pct_tier"]=d.borrow+d.borrow_penalty-d.charge_if_100pct_tier
        np.testing.assert_allclose(d.borrow,d[["borrow_50bp","borrow_150bp","borrow_350bp"]].sum(axis=1),atol=1e-8,rtol=0)
        exposure.append(long_stats(account,d,["net_asset","stock_net","stock_gross","long","short","future",
              "cash","free_cash","restricted_cash_model","required_margin","short_margin","future_margin",
              "loan","proceeds","shortfall","purchasing_margin_headroom","incremental_long_buying_power",
              "funded_cash_before_loan","free_cash_interest_eligible_total","claims","gross_claims",
              "unknown_claims","BA_value","stale_value","missing_return_value","borrow_unknown",
              "short_basis_50bp","short_basis_150bp","short_basis_350bp"]))
        costs.append(long_stats(account,d,["interest","financing","borrow","borrow_50bp","borrow_150bp",
                     "borrow_350bp","borrow_penalty","charge_if_100pct_tier","net_delta_vs_100pct_tier",
                     "trade_fee","market_fee","hedge_fee","roll","distribution","claims_created","claim_cash_received"]))
        print(account,len(d),flush=True)
    pd.concat(o,ignore_index=True).to_csv(HERE/"ORDER_ATTRIBUTION.csv",index=False,encoding="utf-8-sig")
    pd.concat(exposure,ignore_index=True).to_csv(HERE/"ACCOUNT_EXPOSURE.csv",index=False,encoding="utf-8-sig")
    pd.concat(costs,ignore_index=True).to_csv(HERE/"COST_COMPONENTS.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":
    main()
