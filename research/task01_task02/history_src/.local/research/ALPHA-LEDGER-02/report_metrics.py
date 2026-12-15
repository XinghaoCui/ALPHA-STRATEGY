"""Summarize the frozen H0 and the four fixed LEDGER02 paths."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from run_ledger02 import HERE, ROOT, GA, BASE, csv

sys.path.insert(0,str(ROOT/"src"))
from alpha_lab.inference import fixed_alpha


def drawdown(nav):
    track=np.r_[1.,nav]
    return (track/np.maximum.accumulate(track)-1).min()


def measure(frame, factors, path, mode, nav=None):
    t=frame["return"]
    excess=t-frame.rf
    alpha=fixed_alpha(excess,factors,lags=5)
    return dict(path=path,mode=mode,months=len(t),cagr=(1+t).prod()**(12/len(t))-1,
                excess_sharpe=excess.mean()/excess.std(ddof=1)*np.sqrt(12),
                annual_vol=t.std(ddof=1)*np.sqrt(12),monthly_mdd=drawdown((1+t).cumprod()),
                daily_mdd=drawdown(nav/nav.iloc[0]*nav.attrs.get("first_return_multiplier",1.))
                if nav is not None else np.nan,ff6_alpha_annual=12*alpha.alpha,ff6_nw5_t=alpha.t_stat,
                annual_stock_turn=12*frame.turnover.mean(),
                **{key:frame[key].sum(min_count=1) for key in
                ["trade_fee","market_fee","hedge_fee","financing","borrow","borrow_penalty","roll","interest",
                 "requested","unfilled","internal_cross","blocked_tools"]},
                largest_stale=frame.stale_value.max(),terminal_claims=frame.claims.iloc[-1],
                terminal_gross_claims=frame.gross_claims.iloc[-1],terminal_unknown_claims=frame.unknown_claims.iloc[-1],
                margin_shortfall_peak=frame.shortfall.max())


def daily_to_month(df):
    months=df.groupby("month",sort=True)
    c=months.end_asset.last() if "end_asset" in df else months.net_asset.last()
    start=months.before.first()
    x=pd.DataFrame(index=c.index)
    x["return"]=c/start-1
    x["opening_nav"]=start
    x["ending_nav"]=c
    x["rf"]=months.rf.agg(lambda z:np.prod(1+z)-1)
    x["turnover"]=.5*months.traded.sum()/start
    for field in ["trade_fee","market_fee","hedge_fee","financing","borrow","borrow_penalty","roll",
                  "interest","requested","unfilled","internal_cross","blocked_tools",
                  "stock_gain","hedge_gain","market_gain","distribution","claims_created"]:
        x[field]=months[field].sum()
    for field in ["stale_value","BA_value","missing_return_value","shortfall","borrow_unknown"]:
        x[field]=months[field].max()
    for field in ["claims","gross_claims","unknown_claims","cash","future","free_cash","proceeds"]:
        x[field]=months[field].last()
    x["max_engine_error"]=df.assign(e=df.error.abs()).groupby("month").e.max()
    return x


def summarize(out):
    factors=csv(BASE/"d02/monthly_factors.csv",index_col=0)
    ff=factors[["mktrf","smb","hml","rmw","cma","umd"]]
    monthly=[]; metrics=[]
    exceptions=[]
    h=csv(GA/"H0_formula.csv",index_col="month")
    cost=csv(GA/"H0/ibes6_ledger.csv")
    cost.index=pd.to_datetime(cost.realized_month).dt.to_period("M").astype(str)
    np.testing.assert_allclose(h.v0,cost.net,rtol=0,atol=1e-12)
    np.testing.assert_allclose(h.rf,factors.rf,rtol=0,atol=1e-12)
    v0_cap=1e6*(1+h.v0).cumprod().shift(fill_value=1.)
    keys=["trade_fee","market_fee","hedge_fee","financing","borrow","borrow_penalty","roll","interest",
          "requested","unfilled","internal_cross","blocked_tools","stale_value","claims","gross_claims","unknown_claims","shortfall"]
    for mode,col in [("V0","v0"),("V10_FORMULA","v10_blend")]:
        x=pd.DataFrame(np.nan,index=h.index,columns=keys)
        x["return"]=h[col]
        x["rf"]=h.rf
        x["ending_nav"]=1e6*(1+h[col]).cumprod()
        x["opening_nav"]=x.ending_nav.shift(fill_value=1e6)
        multiplier=1. if mode=="V0" else .9
        historical_cap=x.opening_nav if mode=="V10_FORMULA" else v0_cap
        x["turnover"]=multiplier*cost.turnover
        for target,source in [("trade_fee","trade_cost"),("borrow","borrow_fee"),("borrow_penalty","unborrowable_cost"),
                              ("roll","futures_basis_roll_cost"),("financing","financing_cost")]:
            x[target]=historical_cap*multiplier*cost[source]
        x["interest"]=historical_cap*multiplier*cost[["cash_interest","proceeds_interest","short_margin_interest","futures_margin_interest"]].sum(axis=1)
        metrics.append(measure(x,ff,"H0",mode))
        monthly.append(x.assign(path="H0",mode=mode))
    for path in ["L0","L1F","L1","L2"]:
        for mode in ["V0","V10_ACCOUNT"]:
            df=pd.read_parquet(out/f"{path}_{mode}_DAILY.parquet")
            orders=pd.read_parquet(out/f"{path}_{mode}_ORDERS.parquet",
                                   columns=["date","reason","net_requested","net_filled","ref_price",
                                            "missing_target_dollars"])
            orders["month"]=orders.date.dt.to_period("M").astype(str)
            orders["requested"]=abs(orders.net_requested*orders.ref_price)+orders.missing_target_dollars
            orders["unfilled"]=abs((orders.net_requested-orders.net_filled)*orders.ref_price)+orders.missing_target_dollars
            breakdown=orders.groupby(["month","reason"],as_index=False).agg(
                rows=("date","size"),requested=("requested","sum"),unfilled=("unfilled","sum"))
            exceptions.append(breakdown.assign(path=path,mode=mode))
            m=daily_to_month(df)
            assert m.index.equals(ff.index)
            np.testing.assert_allclose(m.rf,factors.rf,atol=1e-12,rtol=0)
            np.testing.assert_allclose(m.unfilled,breakdown.groupby("month").unfilled.sum().reindex(m.index,fill_value=0),
                                       atol=1e-6,rtol=0)
            nav=df.net_asset.copy();nav.attrs["first_return_multiplier"]=nav.iloc[0]/df.before.iloc[0]
            metrics.append(measure(m,ff,path,mode,nav))
            monthly.append(m.assign(path=path,mode=mode))
            if mode=="V0":
                # Monthly rebased formula, with an arithmetic-composite daily diagnostic.
                day_growth=df.net_asset/df.groupby("month").before.transform("first")
                market_growth=(1+df.market_return).groupby(df.month).cumprod()
                composed=.9*day_growth+.1*market_growth
                f=m.copy()
                f["return"]=.9*m["return"]+.1*factors.mkt
                f["ending_nav"]=1e6*(1+f["return"]).cumprod()
                f["opening_nav"]=f.ending_nav.shift(fill_value=1e6)
                for key in keys+["turnover"]:
                    if key=="turnover":
                        f[key]=.9*m[key]
                    elif key in ("market_fee","blocked_tools"):
                        f[key]=np.nan
                    else:
                        scale=.9*f.opening_nav/m.opening_nav
                        f[key]=m[key]*scale
                for key in ["stock_gain","hedge_gain","distribution","claims_created",
                            "BA_value","missing_return_value","borrow_unknown"]:
                    f[key]=m[key]*scale
                f["market_gain"]=.1*f.opening_nav*factors.mkt
                for key in ["cash","future","free_cash","proceeds","max_engine_error"]:
                    f[key]=np.nan
                formula_nav=composed*df.month.map(f.opening_nav)
                np.testing.assert_allclose(formula_nav.groupby(df.month).last(),f.ending_nav,rtol=0,atol=1e-6)
                formula_nav.attrs["first_return_multiplier"]=formula_nav.iloc[0]/1e6
                metrics.append(measure(f,ff,path,"V10_FORMULA",formula_nav))
                monthly.append(f.assign(path=path,mode="V10_FORMULA"))
    comp=pd.DataFrame(metrics)
    comp.to_csv(out.parent/"LEDGER02_COMPARISON.csv",index=False,encoding="utf-8-sig")
    df=pd.concat(monthly).rename_axis("month").reset_index()
    assert len(df)==14*130 and not df.duplicated(["path","mode","month"]).any()
    df.to_csv(out.parent/"LEDGER02_MONTHLY.csv",index=False,encoding="utf-8-sig")
    pd.concat(exceptions,ignore_index=True).to_csv(out/"ORDER_EXCEPTIONS.csv",index=False)
    print(comp[["path","mode","cagr","excess_sharpe","ff6_alpha_annual","ff6_nw5_t","unfilled","largest_stale"]].to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=HERE/"artifacts")
    args=parser.parse_args()
    out=args.output.resolve()
    out.relative_to(HERE)
    summarize(out)
