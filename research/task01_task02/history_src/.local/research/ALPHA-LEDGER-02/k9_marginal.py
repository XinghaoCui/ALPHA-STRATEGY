"""One fixed-budget cash ablation of K9 and comparisons with the saved accounts."""
import argparse
import json
import sys

from run_ledger02 import (
    HERE, ROOT, BASE, D01, DAILY, Market, account, csv, pd, np, stock_mark, STOCK_FEE,
)
from reconcile import verify
from report_metrics import daily_to_month, drawdown

sys.path.insert(0, str(ROOT/"src"))
from alpha_lab.inference import fixed_alpha

STRATEGY = ROOT.parent/"ALPHA-STRATEGY-LATEST"
sys.path[:0] = [str(STRATEGY),str(STRATEGY/"results/fiveleg_improvement_20261201")]
from c1_capital_efficient import paired_block_bootstrap

EXISTING = HERE/"artifacts"
OUT = HERE/"k9_marginal"
PATHS = ("L1-4C", "L1F", "L1")


def cash_account(out):
    source = pd.read_parquet(D01/"V10_TARGET_INSTRUCTIONS.parquet")
    market = Market(source.permno.unique())
    mask = source.leg.eq("K9")
    source.loc[mask,["old","new"]] = 0.
    fixed = csv(D01/"V10_FROZEN_BUDGET.csv", index_col=0, parse_dates=True)
    # The account applies exactly the usual four saved weights and hedge formula.
    # Zeroing K9 instructions leaves its budget in cash with no redistribution.
    account("L1-4C", "V0", market, source, fixed, fixed, out)
    fills = pd.read_parquet(out/"L1-4C_V0_ORDERS.parquet",columns=["ipca_target_shares","ipca_filled"])
    assert not fills.to_numpy().any()
    info = verify(out,"L1-4C_V0")
    (out/"RECON_SUMMARY.json").write_text(json.dumps(info,indent=2),encoding="utf-8")


def matched_natural_original(formations):
    """Fill the missing original natural series on the C natural-leg mark rules.

    This is a unit long-short sleeve with no PB finance or Market allocation.
    It uses the same split/fee/locked-claim method as Task02's saved C sleeve.
    """
    existing = pd.read_parquet(D01/"K9_REBUILT_TARGETS.parquet",columns=["permno"])
    old = pd.read_parquet(D01/"K9_TARGETS.parquet",columns=["date","permno","weight_old"])
    old = old.dropna(subset=["weight_old"])
    market = Market(existing.permno.unique())
    days = market.days
    month_end = days[~days.to_period("M").duplicated(keep="last")]
    groups = old.groupby("date")
    n = len(market.ids)
    shares = np.zeros((1,n))
    initial = days.get_loc(formations[0])
    marks = np.nan_to_num(abs(market.prc[initial,market.pos]).astype(float))
    last_factor = np.nan_to_num(market.cfacshr[initial,market.pos].astype(float))
    cash, locked_claims = 1., 0.
    rows = []
    for decision in formations:
        i = days.get_loc(decision)
        last = days.get_loc(month_end[month_end.get_loc(decision)+1])
        start = cash + np.dot(shares[0],marks) + locked_claims
        weights = groups.get_group(decision).set_index("permno").weight_old
        target = weights.reindex(market.ids,fill_value=0).to_numpy()*start
        goals = np.divide(target,marks,out=shares[0].copy(),where=marks>0)
        for day in range(i+1,last+1):
            price, _, ret, split, event, exit_ret, allowed = market.session(day,last_factor)
            shares,marks,distribution,claim,_ = stock_mark(shares,marks,split,price,ret,event,exit_ret)
            cash += distribution.sum()
            locked_claims += claim.sum()
            if day==i+1:
                fill = np.where(allowed,goals*split-shares[0],0.)
                signed = fill*marks
                cash -= signed.sum()+STOCK_FEE*abs(signed).sum()
                shares[0] += fill
        rows.append((cash+np.dot(shares[0],marks)+locked_claims)/start-1)
    return pd.Series(rows,index=formations,name="ipca")


def return_metrics(ret, rf, factors, daily_nav=None):
    excess = ret-rf
    alpha = fixed_alpha(excess,factors,lags=5)
    result = dict(annual_mean=ret.mean()*12,cagr=(1+ret).prod()**(12/len(ret))-1,
                  excess_sharpe=np.sqrt(12)*excess.mean()/excess.std(),
                  raw_sharpe=np.sqrt(12)*ret.mean()/ret.std(),
                  annual_vol=ret.std()*np.sqrt(12),monthly_drawdown=drawdown((1+ret).cumprod()),
                  ff6_alpha_annual=12*alpha.alpha,ff6_nw5_t=alpha.t_stat,months=len(ret))
    if daily_nav is not None:
        result["daily_drawdown"]=drawdown(daily_nav/1e6)
    return result


def net_order_deltas(left, right, out):
    def book(path, suffix):
        root = out if path=="L1-4C" else EXISTING
        x = pd.read_parquet(root/f"{path}_V0_ORDERS.parquet",
                            columns=["date","permno","net_requested","ref_price","missing_target_dollars"])
        return x.assign(order_usd=x.net_requested*x.ref_price)[
            ["date","permno","order_usd","missing_target_dollars"]].rename(
                columns={"order_usd":suffix,"missing_target_dollars":"unsized_"+suffix})
    x = book(left,"path").merge(book(right,"base"),how="outer",on=["date","permno"],
                               validate="1:1").fillna({"path":0,"base":0,"unsized_path":0,"unsized_base":0})
    x = x.assign(month=x.date.dt.to_period("M").astype(str),
                 different=abs(x.path-x.base)>1e-7,
                 sign_reversal=x.path*x.base < -1e-14,
                 signed_demand_l1=abs(x.path-x.base),
                 opened_keys=abs(x.path).gt(1e-7)&abs(x.base).le(1e-7),
                 removed_keys=abs(x.base).gt(1e-7)&abs(x.path).le(1e-7))
    return x.groupby("month")[["different","sign_reversal","signed_demand_l1","opened_keys","removed_keys",
                               "unsized_path","unsized_base"]].sum()


def analyze(out):
    f = csv(BASE/"d02/monthly_factors.csv",index_col=0)
    ff = f[["mktrf","smb","hml","rmw","cma","umd"]]
    natural = csv(out/"K9_NATURAL_RETURNS.csv",index_col=0,parse_dates=True)
    natural.index = pd.to_datetime(natural.realized_through).dt.to_period("M").astype(str)
    natural = natural.reindex(f.index)
    assert len(f)==130 and natural[["original_matched","corrected","original_GA03"]].notna().all().all()
    rows=[]

    def put(section,path,mode,values,month="",reference=""):
        for metric,value in values.items():
            rows.append(dict(section=section,path=path,mode=mode,reference=reference,
                             month=month,metric=metric,value=value))

    cash = {}; daily = {}; formula_daily = {}; pnl = {}
    costs = ["trade_fee","hedge_fee","borrow","borrow_penalty","financing","roll"]
    other = ["stock_gain","hedge_gain","interest"]
    for path in PATHS:
        root = out if path=="L1-4C" else EXISTING
        day = pd.read_parquet(root/f"{path}_V0_DAILY.parquet")
        book = daily_to_month(day)
        assert book.index.equals(f.index)
        np.testing.assert_allclose(book.rf,f.rf,atol=1e-12,rtol=0)
        np.testing.assert_allclose((book[other].sum(axis=1)-book[costs].sum(axis=1))/book.opening_nav,
                                   book["return"],atol=1e-12,rtol=0)
        cash[path]=book
        daily[path]=day.net_asset
        month_growth=.9*day.net_asset/day.groupby("month").before.transform("first")
        month_growth+=.1*(1+day.market_return).groupby(day.month).cumprod()
        formula = .9*book["return"]+.1*f.mkt
        formula_nav = 1e6*(1+formula).cumprod().shift(fill_value=1.)
        formula_daily[path]=day.month.map(formula_nav)*month_growth
        np.testing.assert_allclose(formula_daily[path].groupby(day.month).last()/1e6,
                                   (1+formula).cumprod(),atol=1e-12,rtol=0)
        pnl[path]=book[other+costs].div(book.opening_nav,axis=0)
        stats=return_metrics(book["return"],f.rf,ff,daily[path])
        stats.update(book[costs+["interest","requested","unfilled","internal_cross"]].sum().to_dict())
        stats["annual_stock_turn"]=book.turnover.mean()*12
        stats["executed_gross_usd"]=day.traded.sum()
        put("PORTFOLIO",path,"V0",stats)
        put("PORTFOLIO",path,"V10_FORMULA",return_metrics(formula,f.rf,ff,formula_daily[path]))
        for m in f.index:
            put("MONTHLY_PORTFOLIO",path,"V0",
                {"return":book.loc[m,"return"],"rf":f.loc[m,"rf"],"half_stock_turn":book.loc[m,"turnover"],
                 **book.loc[m,costs+["interest","requested","unfilled","internal_cross"]].to_dict()},
                month=m)
            put("MONTHLY_PORTFOLIO",path,"V10_FORMULA",{"return":formula[m]},month=m)
    base = cash["L1-4C"]["return"]
    down = base.lt(0)
    market_down=f.mkt.lt(0)
    for col,path in [("original_matched","L1F"),("corrected","L1"),("original_GA03","GA03_ORIGINAL_LEG")]:
        standalone=natural[col]
        put("NATURAL_LEG",path,"STANDALONE",return_metrics(standalone,f.rf,ff))
        if col=="original_GA03":
            continue
        roll=standalone.rolling(36,min_periods=36).corr(base)
        put("DIVERSIFICATION",path,"STANDALONE",
            dict(correlation=standalone.corr(base),four_leg_down_correlation=standalone[down].corr(base[down]),
                 four_leg_down_months=int(down.sum()),market_down_correlation=standalone[market_down].corr(base[market_down]),
                 market_down_months=int(market_down.sum()),rolling36_mean=roll.mean(),
                 rolling36_min=roll.min(),rolling36_max=roll.max(),rolling36_last=roll.iloc[-1]),reference="L1-4C")
        for m in f.index:
            put("MONTHLY_NATURAL",path,"STANDALONE",dict(return_value=standalone[m],
                rolling36_correlation=roll[m]),month=m,reference="L1-4C")

    for path,ref in (("L1F","L1-4C"),("L1","L1-4C"),("L1","L1F")):
        a,b = cash[path],cash[ref]
        absolute_cost = a[costs].sum()-b[costs].sum()
        change = pnl[path]-pnl[ref]
        friction = change[costs].sum(axis=1)
        pre_friction_change = change[other].sum(axis=1)
        d = a["return"]-b["return"]
        np.testing.assert_allclose(pre_friction_change-friction,d,atol=1e-12,rtol=0)
        orders = net_order_deltas(path,ref,out)
        put("TRADING_EFFECT",path,"V0",{**{"delta_"+k:v for k,v in absolute_cost.items()},
             **{k+"__annual_normalized_drag":12*v for k,v in change[costs].mean().items()},
             **orders.sum().to_dict(),
             "delta_external_executed_usd":(daily_trade(path,out)-daily_trade(ref,out)),
             "delta_unfilled_usd":a.unfilled.sum()-b.unfilled.sum(),
             "delta_internal_cross_usd":a.internal_cross.sum()-b.internal_cross.sum(),
             "annual_net_return_difference":12*d.mean(),
             "annual_before_listed_friction_difference":12*pre_friction_change.mean(),
             "annual_added_friction":12*friction.mean(),
             "annual_stock_gain_difference":12*change.stock_gain.mean(),
             "annual_hedge_gain_difference":12*change.hedge_gain.mean(),
             "annual_interest_difference":12*change.interest.mean()},reference=ref)
        for mode,multiplier in [("V0",1.),("V10_FORMULA",.9)]:
            aa=multiplier*a["return"]+(1-multiplier)*f.mkt
            bb=multiplier*b["return"]+(1-multiplier)*f.mkt
            inc=aa-bb
            boot=paired_block_bootstrap(aa-f.rf,bb-f.rf,reps=2000,block=12,seed=20261209)
            variance=12*inc.var()
            interaction=24*bb.cov(inc)
            np.testing.assert_allclose(variance+interaction,12*(aa.var()-bb.var()),atol=1e-15,rtol=0)
            put("MARGINAL",path,mode,dict(
                delta_sharpe=boot["d_sharpe"],delta_sharpe_ci_low=boot["d_sharpe_lo"],
                delta_sharpe_ci_high=boot["d_sharpe_hi"],paired_months=boot["n"],
                annual_increment_vol=inc.std()*np.sqrt(12),
                annual_euler_increment_risk=aa.cov(inc)/aa.std()*np.sqrt(12),
                annual_increment_variance=variance,annual_covariance_interaction=interaction,
                annual_portfolio_variance_delta=variance+interaction,
                account_increment_reference_correlation=bb.corr(inc)),reference=ref)
            for m in f.index:
                values={"net_account_increment":inc[m]}
                if mode=="V0":
                    values.update(orders.loc[m].to_dict(),listed_friction_change=friction[m],
                                  before_listed_friction_change=pre_friction_change[m])
                put("MONTHLY_MARGINAL",path,mode,values,reference=ref,month=m)
    result=pd.DataFrame(rows)
    assert not result.duplicated(["section","path","mode","reference","month","metric"]).any()
    result.to_csv(HERE/"K9_MARGINAL_CONTRIBUTION.csv",index=False,encoding="utf-8-sig")
    block=result[result.month.eq("")]
    print(block.loc[block.metric.isin(["cagr","excess_sharpe","annual_vol","ff6_alpha_annual","delta_sharpe",
                "delta_sharpe_ci_low","delta_sharpe_ci_high","annual_euler_increment_risk",
                "correlation","four_leg_down_correlation","rolling36_last",
                "annual_before_listed_friction_difference","annual_added_friction"])].to_string(index=False))


def daily_trade(path,out):
    root = out if path=="L1-4C" else EXISTING
    return pd.read_parquet(root/f"{path}_V0_DAILY.parquet",columns=["traded"]).traded.sum()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["account","natural","analyze"])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage=="account":
        cash_account(OUT)
    elif args.stage=="natural":
        corrected = csv(EXISTING/"LEG_RETURNS.csv",index_col=0,parse_dates=True)
        prior = csv(DAILY/"returns.csv",index_col=0,parse_dates=True)
        comparison = corrected[["ipca","realized_through"]].rename(columns={"ipca":"corrected"})
        comparison["original_matched"] = matched_natural_original(comparison.index)
        comparison["original_GA03"] = prior.ipca
        assert len(comparison)==190 and np.isfinite(comparison.drop(columns="realized_through")).all().all()
        comparison.to_csv(OUT/"K9_NATURAL_RETURNS.csv")
    else:
        analyze(OUT)


if __name__=="__main__":
    main()
