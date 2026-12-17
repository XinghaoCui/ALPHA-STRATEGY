"""Exhibits from the signed aggregate ledgers only."""
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from results.ipca_budget_20261215 import publish as shared

a,cs = shared.a,shared.cs
BASE = "four_iv_k6_r1"
LEGS = ["core","ibes","neissQ","ipca"]
LABELS = ["Core","IBES","净发行","第四腿"]
CASES = [f"{p}{m:02d}" for p in ("cash","iv") for m in range(1,15)]
EDGES = [(BASE,s) for s in CASES]
DEST = HERE/"exhibits"


def regimes(x):
    daily = pd.read_parquet(cs.ff.RF_PATH,columns=["date","mkt"])
    vol = daily.groupby(pd.DatetimeIndex(daily.date).to_period("M")).mkt.std().loc[x.index]*np.sqrt(252)
    cs.check(np.isfinite(vol).all(),"volatility series")
    return {"full":np.ones(len(x),bool),"up":x.mkt>=0,"down":x.mkt<0,
            "high_vol":vol>=.20,"normal_vol":vol<.20,"ex2021":x.index.year!=2021,
            **{str(k):x.index.year==k for k in x.index.year.unique()}}


def breakdown(tables,paths):
    index = pd.MultiIndex.from_product([a.BPS,a.CALENDAR],names=["mode","month"])
    sides = tables["sides"]
    sides = a.align(sides[sides.spec==BASE],index,"sides")
    contributions = a.align(tables["contribution"],index,"contributions")
    masks = regimes(paths[BASE,"fixed"])
    active,accounts,segment,risk,linked,by_stock = [],[],[],[],[],[]
    for mode in a.BPS:
        base = paths[BASE,mode]
        standalone = pd.DataFrame({s:paths[f"iv{1<<i:02d}",mode].v0-base.rf for i,s in enumerate(LEGS)})
        standalone["first3"] = paths["cash07",mode].v0-base.rf
        standalone["fourth_orig"] = paths["cash08",mode].v0-base.rf
        active.append(standalone.corr().rename_axis("series").reset_index().assign(mode=mode))
        side = sides.loc[mode].set_axis(base.index)
        phi = contributions.loc[mode,LEGS].set_axis(base.index)
        for pf,f in a.PORTS.items():
            net = base[pf]-base.rf
            terms = f*phi
            terms["market"] = (1-f)*(base.mkt-base.rf)
            a.compare("monthly Shapley excess",terms.sum(axis=1),net)
            risk_share = terms.apply(lambda col: col.cov(net))/net.var()
            a.compare("risk contributions",risk_share.sum(),1.)
            opening = (1+base[pf]).cumprod().shift(1,fill_value=1.)
            wealth = terms.assign(rf=base.rf).mul(opening,axis=0)
            a.compare("terminal linkage",wealth.sum().sum(),(1+base[pf]).prod()-1)
            linked.append(wealth.assign(mode=mode,portfolio=pf).reset_index())
            for term in terms:
                risk.append(dict(mode=mode,portfolio=pf,term=term,excess_ann=12*terms[term].mean(),
                                 var_share=risk_share[term],terminal_dollars=wealth[term].sum()))
            cost = pd.DataFrame(dict(long_gross=f*side.long_gross,short_gross=f*side.short_gross,
                hedge=f*side.future_gross,market=terms.market,trade=-f*base.trade_cost,
                borrow=-f*(base.borrow_fee+base.unborrowable_cost),roll=-f*base.futures_basis_roll_cost,
                funding=f*(base.cash_interest+base.proceeds_interest+base.short_margin_interest+
                           base.futures_margin_interest-base.financing_cost-base.violation_spread_cost-base.rf)))
            a.compare("costs to net",cost.sum(axis=1),net)
            accounts.append(pd.concat([terms.add_prefix("phi_"),cost],axis=1).assign(
                mode=mode,portfolio=pf,excess=net,rf=base.rf,mkt=base.mkt).reset_index())
            for segment_name,mask in masks.items():
                y = net.loc[mask]
                cols = pd.concat([terms.add_prefix("phi_"),cost],axis=1).loc[mask]
                a.compare("segment contributions",cols.filter(like="phi_").sum().sum(),y.sum())
                segment.append(dict(mode=mode,portfolio=pf,period=segment_name,n=len(y),total_excess=y.sum(),
                    mean_excess=y.mean(),sharpe=a.sharpe(y.to_numpy()),**cols.sum().to_dict()))
                for spec in [BASE,*CASES]:
                    v = paths[spec,mode].loc[mask]
                    e = v[pf]-v.rf
                    by_stock.append(dict(mode=mode,portfolio=pf,period=segment_name,spec=spec,n=len(e),
                      mean_excess=e.mean(),sharpe=a.sharpe(e.to_numpy()),win=(e>0).mean(),
                      mean_net=v[pf].mean(),mean_market=v.mkt.mean(),vol_net=v[pf].std()*np.sqrt(12)))
    return dict(correlations=pd.concat(active),risk=pd.DataFrame(risk),linked=pd.concat(linked),
                components=pd.concat(accounts),attribution_by_period=pd.DataFrame(segment),
                by_period=pd.DataFrame(by_stock))

def detail(data,paths,metrics,pairs,fits):
    rows = []
    for spec in (BASE,*CASES):
        m = 15 if spec==BASE else int(spec[-2:])
        labels = [l for i,l in enumerate(LABELS) if m & (1<<i)]
        label = "R1" if spec==BASE else "+".join(labels)
        stat = metrics.loc[spec,"fixed","v10"]
        term = fits.loc[("fixed","v10",spec,"level",5,"alpha")]
        row = dict(spec=spec,legs=label,policy="R1" if m==15 else spec[:-2],sharpe=stat.sharpe,
            cagr=stat.cagr,mdd=stat.mdd,stress=metrics.loc[(spec,"stress","v10"),"sharpe"],
            alpha=term.estimate,alpha_t=term.t)
        if m!=15:
            q = pairs.loc[BASE,spec,"fixed","v10","full",12]
            row.update({k:q[k] for k in ("ds","ds_lo","ds_hi","dc","dc_lo","dc_hi","holm","loo_positive")})
        rows.append(row)
    data["overview"] = pd.DataFrame(rows)
    # Falling below RF is a retrospective conditioning event, not a timing rule.
    out = []
    for mode in a.BPS:
        for pf in a.PORTS:
            b = paths[BASE,mode]
            for i,leg in enumerate(LEGS):
                x = paths[f"cash{15-(1<<i):02d}",mode]
                v = paths[f"cash{1<<i:02d}",mode]
                d = b[pf]-x[pf]
                passive = a.PORTS[pf]*b.rf+(1-a.PORTS[pf])*b.mkt
                rest = x[pf]-passive
                missing = x[pf]<x.rf
                out.append(dict(mode=mode,portfolio=pf,leg=leg,n_loss=missing.sum(),
                    n_better=(d[missing]>0).sum(),mean_gain=d[missing].mean(),
                    orig_corr=(v[pf]-passive).corr(rest),marginal_corr=d.corr(rest),
                    var_delta=12*((b[pf]-b.rf).var()-(x[pf]-x.rf).var()),
                    annual_increment=12*d.mean()))
    data["downside"] = pd.DataFrame(out)


def charts(stage,nav,pairs):
    labels = {BASE:"正式 R1"}
    for spec in CASES:
        mask = int(spec[-2:])
        labels[spec] = ("留现 " if spec.startswith("cash") else "重配 ")+ "+".join(
            l for i,l in enumerate(LABELS) if mask & (1<<i))
    for policy in ["iv","cash"]:
        groups = [[f"{policy}{m:02d}" for m in masks]
                  for masks in ([1,2,4,8],[3,5,9],[6,10,12],[14,13,11,7])]
        shared.draw_comparisons(nav,BASE,groups,labels,stage/(policy+".png"))
    labels = {f"{p}{15-(1<<i):02d}":"删"+l+("，重配" if p=="iv" else "，留现")
              for i,l in enumerate(LABELS) for p in ("cash","iv")}
    shared.draw_intervals(pairs,[(BASE,k) for k in labels],labels,stage/"intervals.png")
    plt = shared.plot_tools()
    with plt.rc_context(shared.STYLE):
        fig,axes = plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
        for ax,mode in zip(axes,a.BPS):
            ax.set_title(f"单边 {a.BPS[mode]} bp",loc="left")
            for key,label,c in [(mode+"_v10_"+BASE,"R1 V10",shared.BLUE),(mode+"_v0_"+BASE,"R1 V0",shared.RED),
                                ("mix","90% 现金 + 10% 市场",shared.GREEN),("market","美国市场","#926837"),("rf","现金","#808895")]:
                ax.plot(nav.index.to_timestamp("M"),nav[key]-1,label=label,color=c,lw=2 if key.startswith(mode) else 1.4)
            shared.format_time(ax)
            ax.legend(frameon=False,loc="upper left",fontsize=9)
        fig.suptitle("四腿组合与被动基准  |  累计净收益，2015 年 2 月至 2025 年 11 月")
        fig.savefig(stage/"benchmark.png",dpi=155)
        plt.close(fig)

def main():
    cs.check(not DEST.exists(),"exhibits already present")
    tables,sources = shared.read_audited(HERE,EDGES,extra=("sides","contribution","bridge","concentration"))
    for helper in (Path(shared.__file__), Path(shared.scoring.__file__)):
        key = helper.relative_to(ROOT).as_posix()
        ref = json.loads((HERE/"out/manifest.json").read_bytes())
        cs.check(cs.sha(helper)==ref["sources"][key],"helper version "+key)
    paths,scores,pairs,_ = shared.compare_accounts(tables,EDGES)
    nav = shared.wealth_table(paths)
    metrics = shared.account_table(paths,scores,nav)
    fits = shared.factor_table(paths,tables["attribution"],EDGES)
    cols = ["n","estimate","se","t","p","lo","hi","r2"]
    cs.check(len(fits)==(29+28)*4*3*7 and fits.index.is_unique and fits.n.eq(130).all()
             and np.isfinite(fits[cols].to_numpy(float)).all()
             and fits.xs("level",level="role").ref.eq("").all()
             and fits.xs("delta",level="role").ref.eq(BASE).all(),"FF6 coverage")
    data = breakdown(tables,paths)
    g = tables["concentration"].copy()
    g["year"] = g.month.str[:4]
    data["stock_by_year"] = g.groupby(["year","group","bucket"],as_index=False).gross.sum()
    detail(data,paths,metrics,pairs,fits)
    data.update(ff6=fits.reset_index(),wealth=nav.reset_index(),metrics=metrics.reset_index())
    sources["exhibit_script"] = cs.sha(Path(__file__))
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        stage = Path(folder)/DEST.name
        stage.mkdir()
        for name,df in data.items():
            df.to_csv(stage/(name+".csv"),index=False)
        charts(stage,nav,pairs)
        after = shared.signatures(HERE,EDGES,[n+".csv" for n in tables])
        cs.check(after.items() <= sources.items() and sources["exhibit_script"]==cs.sha(Path(__file__)),"changed files")
        sources["outputs"] = {f.name:cs.sha(f) for f in sorted(stage.iterdir())}
        (stage/"sources.json").write_text(json.dumps(sources,indent=2,ensure_ascii=False),encoding="utf8")
        stage.rename(DEST)
    print("Signed exhibits", len(metrics),"accounts",len(fits),"factor rows")


if __name__=="__main__":
    main()
