"""Independent checks. Read archived CSVs, not the selector or strategy code."""
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
from .release import reset, fingerprints

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
AB = HERE.parent / "core_ablation_20261214" / "out"
FIVE = HERE.parent / "ibes_own_risk_20261214" / "out"


def near(x, y):
    np.testing.assert_allclose(x,y,atol=1e-10,rtol=0,equal_nan=False)


def calc(r, rf):
    x = r-rf
    return np.array([math.sqrt(12)*x.mean()/x.std(ddof=1), (1+r).prod()**(12/len(r))-1])


def keys(frame, columns, expected):
    found=list(frame[columns].itertuples(index=False,name=None))
    if len(found)!=len(expected) or set(found)!=expected:
        raise ValueError(f"Missing, repeated or extra {columns}")


def coverage(summary,pairs,years,months):
    old,new="mih_12_15","ih_12_15"
    specs={("train",s+"_12_15") for s in ("m","i","h","mi","mh","ih","mih")}
    specs.update({("train","mih_flat"),("train","ih_flat"),("validation",old),("validation",new)})
    edges={("train",new,s):range(2005,2010) for s in (old,"i_12_15","h_12_15")}
    edges["train","ih_flat","mih_flat"]=range(2005,2010)
    edges["validation",new,old]=range(2010,2015)
    for pf in ("v0","v10"):
        for cost in ("10","20"):
            a,b=[s+"_pit_ibes_"+cost for s in ("core","ih")]
            for tag,yr in [("full",range(2015,2026)),("early",range(2015,2021)),("late",range(2020,2026))]:
                label="_".join([pf,cost,tag])
                specs.update({(label,a),(label,b)})
                edges[label,b,a]=yr
    keys(summary,["period","spec"],specs)
    keys(pairs,["period","new","old","block"],{(*k,j) for k in edges for j in (6,12,18)})
    keys(years,["period","new","old","year"],{(*k,j) for k,v in edges.items() for j in v})
    keys(months,["month"],{(str(j),) for j in pd.period_range("2005-01","2009-12",freq="M")})


def audit():
    reset(OUT)
    initial=fingerprints(OUT)
    train = pd.read_csv(AB / "training.csv")
    old = pd.read_csv(AB / "monthly.csv", usecols=["spec","mode","month","v0","rf","mkt"])
    val = old.loc[old["mode"].eq("core") & old.month.between("2010-01","2014-12")]
    live = pd.read_csv(FIVE / "monthly.csv")
    summary = pd.read_csv(OUT / "summary.csv")
    pairs = pd.read_csv(OUT / "pairs.csv")
    years = pd.read_csv(OUT / "years.csv")
    months = pd.read_csv(OUT / "months.csv")
    chosen = json.loads((OUT/"decision.json").read_text(encoding="utf8"))
    coverage(summary,pairs,years,months)
    data = {}
    scores = {}
    for row in summary.itertuples():
        label = row.period
        if label in ("train","validation"):
            part = train if label=="train" else val
            y = part.loc[part.spec == row.spec].sort_values("month")
            r = y.v0.to_numpy()
            dates = pd.period_range("2005-01" if label=="train" else "2010-01", periods=60, freq="M")
        else:
            pf, bp, window = label.split("_")
            core = row.spec.split("_")[0]
            sub = live.loc[(live.pool=="pit") & (live.source=="ibes") &
                           (live.bp==int(bp)) & (live.core_id==core)].sort_values("month")
            idx = {"full":slice(None),"early":slice(60),"late":slice(60,None)}[window]
            y = sub.iloc[idx]
            dates = pd.period_range("2015-02",periods=130,freq="M")[idx]
            r = y.v0.to_numpy() if pf=="v0" else (.9*y.v0+.1*y.mkt).to_numpy()
        assert list(y.month)==list(dates.astype(str))
        rf = y.rf.to_numpy()
        data[label,row.spec] = (r,rf,dates)
        s, c = calc(r,rf)
        wealth = np.cumprod(np.r_[1.,1.+r])
        near([s,c,min(wealth/np.maximum.accumulate(wealth))-1,12*(r-rf).mean()],
             [row.sharpe,row.cagr,row.mdd,row.excess_mean])
        near([c-((1+rf).prod()**(12/len(r))-1),c-((1+y.mkt).prod()**(12/len(r))-1),
              np.std(r,ddof=1)*math.sqrt(12),np.std(r-rf,ddof=1)*math.sqrt(12),
              np.polyfit(y.mkt-rf,r-rf,1)[0]],
             [row.geo_rf,row.geo_market,row.vol,row.excess_vol,row.beta])
        if label!="validation":
            k=.9 if label.startswith("v10_") else 1.
            near([12*k*(y.ls_net+y.trade_cost).mean(),-12*k*y.trade_cost.mean(),-12*k*y.borrow_fee.mean(),
                  12*k*(y.v0-y.rf-y.ls_net+y.borrow_fee).mean(),k*y.turnover.mean(),k*y.core_weight.mean()],
                 [row.gross_ls,row.trading,row.borrow,row.other_pb,row.turnover,row.core_budget])
        if label=="train":
            near(y[["wm","wi","wh","lev"]].mean(), [row.wm,row.wi,row.wh,row.lev])
            if row.spec.endswith("_12_15"):
                scores[row.spec]=s
    assert len(scores)==7 and chosen["through"]=="2009-12"
    assert max(scores,key=scores.get)==chosen["spec"]=="ih_12_15"
    near(scores["ih_12_15"]-scores["mih_12_15"],chosen["delta"])
    grid=pd.read_csv(AB/"training_grid.csv").set_index("spec")
    line=grid.loc["ih_12_15"]
    assert chosen["original_primary"]==grid.loc[grid.admissible,"train_sharpe"].idxmax()=="mih_12_15"
    assert chosen["channel"]=="signal" and chosen["control"]=="mih_12_15" and chosen["months"]==60
    assert chosen["combination"]=="ih_pit_ibes_10" and chosen["scope"]=="research_default"
    near([chosen["simultaneous_lower"],chosen["worst_leave_year"]],
         [line.delta-line.simultaneous_critical,line.loo_floor])
    pub=pd.read_csv(OUT/"current_monthly.csv")
    assert list(pub.columns)==["formation_date","month","spec","v0","v10","rf","mkt","core_weight",
                               "weight_ibes","weight_wq40Q","weight_neissQ","weight_ipca"]
    archived=live.loc[live.spec=="ih_pit_ibes_10",pub.columns].sort_values("month").reset_index(drop=True)
    pd.testing.assert_frame_equal(pub,archived,rtol=0,atol=1e-12)
    assert len(pub)==130
    report=pd.read_csv(OUT/"current_summary.csv").set_index("portfolio")
    assert list(report.index)==["V0","V10"]
    for pf in report.index:
        ref=summary.loc[(summary.period==pf.lower()+"_10_full")&(summary.spec=="ih_pit_ibes_10")]
        near(report.loc[pf],ref[report.columns].iloc[0])
    for p in pairs.itertuples():
        a,rf,dates = data[p.period,p.new]
        b,cash,other = data[p.period,p.old]
        near(rf,cash)
        assert dates.equals(other)
        near(calc(a,rf)-calc(b,rf),[p.ds,p.dc])
        n=len(a)
        starts=np.random.default_rng(20261214).integers(n,size=(5000,math.ceil(n/p.block)))
        counts=np.zeros((5000,n))
        for offset in range(n):
            col=(starts[:,offset//p.block]+offset%p.block)%n
            counts[np.arange(5000),col]+=1
        def boot(r):
            v=r-rf
            mu=(counts@v)/n
            sd=np.sqrt((counts@(v*v)-mu*mu*n)/(n-1))
            return np.stack([np.sqrt(12)*mu/sd,np.exp(counts@np.log1p(r)*(12/n))-1])
        ds,dc=boot(a)-boot(b)
        near([*np.percentile(ds,[2.5,97.5]),*np.percentile(dc,[2.5,97.5]),(ds>1e-12).mean(),
              ((ds>1e-12)&(dc>1e-12)).mean()],
             [p.ds_lo,p.ds_hi,p.dc_lo,p.dc_hi,p.sh_win,p.both_win])
        if p.block==12:
            cut=years.loc[(years.period==p.period)&(years.old==p.old)&(years.new==p.new)]
            assert list(cut.year)==list(dates.year.unique())
            for t in cut.itertuples():
                keep=dates.year!=t.year
                near(calc(a[keep],rf[keep])[0]-calc(b[keep],rf[keep])[0], t.leave_year_ds)
                near((1+a[~keep]).prod()-(1+b[~keep]).prod(),t.year_difference)
            if p.period=="train" and p.old=="mih_12_15":
                near(a-b,months.delta)
                for row in months.itertuples():
                    k=dates.astype(str)!=row.month
                    near(calc(a[k],rf[k])[0]-calc(b[k],rf[k])[0],row.leave_month_ds)

    # Recompute both sides by stable ordering of eligible columns (no qcut).
    sw = pd.read_csv(OUT/"switches.csv")
    f = HERE.parent/"window_layer_20261204"/"window_layer_core_signal_panel.parquet"
    z = pd.read_parquet(f,filters=[("formation_date",">=",pd.Timestamp("2004-12-01")),
                                  ("formation_date","<",pd.Timestamp("2009-12-01"))])
    assert len(sw)==120 and not sw.duplicated(["formation_date","side"]).any()
    weights=train.set_index(["formation_date","spec"])[["wm","wi","wh"]]
    for date,group in z.loc[z.eligible].groupby("formation_date"):
        label=str(date.date())
        g=group.sort_values("column_position")
        raw=g[["m","i","h"]].to_numpy()
        filled=np.nan_to_num(raw)
        sides=[]
        for spec in ("mih_12_15","ih_12_15"):
            ok=np.isfinite(raw[:,0])
            if spec=="ih_12_15":
                ok &= np.isfinite(raw[:,1:]).any(axis=1)
            idx=np.flatnonzero(ok)
            v=(filled[idx]*weights.loc[(label,spec)].values).sum(1)
            rank=idx[np.argsort(v,kind="stable")]
            sides.append({"long":set(rank[math.floor((len(rank)-1)*.9)+1:]),
                          "short":set(rank[:math.floor((len(rank)-1)*.1)+1])})
        for side in ("long","short"):
            row=sw.loc[(sw.formation_date==label)&(sw.side==side)].iloc[0]
            a,b=[s[side] for s in sides]
            near([len(a),len(b),len(a&b),len(a&b)/len(a)],[row.old,row.new,row.kept,row.retained])
            for k,ids in [("add",b-a),("drop",a-b)]:
                near(filled[list(ids)].mean(0),[row[k+"_"+s] for s in "mih"])
    comp=pd.read_csv(f.parent/"window_layer_signal_component_returns.csv").set_index("formation_date")
    v=comp.loc[train.loc[train.spec=="ih_12_15","formation_date"],["m","i","h"]]
    near(pd.read_csv(OUT/"correlation.csv",index_col=0), np.corrcoef(v.T))
    assert initial==fingerprints(OUT)
    results=dict(status="PASS",outputs=initial,summary=len(summary),pairs=len(pairs),leave_year=len(years),
                 leave_month=len(months),book_sides=len(sw),draws=5000)
    (OUT/"audit.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
    print(results)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    audit()
