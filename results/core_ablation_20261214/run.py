"""Pre-2010 core lock, then fixed comparisons using the adopted monthly H8 accounting."""
from __future__ import annotations
import gc
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = ROOT/"results"
WIN = R/"window_layer_20261204"
ADOPT = R/"ibes6_baseline_20261209"
REF = ADOPT/"adoption_monthly_ibes6.csv"
FIVE = R/"fiveleg_improvement_20261201"
OUT = HERE/"out"
sys.path[:0] = [str(ROOT),str(FIVE),str(R/"sharpe_offensive_20261202")]
from design import BASE, TEST, TRAIN, require, digest, registry, lock, multipliers, trailing_mix, composite
import exp_combo_methods as ecm
import research_ibes_small_replacement_h8 as h8
from holdings_ledger import Month, scaled_core
from engine import Panel, batch, tiers, scale_core_only, LEGS
from metrics import evaluate
from diagnostics import attribution, overlap

CLOCK = time.monotonic()


def log(*args):
    print(f"[{time.monotonic()-CLOCK:6.1f}s]",*args,flush=True)


def align(x,y,name,atol=1e-10):
    a,b = np.asarray(x,float),np.asarray(y,float)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),name)
    err = float(np.max(abs(a-b)))
    require(err<=atol,f"{name} diff {err}")
    return err


def artifacts():
    manifest = WIN/"window_layer_manifest.json"
    m = json.loads(manifest.read_text(encoding="utf8"))
    require(digest(manifest)=="00e024f7f0a60b0ad7e758da07795831f121041ab0ef6b715f12b5bd99d7dd27",
            "wrong window-layer manifest")
    paths = {}
    for x in ("core_signal_panel.parquet","book_vectors.parquet","book_months.csv",
              "leg_returns.csv","signal_component_returns.csv","core_risk.csv","outer_weights.csv"):
        p = WIN/("window_layer_"+x)
        paths[p] = m["outputs"][p.name]["sha256"]
    for a in m["inputs"]:
        if a["relative_path"] in ("Data/crsp_clean_daily.parquet","Data/ff_factors_daily.parquet"):
            paths[ROOT/a["relative_path"]] = a["sha256"]
    require(len(paths)==9 and all(digest(p)==h for p,h in paths.items()),"source fingerprint")
    extra = [REF,ROOT/"AlphaLAB_US_Data/IBES/ibes_eps.parquet", h8.OUT/"h8_replacement_monthly.csv",
             h8.OUT/"h7_target_counts.csv",h8.OUT/"ibes_mechanism_monthly.csv",
             FIVE/"p03_config_pb.json",HERE/"PREREG.md",ROOT/"DAta.updated/Compustat/raw/ff_fivefactors.parquet",
             R/"sharpe_offensive_20261202/ff6_fiveleg_exposure.py",ROOT/"factors.py",ROOT/"data_loader.py",
             ROOT/"momentum_targetvol.py",ROOT/"sota_additions.py",ROOT/"capped_weights.py",
             ROOT/"portfolio_multifactor.py",ROOT/"research_ibes_alpha.py",FIVE/"p01_baseline.py",
             ROOT/"holdings_ledger.py",ROOT/"exp_combo_methods.py",ROOT/"fiveleg_variant_utils.py",
             ROOT/"research_ibes_small_replacement_h8.py",FIVE/"p03_capital_ledger.py",
             FIVE/"c1_capital_efficient.py",*sorted(HERE.glob("*.py"))]
    paths.update({p:digest(p) for p in extra})
    return {p.relative_to(ROOT).as_posix():h for p,h in paths.items()}


def table(name):
    return pd.read_csv(WIN/f"window_layer_{name}.csv",parse_dates=["formation_date"],
                       float_precision="round_trip").set_index("formation_date")


def restrict(d, start, end):
    k = (d.rebal>=start)&(d.rebal<=end)
    days = slice(start,end)
    return ecm.FactorData(d.close.loc[days], d.ret.loc[days],d.mcap.loc[days],
                          d.dollarvol.loc[days],d.ff.loc[days],d.rebal[k],d.univ.loc[days])


def signals(d):
    cols,dates = d.close.columns,d.rebal
    source = pd.read_parquet(WIN/"window_layer_core_signal_panel.parquet",
                              filters=[("formation_date","<=",dates[-1].to_pydatetime())])
    n,p=len(dates),len(cols)
    require(len(source)==n*p,"size of score panel")
    def field(name):
        return source[name].to_numpy().reshape(n,p)
    ids = np.array(["int:"+str(int(k)) for k in cols],object)
    require((field("instrument_id")==ids).all() and
            (field("formation_date")==dates.to_numpy()[:,None]).all() and
            (field("column_position")==np.arange(p)).all() and
            np.array_equal(field("eligible"),d.univ.values),"score keys or eligibility")
    scores = {k:pd.DataFrame(field(k).copy(),index=dates,columns=cols) for k in "mih"}
    hist = table("signal_component_returns").loc[:dates[-2]]
    require(hist.index.to_period("M").equals(pd.period_range("2000-07",
            dates[-2].to_period("M"),freq="M")),"component history")
    return scores,hist


def frozen_books(d,dates):
    # Quarterly carry, IPCA and small-cap budgeting come from the audited production archive.
    common = {}
    keys = ["common_"+s for s in LEGS[2:]]
    months = table("book_months")
    vectors = pd.read_parquet(WIN/"window_layer_book_vectors.parquet",
                               filters=[("book_id","in",keys)])
    require(vectors.instrument_kind.eq("stock").all() and
            vectors.instrument_id.str.fullmatch(r"int:[0-9]+").all(),"frozen stock identifiers")
    vectors["permno"] = vectors.instrument_id.str.slice(4).astype("int64")
    for s in LEGS[2:]:
        k = "common_"+s
        meta = months.loc[months.book_id==k].loc[dates]
        vg = vectors.loc[vectors.book_id==k].groupby("formation_date")
        book = {}
        for t,m in meta.iterrows():
            row = vg.get_group(t).set_index("permno",verify_integrity=True)
            require(len(row)==m.n_instruments,"missing common holding")
            book[t]=Month(m.gross,row.target,row.end_value,m.internal_cost,
                          m.internal_turnover,m.overnight_carry,m.execution_clock)
        common[s] = book
    del vectors,vg
    log("Rebuilding original H8 IBES6 targets, counts and next-close book")
    ibes,_ = h8.signal_books(restrict(d,"2010-01-01","2025-12-31"))
    common["ibes"] = ibes["ibes6"]
    return common


def allocation(leg):
    w = ecm.rolling_alloc(leg,"iv",warmup=60,reest=6,vol_win=36).loc["2015-01":"2025-10"]
    require(len(w)==130 and (w.index.to_period("M")+1).astype(str).equals(TEST),"weight timing")
    return h8.fixed_allocations(w)["replace_small_ibes6"][LEGS]


def load_reference(d,dates):
    legs = table("leg_returns")
    legs = legs.loc[legs.inner_window==36,list(h8.LEGS)]
    require(legs.index.to_period("M").equals(pd.period_range("2010-01","2025-11",freq="M"))
            and np.isfinite(legs.values).all(),"leg history")
    fixed = allocation(legs)
    saved = table("outer_weights")
    saved = saved.loc[saved.spec_id=="inner36_outer36_reest6"].loc[dates]
    align(fixed,saved[["core","small","wq40Q","neissQ","ipca"]],"H8 weights")
    require(fixed.index.equals(dates),"budget alignment")
    common = frozen_books(d,dates)
    panels = [Panel(dates,d.close.columns,common[k]) for k in LEGS[1:]]
    return SimpleNamespace(legs=legs, fixed=fixed, books=common, panels=panels)


def unscaled(d,score,hedge,market_full,market_carry):
    me = d.rebal
    target = ecm._targets(d,score,me,"equal")
    raw = ecm._target_sleeve(d,target,me,d.close,"next_close")
    g = ecm._natural_book_series(raw,cost=0.)["net"]
    _,beta = ecm.hedge_series(g,d,36)
    if not hedge:
        beta = beta*0.
    daily = ecm.daily_returns_from_targets(target,d.ret,me,execution_lag=1)
    one = pd.Series(1.,index=g.index)
    book = scaled_core(raw,one,beta,market_full,market_carry)
    require(all(len(m.target)>1 for t,m in book.items() if t>=pd.Timestamp("2004-12-01")),
            "empty core")
    return book,daily,beta


def risk_data(group,dates,daily,beta,w):
    base = dict(spec=group.spec.to_numpy())
    n = len(group)
    def broadcast(x):
        return np.broadcast_to(x.loc[dates].to_numpy(float),(n,len(dates)))
    base.update({"w"+k:broadcast(w[k]) for k in "mih"})
    base["beta"] = broadcast(beta)
    sigmas = {days:ecm.realized_vol(daily,dates,days).to_numpy(float)
              for days in group.vol_days.unique()}
    base["sigma"] = np.stack([sigmas[days] for days in group.vol_days])
    paths = [multipliers(s,a.target,a.cap) for s,a in zip(base["sigma"],group.itertuples())]
    base["lev"],base["cap_hit"] = map(np.stack,zip(*paths))
    require(all(np.isfinite(v).all() for k,v in base.items() if k!="spec"),"risk inputs")
    return base


def subset(risk,idx):
    return {k:v if k=="spec" else v[:,idx] for k,v in risk.items()}


def compare_exact(d,ref,unit,spec,lev,weights,frame,rf,cfg,mode):
    dates = weights.index
    book = {}
    for t,x in zip(dates,lev):
        m=unit[t]
        book[t]=Month(x*m.gross,x*m.target,x*m.end_value,x*m.internal_cost,
                      x*m.internal_turnover,x*m.overnight_carry,m.execution_clock)
    books = {"core":book}
    if ref:
        books.update(ref.books)
    rate=.002 if mode=="stress" else .001
    exp,det=h8.p03.exposure_from_books(books,weights,cost=rate,return_details=True)
    mix=h8.c1.measured_short_mix(books,weights,d.mcap,d.univ,dates=dates)
    ledger,_=h8.p03.build_ledger(h8.c1.attach_measured_mix(exp,mix),rf,cfg)
    exact=ledger[["ls_net","total_net","borrow_fee","long_notional","short_notional",
                  "futures_notional","financing_cost"]].rename(columns={"total_net":"v0"})
    exact=exact.join(det[["turnover","cost"]].rename(columns={"cost":"trade_cost"}))
    trial=frame.loc[frame.spec==spec].set_index("formation_date")
    require(exact.index.equals(dates) and trial.index.equals(dates),"missing check dates")
    diff=align(exact,trial[exact.columns],spec+"/"+mode)
    return dict(reference="P03_C1",mode=mode,spec=spec,n=len(dates),max_abs=diff)


def baseline(frame):
    b=frame.loc[frame.spec==BASE].sort_values("formation_date")
    checks=[]
    for name,path in (("adoption",REF),("h8",h8.OUT/"h8_replacement_monthly.csv")):
        tab=pd.read_csv(path,parse_dates=["formation_date"])
        t=tab.loc[tab.variant=="replace_small_ibes6"].sort_values("formation_date")
        require(t.formation_date.tolist()==b.formation_date.tolist() and
                t.realized_month.str[:7].tolist()==b.month.tolist(),"frozen dates")
        for col in ("v0","rf","mkt","ls_net","turnover","trade_cost","borrow_fee",
                    "long_notional","short_notional","cash_interest","financing_cost"):
            diff=align(b[col],t["net" if col=="v0" else col],name+"/"+col)
            checks.append(dict(reference=name+"_"+col,mode="fixed",spec=BASE,n=len(b),max_abs=diff))
    return checks


def run_stage(d,reg,cfg,training):
    z,history = signals(d)
    market_full,market_carry = ecm._delayed_market(d,d.rebal)
    require(np.isfinite(d.ff[["rf","mkt","mktrf"]]).all().all(),"missing daily benchmark")
    align(d.ff.mkt,d.ff.rf+d.ff.mktrf,"daily mkt")
    rf = h8.p01.rf_monthly(d.ff.rf.astype(float))
    market = h8.p01.rf_monthly(d.ff.mkt.astype(float))
    through = "2009-11" if training else "2025-10"
    live = d.rebal[(d.rebal>=pd.Timestamp("2004-12-01")) &
                   (d.rebal.to_period("M")<=pd.Period(through))]
    require((live.to_period("M")+1).equals(pd.period_range("2005-01",
            "2009-12" if training else "2025-11",freq="M")),"core evaluation dates")
    buckets = tiers(d,live)
    dst = live[-130:]
    ref = None if training else load_reference(d,dst)
    records,checks=[],[]
    comparisons=[]
    specs = reg.loc[reg.family=="grid" if training else reg.family!="cash"].copy()
    specs["common"] = specs.family=="common"
    if not training:
        prod = table("core_risk")
        prod = prod.loc[prod.inner_window==36].loc[live]
    for (name,method,shared,hedged),group in specs.groupby(
            ["signals","signal_weight","common","hedge"],sort=False):
        log("training" if training else "evaluation",name,method,
            "common" if shared else "anchor", "hedge" if hedged else "unhedged", len(group))
        # Last decision has no realized holding month; do not require a future label.
        w=trailing_mix(history,name,method,d.rebal[:-1])
        score=composite(z,w,name,shared)
        unit,daily,beta = unscaled(d,score,hedged,market_full,market_carry)
        dates=pd.DatetimeIndex(unit)
        panel=Panel(dates,d.close.columns,unit)
        ridx=dates.get_indexer(live)
        require((ridx>=0).all(),"unit calendar")
        risk=risk_data(group,dates,daily,beta,w)
        cr=subset(risk,ridx)
        capital=np.full((len(group),len(live),1),.5)
        core=batch(live,[panel],capital,cr,buckets,rf,market,cfg,"core")
        records.append(core)
        if training:
            continue
        if BASE in group.spec.values:
            baseline_unit={t:unit[t] for t in dst}
        if method=="iv36" and hedged:
            comparisons.extend(overlap(score,unit,baseline_unit,dst,name+("_common" if shared else "")))
        logs = scale_core_only(panel,risk["lev"])
        path = []
        for key,returns in zip(risk["spec"],logs):
            core_leg=pd.Series(returns,index=dates).reindex(ref.legs.index)
            require(np.isfinite(core_leg.values).all(),"core P&L dates")
            if key==BASE:
                align(core_leg,ref.legs.core,"baseline core natural P&L")
            path.append(allocation(ref.legs.assign(core=core_leg)).to_numpy(float))
        adaptive=np.stack(path)
        fixed=np.broadcast_to(ref.fixed.to_numpy(float),adaptive.shape)
        fr=subset(cr,slice(-130,None))
        combined=[panel,*ref.panels]
        for mode,W in (("fixed",fixed),("stress",fixed),("adaptive",adaptive)):
            frame=batch(dst,combined,W,fr,buckets[-130:],rf,market,cfg,mode)
            records.append(frame)
            for key in (BASE,"ih_15_20"):
                if key not in fr["spec"]:
                    continue
                i=list(fr["spec"]).index(key)
                if mode=="fixed":
                    checks.append(compare_exact(d,None,unit,key,cr["lev"][i],
                                  pd.DataFrame({"core":.5},index=live),core,rf,cfg,"core"))
                checks.append(compare_exact(d,ref,unit,key,fr["lev"][i],
                              pd.DataFrame(W[i],index=dst,columns=LEGS),frame,rf,cfg,mode))
                if key==BASE:
                    align(W[i],ref.fixed,"unmodified budgets")
                    if mode=="fixed":
                        for k,t in (("sigma","sigma"),("lev","leverage"),("beta","beta")):
                            align(cr[k][i],prod[t],k)
                        checks.extend(baseline(frame))
                        log("130 H8 and adoption months agree with reference")
                    if mode!="adaptive":
                        zero={k:np.array(["cash"]) if k=="spec" else np.zeros_like(v[:1])
                              for k,v in fr.items()}
                        cash=fixed[:1].copy()
                        cash[:,:,0]=0.
                        records.append(batch(dst,combined,cash,zero,buckets[-130:],rf,market,cfg,mode))
        if BASE in group.spec.values:
            ss=history.loc[dst]
            ss.corr().rename_axis("signal").to_csv(OUT/"component_correlation.csv")
            w.loc[dst].rename_axis("formation_date").to_csv(OUT/"production_mix.csv")
        del panel,combined,unit
    if not training:
        pd.DataFrame(comparisons).to_csv(OUT/"overlap.csv",index=False)
    return pd.concat(records,ignore_index=True),pd.DataFrame(checks)


def main():
    require(not OUT.exists(),"output exists; preserve or archive before rerun")
    reg=registry()
    hashes=artifacts()
    OUT.mkdir()
    reg.to_csv(OUT/"registry.csv",index=False)
    log("Inputs verified. Loading one shared CRSP panel")
    d0=ecm.prepare(None,None,top_univ=3000)
    cols=d0.close.columns[d0.univ.any(axis=0)]
    d=ecm.FactorData(d0.close[cols],d0.ret[cols],d0.mcap[cols],d0.dollarvol[cols],
                     d0.ff,d0.rebal,d0.univ[cols])
    del d0
    gc.collect()
    require(d.close.shape==(6539,10663),"production universe")
    cfg=h8.c1.load_cap_configs()["PB"]
    train=restrict(d,"2000-01-01","2009-12-31")
    training,_=run_stage(train,reg,cfg,True)
    frozen=lock(training,reg,OUT)
    log("Selection locked through 2009-12, SHA256",frozen)
    del train
    full,checks=run_stage(d,reg,cfg,False)
    del d
    gc.collect()
    key=["spec","month"]
    prior=training.set_index(key).sort_index()
    replay=full.loc[(full["mode"]=="core") & full.month.isin(TRAIN) &
                    full.spec.isin(training.spec)].set_index(key).sort_index()
    require(prior.index.equals(replay.index),"training keys drift")
    fields=["v0","trade_cost","borrow_fee","sigma","lev","beta","wm","wi","wh","rf"]
    gap=align(prior[fields],replay[fields],"truncated vs whole-sample training",1e-11)
    require(digest(OUT/"lock.json")==frozen,"lock changed")
    checks.to_csv(OUT/"reconciliation.csv",index=False)
    full=full.sort_values(["mode","spec","month"])
    full.to_csv(OUT/"monthly.csv",index=False)
    log("Portfolio paths saved, training max diff",gap,"rows",len(full))
    evaluate(full,OUT)
    attribution(full,OUT)
    obj=dict(through="2009-12",lock_sha256=frozen,training_replay_max_abs=gap,
             sources=hashes,outputs={p.name:digest(p) for p in sorted(OUT.glob("*.csv"))})
    (OUT/"manifest.json").write_text(json.dumps(obj,indent=2),encoding="utf8")
    log("Completed. Independent saved-output audit required.")


if __name__=="__main__":
    import subprocess
    import unittest
    import test_core
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_core)
    require(suite.countTestCases()>=5 and unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful(),
            "lightweight tests failed")
    if "--tests-only" not in sys.argv:
        main()
        subprocess.run([sys.executable,"-B",str(HERE/"audit_saved.py")],check=True)
        subprocess.run([sys.executable,"-B",str(HERE/"report.py")],check=True)
