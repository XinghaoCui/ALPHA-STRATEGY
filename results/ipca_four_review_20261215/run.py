"""Frozen OLS18/K9 marginal accounts. Run from the repository root after review."""
import gc
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE/"out"
sys.path.insert(0, str(ROOT))
from results.quote_settlement_20261215 import run_fixed as q
import strategy_current as current
import characteristics as ch
import data_loader as dl
from factor_eval import forward_returns_delayed
from walkforward_protocol import return_realization_dates
from factors import FactorData
import pandas as pd
import numpy as np

need, sha, e, bt = q.need, q.sha, q.e, q.old.bt
SPECS = ("four_iv", "cash3", "iv3", "only_k9")
PIN = "b561436c22b2346685b74e7a02515244a4722718b9b1bf6db1d9edb218059a92"
PRIOR = HERE.parent/"ols_window_audit_20261215/out/monthly.csv"
TARGETS = HERE.parent/"ipca_full_ols_holdings_20100101.csv"


def budgets(legs):
    need(tuple(legs)==("ih","ibes","pit","neissQ","ipca") and
         current.BASELINE=="four_iv", "unexpected base")
    history = legs[list(current.SOURCES)].copy()
    history.index = history.index.to_period("M")+1
    w = current.sleeve_weights(history.iloc[:-1])
    need(w.index.equals(history.index[60:]-1) and tuple(w)==current.LEGS, "decision alignment")
    w.insert(2,"pit",0.)
    four = w.to_numpy()
    cash = four.copy()
    cash[:,-1] = 0.
    three = cash/cash.sum(axis=1,keepdims=True)
    single = np.zeros_like(four)
    single[:,-1] = 1.
    return np.stack([four,cash,three,single])


def coverage(d, targets, dates):
    # Residual sample variance in fit_ipca uses ddof=1. Two finite training
    # observations suffice for coverage, even if the estimate is floored.
    end = pd.Timestamp("2007-01-31")
    ix = d.rebal[d.rebal<=end]
    part = FactorData(d.close.loc[:end],d.ret.loc[:end],d.mcap.loc[:end],
                      d.dollarvol.loc[:end],d.ff.loc[:end],ix,d.univ.loc[ix])
    me = dl.crsp_monthend_me(end=end,decisions=ix)
    with patch.object(ch,"crsp_monthend_me",side_effect=lambda decisions:me.copy()):
        chars = ch.all_chars_ext(part)
    _, complete, names, _ = ch.build_panel(part,forward_returns_delayed(part),chars)
    known = return_realization_dates(ix,part.close.index,lag=1)
    train = complete.loc[complete.t.lt("2007-01-01") & complete.t.map(known).le(end)
                         & np.isfinite(complete.ret)]
    n = train.groupby("permno").size()
    need((len(names),len(train),len(n),train.t.nunique())==(18,183127,4778,65)
         and train.t.map(known).max()==pd.Timestamp("2007-01-03")
         and np.isfinite(train[names]).all().all() and not train.duplicated(["t","permno"]).any(),
         "training support")
    missing = n.reindex(d.close.columns,fill_value=0).to_numpy()<2
    # Raw formation weights precede the archived book's next-close quote mask.
    raw = pd.read_csv(TARGETS,parse_dates=["date"],usecols=["date","permno","target_weight"])
    raw = raw[raw.date.isin(dates)].pivot(index="date",columns="permno",values="target_weight")
    need(raw.index.equals(dates) and raw.columns.isin(d.close.columns).all(),"K9 keys")
    original = raw.reindex(columns=d.close.columns).fillna(0.).to_numpy()
    price = d.close.iloc[d.close.index.get_indexer(dates)+1].to_numpy()
    expected = np.where(np.isfinite(price)&(price>0),original,0.)
    np.testing.assert_allclose(expected,targets[:,4,:-1],atol=1e-12,rtol=0)
    weight = np.abs(original)
    np.testing.assert_allclose(weight.sum(1),1.,atol=1e-10,rtol=0)
    result = pd.DataFrame(dict(formation_date=dates,month=(dates.to_period("M")+1).astype(str),
        gross_missing=weight[:,missing].sum(1),quote_masked=np.abs(original-expected).sum(1),
        hhi=(weight**2).sum(1),
        top10=np.sort(weight,axis=1)[:,-10:].sum(1)))
    old = pd.read_csv(PRIOR,parse_dates=["date"])
    need(len(old)==58 and pd.DatetimeIndex(old.date).equals(dates[:58]),"fallback dates")
    np.testing.assert_allclose(old.gross_missing,result.gross_missing.iloc[:58],atol=1e-10,rtol=0)
    return result


def replay(d, targets, periods, legs):
    dates = legs.index[60:]
    weights = budgets(legs)
    alloc = np.concatenate([weights,weights])
    keys = [(mode,s) for mode in ("fixed","stress") for s in SPECS]
    rates = np.repeat([.001,.002],len(SPECS))
    last = np.zeros((len(keys),targets.shape[-1]))
    carry = np.zeros(len(keys))
    cfg, tier = e.M.c1.load_cap_configs()["PB"], e.tiers(d,dates)
    rf, market = [e.M.p01.rf_monthly(x.astype(float)) for x in (d.ff.rf,d.ff.mkt)]
    rows, checks = [], []
    for j,t in enumerate(dates):
        m = t.to_period("M")+1
        desired = alloc[:,j] @ targets[j+60]
        held,last,carry,ls,volume,detail = periods[j+60].advance(desired,last,carry,rates,True)
        for i,(mode,spec) in enumerate(keys):
            p = q.account(t,alloc[i,j],held[i],ls[i],volume[i],rates[i],tier[j],
                          float(rf.loc[m]),float(market.loc[m]),cfg)
            p.update(mode=mode,spec=spec,unfilled_abs=np.abs(desired[i]-held[i]).sum())
            rows.append(p)
            checks.append(dict(mode=mode,spec=spec,month=str(m),**{k:v[i] for k,v in detail.items()}))
    return pd.DataFrame(rows),pd.DataFrame(checks)


def summarize(monthly,out):
    # Existing three-way writer pairs the first two names. Apply it to each
    # registered contrast, retaining the diagnostic standalone in the summary.
    stats, pairs, years = [], [], []
    for s in SPECS[1:3]:
        subset = (SPECS[0],s,SPECS[3])
        with patch.object(q.old,"ALL",subset):
            tab,p,y = q.old.summarize(monthly[monthly.spec.isin(subset)],out)
        stats.append(tab if not stats else tab[tab.spec.eq(s)])
        pairs.append(p)
        years.append(y)
    e.ab.attribution(monthly,out)
    paired = pd.concat(pairs,ignore_index=True)
    family = paired["mode"].eq("fixed") & paired.portfolio.eq("v10") & paired.period.eq("full") & paired.block.eq(12)
    need(family.sum()==2,"Holm family")
    paired.loc[family,"holm"] = bt.metrics._holm(paired.loc[family,"p"].to_numpy())
    return pd.concat(stats,ignore_index=True),paired,pd.concat(years,ignore_index=True)


def main(out):
    sources, ref = q.inputs()
    archive = q.OUT/"manifest.json"
    need(sha(archive)==PIN and sources==json.loads(archive.read_bytes())["sources"],"frozen inputs")
    need(sha(TARGETS)=="57b8507ae8e36621766aa8ae3a03da1a82e625ec8d391a175dc551b0a6a125d2","K9 archive")
    for f in (archive,PRIOR,TARGETS,ROOT/"strategy_current.py",ROOT/"compare_strategy.py",
              ROOT/"characteristics.py",ROOT/"factor_eval.py",ROOT/"walkforward_protocol.py",
              ROOT/"Data/Compustat/clean/comp_funda.parquet",ROOT/"Data/Compustat/link.parquet",
              HERE/"PREREG.md",HERE/"run.py",HERE/"verify.py"):
        sources[f.relative_to(ROOT).as_posix()] = sha(f)
    e.log("Building common targets and settlement panel")
    d,targets,periods = q.build(ref)
    legs = q.unit_history(ref.index,targets,periods)
    e.log("Checking training support")
    support = coverage(d,targets,ref.index)
    e.log("Replaying net accounts")
    monthly, checks = replay(d,targets,periods,legs)
    del d,targets,periods
    gc.collect()
    stats,pairs,deleted = summarize(monthly,out)
    for name,x in dict(legs=legs.reset_index(),monthly=monthly,checks=checks,coverage=support,
                       summary=stats,pairs=pairs,leave_year=deleted).items():
        x.to_csv(out/(name+".csv"),index=False)
    outputs = {p.name:sha(p) for p in sorted(out.glob("*.csv"))}
    need(len(outputs)==8,"output count")
    (out/"manifest.json").write_text(json.dumps(dict(sources=sources,outputs=outputs),indent=2),encoding="utf8")
    out.rename(OUT)
    e.log("Saved for independent verification")


def test():
    q.ex.test()
    x = pd.DataFrame(np.random.default_rng(10).normal(0,.02,(80,5)),columns=e.SOURCES,
                     index=pd.date_range("2010-01-31",periods=80,freq="ME"))
    w = budgets(x)
    x["pit"] *= 50
    np.testing.assert_allclose(w,budgets(x))
    x.loc[x.index[60]:,"ipca"] *= 4
    z = budgets(x)
    np.testing.assert_allclose(w[:,:6],z[:,:6])
    np.testing.assert_allclose(w[2:],z[2:])
    need(z[0,6,-1]<w[0,6,-1] and not w[1:3,:,-1].any(),"timing or exclusion")
    print("Synthetic trades and budgets passed")


if __name__=="__main__":
    if sys.argv[1:]==["--test"]:
        test()
    else:
        need(len(sys.argv)==1 and not OUT.exists(),"arguments or existing archive")
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            stage = Path(folder)/"stage"
            stage.mkdir()
            main(stage)
