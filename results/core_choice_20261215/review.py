"""Reconcile the frozen choice, then explain it from the saved books."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import fiveleg_current as current
from fiveleg_variant_utils import decile_target
from results.core_ablation_20261214 import design as d, metrics
from results.core_ablation_20261214.design import require, digest
from results.core_v2_20261214 import challenger
from .release import reset

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
AB = challenger.OUT
RISK = HERE.parent / "ibes_own_risk_20261214" / "out"
OTHER = HERE.parent / "four_sleeves_20261214" / "out"
WIN = HERE.parent / "window_layer_20261204"
OLD, NEW = d.BASE, current.SPEC


def load(file):
    return json.loads(file.read_text(encoding="utf8"))


def read(file, sha, **kwargs):
    require(digest(file) == sha, f"Source changed: {file}")
    return pd.read_csv(file, float_precision="round_trip", **kwargs)


def check(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-11, equal_nan=False)


def decide():
    require(challenger.specs().spec.tolist() == [OLD, NEW], "historical card")
    lock = load(AB / "lock.json")
    require(lock["protocol"] == digest(AB.parent / "PREREG.md"), "protocol")
    train = read(AB / "training.csv", lock["sha256"]["training.csv"])
    reg = read(AB / "registry.csv", lock["sha256"]["registry.csv"])
    chosen, grid = d.choose(train, reg)
    row = grid.set_index("spec").loc[NEW]
    require(chosen == lock["choices"] and chosen["signal"] == NEW and row.delta > 1e-12
            and chosen["primary"] == OLD and not row.admissible, "choice mismatch")
    other = load(OTHER / "lock.json")
    require(digest(OTHER / "lock.json") == load(OTHER / "manifest.json")["lock_sha256"], "second lock")
    require(other["through"] == lock["through"] == "2009-12"
            and other["chosen"]["core"] == current.CORE, "four-sleeve lock")
    alt = read(OTHER / "training.csv", other["files"]["training.csv"])
    alt = alt.loc[alt.leg == "core"].copy()
    alt["spec"] += "_12_15"
    keys = ["spec", "month"]
    x = train.loc[train.spec.isin([s + "_12_15" for s in d.GROUPS])].set_index(keys).sort_index()
    y = alt.set_index(keys).sort_index()
    require(x.index.equals(y.index) and len(x) == 420, "training coverage")
    fields = ["v0", "rf", "mkt", "trade_cost", "borrow_fee"]
    check(x[fields], y[fields])
    decision = dict(as_of="2026-12-15", scope="research_default", spec=NEW,
                    control=OLD, channel="signal", original_primary=chosen["primary"],
                    through=lock["through"], months=60, delta=row.delta,
                    simultaneous_lower=row.delta-row.simultaneous_critical,
                    worst_leave_year=row.loo_floor, combination=current.BASELINE,
                    training_lock=digest(AB / "lock.json"), second_lock=digest(OTHER / "lock.json"))
    return train, decision


def targets(train):
    """Rebuild the two ranked books before risk scaling. No realized stock returns."""
    hashes = load(AB / "manifest.json")["sources"]
    def source(name):
        f = WIN / ("window_layer_" + name)
        require(digest(f) == hashes[f.relative_to(HERE.parents[1]).as_posix()], name)
        return f

    dates = pd.DatetimeIndex(train.loc[train.spec == OLD, "formation_date"]).sort_values()
    panel = pd.read_parquet(source("core_signal_panel.parquet"),
                            filters=[("formation_date", ">=", dates[0].to_pydatetime()),
                                     ("formation_date", "<=", dates[-1].to_pydatetime())])
    # Preserve original column order for tied deciles.
    panel = panel.loc[panel.eligible].set_index(["formation_date", "column_position"])
    z = {k: panel[k].unstack().sort_index(axis=1) for k in "mih"}
    require(z["m"].index.equals(dates), "score calendar")
    history = pd.read_csv(source("signal_component_returns.csv"), index_col=0, parse_dates=[0],
                          float_precision="round_trip").loc[:dates[-1]]
    raw = history.loc[dates]
    require(np.isfinite(raw.values).all(), "component month missing")
    raw.corr().rename_axis("signal").to_csv(OUT / "correlation.csv")
    v2, w = current.core_scores(z, history)
    scores = {}
    for key in (OLD, NEW):
        ws = train.loc[train.spec == key].sort_values("month")[["wm", "wi", "wh"]]
        ws = ws.set_axis(dates).set_axis(list("mih"), axis=1)
        scores[key] = d.composite(z, ws, key.split("_")[0], False)
        if key == NEW:
            check(w, ws)
            pd.testing.assert_frame_equal(v2, scores[key])
    records = []
    for t in dates:
        books = [decile_target(s.loc[t], z["m"].loc[t].notna(), s.columns) for s in scores.values()]
        for name, sign in [("long", 1), ("short", -1)]:
            a, b = [x.index[x * sign > 0] for x in books]
            add, drop = b.difference(a), a.difference(b)
            require(min(len(add), len(drop)) > 0, "no switch")
            row = dict(formation_date=t, side=name, old=len(a), new=len(b),
                       kept=len(a.intersection(b)), retained=len(a.intersection(b))/len(a))
            for k in "mih":
                # Original neutral imputation, including for feature descriptions.
                f = z[k].loc[t].fillna(0.)
                row["add_"+k], row["drop_"+k] = f[add].mean(), f[drop].mean()
            records.append(row)
    pd.DataFrame(records).to_csv(OUT / "switches.csv", index=False)


def describe(x, field):
    scale = .9 if field == "v10" else 1.
    r, rf = x[field].to_numpy(), x.rf.to_numpy()
    e, market = r-rf, x.mkt.to_numpy()-rf
    pb = (x.cash_interest+x.proceeds_interest+x.short_margin_interest+x.futures_margin_interest
          -x.financing_cost-x.violation_spread_cost-x.unborrowable_cost-x.futures_basis_roll_cost-rf)
    parts = dict(gross_ls=scale*(x.ls_net+x.trade_cost), trading=-scale*x.trade_cost,
                 borrow=-scale*x.borrow_fee, other_pb=scale*pb, market_part=(1-scale)*market)
    check(sum(parts.values()), e)
    return dict(n=len(x), sharpe=metrics._sharpe(e), cagr=metrics._cagr(r),
                geo_rf=metrics._cagr(r)-metrics._cagr(rf),
                geo_market=metrics._cagr(r)-metrics._cagr(x.mkt.to_numpy()),
                vol=r.std(ddof=1)*np.sqrt(12),
                mdd=metrics._mdd(r[None])[0], excess_mean=12*e.mean(),
                excess_vol=e.std(ddof=1)*np.sqrt(12), beta=np.cov(e, market)[0, 1]/market.var(ddof=1),
                turnover=scale*x.turnover.mean(), core_budget=scale*x.core_weight.mean(),
                **{k: 12*v.mean() for k, v in parts.items()},
                **({k:x[k].mean() for k in ("wm","wi","wh","lev")} if "wm" in x else {}))


def analyze(x, names, edges, period, months, field, tables):
    summary, pairs, omitted, by_month = tables
    data = {}
    for key in names:
        y = x.loc[x.spec == key].set_index("month").sort_index()
        require(y.index.equals(months) and not y.margin_violation.any(), key)
        require((pd.DatetimeIndex(y.formation_date).to_period("M")+1).astype(str).equals(months),
                "formation dates")
        data[key] = y
        summary.append(dict(period=period, spec=key, **describe(y, field)))
    for new, old in edges:
        a, b = data[old], data[new]
        check(a[["rf","mkt"]], b[["rf","mkt"]])
        require(a.formation_date.equals(b.formation_date), "unpaired dates")
        r, rf = np.stack([a[field], b[field]]), a.rf.to_numpy()
        e = r - rf
        info = dict(period=period, new=new, old=old)
        for block in (12, 6, 18):
            n = len(months)
            starts = np.random.default_rng(20261214).integers(n, size=(5000, (n+block-1)//block))
            idx = ((starts[:,:,None]+np.arange(block)) % n).reshape(5000,-1)[:,:n]
            ds, dc = np.diff(metrics._sharpe(e[:,idx]), axis=0)[0], np.diff(metrics._cagr(r[:,idx]), axis=0)[0]
            sl, sh = np.quantile(ds, [.025, .975])
            cl, ch = np.quantile(dc, [.025, .975])
            pairs.append(dict(**info, block=block, ds=np.diff(metrics._sharpe(e))[0],
                              dc=np.diff(metrics._cagr(r))[0], ds_lo=sl, ds_hi=sh, dc_lo=cl, dc_hi=ch,
                              sh_win=(ds>1e-12).mean(), both_win=((ds>1e-12)&(dc>1e-12)).mean()))
        years = months.str[:4]
        for yr in years.unique():
            mask = years == yr
            omitted.append(dict(**info, year=yr, year_difference=np.diff(np.prod(1+r[:,mask],axis=1))[0],
                                leave_year_ds=np.diff(metrics._sharpe(e[:,~mask]))[0]))
        if period == "train" and old == OLD:
            for j, m in enumerate(months):
                by_month.append(dict(month=m, delta=r[1,j]-r[0,j],
                                     leave_month_ds=np.diff(metrics._sharpe(np.delete(e,j,axis=1)))[0]))


def evaluate(tables):
    val = pd.period_range("2010-01","2014-12",freq="M").astype(str)
    monthly = challenger._table("monthly.csv")
    x = monthly.loc[monthly["mode"].eq("core") & monthly.month.isin(val)]
    analyze(x, [OLD, NEW], [(NEW, OLD)], "validation", val, "v0", tables)
    mf = RISK / "manifest.json"
    audit = load(RISK / "audit.json")
    require(audit["status"] == "PASS" and digest(mf) == audit["manifest_hash"], "risk audit")
    hashes = load(mf)["outputs"]
    live = read(RISK / "monthly.csv", hashes["monthly.csv"])
    legs = read(RISK / "leg_returns.csv", hashes["leg_returns.csv"], index_col=0, parse_dates=[0])
    actual = legs[list(current.SOURCES)].iloc[:-1].copy()
    actual.index = actual.index.to_period("M")+1
    w = current.sleeve_weights(actual)
    ref = live.loc[live.spec == current.BASELINE].sort_values("month")
    require((w.index+1).astype(str).equals(pd.Index(ref.month)), "budget calendar")
    check(w, ref[["core_weight","weight_ibes","weight_wq40Q","weight_neissQ","weight_ipca"]])
    require(ref.core_id.eq("ih").all() and ref.pool.eq("pit").all()
            and ref.source.eq("ibes").all() and ref.bp.eq(10).all(), "active portfolio")
    check(ref.v10, .9*ref.v0+.1*ref.mkt)
    fields = ["formation_date","month","spec","v0","v10","rf","mkt","core_weight",
              "weight_ibes","weight_wq40Q","weight_neissQ","weight_ipca"]
    ref[fields].to_csv(OUT/"current_monthly.csv",index=False)
    pd.DataFrame([dict(portfolio=k.upper(),**describe(ref,k)) for k in ("v0","v10")]).to_csv(
        OUT/"current_summary.csv",index=False)
    for bp in (10,20):
        old, new = [f"{k}_pit_ibes_{bp}" for k in ("core","ih")]
        for field in ("v10","v0"):
            for tag, months in [("full",d.TEST),("early",d.TEST[:60]),("late",d.TEST[60:])]:
                x = live.loc[live.month.isin(months)]
                analyze(x, [old,new], [(new,old)], f"{field}_{bp}_{tag}", months, field, tables)


def main():
    OUT.mkdir(exist_ok=True)
    reset(OUT)
    train, lock = decide()
    (OUT / "decision.json").write_text(json.dumps(lock,indent=2)+"\n",encoding="utf8")
    tables = ([], [], [], [])
    names = [s+"_12_15" for s in d.GROUPS] + ["mih_flat","ih_flat"]
    edges = [(NEW, k) for k in (OLD,"h_12_15","i_12_15")] + [("ih_flat","mih_flat")]
    analyze(train, names, edges, "train", d.TRAIN, "v0", tables)
    targets(train)
    evaluate(tables)
    for name, rows in zip(["summary","pairs","years","months"],tables):
        pd.DataFrame(rows).to_csv(OUT / (name+".csv"),index=False)
    print(lock, [len(t) for t in tables])


if __name__ == "__main__":
    main()
