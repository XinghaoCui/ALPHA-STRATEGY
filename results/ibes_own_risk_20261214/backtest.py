"""Replay the active five-sleeve budget and the matched H8 proxy control."""
import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
ROOT = HERE.parents[1]
PREV = HERE.parent / "four_sleeves_20261214"
sys.path[:0] = [str(ROOT), str(PREV)]
import study as prev
from study import ab, M, u, flow, TEST, LEGS, Panel, batch, tiers, require, digest, log
from results.core_v2_20261214 import challenger
from fiveleg_ibes_allocation import own_risk_weights
from analysis4 import bootstrap, pairs
import metrics


def selftest():
    ix = pd.period_range("2010-02", periods=85, freq="M")
    a = np.random.default_rng(18).normal(0., .02, (len(ix), 5))
    x = pd.DataFrame(a, index=ix, columns=LEGS)
    w = own_risk_weights(x)
    require(w.index[0] == pd.Period("2015-01") and w.index[-1] == ix[-1], "decision dates")
    inv = 1 / x.iloc[24:60].std()
    ab.align(w.iloc[0], inv / inv.sum(), "first budget")
    ab.align(own_risk_weights(x.iloc[:60]).iloc[0], w.iloc[0], "no future required")
    changed = x.copy()
    changed.loc[ix[60]:, "ibes"] *= 5
    after = own_risk_weights(changed)
    ab.align(after.iloc[:6], w.iloc[:6], "no future contamination")
    require(after.ibes.iloc[6] < w.ibes.iloc[6], "risk update")
    for bad in (x.rename(columns={"ibes": "small"}), x.assign(small=0.),
                x.drop(ix[62]), x.mask(x.index.to_series().eq(ix[40]), axis=0),
                x.assign(ibes=0.), x.iloc[:59]):
        try:
            own_risk_weights(bad)
        except ValueError:
            continue
        raise AssertionError("invalid risk source accepted")
    log("Allocation tests passed")


def assemble(d):
    legs = ab.table("leg_returns")
    legs = legs.loc[legs.inner_window.eq(36), list(M.LEGS)].loc[:"2025-10"].copy()
    ix = legs.index
    require(ix.to_period("M").equals(pd.period_range("2010-01", "2025-10", freq="M"))
            and np.isfinite(legs.values).all(), "production return grid")
    dates = ix[60:]
    ref = ab.load_reference(d, dates)
    books = ref.books
    # H8 starts its six-month IBES signal anew in Jan 2010; no trade in the
    # first two months, documented by its original decision-date counts.
    counts = pd.read_csv(M.OUT / "h7_target_counts.csv", parse_dates=["formation_date"])
    counts = counts.loc[counts.signal == "ibes6"].set_index("formation_date")
    require(counts.index.equals(ix) and (counts.iloc[:2][["n_long", "n_short"]] == 0).all().all()
            and min(counts.iloc[2].n_long, counts.iloc[2].n_short) > 0, "IBES initialization")
    ib = ab.ecm._natural_book_series(books["ibes"], .001).net.loc[:ix[-1]]
    require(ib.index.equals(ix[2:]) and np.isfinite(ib.values).all(), "IBES missing observations")
    legs["ibes"] = ib.reindex(ix, fill_value=0.)
    log("Rebuilding both Core books and the causal WQ40 book")
    cal = prev.Calendar(d)
    def build(leg, score, freq):
        targets = u.targets(d, leg, score, freq, 10, "equal", {})
        raw = cal.book(targets)
        return prev.overlay(cal, raw, leg == "core", targets, "both", "plain")

    for name, _, _, score in u.momentum(d):
        if name not in ("mih", "ih"):
            continue
        key = "core" if name == "mih" else "ih"
        books[key] = build("core", score, 1)
        r = prev.natural(books[key], .001).loc[ix]
        if key == "core":
            ab.align(r, legs.core, "production Core leg")
        else:
            legs[key] = r
            break
    signal = next(s for key, _, _, s in flow.variants(d, flow.load(d)) if key == "pit")
    books["pit"] = build("wq40Q", signal, 3)
    legs["pit"] = prev.natural(books["pit"], .001).loc[ix]
    require(np.isfinite(legs.values).all(), "risk history missing")
    legs.index.name = "formation_date"
    return legs, books, ref.fixed


def allocate(legs, core, pool, source):
    # No old sleeve history can enter the new path. Keep the control in
    # original column order because H8 checks the identity of every column.
    if source == "ibes":
        actual = legs[[core, "ibes", pool, "neissQ", "ipca"]].iloc[:-1].copy()
        actual.columns = LEGS
        actual.index = actual.index.to_period("M") + 1
        w = own_risk_weights(actual)
        require(w.index.equals(legs.index[60:].to_period("M")), "allocation dates")
        w.index = legs.index[60:]
        return w
    require(source == "small", "unexpected proxy")
    control = legs.loc[:, list(M.LEGS)].assign(core=legs[core], wq40Q=legs[pool])
    return ab.allocation(control)


def replay(d, legs, books, fixed):
    dates = legs.index[60:]
    ab.align(d.ff.mkt, d.ff.rf + d.ff.mktrf, "daily market")
    rf = M.p01.rf_monthly(d.ff.rf.astype(float))
    market = M.p01.rf_monthly(d.ff.mkt.astype(float))
    cfg = M.c1.load_cap_configs()["PB"]
    tier = tiers(d, dates)
    all_panels = {key: Panel(dates, d.close.columns, book) for key, book in books.items()}
    records, checks, decisions = [], [], []
    for core in ("core", "ih"):
        for pool in ("wq40Q", "pit"):
            keys = [core, "ibes", pool, "neissQ", "ipca"]
            ref = SimpleNamespace(books={k: books[n] for k, n in zip(LEGS[1:], keys[1:])})
            panels = [all_panels[k] for k in keys]
            for source in ("small", "ibes"):
                weights = allocate(legs, core, pool, source)
                require(weights.index.equals(dates) and list(weights.columns) == LEGS, "weight labels")
                main = (core, pool, source) == ("core", "wq40Q", "small")
                if main:
                    ab.align(weights, fixed, "H8 allocation")
                for i in range(60, len(legs), 6):
                    window = legs.iloc[i-36:i]
                    sigma = window[[core, source, pool, "neissQ", "ipca"]].std().values * np.sqrt(12)
                    decisions.append(dict(core_id=core, pool=pool, source=source,
                        formation_date=legs.index[i], first_realized=str(window.index[0].to_period("M")+1),
                        last_realized=str(window.index[-1].to_period("M")+1),
                        **dict(zip(["vol_"+k for k in LEGS], sigma)), **weights.iloc[i-60].to_dict()))
                for bp, mode in ((10, "fixed"), (20, "stress")):
                    key = f"{core}_{pool}_{source}_{bp}"
                    risk = dict(spec=[key], lev=np.ones((1, len(dates))))
                    frame = batch(dates, panels, weights.to_numpy()[None], risk, tier, rf, market,
                                  cfg, mode).assign(core_id=core, pool=pool, source=source, bp=bp)
                    require(pd.Index(frame.month).equals(TEST), "realized dates")
                    if main and bp == 10:
                        checks.extend(ab.baseline(frame.assign(spec=ab.BASE)))
                    checks.append(ab.compare_exact(d, ref, books[core], key, risk["lev"][0],
                                                   weights, frame, rf, cfg, mode))
                    records.append(frame)
                    log("Verified", key)
    return pd.concat(records, ignore_index=True), pd.DataFrame(checks), pd.DataFrame(decisions)


def report(monthly):
    stats, paired, deleted = [], [], []
    ids = pd.Index(["small", "ibes"])
    for (core, pool, bp), df in monthly.groupby(["core_id", "pool", "bp"]):
        for pf in ("v0", "v10"):
            info = dict(core_id=core, pool=pool, bp=bp, portfolio=pf)
            r = df.pivot(index="month", columns="source", values=pf).loc[TEST, ids].to_numpy().T
            rf = df.pivot(index="month", columns="source", values="rf").loc[TEST, ids].to_numpy().T
            ab.align(rf[0], rf[1], "cash")
            for block in (6, 12, 18):
                diag = bootstrap(r, rf, TEST, block)
                rows = list(pairs("budget", f"{core}_{pool}_{bp}", pf, "full", ids,
                                  diag, block, deleted, TEST))
                require(len(rows) == 1 and rows[0]["spec"] == "ibes", "paired series")
                paired.append({**info, **rows[0]})
            for src in ids:
                a = df.loc[df.source == src].sort_values("month")
                for period, frame in (("full", a), ("early", a.iloc[:60]), ("late", a.iloc[60:])):
                    ret = frame[pf].to_numpy()
                    excess = ret - frame.rf.to_numpy()
                    mkt = frame.mkt.to_numpy()
                    active = ret - mkt
                    scale = .9 if pf == "v10" else 1.
                    stats.append(dict(**info, period=period, source=src, n=len(ret),
                        sharpe=metrics._sharpe(excess), cagr=metrics._cagr(ret),
                        vol=ret.std(ddof=1)*np.sqrt(12), mdd=metrics._mdd(ret[None])[0],
                        rf_cagr=metrics._cagr(frame.rf.to_numpy()), market_cagr=metrics._cagr(mkt),
                        ir=metrics._sharpe(active), te=active.std(ddof=1)*np.sqrt(12),
                        **{k: scale*frame[k].mean() for k in ("turnover", "trade_cost", "borrow_fee")}))
    return pd.DataFrame(stats), pd.DataFrame(paired), pd.DataFrame(deleted)


def main():
    require(not OUT.exists(), "preserve existing results")
    challenger.specs()
    log("Checking input fingerprints")
    hashes = ab.artifacts()
    for path in (ROOT/"fiveleg_ibes_allocation.py", HERE/"PREREG.md", *HERE.glob("*.py"),
                 *PREV.glob("*.py"), ROOT/"research_ibes_fiveleg_ablation.py", ROOT/"alpha_ops.py"):
        hashes[path.relative_to(ROOT).as_posix()] = digest(path)
    lock = PREV / "out" / "lock.json"
    require(digest(lock) == "a19bdb0cd88f7249028845276a2472788d865e6a812d8ae673cdd335e4159693", "prior lock")
    for name, sha in json.loads(lock.read_text(encoding="utf8"))["sources"].items():
        if name in hashes:
            require(hashes[name] == sha, "input changed: " + name)
    log("Loading one CRSP panel")
    d0 = ab.ecm.prepare(None, None, top_univ=3000)
    cols = d0.close.columns[d0.univ.any(axis=0)]
    d = ab.ecm.FactorData(d0.close[cols], d0.ret[cols], d0.mcap[cols],
                          d0.dollarvol[cols], d0.ff, d0.rebal, d0.univ[cols])
    del d0
    gc.collect()
    require(d.close.shape == (6539, 10663), "archive universe")
    legs, books, fixed = assemble(d)
    monthly, checks, decisions = replay(d, legs, books, fixed)
    stats, paired, deleted = report(monthly)
    require((len(monthly), len(stats), len(paired), len(decisions), len(deleted))
            == (2080, 96, 48, 176, 176), "incomplete saved tables")
    OUT.mkdir()
    for label, table in (("leg_returns", legs.reset_index()), ("monthly", monthly),
                         ("summary", stats), ("pairs", paired), ("checks", checks),
                         ("decisions", decisions), ("leave_year", deleted)):
        table.to_csv(OUT / (label+".csv"), index=False)
    manifest = dict(sources=hashes, outputs={p.name: digest(p) for p in OUT.glob("*.csv")})
    (OUT/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    log("Saved for independent audit")


if __name__ == "__main__":
    selftest()
    if sys.argv[1:] != ["--test"]:
        require(len(sys.argv) == 1, "unknown options")
        main()
