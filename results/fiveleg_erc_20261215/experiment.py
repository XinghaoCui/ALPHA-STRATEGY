"""Frozen comparison of active sleeve allocations. One CRSP process, no IPCA refit."""
import gc
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
sys.path.insert(0, str(ROOT))
from results.corrected_research_20261215 import replay as prev
from results.ibes_own_risk_20261214 import backtest as bt
from study import ab, M, u, flow, TEST, LEGS, Panel, batch, tiers, require, digest, log
from budget import decisions, selftest, SPECS, SOURCES
import numpy as np
import pandas as pd

ARCHIVE = HERE.parent / "corrected_research_20261215/out"


def inputs():
    key = "7644c119c4a0b0179c7c7cf9d87cc4181bbf7ff167ce02a5e0e9f94943902959"
    original = ARCHIVE / "manifest.json"
    stamp = ARCHIVE / "audit.json"
    require(digest(original) == key and digest(stamp) ==
            "96df17e75d0d3fa5bc1ca9b54d5a69dcdbceb1f782806c8bf2a7a905e6519736", "archive ID")
    source = json.loads(original.read_bytes())
    audit = json.loads(stamp.read_bytes())
    require(audit["status"] == "PASS" and audit["manifest_hash"] == key, "prior audit")
    hashes = prev.inputs()
    require(hashes == source["sources"], "archive inputs changed")
    for f in ("legs.csv", "monthly.csv"):
        require(digest(ARCHIVE/f) == source["outputs"][f] == audit["outputs"][f], f)
    for p in [original, stamp, ARCHIVE/"legs.csv", ARCHIVE/"monthly.csv",
              HERE/"PREREG.md", *sorted(HERE.glob("*.py"))]:
        hashes[p.relative_to(ROOT).as_posix()] = digest(p)
    legs = prev.read(ARCHIVE, "legs").set_index("formation_date")[list(SOURCES)]
    require(legs.index.to_period("M").equals(pd.period_range("2010-01","2025-10",freq="M"))
            and np.isfinite(legs.values).all(), "unit returns")
    require(SOURCES == ("ih", "ibes", "pit", "neissQ", "ipca") and
            LEGS == ["core","ibes","wq40Q","neissQ","ipca"], "unexpected sleeves")
    return hashes, legs


def holdings(d, legs):
    """Only the three target books not stored in the frozen archive need rebuilding."""
    ix = legs.index
    require(ix.equals(d.rebal[120:-2]), "formation calendar")
    books = prev.frozen(ix[60:])
    cal = bt.prev.Calendar(d)
    def build(name, leg, variants, key):
        score = next(s for k, _, _, s in variants if k == key)
        targets = u.targets(d, leg, score, *u.defaults(leg), "equal", {})
        gap = 2 if leg == "ibes" else 0
        if gap:
            targets = {t: targets[t] for t in ix}
            require(all(targets[t].empty for t in ix[:gap]) and not targets[ix[gap]].empty
                    and legs[name].iloc[:gap].eq(0).all(), "IBES initialization")
        book = bt.prev.overlay(cal, cal.book(targets), leg == "core", targets, "both", "plain")
        r = bt.prev.natural(book, .001)
        ab.align(r.loc[ix[gap:]], legs[name].iloc[gap:], name+" return history")
        books[name] = book
        log("Verified book:", name)
    build("ih", "core", u.momentum(d), "ih")
    rev = bt.prev.revision
    build("ibes", "ibes", rev.variants(d, rev.load(d)), "base")
    build("pit", "wq40Q", flow.variants(d, flow.load(d)), "pit")
    return books


def replay(legs, weights):
    log("Loading single panel")
    raw = ab.ecm.prepare(None, None, top_univ=3000)
    cols = raw.close.columns[raw.univ.any(axis=0)]
    d = ab.ecm.FactorData(raw.close[cols], raw.ret[cols], raw.mcap[cols],
                          raw.dollarvol[cols], raw.ff, raw.rebal, raw.univ[cols])
    del raw
    gc.collect()
    require(d.close.shape == (6539,10663), "universe")
    dates = legs.index[60:]
    books = holdings(d, legs)
    ab.align(d.ff.mkt, d.ff.rf+d.ff.mktrf, "daily market")
    rf, market = [M.p01.rf_monthly(x.astype(float)) for x in (d.ff.rf, d.ff.mkt)]
    cfg, tier = M.c1.load_cap_configs()["PB"], tiers(d, dates)
    panels = [Panel(dates, cols, books[k]) for k in SOURCES]
    ref = SimpleNamespace(books={k:books[n] for k,n in zip(LEGS[1:], SOURCES[1:])})
    old = prev.read(ARCHIVE)
    rows, checks = [], []
    risk = dict(spec=SPECS, lev=np.ones((len(SPECS), len(dates))))
    for mode in prev.MODES:
        frame = batch(dates, panels, weights, risk, tier, rf, market, cfg, mode)
        frozen = old.loc[old.spec.eq("base") & old["mode"].eq(mode)]
        for i, spec in enumerate(SPECS):
            part = frame.loc[frame.spec.eq(spec)]
            require(pd.Index(part.month).equals(TEST) and
                    pd.DatetimeIndex(part.formation_date).equals(dates), "execution calendar")
            ab.align(part[prev.WEIGHTS], weights[i], "budget order")
            if spec == "base":
                require(pd.Index(frozen.month).equals(TEST), "frozen calendar")
                fields = part.columns.difference(["month","spec","formation_date","mode"])
                err = ab.align(part[fields], frozen[fields], "baseline "+mode)
                log("Max baseline error", mode, err)
            w = pd.DataFrame(weights[i], index=dates, columns=LEGS)
            checks.append(ab.compare_exact(d, ref, books["ih"], spec, risk["lev"][i],
                                           w, part, rf, cfg, mode))
            log("Verified P03/C1", mode, spec)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(checks)


def summarize(monthly, out):
    ids = pd.Index(SPECS)
    stats, pairs, removed = [], [], []
    for mode in prev.MODES:
        frame = monthly.loc[monthly["mode"].eq(mode)]
        for period, span in prev.PERIODS.items():
            months = TEST[span]
            def array(field):
                return frame.pivot(index="spec", columns="month", values=field).loc[ids, months].to_numpy()
            rf, market = array("rf")[0], array("mkt")[0]
            for pf, scale in (("v0",1.),("v10",.9)):
                r = array(pf)
                active, excess = r-market, r-rf
                cg, sr = bt.metrics._cagr, bt.metrics._sharpe
                stats.append(pd.DataFrame(dict(spec=ids, mode=mode, portfolio=pf, period=period,
                    n=len(months), sharpe=sr(excess), cagr=cg(r), vol=r.std(axis=1,ddof=1)*np.sqrt(12),
                    mdd=bt.metrics._mdd(r), rf_cagr=cg(rf), market_cagr=cg(market),
                    geo_rf=cg(r)-cg(rf), geo_market=cg(r)-cg(market), excess_ann=12*excess.mean(axis=1),
                    ir=sr(active), te=active.std(axis=1,ddof=1)*np.sqrt(12),
                    **{k:scale*array(k).mean(axis=1) for k in ("turnover","trade_cost","borrow_fee")})))
                for block in (6,12,18):
                    sr_draws, cg_draws, n = bt.bootstrap(r, rf, months, block)
                    for labels in (ids, pd.Index(["diag60", "erc60"])):
                        j = ids.get_indexer(labels)
                        require((j >= 0).all(), "contrast labels")
                        sample = sr_draws[:, j], cg_draws[:, j], n
                        pairs.extend(bt.pairs("study",mode,pf,period,labels,sample,block,removed,months))
    paired = pd.DataFrame(pairs)
    family = (paired["mode"].eq("fixed") & paired.portfolio.eq("v10") &
              paired.period.eq("full") & paired.block.eq(12))
    require((len(monthly), len(paired), family.sum(), len(removed)) ==
            (1560,216,6,552), "incomplete contrasts")
    paired.loc[family,"holm"] = bt.metrics._holm(paired.loc[family,"p"].to_numpy())
    ab.attribution(monthly, out)
    return pd.concat(stats, ignore_index=True), paired, pd.DataFrame(removed)


def main(out):
    log("Checking audited inputs")
    sources, legs = inputs()
    h = legs.iloc[:-1].copy()
    h.index = h.index.to_period("M")+1
    dates, weights, diag = decisions(h)
    require(dates.equals(legs.index[60:].to_period("M")) and len(diag)==660, "decision months")
    monthly, checks = replay(legs, weights)
    gc.collect()
    stats, pairs, deleted = summarize(monthly, out)
    tables = dict(legs=legs.reset_index(), monthly=monthly, checks=checks, decisions=diag,
                  summary=stats, pairs=pairs, leave_year=deleted)
    for name, table in tables.items():
        table.to_csv(out/(name+".csv"), index=False)
    files = {p.name:digest(p) for p in sorted(out.glob("*.csv"))}
    require(len(files)==8, "missing tables")
    (out/"manifest.json").write_text(json.dumps(dict(sources=sources, outputs=files), indent=2),
                                    encoding="utf8")
    out.rename(OUT)
    log("Ready for independent verification")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        selftest()
        log("Allocation tests passed")
    else:
        require(len(sys.argv)==1 and not OUT.exists(), "unexpected arguments or outputs exist")
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            work = Path(temp)/"stage"
            work.mkdir()
            main(work)
