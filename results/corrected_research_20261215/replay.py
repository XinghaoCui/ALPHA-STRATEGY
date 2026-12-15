"""Only build missing combinations. Run from the repository root after static review."""
import gc
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
sys.path[:0] = [str(ROOT), str(HERE)]
from results.ibes_own_risk_20261214 import backtest as bt
from results.core_choice_20261215.release import verified
from fiveleg_current import SOURCES, sleeve_weights
from study import ab, M, u, flow, TEST, LEGS, Panel, batch, tiers, require, digest, log
import flow_check
import numpy as np
import pandas as pd

OWN, FOUR = bt.OUT, bt.PREV / "out"
HISTORY = [*SOURCES, "raw", "original", "weighted", "m12", "n504", "h", "core"]
DROP = dict(drop_core=0, drop_ibes=1, drop_wq=2, drop_neiss=3)
PATHS = {"base": SOURCES, **dict.fromkeys(DROP, SOURCES),
         **{"wq_"+k: ("ih", "ibes", k, "neissQ", "ipca") for k in u.BRIDGE[1:]},
         "ibes_m12": ("ih", "m12", "pit", "neissQ", "ipca"),
         "neiss_n504": ("ih", "ibes", "pit", "n504", "ipca"),
         "all_train": ("ih", "m12", "raw", "n504", "ipca"),
         "core_h": ("h", *SOURCES[1:]), "core_mih": ("core", *SOURCES[1:])}
MODES = ("fixed", "stress")
WEIGHTS = ["core_weight"] + ["weight_"+k for k in LEGS[1:]]
PERIODS = {"full": slice(None), "early": slice(60), "late": slice(60, None)}


def inputs():
    hashes = ab.artifacts()
    for folder, fingerprint, files in (
        (OWN, "834dcfacb398da4d26f8de354b461bc2cc4b652435d9e5219dcbc208bfd756d2",
         ("leg_returns.csv", "monthly.csv")),
        (FOUR, "7a52a50c2f24e58092aa0395b9a55cabfe7cd492ae6d012b0e88fa2f82ddae73",
         ("monthly.csv",))):
        path = folder / "manifest.json"
        require(digest(path) == fingerprint, "prior manifest")
        manifest = json.loads(path.read_text(encoding="utf8"))
        hashes[path.relative_to(ROOT).as_posix()] = fingerprint
        for name in files:
            sha = digest(folder / name)
            require(sha == manifest["outputs"][name], "changed " + name)
            hashes[(folder/name).relative_to(ROOT).as_posix()] = sha
        if folder == OWN:
            require(digest(OWN/"audit.json") ==
                    "5313b93cd1b82c6208a2826b198952d84a0935571e2af51a8560b207f1d4d036",
                    "budget audit signature")
            audit = json.loads((OWN/"audit.json").read_text(encoding="utf8"))
            require(audit["status"] == "PASS" and audit["manifest_hash"] == fingerprint, "budget audit")
            for k, v in manifest["sources"].items():
                # That review finalized its independent audit AFTER replay (see REVIEW.md).
                if ROOT/k == OWN.parent/"audit.py":
                    v = audit["audit_sha256"]
                if k not in hashes:
                    hashes[k] = digest(ROOT / k)
                require(hashes[k] == v, "source changed: "+k)
    lock = FOUR/"lock.json"
    require(digest(lock) == manifest["lock_sha256"] ==
            "a19bdb0cd88f7249028845276a2472788d865e6a812d8ae673cdd335e4159693", "training lock")
    record = json.loads(lock.read_text(encoding="utf8"))
    require(record["through"] == "2009-12" and record["chosen"] ==
            dict(core="ih", ibes="m12", wq40Q="raw", neissQ="n504"), "all_train")
    current = HERE.parent/"core_choice_20261215/out"
    verified(current)
    for p in [lock, OWN/"audit.json", current/"current_monthly.csv", current/"audit.json",
              ROOT/"fiveleg_current.py", HERE/"PREREG.md", HERE/"FLOW.md", *sorted(HERE.glob("*.py"))]:
        hashes[p.relative_to(ROOT).as_posix()] = digest(p)
    return hashes


def read(folder, name="monthly"):
    return pd.read_csv(folder / (name+".csv"), parse_dates=["formation_date"],
                       float_precision="round_trip", low_memory=False)


def existing():
    old = read(OWN)
    saved = {}
    for spec, core in (("base", "ih"), ("core_mih", "core")):
        for mode, bp in zip(MODES, (10, 20)):
            x = old.loc[(old.spec == f"{core}_pit_ibes_{bp}") & old["mode"].eq(mode)]
            require(x.pool.eq("pit").all() and x.source.eq("ibes").all()
                    and x.core_id.eq(core).all() and x.bp.eq(bp).all(), "wrong control")
            saved[spec, mode] = x.drop(columns=["core_id","pool","source","bp"]).assign(spec=spec)
    four = read(FOUR)
    x = four.loc[four.leg.eq("joint") & four.spec.eq("locked") & four["mode"].eq("adaptive")]
    saved["all_train","fixed"] = x.drop(columns="leg").assign(spec="all_train", mode="fixed")
    require(len(saved) == 5 and all(pd.Index(v.month).equals(TEST) for v in saved.values()),
            "missing saved rows")
    return saved


def frozen(dates):
    # Read only the two unchanged stock books from the audited window archive.
    keys = ["common_neissQ", "common_ipca"]
    months = ab.table("book_months")
    vec = pd.read_parquet(ab.WIN/"window_layer_book_vectors.parquet",
                          filters=[("book_id", "in", keys)])
    require(vec.instrument_kind.eq("stock").all() and
            vec.instrument_id.str.fullmatch(r"int:[0-9]+").all(), "stock identifiers")
    vec["id"] = vec.instrument_id.str.slice(4).astype("int64")
    groups = vec.groupby(["book_id", "formation_date"])
    books = {}
    for k in keys:
        meta = months.loc[months.book_id.eq(k)].loc[dates]
        require(meta.index.equals(dates), "frozen calendar")
        book = {}
        for t, m in meta.iterrows():
            row = groups.get_group((k, t)).set_index("id", verify_integrity=True)
            require(len(row) == m.n_instruments, k+" holdings")
            book[t] = ab.Month(m.gross, row.target, row.end_value, m.internal_cost,
                               m.internal_turnover, m.overnight_carry, m.execution_clock)
        books[k.removeprefix("common_")] = book
    return books

def assemble(d, out):
    legs = read(OWN,"leg_returns").set_index("formation_date")[[*SOURCES,"core"]].copy()
    ix = legs.index
    require(ix.to_period("M").equals(pd.period_range("2010-01", "2025-10", freq="M"))
            and ix.equals(d.rebal[120:-2]), "history calendar")
    cal = bt.prev.Calendar(d)
    books = frozen(ix[60:])
    wq_targets = {}

    def build(key, leg, score):
        require(score.index.equals(d.rebal) and score.columns.equals(cal.cols), key+" score")
        targets = u.targets(d, leg, score, *u.defaults(leg), "equal", {})
        if leg == "wq40Q":
            wq_targets[key] = targets
        gap = 0
        if leg == "ibes":
            targets = {t: targets[t] for t in ix}
            gap = {"ibes": 2, "m12": 5}[key]
            require(all(targets[t].empty for t in ix[:gap]) and
                    len(targets[ix[gap]]) > 0, key+" initial targets")
        unit = bt.prev.overlay(cal, cal.book(targets), leg=="core", targets, "both", "plain")
        r = bt.prev.natural(unit, .001)
        if leg == "ibes":
            require(r.index[r.index <= ix[-1]].equals(ix[gap:]), key+" active returns")
        r = r.loc[ix[gap:]].reindex(ix, fill_value=0.)
        if key in legs:
            ab.align(r, legs[key], key+" unit book")
        else:
            legs[key] = r
        books[key] = unit
        log("Book ready", key)

    def selected(iterator, keys):
        scores = {}
        for name, _, _, score in iterator:
            if name in keys:
                scores[name] = score
            if len(scores) == len(keys):
                break
        require(set(scores) == set(keys), "missing signals")
        return scores

    for key, x in selected(u.momentum(d), ["ih","h"]).items():
        build(key, "core", x)
    build("n504", "neissQ", selected(u.issuance(d, u.shares(d)), ["n504"])["n504"])
    revisions = bt.prev.revision
    for key, x in selected(revisions.variants(d, revisions.load(d)), ["base","m12"]).items():
        build("ibes" if key=="base" else key, "ibes", x)
    data = flow.load(d)
    signals = selected(flow.variants(d, data), u.BRIDGE)
    for key, score in signals.items():
        build(key, "wq40Q", score)
    log("Quarterly flow diagnostics")
    flow_check.collect(d, cal, data, signals, wq_targets, books, out)
    require(np.isfinite(legs.values).all() and set(books) == set(HISTORY)-{"core"}, "unit histories")
    return legs[HISTORY], books


def weights(legs, spec):
    selected = legs[list(PATHS[spec])].copy()
    selected.columns = LEGS
    w = bt.allocate(selected, "core", "wq40Q", "ibes")
    if spec == "base":
        h = legs[list(SOURCES)].iloc[:-1].copy()
        h.index = h.index.to_period("M")+1
        same = sleeve_weights(h)
        require(same.index.equals(w.index.to_period("M")) and same.columns.equals(w.columns),
                "current allocation labels")
        ab.align(w, same, "current budget")
    if spec in DROP:
        w.iloc[:, DROP[spec]] = 0.
    return w


def replay(d, legs, books, saved):
    dates = legs.index[60:]
    ab.align(d.ff.mkt, d.ff.rf + d.ff.mktrf, "daily market")
    rf, market = [M.p01.rf_monthly(a.astype(float)) for a in (d.ff.rf, d.ff.mkt)]
    cfg = M.c1.load_cap_configs()["PB"]
    tier = tiers(d, dates)
    panels = {k: Panel(dates, d.close.columns, b) for k, b in books.items()}
    rows, checks = [], []
    for spec, keys in PATHS.items():
        w = weights(legs, spec)
        require(w.index.equals(dates) and list(w) == LEGS, "weight labels")
        risk = dict(spec=[spec], lev=np.ones((1, len(dates))))
        for mode in MODES:
            reused = (spec,mode) in saved
            if reused:
                frame = saved[spec,mode]
            else:
                frame = batch(dates, [panels[k] for k in keys], w.to_numpy()[None], risk,
                              tier, rf, market, cfg, mode)
            require(pd.Index(frame.month).equals(TEST) and pd.DatetimeIndex(frame.formation_date).equals(dates)
                    and frame.spec.eq(spec).all() and frame["mode"].eq(mode).all(), "monthly id")
            ab.align(frame[WEIGHTS], w, spec+" risk budget")
            if not reused or (mode=="fixed" and spec in ("base","all_train")):
                ref = SimpleNamespace(books={k: books[n] for k,n in zip(LEGS[1:],keys[1:])})
                checks.append(ab.compare_exact(d, ref, books[keys[0]], spec, risk["lev"][0],
                                               w, frame, rf, cfg, mode))
            rows.append(frame)
        log("Verified", spec)
    require(len(checks)==23, "ledger checks")
    return pd.concat(rows, ignore_index=True), pd.DataFrame(checks)

def report(monthly, out):
    ids = pd.Index(PATHS.keys())
    stats, paired, deleted = [], [], []
    for mode in MODES:
        rows = monthly.loc[monthly["mode"].eq(mode)]
        for period, loc in PERIODS.items():
            months = TEST[loc]
            def matrix(col):
                return rows.pivot(index="month", columns="spec", values=col).loc[months, ids].to_numpy().T
            rf, mkt = matrix("rf")[0], matrix("mkt")[0]
            for pf, scale in (("v0",1.), ("v10",.9)):
                r = matrix(pf)
                active, e = r-mkt, r-rf
                cg = bt.metrics._cagr
                diag = pd.DataFrame(dict(spec=ids, mode=mode, portfolio=pf, period=period, n=len(months),
                    sharpe=bt.metrics._sharpe(e), cagr=cg(r), vol=r.std(axis=1,ddof=1)*np.sqrt(12),
                    mdd=bt.metrics._mdd(r), rf_cagr=cg(rf), market_cagr=cg(mkt), geo_rf=cg(r)-cg(rf),
                    geo_market=cg(r)-cg(mkt), excess_ann=12*e.mean(axis=1),
                    ir=bt.metrics._sharpe(active), te=active.std(axis=1,ddof=1)*np.sqrt(12),
                    **{k: scale*matrix(k).mean(axis=1) for k in ("turnover","trade_cost","borrow_fee")}))
                stats.append(diag)
                for block in (6,12,18):
                    sample = bt.bootstrap(r,rf,months,block)
                    paired.extend(bt.pairs("study",mode,pf,period,ids,sample,block,deleted,months))
    p = pd.DataFrame(paired)
    family = p["mode"].eq("fixed") & p.portfolio.eq("v10") & p.period.eq("full") & p.block.eq(12)
    require((len(monthly), len(p), family.sum(), len(deleted)) == (3380,432,12,1104), "study size")
    p.loc[family,"holm"] = bt.metrics._holm(p.loc[family,"p"].to_numpy())
    ab.attribution(monthly, out)
    return pd.concat(stats, ignore_index=True), p, pd.DataFrame(deleted)


def selftest():
    # Changing a formation row cannot change a decision made on that day.
    ix = pd.date_range("2010-01-01", periods=190, freq="BME")
    legs = pd.DataFrame(np.random.default_rng(47).normal(0,.02,(len(ix),len(HISTORY))),
                        index=ix, columns=HISTORY)
    base = weights(legs, "base")
    shock = legs.copy()
    shock.loc[ix[60]:, "m12"] *= 10
    before, after = weights(legs,"ibes_m12"), weights(shock,"ibes_m12")
    ab.align(before.iloc[:6], after.iloc[:6], "no forward risk")
    require(after.ibes.iloc[6] < before.ibes.iloc[6], "missing change")
    ab.align(base, weights(shock,"base"), "unused history")
    for spec, j in DROP.items():
        w = weights(legs, spec)
        ab.align(w.sum(axis=1), 1-base.iloc[:,j], "cash left idle")
        require(w.iloc[:,j].eq(0.).all(), "drop position")
    flow_check.selftest()
    log("Synthetic checks passed")


def main(out):
    log("Check archive fingerprints")
    hashes = inputs()
    saved = existing()
    log("Open one CRSP panel")
    panel = ab.ecm.prepare(None, None, top_univ=3000)
    cols = panel.close.columns[panel.univ.any(axis=0)]
    d = ab.ecm.FactorData(panel.close[cols], panel.ret[cols], panel.mcap[cols],
                          panel.dollarvol[cols], panel.ff, panel.rebal, panel.univ[cols])
    del panel
    gc.collect()
    require(d.close.shape == (6539,10663), "archive universe")
    legs, books = assemble(d, out)
    monthly, checks = replay(d, legs, books, saved)
    del books, d
    gc.collect()
    stats, paired, deleted = report(monthly, out)
    for name, data in (("legs",legs.reset_index()), ("monthly",monthly), ("checks",checks),
                       ("summary",stats), ("pairs",paired), ("leave_year",deleted)):
        data.to_csv(out/(name+".csv"),index=False)
    files = {p.name:digest(p) for p in sorted(out.glob("*.csv"))}
    require(len(files) == 10, "incomplete output")
    manifest = dict(sources=hashes, outputs=files, reused=[list(x) for x in saved])
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    out.rename(OUT)
    log("Ready for independent audit")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        selftest()
    else:
        require(len(sys.argv) == 1 and not OUT.exists(), "usage or output exists")
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            work = Path(temp)/"pending"
            work.mkdir()
            main(work)
