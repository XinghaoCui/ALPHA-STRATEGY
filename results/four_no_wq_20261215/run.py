"""One new allocation only: exclude WQ40, reinvest with the existing IV36 rule."""
import gc
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ERC = HERE.parent / "fiveleg_erc_20261215"
OUT = HERE / "out"
sys.path[:0] = [str(ROOT), str(ERC)]
from results.fiveleg_erc_20261215 import experiment as engine
from exp_combo_methods import rolling_alloc
from fiveleg_current import sleeve_weights
from fiveleg_ibes_allocation import WARMUP, STEP, LOOKBACK
import numpy as np
import pandas as pd

prev, bt, require, digest = engine.prev, engine.bt, engine.require, engine.digest
NEW = ("base", "four_iv")
ALL = (*NEW, "drop_wq")


def weights(legs):
    require((WARMUP, LOOKBACK, STEP) == (60, 36, 6) and
            tuple(legs) == ("ih", "ibes", "pit", "neissQ", "ipca"), "active sleeves or clock")
    pnl = legs.copy()
    pnl.index = pnl.index.to_period("M") + 1
    base = sleeve_weights(pnl.iloc[:-1])
    # rolling_alloc excludes the current realization row. WQ is absent from the input.
    four = rolling_alloc(pnl.drop(columns="pit"), "iv", warmup=WARMUP, vol_win=LOOKBACK,
                         reest=STEP).iloc[WARMUP:].copy()
    require((four.index - 1).equals(base.index) and list(base) == engine.LEGS and
            (four.values > 0).all() and np.isfinite(four.values).all(), "four-leg decisions")
    four.insert(2, "pit", 0.)
    require(tuple(four) == tuple(legs), "sleeve order")
    return np.stack([base.to_numpy(), four.to_numpy()])


def selftest():
    rng = np.random.default_rng(17)
    x = pd.DataFrame(rng.normal(0., .01, (75, 5)), columns=engine.SOURCES,
                     index=pd.date_range("2010-01-31", periods=75, freq="ME"))
    b, w = weights(x)
    norm = b.copy()
    norm[:, 2] = 0
    engine.ab.align(w, norm/norm.sum(axis=1, keepdims=True), "renormalized control")
    x["pit"] *= 7
    engine.ab.align(w, weights(x)[1], "WQ removed from risk model")
    x.loc[x.index[60]:, "ibes"] *= 9
    after = weights(x)[1]
    engine.ab.align(w[:6], after[:6], "future data changed decision")
    require(after[6, 1] < w[6, 1], "no response to realized risk")
    print("Allocation invariance and timing: PASS")


def summarize(monthly, out):
    stats, pairs, removed = [], [], []
    ids = pd.Index(ALL)
    for mode in prev.MODES:
        frame = monthly.loc[monthly["mode"].eq(mode)]
        for period, span in prev.PERIODS.items():
            months = engine.TEST[span]
            def array(k):
                return frame.pivot(index="spec", columns="month", values=k).loc[ids, months].to_numpy()
            rf, mkt = array("rf")[0], array("mkt")[0]
            for pf, scale in (("v0", 1.), ("v10", .9)):
                r = array(pf)
                cg, sr = bt.metrics._cagr, bt.metrics._sharpe
                stats.append(pd.DataFrame(dict(spec=ids, mode=mode, portfolio=pf, period=period,
                    n=len(months), sharpe=sr(r-rf), cagr=cg(r), vol=r.std(axis=1,ddof=1)*np.sqrt(12),
                    mdd=bt.metrics._mdd(r), rf_cagr=cg(rf), market_cagr=cg(mkt),
                    geo_rf=cg(r)-cg(rf), geo_market=cg(r)-cg(mkt), excess_ann=12*(r-rf).mean(axis=1),
                    ir=sr(r-mkt), te=(r-mkt).std(axis=1,ddof=1)*np.sqrt(12),
                    **{k:scale*array(k).mean(axis=1) for k in ("turnover","trade_cost","borrow_fee")})))
                for block in (6, 12, 18):
                    sample = bt.bootstrap(r[:2], rf, months, block)
                    pairs.extend(bt.pairs("study", mode, pf, period, ids[:2], sample, block, removed, months))
    engine.ab.attribution(monthly, out)
    require((len(pairs), len(removed)) == (36,92), "incomplete comparisons")
    return pd.concat(stats, ignore_index=True), pd.DataFrame(pairs), pd.DataFrame(removed)


def run(dest):
    engine.log("Checking input fingerprints")
    sources, legs = engine.inputs()
    frozen = ERC / "out/manifest.json"
    require(digest(frozen) == "a521dcaea4906329633b460f2f9422a2182aa68551e71a3d25ff851c733db2a7"
            and sources == json.loads(frozen.read_bytes())["sources"], "engine inputs changed")
    for p in (frozen, ROOT/"fiveleg_ibes_allocation.py", HERE/"PREREG.md", HERE/"verify.py", HERE/"run.py"):
        sources[p.relative_to(ROOT).as_posix()] = digest(p)
    w = weights(legs)
    # Use the audited engine without editing its archived source or running other models.
    original = engine.SPECS
    try:
        engine.SPECS = NEW
        fresh, checks = engine.replay(legs, w)
    finally:
        engine.SPECS = original
    gc.collect()
    old = prev.read(engine.ARCHIVE)
    cash = old.loc[old.spec.eq("drop_wq")]
    monthly = pd.concat([fresh, cash], ignore_index=True)
    require(len(monthly) == 780 and len(checks)==4 and len(cash)==260, "path coverage")
    stats, pairs, deleted = summarize(monthly, dest)
    tables = dict(monthly=monthly, checks=checks, legs=legs.reset_index(),
                  summary=stats, pairs=pairs, leave_year=deleted)
    for name, table in tables.items():
        table.to_csv(dest/(name+".csv"), index=False)
    outputs = {f.name:digest(f) for f in sorted(dest.glob("*.csv"))}
    require(len(outputs)==7, "missing output")
    (dest/"manifest.json").write_text(json.dumps(dict(sources=sources, outputs=outputs),
                                                 indent=2), encoding="utf8")
    dest.rename(OUT)
    engine.log("Saved; independent audit required")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        selftest()
    else:
        require(len(sys.argv)==1 and not OUT.exists(), "arguments or existing output")
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            stage = Path(folder) / "stage"
            stage.mkdir()
            run(stage)
