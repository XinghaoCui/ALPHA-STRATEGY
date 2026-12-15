"""V10-DATA01 signal-only replay with frozen H8 allocations."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import warnings

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from ibes_dates import FIELDS, select_snapshots

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / ".local/V10-20261212-01"
GA = ROOT / ".local/audit/GLOBAL-AUDIT-03"
STRATEGY = ROOT.parent / "ALPHA-STRATEGY-LATEST"
DATA = Path(__import__("os").environ["ALPHA_DATA"])
CACHE = BASE / "private2"
sys.path.insert(0, str(STRATEGY))


def array(field):
    return np.load(CACHE / (field + ".npy"), mmap_mode="r", allow_pickle=False)


def frame(series, name):
    return pd.concat(series, names=["date", "permno"]).rename(name).reset_index()


def archived(name):
    return pd.read_parquet(GA / "private" / (name + ".parquet"))


def compare(left, right, names, tolerance=1e-12):
    v = left.merge(right, on=["date", "permno"], how="outer", suffixes=("_old", "_new"),
                   validate="1:1")
    for name in names:
        a, b = v[name + "_old"], v[name + "_new"]
        v[name + "_changed"] = a.isna().ne(b.isna()) | (a - b).abs().gt(tolerance)
    return v.sort_values(["date", "permno"]).reset_index(drop=True)


def ibes(book, out):
    import research_ibes_small_replacement_h8 as h8
    from research_new_data_alpha import _signal_matrix

    links = pd.read_parquet(DATA / "Raw/alt/ibes_link.parquet")
    raw = DATA / "Raw/alt/ibes_epsus"
    histories = []
    for date in book.rebal:
        if date.month != 1:
            continue
        path = raw / f"{date.year}.parquet"
        histories.append(pd.read_parquet(path, columns=FIELDS,
                                         filters=[("measure", "=", "EPS"), ("fiscalp", "=", "QTR")]))
    observations = pd.concat(histories, ignore_index=True)
    snapshots, stats = select_snapshots(observations, links, book.rebal)
    cut = pd.Timestamp("2020-12-31")
    prefix = book.rebal[book.rebal <= cut]
    truncated, _ = select_snapshots(observations[pd.to_datetime(observations.statpers) < cut], links, prefix)
    keys = ["permno", "signal_month"]
    pd.testing.assert_frame_equal(truncated.sort_values(keys).reset_index(drop=True),
                                  snapshots.loc[snapshots.signal_month.le(cut)].sort_values(keys).reset_index(drop=True))
    sample = observations.loc[pd.to_datetime(observations.statpers).dt.year.eq(2020)]
    expected, _ = select_snapshots(sample, links, prefix)
    shuffled, _ = select_snapshots(sample.sample(frac=1, random_state=29),
                                   links.sample(frac=1, random_state=12), prefix)
    pd.testing.assert_frame_equal(expected, shuffled)
    stats.update(rows=len(snapshots), prefix_cut=str(cut.date()), shuffled_rows=len(sample))

    def call(source, frozen=None):
        raw_signal = _signal_matrix(source, "revision_breadth", book.rebal, book.univ.columns)
        smooth = {w: raw_signal.rolling(w, min_periods=m).mean().where(raw_signal.notna())
                  for w, m in [(3, 2), (6, 3)]}
        if frozen is None:
            frozen = {}
            for w, label in [(3, "revision_breadth_3m"), (6, "ibes6")]:
                counts = []
                for t in book.rebal[:-2]:
                    values = smooth[w].loc[t].where(book.univ.loc[t] & book.mcap.loc[t].gt(0)).dropna()
                    lo, hi = values.quantile([.2, .8])
                    short, long = int(values.lt(lo).sum()), int(values.gt(hi).sum())
                    if len(values) < 100 or values.nunique() < 5 or min(short, long) < 20:
                        short = long = 0
                    counts.append((t, label, long, short))
                frozen[w] = pd.DataFrame(counts, columns=["formation_date", "signal", "n_long", "n_short"])

        def capture(d, target, days, cost, execution_prices, execution_clock):
            assert execution_clock == "next_close" and cost == .001
            return {t: SimpleNamespace(target=target(t, i), execution_clock=execution_clock)
                    for i, t in enumerate(days)}

        with patch.object(h8, "build_ibes_monthly", return_value=source), patch.object(h8, "target_book", capture):
            books, _ = h8.signal_books(book, frozen_counts=frozen)
        return frame({t: books["ibes6"][t].target for t in book.rebal[:-2]}, "weight"), smooth[6]

    old_source = pd.concat([pd.read_parquet(p) for p in sorted(CACHE.glob("ib*.parquet"))], ignore_index=True)
    original = {3: pd.read_csv(h8.OUT / "ibes_mechanism_monthly.csv", parse_dates=["formation_date"]),
                6: pd.read_csv(h8.OUT / "h7_target_counts.csv", parse_dates=["formation_date"])}
    old, old_score = call(old_source, original)
    fixed, score = call(snapshots, None)
    reference = archived("ibes")
    check = compare(old[old.date.isin(reference.date)], reference, ["weight"])
    assert not check.weight_changed.any(), "H8 baseline target mismatch"
    snapshots.to_parquet(out / "IBES6_SNAPSHOTS.parquet", index=False)
    stats["h8_baseline_targets_matched"] = len(check)
    (out / "IBES6_TESTS.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return old, fixed, old_score.iloc[:-2], score.iloc[:-2]


def quarter_signals(days, ids, universe, out):
    from fiveleg_variant_utils import decile_target
    from alpha_ops import cs_rank, ts_corr
    dates = sorted(archived("daily").date.unique())
    monthly = days.get_indexer(universe.index)
    ever = universe.to_numpy().any(axis=0)
    first = np.full(len(ids), len(days))
    first[ever] = monthly[universe.to_numpy()[:, ever].argmax(axis=0)]
    high, volume, shares, split = map(array, ("high", "vol", "shrout", "cfacshr"))
    result = {leg: [{}, {}, {}, {}] for leg in ("Modified_WQ40Q", "NEISSQ")}
    for t in dates:
        i = days.get_loc(t)
        eligible = universe.loc[t]
        old_wq = -ts_corr(*(np.array([cs_rank(v[ever]) for v in col[i-9:i+1]], float)
                            for col in (high, volume)), min_obs=8)
        old_wq = pd.Series(old_wq, index=ids[ever]).reindex(ids)
        ranked = []
        for col in (high, volume):
            stack = np.full((10, len(ids)), np.nan)
            for k, j in enumerate(range(i - 9, i + 1)):
                visible = (first <= j) & np.isfinite(col[j])
                assert np.array_equal(first <= j, universe.loc[:days[j]].any(axis=0))
                stack[k, visible] = rankdata(col[j, visible]) / visible.sum()
            ranked.append(stack)
        a, b = ranked
        valid = np.isfinite(a) & np.isfinite(b)
        use = valid.sum(axis=0) >= 8
        for v in ranked:
            use &= (np.max(np.where(valid, v, -np.inf), axis=0)
                    - np.min(np.where(valid, v, np.inf), axis=0)) > 32 * np.finfo(float).eps
        centered = []
        for v in ranked:
            z = np.where(valid[:, use], v[:, use], np.nan)
            centered.append(np.where(valid[:, use], z - np.nanmean(z, axis=0), 0))
        x, y = centered
        wq = pd.Series(np.nan, index=ids)
        wq.iloc[use] = -(x*y).sum(0) / np.sqrt((x*x).sum(0)*(y*y).sum(0))
        scores = [old_wq.where(eligible), wq.where(eligible)]
        targets = [decile_target(z, eligible, ids) for z in scores]
        for container, value in zip(result["Modified_WQ40Q"], [*targets, *scores]):
            container[t] = value
        now = shares[i] * split[i]
        with np.errstate(invalid="ignore", divide="ignore"):
            scores = [pd.Series(-np.log(now / (shares[i-j]*split[i-j])), index=ids
                                ).where(eligible & (shares[i] > 0) & (split[i] > 0)
                                        & (shares[i-j] > 0) & (split[i-j] > 0))
                      for j in (251, 252)]
        targets = [decile_target(z, eligible & np.isfinite(z) & (now > 0)
                                 & (shares[i-j] > 0) & (split[i-j] > 0), ids)
                   for z, j in zip(scores, (251, 252))]
        for container, value in zip(result["NEISSQ"], [*targets, *scores]):
            container[t] = value
    for label, files in [("Modified_WQ40Q", ("wq40Q", "daily")), ("NEISSQ", ("neissQ", "n252"))]:
        for source, name in zip(result[label], files):
            actual = frame(source, "weight")
            ref = archived(name)
            ref = ref[ref.date.isin(dates)]
            assert not compare(actual, ref, ["weight"]).weight_changed.any(), name
    return {k: (frame(a, "weight"), frame(b, "weight"), frame(c, "score").dropna(),
                frame(d, "score").dropna()) for k, (a, b, c, d) in result.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("section", choices=["ibes", "quarter"])
    args = parser.parse_args()
    out = args.out.resolve()
    out.relative_to(HERE)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(CACHE / "keys.npz", allow_pickle=False) as keys:
        days, ids = pd.DatetimeIndex(keys["days"]), pd.Index(keys["ids"])
    month = days[~days.to_period("M").duplicated(keep="last")]
    ix = days.get_indexer(month)
    cap = pd.DataFrame(array("mvel1")[ix], index=month, columns=ids)
    universe = cap.where((np.abs(array("prc")[ix]) >= 5) & np.isfinite(array("adjclose")[ix])
                         ).rank(axis=1, method="first", ascending=False).le(3000)
    if args.section == "ibes":
        rebal = month[(month >= "2010") & (month < "2026")]
        book = SimpleNamespace(rebal=rebal, univ=universe.loc[rebal], mcap=cap.loc[rebal], close=None)
        a, b, c, d = ibes(book, out)
        results = {"IBES6": (a, b, frame({t: c.loc[t].dropna() for t in c.index}, "score"),
                             frame({t: d.loc[t].dropna() for t in d.index}, "score"))}
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "invalid value encountered")
            results = quarter_signals(days, ids, universe, out)
    for leg, (a, b, c, d) in results.items():
        compare(a, b, ["weight"]).to_parquet(out / f"{leg}_TARGETS.parquet", index=False)
        compare(c, d, ["score"]).to_parquet(out / f"{leg}_SCORES.parquet", index=False)
        print(leg, "formation dates", b.date.nunique(), "target rows", len(b), flush=True)


if __name__ == "__main__":
    main()
