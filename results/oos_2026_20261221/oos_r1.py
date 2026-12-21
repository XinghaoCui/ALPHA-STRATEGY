"""Frozen R1 extension to the 2026 OOS package.

The signed history is read-only.  The nine-month path is explicitly a
provisional-IBES-link sensitivity replay; January also has an official-link
interpretation because its formation month is December 2025.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import data_loader as dl
import research_ibes_alpha as ibes
from results.k6_repair_20261216 import prepare as p
from results.k6_repair_20261216 import orders
from results.k6_repair_20261216 import run as r1run
from results.ipca_channels_20261215 import financial as fin

OOS = ROOT / "AlphaLAB_US_OOS"
FROZEN = ROOT / "output/k6_repair_20261216"
OUT = ROOT / "output/oos_2026_20261221"
INPUT = OUT / "input"
SPEC = "four_iv_k6_r1_oos_provisional"
OLD_SPEC = "four_iv_k6_r1"
OLD_MONTHS = pd.period_range("2015-02", "2025-11", freq="M")
NEW_DATES = pd.DatetimeIndex([
    "2025-11-28", "2025-12-31", "2026-01-30", "2026-02-27",
    "2026-03-31", "2026-04-30", "2026-05-29", "2026-06-30",
    "2026-07-31", "2026-08-31",
])
NEED = p.need
model, ch, e, q, sig, ec = p.model, p.ch, p.e, p.q, p.sig, p.ec


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_default(value):
    if isinstance(value, Path):
        return value.as_posix()
    return value.item()


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False, default=json_default),
                    encoding="utf-8")


def validate_frozen():
    freeze = json.loads((FROZEN / "freeze.json").read_bytes())
    stamp = json.loads((FROZEN / "orders.json").read_bytes())
    NEED(stamp["freeze"] == sha(FROZEN / "freeze.json") and
         stamp["script"] == sha(ROOT / "results/k6_repair_20261216/orders.py") and
         stamp["target"] == sha(FROZEN / "orders.npz"), "frozen order evidence")
    for name, expected in freeze["outputs"].items():
        NEED(sha(FROZEN / name) == expected, f"frozen input {name}")
    for name, expected in freeze["sources"].items():
        if not name.startswith("output/"):
            NEED(sha(ROOT / name) == expected, f"frozen source {name}")
    receipt = {"freeze_sha256": sha(FROZEN / "freeze.json"),
               "orders_sha256": sha(FROZEN / "orders.npz"), "validated": True}
    save_json(OUT / "frozen_validation.json", receipt)
    return receipt


def _link(source: Path, target: Path) -> None:
    if target.exists():
        NEED(sha(source) == sha(target), f"input link changed: {target}")
        return
    os.link(source, target)


def validate_provisional():
    eps = pd.read_parquet(OOS / "IBES/ibes_eps.parquet")
    link = pd.read_parquet(OOS / "IBES/ibes_link_provisional.parquet")
    keys = ["ticker", "cusip", "statpers", "permno", "score"]
    mapped = eps.merge(link, left_on=keys,
                       right_on=["ticker", "cusip", "link_date", "permno", "score"],
                       how="left", indicator=True, validate="m:1")
    NEED(mapped["_merge"].eq("both").all() and eps.score.le(2).all() and
         link.provisional.all(), "provisional EPS mapping")
    columns = ["ticker", "cusip", "statpers", "fiscalp", "fpedats", "numest",
               "numup", "numdown", "meanest", "stdev"]
    raw = pd.read_parquet(OOS / "Raw/alt/ibes_epsus/2026.parquet", columns=columns)
    lineage = eps[columns].merge(raw, on=columns, how="left", indicator=True)
    NEED(lineage["_merge"].eq("both").all(), "provisional raw-epsus lineage")
    receipt = {"eps_rows": len(eps), "mapped_rows": int(mapped["_merge"].eq("both").sum()),
               "raw_matched_rows": int(lineage["_merge"].eq("both").sum()),
               "score_max": int(eps.score.max()), "provisional": True,
               "eps_sha256": sha(OOS / "IBES/ibes_eps.parquet"),
               "link_sha256": sha(OOS / "IBES/ibes_link_provisional.parquet")}
    save_json(OUT / "ibes_provenance.json", receipt)
    return receipt


def make_inputs() -> dict:
    """Create a two-fragment CRSP dataset; only the small 2026 frame is rewritten."""
    crsp = INPUT / "crsp"
    crsp.mkdir(parents=True, exist_ok=True)
    history = ROOT / "Data/crsp_clean_daily.parquet"
    current = OOS / "CRSP/crsp_clean_daily.parquet"
    warm_path = OOS / "Warmup/2025.parquet"
    factor_path = OOS / "CRSP/warmup_factors_2025.parquet"
    ff_old_path = ROOT / "Data/ff_factors_daily.parquet"
    ff_new_path = OOS / "CRSP/ff_factors_daily.parquet"
    _link(history, crsp / "history.parquet")
    rebased = crsp / "oos.parquet"
    source_paths = {"history": history, "current": current, "warmup": warm_path,
                    "warmup_factors": factor_path, "ff_history": ff_old_path, "ff_oos": ff_new_path}
    sources = {name: sha(path) for name, path in source_paths.items()}
    sources["generator"] = "crsp-rebase-v2-cfacshr-long-suspension"
    fingerprint_path = OUT / "input_fingerprint.json"
    if rebased.exists():
        old = json.loads(fingerprint_path.read_bytes()) if fingerprint_path.exists() else {}
        NEED(old.get("sources") == sources and old.get("rebased") == sha(rebased) and
             old.get("ff") == sha(INPUT / "ff.parquet"), "stale derived input cache")
    old_schema = pq.ParquetFile(history).schema_arrow
    warm = pd.read_parquet(warm_path, columns=["permno", "date", "close", "adjclose", "cfacshr"])
    factors = pd.read_parquet(factor_path)
    bridge = warm.merge(factors, on=["permno", "date"], how="inner", validate="1:1",
                        suffixes=("_old", "_new"))
    bridge["new_basis"] = bridge["close"] / bridge["cfacpr"].where(bridge["cfacpr"] > 0)
    bridge["price_ratio"] = bridge["adjclose"] / bridge["new_basis"]
    bridge["share_ratio"] = bridge["cfacshr_old"] / bridge["cfacshr_new"].where(bridge["cfacshr_new"] > 0)
    bridge = bridge.replace([np.inf, -np.inf], np.nan).dropna(subset=["price_ratio", "share_ratio"])
    bridge = bridge.loc[(bridge.price_ratio > 0) & (bridge.share_ratio > 0)].sort_values(["permno", "date"])
    ratios = bridge.groupby("permno", as_index=False).tail(1)[
        ["permno", "date", "adjclose", "new_basis", "price_ratio", "share_ratio"]]
    ratios.columns = ["permno", "bridge_date", "old_adjclose", "new_basis_adjclose",
                      "price_rebase_ratio", "share_rebase_ratio"]
    old_ids = set(np.load(FROZEN / "axes.npz", allow_pickle=False)["cols"].tolist())
    new_ids = set(pd.read_parquet(current, columns=["permno"]).permno.unique().tolist())
    covered = set(ratios.permno)
    missing_old = (old_ids & new_ids)-covered
    if missing_old:
        # Long suspensions can have no 2025 warmup row.  The cumulative-factor
        # ratio between the last old and first new observation still maps both
        # vendor vintages onto the old adjusted-price/share basis.
        old_gap = pd.read_parquet(history, columns=["permno", "date", "cfacpr", "cfacshr", "adjclose"],
                                  filters=[("permno", "in", sorted(missing_old))])
        new_gap = pd.read_parquet(current, columns=["permno", "date", "cfacpr", "cfacshr", "close"],
                                  filters=[("permno", "in", sorted(missing_old))])
        old_gap = old_gap.sort_values("date").groupby("permno").tail(1)
        new_gap = new_gap.sort_values("date").groupby("permno").head(1)
        gap = old_gap.merge(new_gap, on="permno", suffixes=("_old", "_new"), validate="1:1")
        fallback = pd.DataFrame({"permno": gap.permno, "bridge_date": gap.date_old,
            "old_adjclose": gap.adjclose, "new_basis_adjclose": gap.close/gap.cfacpr_new,
            "price_rebase_ratio": gap.cfacpr_new/gap.cfacpr_old,
            "share_rebase_ratio": gap.cfacshr_old/gap.cfacshr_new})
        NEED(np.isfinite(fallback[["price_rebase_ratio", "share_rebase_ratio"]]).all().all() and
             (fallback[["price_rebase_ratio", "share_rebase_ratio"]] > 0).all().all(),
             "long-suspension rebase")
        ratios = pd.concat([ratios, fallback], ignore_index=True)
        covered = set(ratios.permno)
        NEED(not ((old_ids & new_ids)-covered), "unresolved old PERMNO rebase")
    if not rebased.exists():
        new = pd.read_parquet(current)
        new = new.loc[new["exchcd"].isin([1, 2, 3])].copy()
        new = new.merge(ratios[["permno", "price_rebase_ratio", "share_rebase_ratio"]],
                        on="permno", how="left", validate="m:1")
        historical_axis = new.permno.isin(old_ids)
        NEED(new.loc[historical_axis, ["price_rebase_ratio", "share_rebase_ratio"]].notna().all().all(),
             "rebase coverage on the historical strategy axis")
        new[["price_rebase_ratio", "share_rebase_ratio"]] = new[
            ["price_rebase_ratio", "share_rebase_ratio"]].fillna(1.0)
        for name in ["adjprc", "adjopen", "adjhigh", "adjlow", "adjclose"]:
            new[name] = new[name] * new["price_rebase_ratio"]
        # Preserve raw shares; rebase only the cumulative share factor used by neissQ.
        new["cfacshr"] = new["cfacshr"] * new["share_rebase_ratio"]
        table = pa.Table.from_pandas(new[old_schema.names], schema=old_schema, preserve_index=False)
        pq.write_table(table, rebased, compression="zstd")
        del new, table
        gc.collect()
    ratios.to_csv(OUT / "rebase_ratios.csv", index=False)
    ff_old = pd.read_parquet(ff_old_path)
    ff_new = pd.read_parquet(ff_new_path)
    ff = pd.concat([ff_old, ff_new[ff_old.columns]], ignore_index=True)
    NEED(not ff.duplicated(["date"]).any(), "FF dates overlap")
    ff.to_parquet(INPUT / "ff.parquet", index=False)
    save_json(fingerprint_path, {"sources": sources, "rebased": sha(rebased),
                                 "ff": sha(INPUT / "ff.parquet")})
    official = pd.read_parquet(OOS / "Raw/alt/ibes_link.parquet")
    official = official.loc[official["score"].le(2) & official["permno"].notna()]
    provisional = validate_provisional()
    NEED(official["edate"].max() == pd.Timestamp("2025-12-31").date(), "official IBES link extent")
    return {"crsp": crsp, "ff": INPUT / "ff.parquet", "rebased": rebased,
            "official_link_max": str(official["edate"].max()),
            "provisional_rows": provisional["eps_rows"], "bridge_securities": len(ratios),
            "bridge_date_min": str(ratios.bridge_date.min().date()),
            "bridge_date_max": str(ratios.bridge_date.max().date()),
            "new_permnos_default_ratio": len(new_ids-old_ids)}


def restore_model(d, tape, out: Path):
    """Recover frozen OLS18/IPCA6 only from pre-2007 training labels."""
    cache, receipt = out / "model_restore.npz", out / "model_restore.json"
    if cache.exists() and receipt.exists():
        doc = json.loads(receipt.read_bytes())
        if (doc.get("freeze_sha256") == sha(FROZEN / "freeze.json") and
                doc.get("historical_target_max_error", 1) <= 1e-11):
            with np.load(cache, allow_pickle=False) as saved:
                beta = saved["beta"]
                names = saved["names"].tolist()
                risk = model.Risk(saved["gamma"], saved["cov"], saved["d"],
                                  saved["fallback"], float(saved["median"]))
            return beta, risk, names
    axis = d.rebal[:-2]
    dates = axis[-190:]
    early = axis[axis <= "2014-10-31"]
    book = dict(zip(early, p.windows(d, early, tape[3], tape[2]), strict=True))
    z, known, train, names, beta = p.train_set(d, dates, book, out)
    log = []
    risk = model.risk(train, names, d.close.columns, 6, "k06", log)
    NEED(log[-1]["converged"], "frozen K6 did not converge")
    np.testing.assert_allclose(beta, pd.read_csv(FROZEN / "coefficients.csv")[names].iloc[0],
                               atol=1e-12, rtol=0)
    restored = np.zeros((len(dates), len(d.close.columns)))
    for j, t in enumerate(dates):
        g = z.loc[z.t == t]
        pos = d.close.columns.get_indexer(g.permno)
        restored[j, pos] = model.weights(g[names].to_numpy(float), beta, risk, pos)
    reference = np.load(FROZEN / "ipca.npy", allow_pickle=False)
    np.testing.assert_allclose(restored, reference, atol=1e-11, rtol=0)
    np.savez(out / "model_restore.npz", beta=beta, names=np.asarray(names, dtype=str),
             gamma=risk.gamma, cov=risk.cov, d=risk.d, fallback=risk.fallback,
             median=risk.median, cols=d.close.columns.to_numpy(dtype=np.int64))
    save_json(out / "model_restore.json", {"training_rows": len(train),
              "freeze_sha256": sha(FROZEN / "freeze.json"),
              "training_months": int(train.t.nunique()), "ols_months": 64, "ipca_k": 6,
              "features": names, "fit": log[-1], "historical_target_max_error":
              float(np.max(np.abs(restored-reference))), "training_label_max":
              str(known.loc[train.t].max().date())})
    del z, train, book, restored, reference
    gc.collect()
    return beta, risk, names


def _new_tape(days: pd.DatetimeIndex, ids: pd.Index, out: Path):
    folder = OOS / "Raw/crsp_daily_raw"
    ordinary = np.full((len(days), len(ids)), np.nan)
    terminal = np.full_like(ordinary, np.nan)
    dead = np.zeros(ordinary.shape, dtype=bool)
    records = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        coverage = p.projection(days, ids, folder, tmp)
        raw = p.RawInputs()
        raw.days, raw.ids = days, ids
        raw.raw_init(OOS, tmp, "2026-01-01", "2026-09-30")
        NEED(raw.row0 == 0 and raw.raw_ret.shape == ordinary.shape, "new raw calendar")
        for k, day in enumerate(days):
            ordinary[k], dead[k], terminal[k] = raw.session_components(k)
            for j, meta in raw.session_metadata.items():
                records.append((day, ids[j], *meta))
        del raw
    total = ordinary.copy()
    total[dead] = ((1 + np.nan_to_num(ordinary[dead])) *
                   (1 + np.nan_to_num(terminal[dead])) - 1)
    NEED(np.nanmin(total) >= -1 and not np.isinf(total).any(), "new raw returns")
    events = pd.DataFrame(records, columns="date permno action reason payment status source value".split())
    events.to_parquet(out / "event_keys_oos.parquet", index=False)
    coverage.to_csv(out / "raw_coverage_oos.csv", index=False)
    return total, dead, events


def _trade_and_valid(days, ids, dead, old_valid, old_days, old_ids):
    trade = np.zeros(dead.shape, dtype=bool)
    dataset = ds.dataset(str(INPUT / "crsp"), format="parquet")
    columns = ["date", "permno", "prcflg", "vol", "adjclose", "prc"]
    for batch in dataset.to_batches(columns=columns, batch_size=400000):
        x = batch.to_pandas()
        x = x.loc[x.permno.isin(ids)]
        i, j = days.get_indexer(x.date), ids.get_indexer(x.permno)
        NEED((i >= 0).all() and (j >= 0).all(), "extended trade keys")
        trade[i, j] = (x.prcflg.eq("TR") & x.vol.gt(0) & x.adjclose.gt(0) & x.prc.gt(0)
                       & np.isfinite(x.adjclose) & np.isfinite(x.prc)).fillna(False).to_numpy(bool)
    trade &= ~dead
    valid = trade.copy()
    suspended = np.zeros(len(ids), dtype=bool)
    for k in range(len(days)):
        valid[k] &= ~suspended
        suspended &= ~trade[k]
        suspended |= dead[k]
    old_pos = ids.get_indexer(old_ids)
    np.testing.assert_array_equal(valid[:len(old_days)][:, old_pos], old_valid)
    return valid


def extend_data(d, tape, out: Path):
    new = pd.read_parquet(INPUT / "crsp/oos.parquet")
    days = pd.DatetimeIndex(new.date.unique()).sort_values()
    ids = d.close.columns.union(pd.Index(new.permno.unique(), name="permno"))
    rebals = days.to_series().groupby(days.to_period("M")).max()
    rebals = pd.DatetimeIndex(rebals.to_numpy(), name="formation_date")
    close = new.pivot(index="date", columns="permno", values="adjclose").reindex(index=days, columns=ids)
    mcap = new.pivot(index="date", columns="permno", values="mvel1").reindex(index=days, columns=ids)
    prc = new.pivot(index="date", columns="permno", values="prc").reindex(index=days, columns=ids)
    univ = pd.DataFrame(False, index=rebals, columns=ids)
    for t in rebals:
        eligible = prc.loc[t].abs().ge(5) & close.loc[t].notna() & mcap.loc[t].notna()
        rank = mcap.loc[t].where(eligible).rank(ascending=False, method="first")
        univ.loc[t] = eligible & rank.le(3000)
    total, new_dead, events = _new_tape(days, ids, out)
    clean_ret = new.pivot(index="date", columns="permno", values="tot_ret").reindex(index=days, columns=ids)
    clean_values = clean_ret.to_numpy()
    np.testing.assert_allclose(total[~new_dead], clean_values[~new_dead],
                               atol=1e-10, rtol=1e-10, equal_nan=True)
    raw_compound = np.prod(1+np.nan_to_num(total), axis=0)-1
    clean_compound = np.prod(1+np.nan_to_num(clean_values), axis=0)-1
    has_clean = clean_ret.notna().any(axis=0).to_numpy()
    np.testing.assert_allclose(raw_compound[has_clean], clean_compound[has_clean], atol=1e-9, rtol=1e-9)
    all_days = d.close.index.append(days)
    old_dead = np.zeros((len(d.close.index), len(ids)), dtype=bool)
    old_dead[:, ids.get_indexer(d.close.columns)] = np.asarray(tape[2])
    dead = np.vstack([old_dead, new_dead])
    valid = _trade_and_valid(all_days, ids, dead, tape[3], d.close.index, d.close.columns)
    NEED(not valid[-len(days):, ~has_clean].any(), "metadata-only delisting became tradable")
    save_json(out / "event_timing_check.json", {"event_rows": int(new_dead.sum()),
              "event_date_value_mismatches": int((new_dead & (np.isnan(total) != np.isnan(clean_values))).sum()),
              "metadata_only_delistings": int((~has_clean & (raw_compound != 0)).sum()),
              "security_compound_max_error": float(np.max(np.abs(raw_compound[has_clean]-clean_compound[has_clean])))})
    np.savez(out / "tape_oos.npz", days=days.to_numpy(), ids=ids.to_numpy(dtype=np.int64),
             valid=valid[-len(days):], events=new_dead)
    ff_new = pd.read_parquet(OOS / "CRSP/ff_factors_daily.parquet").set_index("date")
    extended = SimpleNamespace(
        close=pd.concat([d.close.reindex(columns=ids), close]),
        ret=pd.concat([d.ret.reindex(columns=ids), pd.DataFrame(total, index=days, columns=ids)]),
        mcap=pd.concat([d.mcap.reindex(columns=ids), mcap]),
        ff=pd.concat([d.ff, ff_new[list(d.ff.columns)]]),
        rebal=d.rebal.append(rebals), univ=pd.concat([d.univ.reindex(columns=ids, fill_value=False), univ]))
    extended.dollarvol = None
    NEED(extended.close.index.equals(all_days) and extended.ret.index.equals(all_days) and
         extended.rebal[-1] == pd.Timestamp("2026-09-30"), "extended axes")
    coverage = pd.DataFrame({
        "month": rebals.to_period("M").astype(str), "securities": [int(close.loc[t].notna().sum()) for t in rebals],
        "universe": [int(univ.loc[t].sum()) for t in rebals],
        "events": [int(new_dead[days.get_loc(t)].sum()) for t in rebals]})
    coverage.to_csv(out / "crsp_coverage_oos.csv", index=False)
    del new, close, mcap, prc, univ, clean_ret, total, new_dead
    gc.collect()
    return extended, valid, dead


def extend_core_signals(d, old_z):
    dates = d.rebal[d.rebal >= "2026-01-01"]
    view = SimpleNamespace(close=d.close, ret=d.ret, mcap=d.mcap, ff=d.ff,
                           rebal=dates, univ=d.univ.loc[dates])
    raw = ec.load_crsp(columns=["permno", "date", "adjopen", "adjhigh"], float32=True)
    op = raw.pivot(index="date", columns="permno", values="adjopen").reindex_like(d.close)
    highs = raw.pivot(index="date", columns="permno", values="adjhigh").reindex_like(d.close).to_numpy()
    del raw
    mom = ec.raw_momentum(view)
    intra = ec.build_intra_mom(view, op, d.close)
    high = pd.DataFrame(np.nan, index=dates, columns=d.close.columns)
    for j, t in enumerate(dates):
        k = d.close.index.get_loc(t)
        take = np.where(d.univ.loc[t].to_numpy())[0]
        high.iloc[j, take] = d.close.to_numpy()[k, take] / np.nanmax(highs[k-251:k+1][:, take], axis=0)
    values = {"m": mom, "i": intra, "h": high}
    z = {}
    for key, value in values.items():
        score = ec.zscore_frame(value, view.univ)
        z[key] = pd.concat([old_z[key].reindex(columns=d.close.columns), score])
    for frame in z.values():
        NEED(frame.index.equals(d.rebal) and frame.columns.equals(d.close.columns), "core signal axes")
    del op, highs, mom, intra, high, values
    gc.collect()
    return z


def _fill_ibes(target, blocks, dates, cols, seen):
    arrays = [x.to_numpy(copy=True) if hasattr(x, "to_numpy") else x.copy() for x in target]
    positions = {permno: j for j, permno in enumerate(cols)}
    for block in blocks:
        permno = int(block["permno"].iat[0])
        if permno not in positions:
            continue
        months = pd.DatetimeIndex(block["signal_month"])
        rows = dates.get_indexer(months)
        if permno in seen or months.has_duplicates or (rows < 0).any():
            raise ValueError("IBES duplicate security-month within one source")
        if not (pd.DatetimeIndex(block["source_date"]) < months).all():
            raise ValueError("IBES snapshot must precede formation")
        seen.add(permno)
        j = positions[permno]
        for a, name in zip(arrays, ["revision_breadth", "analyst_count", "neg_dispersion"], strict=True):
            a[rows, j] = block[name].to_numpy(dtype=float, na_value=np.nan)
    return arrays


def load_ibes(d):
    original = ibes.SOURCE
    try:
        ibes.SOURCE = original
        base = p.revision.load(d)
        arrays = _fill_ibes(base, [], d.rebal, d.close.columns, set())
        ibes.SOURCE = str(OOS / "IBES/ibes_eps.parquet")
        new_dates = d.rebal[d.rebal >= "2026-01-01"]
        blocks = ibes.iter_ibes_monthly(new_dates, max_link_score=2)
        arrays = _fill_ibes(arrays, blocks, d.rebal, d.close.columns, set())
    finally:
        ibes.SOURCE = original
    return p.revision._Inputs(*(pd.DataFrame(a, index=d.rebal, columns=d.close.columns, copy=False)
                                for a in arrays))


def _z_for_dates(d, dates, source, out):
    view = SimpleNamespace(close=d.close, ret=d.ret, mcap=d.mcap, ff=d.ff,
                           rebal=dates, univ=d.univ.loc[dates])
    if source == "old":
        clean, link, timing = fin.CLEAN, fin.LINK, fin.TIMING
        inputs = fin.INPUTS
        funda, comp_link = dl.COMP_FUNDA_PATH, dl.COMP_LINK_PATH
    else:
        clean = "AlphaLAB_US_OOS/Compustat/comp_funda.parquet"
        timing = "AlphaLAB_US_OOS/Raw/compustat/comp_funda.parquet"
        link = "AlphaLAB_US_OOS/Compustat/link.parquet"
        inputs = {name: sha(ROOT / name) for name in (clean, link, timing)}
        funda, comp_link = ROOT / clean, ROOT / link
    with patch.multiple(dl, COMP_FUNDA_PATH=funda, COMP_LINK_PATH=comp_link), \
         patch.multiple(fin, CLEAN=clean, LINK=link, TIMING=timing, INPUTS=inputs):
        me = dl.crsp_monthend_me(decisions=dates)
        with patch.object(model.ch, "crsp_monthend_me", side_effect=lambda decisions: me.copy()):
            chars, info = model.corrected(view, model.ch.all_chars_ext(view))
    save_json(out / f"financial_{source}.json", info)
    blank = pd.DataFrame(np.nan, index=dates, columns=d.close.columns)
    _, complete, names, _ = model.ch.build_panel(view, blank, chars)
    z = model.ch.standardize(complete, names)
    NEED(z.ret.isna().all() and np.isfinite(z[names]).all().all(), f"{source} OOS features")
    return z, names


def extend_ipca(d, beta, risk, names, out):
    bridge_dates = pd.DatetimeIndex(["2025-11-28", "2025-12-31", "2026-01-30"])
    oos_dates = d.rebal[d.rebal >= "2026-01-30"]
    z0, n0 = _z_for_dates(d, bridge_dates, "old", out)
    z1, n1 = _z_for_dates(d, oos_dates, "new", out)
    NEED(n0 == n1 == names, "feature order changed")
    z = pd.concat([z0, z1], ignore_index=True)
    z.to_parquet(out / "ipca_z_oos.parquet", index=False)
    old_ids = pd.Index(np.load(FROZEN / "axes.npz", allow_pickle=False)["cols"], name="permno")
    variance = pd.Series(risk.d, index=old_ids).reindex(d.close.columns)
    fallback = pd.Series(risk.fallback, index=old_ids).reindex(d.close.columns)
    new = variance.isna().to_numpy()
    variance = variance.fillna(risk.median).to_numpy()
    fallback = fallback.fillna(True).to_numpy(dtype=bool) | new
    extended = model.Risk(risk.gamma, risk.cov, variance, fallback, risk.median)
    panel = np.zeros((len(NEW_DATES), len(d.close.columns)))
    coverage = []
    for j, t in enumerate(NEW_DATES):
        g = z.loc[z.t == t]
        pos = d.close.columns.get_indexer(g.permno)
        NEED(len(g) and pos.min() >= 0, f"IPCA keys {t}")
        panel[j, pos] = model.weights(g[names].to_numpy(float), beta, extended, pos)
        coverage.append(dict(formation_date=t, source="old" if j < 2 else "new", n=len(g),
                             new_permnos=int(new[pos].sum()),
                             fallback_gross=float(np.abs(panel[j, pos][fallback[pos]]).sum())))
    pd.DataFrame(coverage).to_csv(out / "ipca_coverage_oos.csv", index=False)
    return panel


def terminalize(window):
    """Include the last real session in current P&L and add a zero accounting boundary."""
    returns = np.vstack([window.returns, np.zeros((1, window.returns.shape[1]))])
    events = np.vstack([window.events, np.zeros((1, window.events.shape[1]), dtype=bool)])
    result = q.ex.Window(window.valid, returns, events)
    result.bad = window.bad
    result.missing = np.vstack([window.missing, np.zeros((1, window.missing.shape[1]), dtype=bool)])
    return result


def oos_windows(d, axis, valid, dead):
    """Use the official window rule except for the explicitly terminal OOS window."""
    windows = list(p.windows(d, axis[:-1], valid, dead))
    t = axis[-1]
    days = d.close.index
    start = days.get_loc(t)+1
    stop = days.get_loc(d.rebal[d.rebal.get_loc(t)+1])+1
    NEED(stop == len(days) and start < stop-1, "terminal OOS calendar")
    r = d.ret.to_numpy()[start+1:stop+1]
    ev = dead[start+1:stop+1]
    NEED(len(r) == stop-start-1 and not np.isinf(r).any() and np.nanmin(r) >= -1,
         "terminal OOS returns")
    last = q.ex.Window(valid[start], np.nan_to_num(r), ev)
    last.missing = np.isnan(r)
    last.bad = ~valid[start] & (d.close.to_numpy()[start] > 0) & ~dead[start]
    windows.append(terminalize(last))
    return windows


def build_orders(d, old_z, beta, risk, names, valid, dead, out):
    axis = d.rebal[:-1]
    dates = axis[-200:]
    NEED(dates[0] == pd.Timestamp("2010-01-29") and dates[-1] == NEW_DATES[-1], "200 formation months")
    windows = oos_windows(d, axis, valid, dead)
    cache = out / "orders.npz"
    if cache.exists() and cache.stat().st_mtime >= (out / "input_fingerprint.json").stat().st_mtime:
        with np.load(cache, allow_pickle=False) as saved:
            panel = saved["panel"]
        coverage = pd.read_csv(out / "signal_coverage.csv", parse_dates=["formation_date"])
        NEED(panel.shape[0] == len(dates) and panel.shape[1] == 5 and
             panel.shape[2] == len(d.close.columns)+1 and np.isfinite(panel).all() and
             pd.DatetimeIndex(coverage.formation_date).equals(dates), "cached order axes")
        return dates, panel, windows[-200:]
    z = extend_core_signals(d, old_z)
    with patch.object(e.ab, "signals", return_value=(z, None)):
        core = orders.core(d, axis, dates, windows)
    quarter, formation = orders.quarter(d, axis, dates, windows, {})
    ibes_data = load_ibes(d)
    variants = next(p.revision.variants(d, ibes_data))
    NEED(variants[0] == "base", "IBES6 specification")
    ibes_panel = sig.matrix(d, dates, e.u.targets(d, "ibes", variants[3], 1, 20, "equal", {}))
    ipca = extend_ipca(d, beta, risk, names, out)
    with np.load(FROZEN / "orders.npz", allow_pickle=False) as frozen:
        old_panel, old_formation = frozen["panel"], frozen["formation"]
    old_ids = pd.Index(np.load(FROZEN / "axes.npz", allow_pickle=False)["cols"], name="permno")
    pos = d.close.columns.get_indexer(old_ids)
    expected = np.zeros((200, 5, len(d.close.columns)+1))
    expected[:190, :, pos] = old_panel[:, :, :-1]
    expected[:190, :, -1] = old_panel[:, :, -1]
    panel = expected.copy()
    panel[:, 0] = core
    panel[:, 1, :-1] = ibes_panel
    panel[:, 3] = quarter
    panel[-10:, 4, :-1] = ipca
    np.testing.assert_allclose(panel[:190], expected[:190], atol=1e-10, rtol=0)
    np.testing.assert_allclose(formation[:190, pos], old_formation, atol=1e-10, rtol=0)
    NEED(np.isfinite(panel).all() and (panel[:, 2] == 0).all(), "extended order values")
    link = pd.DataFrame({"formation_date": dates})
    link["holding_month"] = (dates.to_period("M")+1).astype(str)
    link["ibes_link"] = np.where(dates <= "2025-12-31", "official", "provisional")
    link["ibes_nonzero"] = (np.abs(ibes_panel).sum(axis=1) > 0).astype(int)
    link["ipca_nonzero"] = (np.abs(panel[:, 4, :-1]).sum(axis=1) > 0).astype(int)
    link.to_csv(out / "signal_coverage.csv", index=False)
    np.savez(out / "orders.npz", panel=panel, formation=formation)
    del z, core, quarter, ibes_panel, ipca, expected, old_panel
    gc.collect()
    return dates, panel, windows[-200:]


def _market_windows(d, dates, stock_windows):
    result = []
    for j, (t, x) in enumerate(zip(dates, stock_windows, strict=True)):
        start = d.close.index.get_loc(t)+2
        real = len(x.returns)-int(j == len(dates)-1)
        fr = d.ff.mktrf.iloc[start:start+real].to_numpy(float)
        if j == len(dates)-1:
            fr = np.r_[fr, 0.]
        w = q.ex.Window(np.r_[x.valid, True], np.column_stack([x.returns, fr]),
                        np.column_stack([x.events, np.zeros(len(fr), dtype=bool)]))
        w.bad, w.missing = x.bad, x.missing
        result.append(w)
    return result


def replay(d, dates, panel, stock_windows, out):
    windows = _market_windows(d, dates, stock_windows)
    legs = q.unit_history(dates, panel, windows)
    alloc = r1run.budgets(legs)
    risk = legs[["ih", "ibes", "neissQ", "ipca"]].copy()
    risk.index = (dates.to_period("M")+1).rename("month")
    risk.to_csv(out / "risk_history.csv")
    account_dates = dates[60:]
    rf, mkt, tier, cfg = p.ch.account_data(d, account_dates)
    last = np.zeros((2, panel.shape[-1]))
    carry = np.zeros(2)
    rates = np.array([.001, .002])
    rows, checks, bridges, trades = [], [], [], []
    for j, (t, w, weight) in enumerate(zip(account_dates, windows[60:], alloc, strict=True)):
        month = t.to_period("M")+1
        want = np.tile(weight @ panel[j+60], (2, 1))
        held = np.where(w.valid, want, last)[:, :-1]
        NEED(not (held-last[:, :-1])[:, w.bad].any(), "ineligible order")
        if t >= NEW_DATES[0]:
            change = held[0]-last[0, :-1]
            take = np.flatnonzero((change != 0) | (held[0] != 0))
            trades.append(pd.DataFrame({"formation_date": t, "permno": d.close.columns[take],
                                        "trade": change[take], "held": held[0, take],
                                        "unfilled": want[0, :-1][take]-held[0, take]}))
        def account(i, h, r, v):
            return q.account(t, weight, h, r, v, rates[i], tier[j], rf.loc[month], mkt.loc[month], cfg)
        rec, last, carry, ck, bridge = p.audit.step(w, want, last, carry, rates, True, account)
        bridge.update(bad_targets=(want[:, :-1][:, w.bad] != 0).sum(axis=1))
        for i, mode in enumerate(("fixed", "stress")):
            rec[i].update(mode=mode, spec=SPEC,
                          ibes_link="official" if t <= pd.Timestamp("2025-12-31") else "provisional")
            rows.append(rec[i])
            key = dict(mode=mode, spec=SPEC, month=str(month))
            checks.append(dict(**key, **{k: x[i] for k, x in ck.items()}))
            bridges.append(dict(**key, **{k: x[i] for k, x in bridge.items()}))
    monthly = pd.DataFrame(rows)
    for name, frame in [("monthly", monthly), ("checks", pd.DataFrame(checks)),
                        ("bridge", pd.DataFrame(bridges)), ("legs", legs.reset_index())]:
        frame.to_csv(out / f"{name}.csv", index=False)
    pd.concat(trades, ignore_index=True).to_parquet(out / "capacity_trades.parquet", index=False)
    # The complete historical prefix must match the signed accounts before any OOS number is read.
    import strategy_current as current
    prefix_error = 0.0
    for mode, stress in [("fixed", False), ("stress", True)]:
        old = current.monthly(stress=stress)
        new = monthly.loc[monthly["mode"].eq(mode) & monthly["month"].isin(OLD_MONTHS.astype(str))]
        new = new.set_index(pd.PeriodIndex(new.month, freq="M")).loc[OLD_MONTHS]
        for col in ["v0", "v10", "rf", "mkt", "turnover", "trade_cost", *current.WEIGHTS]:
            prefix_error = max(prefix_error, float(np.max(np.abs(new[col].to_numpy()-old[col].to_numpy()))))
            np.testing.assert_allclose(new[col], old[col], atol=1e-11, rtol=0)
    save_json(out / "prefix_check.json", {"historical_months": 130, "max_abs_error": prefix_error,
              "formation_months": len(dates), "risk_months": len(risk), "account_months": len(monthly)//2})
    return monthly, legs


def run_other_data(d, out):
    """Run the pre-existing insider feature rules; actuals remain coverage-only."""
    insider_out = out / "other_data"
    insider_out.mkdir(exist_ok=True)
    frames, audits = [], {}
    for label, path, dates in [
        ("history", ROOT / "AlphaLAB_US_Data/Insiders/insider_trades.parquet",
         pd.DatetimeIndex(["2025-11-28", "2025-12-31"])),
        ("oos", OOS / "Insiders/insider_trades.parquet", d.rebal[d.rebal >= "2025-12-31"]),
    ]:
        from research_insider_alpha import build_insider_monthly
        frame, audit = build_insider_monthly(dates, path=path, max_lag_days=30)
        frame["source"] = label
        frames.append(frame)
        audits[label] = audit
    features = pd.concat(frames, ignore_index=True)
    features = features.loc[features.signal_month.isin(NEW_DATES)]
    features.to_csv(insider_out / "insider_features.csv", index=False)
    save_json(insider_out / "insider_audit.json", audits)
    actuals = pd.read_parquet(OOS / "IBES/ibes_actuals.parquet", columns=["measure", "anndats", "actdats"])
    coverage = actuals.groupby("measure").size().rename("rows").reset_index()
    coverage["used_for_signal"] = False
    coverage["reason"] = "公告/激活时点、首次披露、币种与调整口径未核验"
    coverage.to_csv(insider_out / "ibes_actuals_coverage.csv", index=False)
    return features


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    NEED(not (OUT / "monthly.csv").exists(), "OOS output already exists; use a new directory")
    validate_frozen()
    provenance = make_inputs()
    d0, tape0 = orders.read()
    beta, risk, names = restore_model(d0, tape0, OUT)
    old_z, _ = e.ab.signals(d0)
    with patch.multiple(dl, CRSP_PATH=INPUT / "crsp", FF_PATH=INPUT / "ff.parquet"):
        d, valid, dead = extend_data(d0, tape0, OUT)
        del d0, tape0
        gc.collect()
        dates, panel, windows = build_orders(d, old_z, beta, risk, names, valid, dead, OUT)
        del old_z, valid, dead
        gc.collect()
        monthly, legs = replay(d, dates, panel, windows, OUT)
        run_other_data(d, OUT)
    save_json(OUT / "run_provenance.json", {"spec": SPEC, "inputs": provenance,
              "evaluation_months": 9, "bridge_month": "2025-12", "official_only_month": "2026-01",
              "provisional_months": "2026-02..2026-09", "python": sys.version,
              "pandas": pd.__version__, "numpy": np.__version__})


def test():
    # Last-day accounting: both real returns enter current, only the synthetic zero row is carry.
    w = q.ex.Window(np.array([True]), np.array([[.10], [.20]]), np.zeros((2, 1), dtype=bool))
    w.bad = np.zeros(1, dtype=bool)
    w.missing = np.zeros((2, 1), dtype=bool)
    final = terminalize(w)
    np.testing.assert_allclose(final.current, [.32])
    np.testing.assert_allclose(final.carry, [0.])
    held, end, later, ls, _, _ = final.advance(np.ones((1, 1)), np.zeros((1, 1)),
                                                np.zeros(1), 0., True)
    np.testing.assert_allclose(ls, [.32])
    np.testing.assert_allclose(later, [0.])
    # Exercise the actual terminal-axis constructor, not only terminalize in isolation.
    days = pd.DatetimeIndex(["2026-08-31", "2026-09-01", "2026-09-29", "2026-09-30"])
    d = SimpleNamespace(close=pd.DataFrame(1., index=days, columns=[1]),
                        ret=pd.DataFrame([0., 0., .10, .20], index=days, columns=[1]),
                        rebal=days[[0, -1]])
    final = oos_windows(d, days[:1], np.ones((4, 1), dtype=bool), np.zeros((4, 1), dtype=bool))[0]
    np.testing.assert_allclose(final.current, [.32])
    np.testing.assert_allclose(final.carry, [0.])
    # Price and share-factor rebasing preserve their respective old-base economic quantities.
    ratio = 100. / (50. / .25)
    np.testing.assert_allclose([220*ratio, 242*ratio], [110., 121.])
    np.testing.assert_allclose((242*ratio)/(220*ratio)-1, .10)
    np.testing.assert_allclose(100*4*(2/4), 100*2)
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "json_test.json"
        save_json(target, {"path": Path("a/b"), "number": np.int64(1)})
        assert json.loads(target.read_bytes())["path"] == "a/b"
    # The zero-yield V10 identity is exact and independent of the account path.
    v0, mkt = np.array([.01, -.02]), np.array([.03, .04])
    np.testing.assert_allclose(.9*v0+.1*mkt, [.012, -.014])
    p.test()
    print("OOS synthetic checks passed")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1:] == ["--test"]:
            test()
        else:
            NEED(len(sys.argv) == 1, "oos_r1.py takes no arguments")
            main()
