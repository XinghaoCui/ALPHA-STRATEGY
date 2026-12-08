"""Isolated frozen five-leg replay and observation-only ledger capture."""
import argparse
import difflib
import hashlib
import inspect
import json
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(r"C:\Users\Han\Projects\ALPHA-STRATEGY")
BASE = ROOT / "results/independent_ipca_alpha"
OLD = ROOT / "results/fiveleg_improvement_20261201"
RUNS = ROOT / "results/portfolio_ipca_alpha/phase6_2_replay_20261208"
PH61 = BASE / "phase6_1_local_evidence_recovery_20261208/run_001"
START = pd.Timestamp("2014-12-31")
LEGS = ("core", "small", "wq40Q", "neissQ", "ipca")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(hashes):
    for path, digest in hashes.items():
        if sha(path) != digest:
            raise RuntimeError(f"Protected input changed: {path}")


class Capture:
    def __init__(self, out):
        self.out = out
        self.leg = None
        self.writers = {}

    def emit(self, name, frame):
        if frame.empty:
            return
        t = pa.Table.from_pandas(frame, preserve_index=False)
        if name not in self.writers:
            self.writers[name] = pq.ParquetWriter(self.out / f"{name}.parquet", t.schema)
        self.writers[name].write_table(t.cast(self.writers[name].schema))

    def trade(self, left, t, date, clock, target, desired, previous, px, nav):
        if self.leg is None or left < START:
            return
        keys = target.index.union(previous.index)
        x = pd.DataFrame({"permno": keys.to_numpy(dtype="int64"),
                          "signal_formation_date": t, "book_formation_date": left,
                          "execution_date": date, "clock": clock, "leg": self.leg,
                          "target_leg_weight": target.reindex(keys, fill_value=0).to_numpy(dtype=float),
                          "before_dollars": previous.reindex(keys, fill_value=0).to_numpy(dtype=float),
                          "after_dollars": desired.reindex(keys, fill_value=0).to_numpy(dtype=float),
                          "adjusted_execution_price": px.reindex(keys).to_numpy(dtype=float),
                          "leg_nav_before_trade": float(nav)})
        x["traded_dollars"] = x.after_dollars - x.before_dollars
        x["adjusted_simulated_quantity"] = x.after_dollars / x.adjusted_execution_price.where(
            x.adjusted_execution_price.gt(0))
        self.emit("04_executed_positions", x)

    def mark(self, left, start_date, end_date, clock, positions, intraday, total_return, close, source):
        if self.leg is None or left < START:
            return
        keys = positions.index
        x = pd.DataFrame({"permno": keys.to_numpy(dtype="int64"), "book_formation_date": left,
                          "session_start": start_date, "session_end": end_date, "clock": clock, "leg": self.leg,
                          "opening_dollars": positions.to_numpy(dtype=float),
                          "close_mark_dollars": (positions * intraday).to_numpy(dtype=float),
                          "end_mark_dollars": (positions * (1+total_return)).to_numpy(dtype=float),
                          "adjusted_close_price": close.reindex(keys).to_numpy(dtype=float),
                          "source_return_missing": source.reindex(keys).isna().to_numpy()})
        self.emit("marked_positions_component_books", x)

    def close(self):
        for writer in self.writers.values():
            writer.close()
        self.writers.clear()


def edit_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Frozen capture anchor changed: {old}")
    return text.replace(old, new, 1)


def instrument(out, capture):
    actual = ROOT / "holdings_ledger.py"
    before = actual.read_text(encoding="utf-8")
    after = edit_once(before, "                desired = target * nav",
        "                desired = target * nav\n"
        "                _capture.trade(left, t, days[i+1], clock, "
        "target_before_filter, desired, positions, execution_prices.iloc[i+1], nav)")
    after = edit_once(after, "                if execution_prices is not None and len(target):",
        "                target_before_filter = target.copy()\n"
        "                if execution_prices is not None and len(target):")
    after = edit_once(after, "            nav += float(positions @ ret)",
        "            _capture.mark(left, days[i+1], days[min(i+2,len(days)-1)], clock, positions, enter, "
        "ret, c0, tr if has_next else pd.Series(dtype=float))\n"
        "            nav += float(positions @ ret)")
    edited = out / "holdings_ledger_capture.py"
    edited.write_text(after, encoding="utf-8")
    (out / "holdings_capture.diff").write_text("".join(difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True), str(actual), edited.name)), encoding="utf-8")
    module = types.ModuleType("phase62_capture_ledger")
    module.__dict__.update(_capture=capture)
    sys.modules[module.__name__] = module
    exec(compile(after, str(edited), "exec"), module.__dict__)
    return module.target_book


def main(probe):
    assert Path.cwd().resolve() == ROOT and sys.dont_write_bytecode
    assert Path(sys.prefix).resolve() == ROOT / ".venv_ipca"
    summary = load(PH61 / "evidence_machine_summary.json")
    hashes = summary["frozen"] | summary["candidate_hashes"]
    for name, digest in load(PH61 / "REPRODUCIBILITY_MANIFEST.json")["outputs_sha256"].items():
        hashes[str(PH61 / name)] = digest
    for name in ("holdings_ledger.py", "exp_combo_methods.py", "data_loader.py",
                 "results/fiveleg_improvement_20261201/p03_capital_ledger.py",
                 "results/fiveleg_improvement_20261201/p01_baseline.py"):
        hashes.setdefault(str(ROOT / name), sha(ROOT / name))
    verify(hashes)
    original_ff = Path(summary["ff_original_path"])
    crsp = original_ff.with_name("crsp_clean_daily.parquet")
    assert str(crsp) in hashes and (ROOT / "Data").resolve() == original_ff.parents[2]
    RUNS.mkdir(parents=True, exist_ok=True)
    for i in range(1, 1000):
        out = RUNS / f"run_{i:03}"
        try:
            out.mkdir()
            break
        except FileExistsError:
            continue
    save(out / "protected_inputs.json", hashes)
    save(out / "replay_input.json", {"historical_crsp_status": "UNVERIFIED", "crsp": str(crsp),
                                    "ff": str(original_ff), "python": sys.executable, "probe": probe})
    print(out, flush=True)
    sys.path[:0] = [str(ROOT), str(OLD)]
    import data_loader
    import exp_combo_methods as combo
    import p03_capital_ledger as p03
    data_loader.CRSP_PATH, data_loader.FF_PATH = crsp, original_ff
    fields = ["permno", "date", "adjclose", "tot_ret", "mvel1", "exchcd", "vol", "prc",
              "adjopen", "adjhigh", "adjlow", "high", "shrout", "cfacshr", "turnover"]
    assert set(fields) <= set(pq.ParquetFile(crsp).schema_arrow.names)
    sample = data_loader.load_crsp(columns=fields, start="2015-01-30", end="2015-02-03",
                                   permnos=[14593, 10107, 12490, 12060])
    assert not sample.empty and not sample.duplicated(["date","permno"]).any()
    save(out / "functional_probe.json", {"rows": len(sample), "columns": fields, "passed": True})
    if probe:
        verify(hashes)
        return
    capture = Capture(out)
    instrumented = instrument(out, capture)
    line_tags = {"ipca_book =": "ipca", '"wq40Q":': "wq40Q", '"neissQ":': "neissQ",
                 "raw_core =": "core", "small_cache[small_key] =": "small"}
    lines = (ROOT / "exp_combo_methods.py").read_text(encoding="utf-8").splitlines()
    original_sleeve = combo._target_sleeve

    def tagged(*args, **kwargs):
        line = lines[inspect.currentframe().f_back.f_lineno - 1]
        capture.leg = next((tag for label, tag in line_tags.items() if label in line), None)
        try:
            return original_sleeve(*args, **kwargs)
        finally:
            capture.leg = None

    combo.target_book, combo._target_sleeve = instrumented, tagged
    scale = combo.scaled_core

    def recorded_scale(book, leverage, beta, market, market_carry):
        pd.concat({"leverage": leverage, "beta": beta, "market": market,
                   "market_carry": market_carry}, axis=1).to_csv(out / "core_scaling_and_hedge.csv")
        return scale(book, leverage, beta, market, market_carry)

    combo.scaled_core = recorded_scale
    try:
        legs, _, books = combo.build_legs(books=True)
    finally:
        capture.close()
    print("Frozen component books computed", flush=True)
    l5 = legs[list(LEGS)].loc[p03.LEG_START:].dropna()
    l5.to_csv(out / "replayed_leg_returns.csv")
    weights = combo.rolling_alloc(l5, "iv", warmup=p03.WARMUP, reest=p03.REEST)
    reference = pd.read_csv(OLD / "p03_pb/p03_ledger_monthly.csv", parse_dates=["formation_date"]).set_index("formation_date")
    cfg = p03.CapitalConfig(**load(OLD / "p03_pb/p03_config.json")["capital_config"])
    exposures = p03.exposure_from_books(books, weights, cost=p03.COST)
    result, _ = p03.build_ledger(exposures, p03.p01.rf_monthly(p03.p01.load_rf_daily(original_ff)), cfg)
    result = result.reindex(reference.index)
    result.to_csv(out / "monthly_replayed_capital.csv")
    weights.reindex(reference.index).to_csv(out / "replayed_capital_weights.csv")
    ref_weights = pd.read_csv(ROOT / "results/ipca_portfolio_evaluation/frozen_mapping_20261208/p03_pb_sleeve_weights.csv",
                              parse_dates=["formation_date"]).set_index("formation_date")
    p01 = pd.read_csv(OLD / "reconciliation.csv", parse_dates=["date"])
    p04 = pd.read_csv(OLD / "long_short_attr.csv", parse_dates=["date"])
    aggregate = combo.apply_books(books, weights, cost=p03.COST, details=True).reindex(reference.index)
    tol = load(OLD / "p03_pb/p03_config.json")["reconciliation_checks"]["tolerance"]
    records = []

    def compare(source, metric, a, b, leg="portfolio"):
        frame = pd.concat([a.rename("expected"), b.reindex(a.index).rename("reconstructed")], axis=1)
        frame["difference"] = frame.reconstructed-frame.expected
        frame["pass"] = frame.difference.abs().le(tol)
        records.append(frame.assign(source=source, metric=metric, affected_leg=leg,
                                    difference_source=np.where(frame["pass"], "within_frozen_tolerance", "UNRESOLVED"),
                                    accounting_explanation="Frozen calculation and same-month reference"))

    for leg in LEGS:
        ref = p01[(p01.level == "leg") & (p01.leg == leg)].set_index("date").reindex(reference.index)
        compare("P01", "natural_net", ref.natural_net, l5[leg], leg)
        for metric, accessor in (("gross","gross"),("carry","overnight_carry")):
            values = pd.Series({date:getattr(m,accessor) for date,m in books[leg].items()})
            compare("P01", metric, ref[metric], values, leg)
        compare("A2/P03", "allocation", ref_weights[leg], weights[leg], leg)
        a = p04[(p04.level == "leg") & (p04.leg == leg)].set_index("date").weighted_gross
        b = pd.Series({date:m.gross for date,m in books[leg].items()}) * weights[leg]
        compare("P04", "weighted_gross", a, b, leg)
    c = p01[p01.level == "combined"].set_index("date").reindex(reference.index)
    compare("P01", "combined_cost", c.combined_cost, aggregate.cost)
    for column in reference.select_dtypes(include="number"):
        compare("P03 PB", column, reference[column], result[column])
    recon = pd.concat(records).rename_axis("formation_date")
    recon.to_csv(out / "06_monthly_reconciliation.csv")
    status = dict(metrics=len(records), comparisons=len(recon), failed=int((~recon["pass"]).sum()),
                  max_abs={f"{k[0]}:{k[1]}": float(g.difference.abs().max()) for k,g in
                           recon.groupby(["source","metric"]) if g.difference.notna().any()},
                  tolerance=tol, rows=int(len(reference)))
    save(out / "monthly_replay_status.json", status)
    verify(hashes)
    print(status["failed"], "failed monthly comparisons", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    main(parser.parse_args().probe)
