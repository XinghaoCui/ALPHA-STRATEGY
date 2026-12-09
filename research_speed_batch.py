"""Run H7, H8, and H9 in one serial process with shared CRSP preparation.

The batch preserves each study's own signal construction, ledgers, and frozen
result gates. It shares only the frozen five-leg books, five-leg allocations,
and the 2010-2025 FactorData panel. Stage duration and sampled peak RSS are
written to one stable CSV for later speed comparisons.
"""
from __future__ import annotations

import argparse
import gc
import sys
import threading
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
FIVE = ROOT / "results" / "fiveleg_improvement_20261201"
MARKET = ROOT / "results" / "market_outperformance_20261127"
OUT = ROOT / "results" / "new_data_alpha_20261208"
TIMING_PATH = OUT / "research_speed_benchmark.csv"
FIVE_LEGS = ("core", "small", "wq40Q", "neissQ", "ipca")
BEGIN, END = pd.Timestamp("2015-01-01"), pd.Timestamp("2025-10-31")

sys.path[:0] = [str(FIVE), str(MARKET)]


def _rss_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        try:
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PMC()
            counters.cb = ctypes.sizeof(PMC)
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.windll.kernel32.GetCurrentProcess(),
                ctypes.byref(counters), counters.cb)
            return int(counters.WorkingSetSize) if ok else None
        except Exception:
            return None


class _PeakRSS:
    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.peak = _rss_bytes() or 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop.wait(self.interval):
            value = _rss_bytes()
            if value is not None:
                self.peak = max(self.peak, value)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        value = _rss_bytes()
        if value is not None:
            self.peak = max(self.peak, value)


def _run_stage(name: str, fn, records: list[dict]):
    start = time.perf_counter()
    with _PeakRSS() as memory:
        result = fn()
    records.append({"stage": name, "seconds": time.perf_counter() - start,
                    "peak_rss_gb_sampled": memory.peak / (1024 ** 3) if memory.peak else None,
                    "completed_at": pd.Timestamp.now().isoformat(timespec="seconds")})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(TIMING_PATH, index=False)
    print(f"[timing] {name}: {records[-1]['seconds']:.1f}s; "
          f"sampled peak RSS={records[-1]['peak_rss_gb_sampled']}", flush=True)
    return result


def _preflight() -> None:
    required = [
        OUT / "ibes_mechanism_monthly.csv",
        OUT / "insider_h6_counts.csv",
        OUT / "ibes_fiveleg_monthly.csv",
        OUT / "h7_target_counts.csv",
        OUT / "h8_replacement_monthly.csv",
        OUT / "h8_replacement_counts.csv",
        FIVE / "c1_monthly.csv",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen reference files: " + ", ".join(missing))
    import research_ibes_insider_h7 as h7
    import research_ibes_small_replacement_h8 as h8
    import research_insider_opportunistic_h9 as h9
    for module in (h7, h8, h9):
        if not callable(module.run):
            raise TypeError(f"{module.__name__}.run is unavailable")
    print("Preflight passed: reference outputs and H7/H8/H9 imports are available.")


def run_batch() -> None:
    _preflight()
    import b4_quality_core as b4
    import exp_combo_methods as ecm
    import p01_baseline as p01
    from factors import prepare
    import research_ibes_insider_h7 as h7
    import research_ibes_small_replacement_h8 as h8
    import research_insider_opportunistic_h9 as h9

    records: list[dict] = []
    start_all = time.perf_counter()
    print("[1/6] Build the common frozen five-leg books once (CRSP-heavy).", flush=True)
    legs, candidates, all_books = _run_stage(
        "build_fiveleg_books", lambda: ecm.build_legs(books=True), records)
    books = {leg: all_books[leg] for leg in FIVE_LEGS}
    del legs, candidates, all_books
    gc.collect()

    print("[2/6] Compute frozen allocation weights once.", flush=True)
    def make_weights():
        frame = b4.leg_natural_frame(books, FIVE_LEGS).loc[p01.LEG_START:].dropna()
        weights = ecm.rolling_alloc(frame, "iv", warmup=p01.WARMUP,
                                    reest=p01.REEST, vol_win=36)
        weights = weights.loc[(weights.index >= BEGIN) & (weights.index <= END)]
        if (tuple(weights.columns) != FIVE_LEGS or len(weights) != 130
                or weights.isna().any().any()):
            raise AssertionError("invalid common 130-month frozen allocation")
        del frame
        return weights
    w5 = _run_stage("build_frozen_weights", make_weights, records)
    gc.collect()

    print("[3/6] Prepare the candidate CRSP panel once.", flush=True)
    data = _run_stage("prepare_research_panel",
                      lambda: prepare(start="2010-01-01", end="2025-12-31", top_univ=3000),
                      records)
    if not data.rebal.is_monotonic_increasing or data.rebal.has_duplicates:
        raise AssertionError("shared CRSP rebalance dates are not unique and ordered")
    # Snapshot downstream regression controls before H7/H8 write new outputs.
    # The consumer scripts receive these frames explicitly, so they cannot read
    # a just-overwritten output as if it were an independent frozen reference.
    frozen_h7_counts = pd.read_csv(
        OUT / "h7_target_counts.csv", parse_dates=["formation_date"])
    frozen_ibes3_counts = pd.read_csv(
        OUT / "ibes_mechanism_monthly.csv", parse_dates=["formation_date"])
    frozen_ibes_counts = {
        3: frozen_ibes3_counts.loc[
            frozen_ibes3_counts.signal.eq("revision_breadth_3m")].copy(),
        6: frozen_h7_counts.loc[frozen_h7_counts.signal.eq("ibes6")].copy(),
    }
    for window, frozen_counts in frozen_ibes_counts.items():
        if (len(frozen_counts) != 190
                or frozen_counts.formation_date.duplicated().any()
                or not {"formation_date", "signal", "n_long", "n_short"}.issubset(
                    frozen_counts.columns)):
            raise AssertionError(f"invalid frozen IBES{window} count snapshot")
    frozen_h8_monthly = pd.read_csv(
        OUT / "h8_replacement_monthly.csv",
        parse_dates=["formation_date", "realized_month"])
    frozen_h8_counts = pd.read_csv(
        OUT / "h8_replacement_counts.csv", parse_dates=["formation_date"])
    shared = {"books": books, "w5": w5, "data": data,
              "frozen_ibes_counts": frozen_ibes_counts,
              "frozen_h8_monthly": frozen_h8_monthly,
              "frozen_h8_counts": frozen_h8_counts}

    print("[4/6] Run H7, then H8, then H9; each reuses the same shared inputs.", flush=True)
    _run_stage("H7_IBES_insider", lambda: h7.run(shared), records)
    _run_stage("H8_IBES_small_replacement", lambda: h8.run(shared), records)
    _run_stage("H9_insider_opportunistic", lambda: h9.run(shared), records)
    records.append({"stage": "batch_total", "seconds": time.perf_counter() - start_all,
                    "peak_rss_gb_sampled": max(
                        (r["peak_rss_gb_sampled"] or 0 for r in records), default=0) or None,
                    "completed_at": pd.Timestamp.now().isoformat(timespec="seconds")})
    pd.DataFrame(records).to_csv(TIMING_PATH, index=False)
    del shared, data, w5, books
    gc.collect()
    print(f"Batch complete. Timing report: {TIMING_PATH}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true",
                        help="check dependencies and imports without loading CRSP")
    args = parser.parse_args()
    if args.preflight:
        _preflight()
    else:
        run_batch()
