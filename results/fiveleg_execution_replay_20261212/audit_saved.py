"""Independent saved-output audit using only CSV, Python stdlib, and NumPy."""
from __future__ import annotations

import csv
import hashlib
import json
from math import isclose, prod, sqrt
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

HERE = Path(__file__).resolve().parent
DAILY_TYPES = {"daily_period_return", "prior_period_close", "new_formation_trade"}


def read(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    if value is None or value == "":
        return float("nan")
    if value is True or value == "True":
        return 1.0
    if value is False or value == "False":
        return 0.0
    return float(value)


def check(a, b, label, atol=5e-11):
    aa, bb = number(a), number(b)
    if np.isnan(aa) or np.isnan(bb):
        if not (np.isnan(aa) and np.isnan(bb)):
            raise ValueError(f"{label}: NaN mismatch ({a} vs {b})")
    elif not isclose(aa, bb, rel_tol=0.0, abs_tol=atol):
        raise ValueError(f"{label}: {a} != {b}")


def validate_manifest_arms(manifest, replay_arms):
    """Require a reviewed manifest to name each saved replay arm exactly once."""
    entries = manifest.get("arms")
    if not isinstance(entries, list):
        raise ValueError("Run manifest has no arm list")
    names = [item.get("name") if isinstance(item, dict) else None for item in entries]
    if (len(names) != 9 or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Run manifest must contain nine uniquely named execution arms")
    if set(names) != set(replay_arms):
        raise ValueError("Run manifest arm names differ from saved daily replay arms")
    if manifest.get("review_completed_before_run") is not True:
        raise ValueError("Run manifest does not confirm review before replay")
    fingerprints = manifest.get("code_sha256", {})
    for name in ("run_replay.py", "rolling_execution.py"):
        expected = fingerprints.get(name)
        if not isinstance(expected, str) or not expected:
            raise ValueError(f"Run manifest has no code fingerprint for {name}")
        actual = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Current source fingerprint differs for {name}")


def delisting_event_digest(keys):
    normalized = []
    for date, permno in keys:
        value = number(permno)
        if not np.isfinite(value) or value != np.floor(value):
            raise ValueError(f"Invalid PERMNO in delisting event key: {permno}")
        normalized.append((str(date)[:10], int(value)))
    payload = json.dumps(sorted(normalized), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_delisting_records(manifest, replay_arms, daily_rows, fills):
    """Reconcile per-security cash settlements to saved daily diagnostics."""
    expected_events = int(manifest.get("delisting_event_count", -1))
    if expected_events < 0:
        raise ValueError("Run manifest has no valid delisting event count")
    records = [x for x in fills if x["session"] == "delisting_cash_settlement"]
    keys = [(x["arm"], x["date"], x["permno"]) for x in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate per-security delisting settlement record")
    expected_digest = manifest.get("delisting_event_sha256")
    if not isinstance(expected_digest, str) or not expected_digest:
        raise ValueError("Run manifest has no delisting event key fingerprint")
    by_arm_date = {}
    for row in records:
        key = (row["arm"], row["date"])
        group = by_arm_date.setdefault(key, {"notional": 0.0, "held": 0, "events": 0})
        value = number(row["pre_settlement_net_value"])
        nav = number(row["nav_at_settlement"])
        notional = number(row["settlement_notional"])
        if not np.isfinite([value, nav, notional]).all() or nav <= 0 or notional < 0:
            raise ValueError(f"Invalid delisting settlement values for {key}")
        check(abs(value) / nav, notional, f"delisting amount {key}")
        check(row["filled_base"], 0.0, f"delisting fill amount {key}")
        check(row["fee_base"], 0.0, f"delisting fee {key}")
        check(row["fill_count"], 0.0, f"delisting fill count {key}")
        check(row["same_close_fill_count"], 0.0, f"same-close delisting fills {key}")
        check(row["same_close_fee_base"], 0.0, f"same-close delisting fee {key}")
        held = int(number(row["held_count"]))
        check(held, int(abs(value) > 1e-12), f"delisting held flag {key}")
        group["notional"] += notional
        group["held"] += held
        group["events"] += 1
    for arm in replay_arms:
        arm_records = [x for x in records if x["arm"] == arm]
        if len(arm_records) != expected_events:
            raise ValueError(f"{arm}: {len(arm_records)} delisting events != {expected_events}")
        digest = delisting_event_digest((x["date"], x["permno"]) for x in arm_records)
        if digest != expected_digest:
            raise ValueError(f"{arm}: delisting date/PERMNO keys differ from frozen manifest")
    daily_map = {(x["arm"], x["date"]): x for x in daily_rows}
    for key, values in by_arm_date.items():
        diag = daily_map.get(key)
        if diag is None:
            raise ValueError(f"No daily diagnostic for delisting settlement {key}")
        check(values["notional"], diag["delisted_settlement_notional"],
              f"daily delisting notional {key}")
        check(values["held"], diag["delisted_held_count"], f"daily delisting count {key}")
    for row in daily_rows:
        key = (row["arm"], row["date"])
        if key not in by_arm_date and (number(row["delisted_held_count"]) != 0 or
                                       number(row["delisted_settlement_notional"]) != 0):
            raise ValueError(f"Daily delisting totals have no security detail for {key}")
    return len(records)


def period(text):
    return str(text)[:7]


def annual_sharpe(values):
    a = np.asarray(values, dtype=float)
    sd = float(a.std(ddof=1))
    return sqrt(12.0) * float(a.mean()) / sd if sd > 0 else float("nan")


def stats(rows):
    r = np.asarray([number(x["total_net"]) for x in rows], dtype=float)
    rf = np.asarray([number(x["rf"]) for x in rows], dtype=float)
    excess = r - rf
    n = len(r)
    if n < 2 or not np.isfinite(np.r_[r, rf]).all() or np.any(1.0 + r <= 0):
        raise ValueError("Invalid monthly series in saved output")
    nav = np.r_[1.0, np.cumprod(1.0 + r)]
    drawdown = nav / np.maximum.accumulate(nav) - 1.0
    borrow = [number(x.get("borrow_fee")) for x in rows]
    borrow = [x for x in borrow if np.isfinite(x)]
    filled = [number(x.get("filled_notional")) for x in rows]
    filled = [x for x in filled if np.isfinite(x)]
    superseded = [number(x.get("superseded_notional")) for x in rows]
    superseded = [x for x in superseded if np.isfinite(x)]
    waits = [number(x.get("residual_wait_sessions")) for x in rows]
    waits = [x for x in waits if np.isfinite(x)]
    return {
        "n_months": n,
        "sharpe_rf_excess": annual_sharpe(excess),
        "net_cagr": prod(1.0 + float(x) for x in r) ** (12.0 / n) - 1.0,
        "rf_cagr": prod(1.0 + float(x) for x in rf) ** (12.0 / n) - 1.0,
        "cagr_minus_rf_pp": (prod(1.0 + float(x) for x in r) ** (12.0 / n)
                              - prod(1.0 + float(x) for x in rf) ** (12.0 / n)),
        "excess_arith_ann": 12.0 * fmean(excess),
        "net_vol_ann": stdev(r) * sqrt(12.0),
        "mdd": float(drawdown.min()),
        "avg_trade_cost": fmean(number(x.get("trade_cost", 0.0) or 0.0) for x in rows),
        "avg_turnover": fmean(number(x.get("turnover", 0.0) or 0.0) for x in rows),
        "sum_borrow_fee": sum(borrow) if borrow else float("nan"),
        "avg_borrow_fee": fmean(borrow) if borrow else float("nan"),
        "sum_ls_net": sum(number(x["ls_net"]) for x in rows
                           if x.get("ls_net") not in (None, "")) if any(x.get("ls_net") not in (None, "") for x in rows) else float("nan"),
        "sum_cash_interest": sum(number(x["cash_interest"]) for x in rows
                                  if x.get("cash_interest") not in (None, "")) if any(x.get("cash_interest") not in (None, "") for x in rows) else float("nan"),
        "sum_proceeds_interest": sum(number(x["proceeds_interest"]) for x in rows
                                      if x.get("proceeds_interest") not in (None, "")) if any(x.get("proceeds_interest") not in (None, "") for x in rows) else float("nan"),
        "sum_short_margin_interest": sum(number(x["short_margin_interest"]) for x in rows
                                          if x.get("short_margin_interest") not in (None, "")) if any(x.get("short_margin_interest") not in (None, "") for x in rows) else float("nan"),
        "sum_futures_margin_interest": sum(number(x["futures_margin_interest"]) for x in rows
                                            if x.get("futures_margin_interest") not in (None, "")) if any(x.get("futures_margin_interest") not in (None, "") for x in rows) else float("nan"),
        "sum_financing_cost": sum(number(x["financing_cost"]) for x in rows
                                   if x.get("financing_cost") not in (None, "")) if any(x.get("financing_cost") not in (None, "") for x in rows) else float("nan"),
        "sum_violation_spread_cost": sum(number(x["violation_spread_cost"]) for x in rows
                                          if x.get("violation_spread_cost") not in (None, "")) if any(x.get("violation_spread_cost") not in (None, "") for x in rows) else float("nan"),
        "sum_unborrowable_cost": sum(number(x["unborrowable_cost"]) for x in rows
                                      if x.get("unborrowable_cost") not in (None, "")) if any(x.get("unborrowable_cost") not in (None, "") for x in rows) else float("nan"),
        "sum_futures_basis_roll_cost": sum(number(x["futures_basis_roll_cost"]) for x in rows
                                            if x.get("futures_basis_roll_cost") not in (None, "")) if any(x.get("futures_basis_roll_cost") not in (None, "") for x in rows) else float("nan"),
        "margin_violations": sum(int(number(x.get("margin_violation", 0) or 0)) for x in rows),
        "max_ledger_identity_resid": max((abs(number(x["resid_identity"])) for x in rows
                                           if x.get("resid_identity") not in (None, "")), default=float("nan")),
        "max_ledger_equity_resid": max((abs(number(x["resid_equity"])) for x in rows
                                         if x.get("resid_equity") not in (None, "")), default=float("nan")),
        "total_filled_notional": sum(filled) if filled else float("nan"),
        "mean_superseded_notional": fmean(superseded) if superseded else float("nan"),
        "total_residual_wait_sessions": sum(int(x) for x in waits) if waits else float("nan"),
    }


def bootstrap(a, b):
    x = np.asarray([number(r["total_net"]) for r in a], dtype=float)
    y = np.asarray([number(r["total_net"]) for r in b], dtype=float)
    rf = np.asarray([number(r["rf"]) for r in a], dtype=float)
    n = len(x)
    rng = np.random.default_rng(20261212)
    block, reps = 12, 2000
    nb = (n + block - 1) // block
    ds, dc = np.empty(reps), np.empty(reps)
    for j in range(reps):
        starts = rng.integers(0, n, size=nb)
        idx = ((starts[:, None] + np.arange(block)[None, :]) % n).reshape(-1)[:n]
        xa, ya = x[idx] - rf[idx], y[idx] - rf[idx]
        ds[j] = annual_sharpe(xa) - annual_sharpe(ya)
        dc[j] = (1.0 + x[idx]).prod() ** (12.0 / n) - (1.0 + y[idx]).prod() ** (12.0 / n)
    return {"d_sharpe": annual_sharpe(x-rf) - annual_sharpe(y-rf),
            "d_sharpe_ci_lo": float(np.quantile(ds, .025)),
            "d_sharpe_ci_hi": float(np.quantile(ds, .975)),
            "d_cagr": float((1+x).prod()**(12/n) - (1+y).prod()**(12/n)),
            "d_cagr_ci_lo": float(np.quantile(dc, .025)),
            "d_cagr_ci_hi": float(np.quantile(dc, .975))}


def daily_exposure(rows, exposure_scale=1.0, market_mix=0.0):
    gross = [exposure_scale * number(x["gross_stock"]) + market_mix for x in rows]
    net = [exposure_scale * number(x["net_stock"]) + market_mix for x in rows]
    long = [exposure_scale * number(x["long_stock"]) + market_mix for x in rows]
    short = [exposure_scale * number(x["short_stock"]) for x in rows]
    hedge = [exposure_scale * number(x["hedge"]) for x in rows]
    residual = [exposure_scale * number(x["residual_notional"]) for x in rows]
    return {
        "avg_gross_stock": fmean(gross),
        "peak_gross_stock": max(gross),
        "avg_abs_net_stock": fmean(abs(x) for x in net),
        "peak_abs_net_stock": max(abs(x) for x in net),
        "avg_long_stock": fmean(long),
        "avg_short_stock": fmean(short),
        "avg_hedge": fmean(hedge),
        "peak_hedge": max(hedge),
        "avg_residual_notional": fmean(residual),
        "peak_residual_notional": max(residual),
        "margin_violation_days": sum(int(number(x["margin_violation"])) for x in rows),
        "missing_return_held_name_days": sum(int(number(x["missing_return_held_names"])) for x in rows),
        "peak_missing_return_held_names": max(int(number(x["missing_return_held_names"])) for x in rows),
    }


def run():
    monthly = read("monthly_returns.csv")
    events = read("daily_account.csv")
    summaries = read("summary.csv")
    pairs = read("paired_bootstrap.csv")
    orders = read("order_detail.csv")
    fills = read("fill_summary.csv")
    cross = read("cross_clock_summary.csv")
    timing = read("timing_reconciliation.csv")
    manifest = json.loads((HERE / "run_manifest.json").read_text(encoding="utf-8"))

    expected = []
    for year in range(2015, 2026):
        for month in range(1, 13):
            value = f"{year}-{month:02d}"
            if "2015-01" < value <= "2025-11":
                expected.append(value)
    arm_rows = {}
    for arm in sorted({x["arm"] for x in monthly}):
        rows = sorted((x for x in monthly if x["arm"] == arm), key=lambda x: x["formation_date"])
        labels = [period(x["realized_month"]) for x in rows]
        if len(rows) != 130 or labels != expected:
            raise ValueError(f"{arm}: unexpected monthly span {len(rows)} / {labels[:1]}..{labels[-1:]}")
        arm_rows[arm] = rows
    if len(arm_rows) != len({x["arm"] for x in monthly}):
        raise ValueError("Duplicate monthly arm name")

    replay_arms = {x["arm"] for x in events if x["event_type"] != "daily_diagnostic"}
    monthly_arms = set(arm_rows)
    if not replay_arms.issubset(monthly_arms):
        raise ValueError("Daily event table references unknown arms")
    grouped = {}
    for row in events:
        if row["event_type"] in DAILY_TYPES:
            grouped.setdefault((row["arm"], row["formation_date"]), []).append(number(row["account_factor"]))
    for arm in replay_arms:
        for row in arm_rows[arm]:
            factors = grouped.get((arm, row["formation_date"]), [])
            if not factors:
                raise ValueError(f"Missing daily account events for {arm}/{row['formation_date']}")
            check(prod(factors) - 1.0, row["total_net"],
                  f"daily event reconstruction {arm}/{row['formation_date']}")

    daily_rows = [x for x in events if x["event_type"] == "daily_diagnostic"]
    if any("delisted_held_count" not in x or "delisted_settlement_notional" not in x
           for x in daily_rows):
        raise ValueError("Daily diagnostics omit CRSP delisting settlement fields")
    delisting_records_checked = validate_delisting_records(
        manifest, replay_arms, daily_rows, fills)
    terminal_rows = [x for x in fills if x["session"] == "ending_residual"]
    if {x["arm"] for x in terminal_rows} != replay_arms or len(terminal_rows) != len(replay_arms):
        raise ValueError("End-of-sample residual rows do not cover every replay arm exactly once")
    daily_by_key = {(x["arm"], x["date"]): x for x in daily_rows}
    for row in terminal_rows:
        last_date = max(x["date"] for x in daily_rows if x["arm"] == row["arm"])
        if row["date"] != last_date:
            raise ValueError(f"Terminal residual date differs from last daily row: {row['arm']}")
        diag = daily_by_key[(row["arm"], row["date"])]
        check(row["residual_notional"], diag["residual_notional"],
              f"ending residual {row['arm']}/notional")
        check(row["residual_entry"], diag["entry_gap"], f"ending residual {row['arm']}/entry")
        check(row["residual_exit"], diag["exit_gap"], f"ending residual {row['arm']}/exit")
        check(row["fill_count"], diag["residual_count"], f"ending residual {row['arm']}/count")
    daily_key = [(x["arm"], x["date"]) for x in daily_rows]
    if len(daily_key) != len(set(daily_key)):
        raise ValueError("Duplicate daily diagnostic rows")
    if any(x["margin_status"] != "PASS" or int(number(x["margin_violation"])) != 0
           for x in daily_rows):
        raise ValueError("Daily P03 margin status is not PASS")
    if any(number(x["margin_actual"]) + 1e-10 < number(x["margin_required"])
           for x in daily_rows):
        raise ValueError("Daily P03 actual margin is below required margin")

    stats_checked = 0
    for row in summaries:
        subset = arm_rows[row["variant"]]
        if row["period"] == "early":
            subset = subset[:60]
        elif row["period"] == "late":
            subset = subset[60:]
        got = stats(subset)
        for key, value in got.items():
            check(value, row[key], f"summary {row['variant']}/{row['period']}/{key}")
            stats_checked += 1
        if abs(number(row["market_mix_weight"]) - 0.1) < 1e-12:
            parent = "adopted_monthly_v0" if row["variant"] == "adopted_monthly_V10" else row["variant"][:-4]
            parent_rows = arm_rows[parent]
            for x, v in zip(subset, parent_rows if row["period"] == "full" else
                             (parent_rows[:60] if row["period"] == "early" else parent_rows[60:]), strict=True):
                check(number(x["total_net"]), .9*number(v["total_net"])+.1*number(v["mkt"]),
                      f"V10 monthly blend {row['variant']}/{x['realized_month']}")
                check(number(x["trade_cost"]), .9*number(v["trade_cost"]),
                      f"V10 monthly cost {row['variant']}/{x['realized_month']}")

        arm = row["variant"]
        if arm.endswith("_V10"):
            parent = "adopted_monthly_v0" if arm == "adopted_monthly_V10" else arm[:-4]
            factor = .9
        else:
            parent, factor = arm, 1.0
        parent_daily = [x for x in daily_rows if x["arm"] == parent]
        if parent_daily:
            formations = {x["formation_date"] for x in subset}
            selected = [x for x in parent_daily if x["formation_date"] in formations]
            values = daily_exposure(selected, factor, number(row["market_mix_weight"]))
            for key, value in values.items():
                check(value, row[key], f"daily exposure {arm}/{row['period']}/{key}")

    for arm, rows in arm_rows.items():
        if arm.endswith("_V10"):
            parent = "adopted_monthly_v0" if arm == "adopted_monthly_V10" else arm[:-4]
            for x, v in zip(rows, arm_rows[parent], strict=True):
                for key in ("total_net", "trade_cost", "turnover"):
                    if key == "total_net":
                        check(number(x[key]), .9*number(v[key])+.1*number(v["mkt"]),
                              f"V10 blend {arm}/{x['realized_month']}")
                    else:
                        check(number(x[key]), .9*number(v[key]),
                              f"V10 scaled {arm}/{x['realized_month']}")

    for row in pairs:
        a, b = arm_rows[row["challenger"]], arm_rows[row["control"]]
        if [x["realized_month"] for x in a] != [x["realized_month"] for x in b]:
            raise ValueError("Paired bootstrap monthly dates differ")
        rec = bootstrap(a, b)
        for key, value in rec.items():
            check(value, row[key], f"paired bootstrap {row['challenger']}/{key}", atol=2e-12)

    raw = {}
    for row in orders:
        if row["permno"] == "index_future":
            continue
        key = (row["formation_date"], row["permno"], row["execution_clock"])
        raw[key] = raw.get(key, 0.0) + number(row["signed_order"])
    by_name = {}
    for (date, permno, clock), value in raw.items():
        by_name.setdefault((date, permno), {})[clock] = value
    month_recalc = {}
    for (date, permno), clocks in by_name.items():
        gross = sum(abs(v) for v in clocks.values())
        net = abs(sum(clocks.values()))
        rec = month_recalc.setdefault(date, {"names": 0, "crossed_names": 0,
                                              "separate_clock_notional": 0.0,
                                              "global_close_notional": 0.0,
                                              "cancelable_weight": 0.0})
        cancel = max(0.0, gross - net)
        rec["names"] += 1
        rec["crossed_names"] += int(cancel > 1e-12)
        rec["separate_clock_notional"] += gross
        rec["global_close_notional"] += net
        rec["cancelable_weight"] += cancel
    if len(month_recalc) != 130 or len(cross) != 130:
        raise ValueError("Cross-clock audit does not cover 130 formations")
    cross_by_date = {x["formation_date"]: x for x in cross}
    for date, values in month_recalc.items():
        for key, value in values.items():
            check(value, cross_by_date[date][key], f"cross-clock {date}/{key}", atol=1e-8)
        check(120.0*values["cancelable_weight"],
              cross_by_date[date]["fee_saved_bp_annual_static"],
              f"cross-clock fee decomposition {date}", atol=1e-8)

    row, = timing
    baseline = arm_rows["production_clocks_unlimited"]
    adopted = arm_rows["adopted_monthly_v0"]
    gaps = [number(a["total_net"])-number(b["total_net"])
            for a,b in zip(baseline, adopted, strict=True)]
    check(max(abs(v) for v in gaps), row["max_abs_monthly_gap"], "timing max gap")
    check(fmean(gaps), row["mean_monthly_gap"], "timing mean gap")
    validate_manifest_arms(manifest, replay_arms)

    result = {"status": "PASS",
              "saved_audit_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "months_per_arm": 130, "arms_checked": len(arm_rows),
              "daily_event_arms_checked": len(replay_arms),
              "summary_metrics_recomputed": stats_checked,
              "paired_bootstrap_pairs_checked": len(pairs), "paired_draws_recomputed": 2000,
              "daily_exposure_rows_checked": len(daily_rows),
              "terminal_residual_rows_checked": len(terminal_rows),
              "delisting_settlement_rows_checked": delisting_records_checked,
              "cross_clock_formations_checked": len(cross),
              "max_engine_vs_frozen_monthly_gap": max(abs(v) for v in gaps),
              "engine_timing_gap_is_separately_reported": True}
    (HERE / "audit_saved_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
