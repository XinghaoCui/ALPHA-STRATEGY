"""仅凭三个 flow_ 聚合表复算。与信号、回测和生产统计模块无导入关系。"""
import hashlib
import json
import math
import sys
from itertools import product
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "out"
KEYS = ["period", "spec", "side", "age"]
RANGES = {"train": ("2004-12", "2009-06"), "validation": ("2009-12", "2014-06"),
          "development": ("2015-03", "2025-06")}
GROUPS = ("down_up", "up_down", "other", "unknown")
TOL = 1e-10


def _check(ok, context):
    if not ok:
        raise ValueError(f"flow audit: {context}")


def _mean(values):
    valid = [v for v in values if not math.isnan(v)]
    return math.fsum(valid) / len(valid) if valid else math.nan


def audit(out=OUT):
    out = Path(out)
    target = out / "flow_audit.json"
    target.unlink(missing_ok=True)  # 失败时不保留上次的通过标记。
    hashes = {}
    worst = 0.

    def read(label, count):
        path = out / f"flow_{label}.csv"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        df = pd.read_csv(path, float_precision="round_trip")
        _check(len(df) == count, (label, len(df)))
        return df

    def match(actual, expected, context):
        nonlocal worst
        if math.isnan(expected):
            _check(math.isnan(actual), (context, actual, "expected missing"))
            return
        err = abs(actual - expected)
        _check(err <= TOL, (context, actual, expected))
        worst = max(worst, err)

    def compare(record, values, key):
        _check(set(record) == set(values), (key, "columns"))
        for name, value in values.items():
            match(record[name], value, (key, name))

    m = read("monthly", 7680)
    summary = read("summary", 288).set_index(KEYS + ["group"], verify_integrity=True).to_dict("index")
    pairs = read("pairs", 144).set_index(KEYS + ["ref"], verify_integrity=True).to_dict("index")
    for name in ("n", "filled", "side_n", "side_filled", "gap_n", "low_n", "age"):
        _check(m[name].ge(0).all() and m[name].mod(1).eq(0).all(), name)
    for name in ("formation_date", "start_close", "end_close"):
        m[name] = pd.to_datetime(m[name], format="%Y-%m-%d")
        _check(m[name].dt.dayofweek.lt(5).all(), name)
    month = m.formation_date.dt.to_period("M")
    _check((month.dt.days_in_month - m.formation_date.dt.day < 7).all()
           and m.groupby(month).formation_date.nunique().eq(1).all(), "formation dates")
    clocks = {}
    for name, offset in (("start_close", 0), ("end_close", 1)):
        dates = m[name]
        actual = dates.dt.to_period("M")
        _check((actual.astype("int64") == month.astype("int64") + m.age + offset).all()
               and dates.dt.day.le(7).all(), name)
        for day in dates.unique():
            ts = pd.Timestamp(day)
            _check(clocks.setdefault(ts.to_period("M"), ts) == ts, (name, ts))
    m["origin"] = month.astype(str)
    frozen = ["n", "filled", "side_n", "side_filled", "dp", "dv", "gap", "gap_n", "low_n"]
    cohort = ["period", "spec", "side", "origin", "group"]
    _check(m.groupby(cohort)[frozen].nunique(dropna=False).eq(1).all().all(), "formation drift")
    data = m.set_index(KEYS + ["origin", "group"], verify_integrity=True).to_dict("index")

    for period, spec, side in product(RANGES, ("pit", "original", "weighted", "raw"), ("long", "short")):
        months = pd.period_range(*RANGES[period], freq="M")[::3].astype(str)
        carry = {}
        for age in (1, 2, 3):
            key = (period, spec, side, age)
            groups = {g: [] for g in GROUPS}
            differences = {"up_down": [], "other": []}
            for origin in months:
                k = key + (origin,)
                batch = {g: data.pop(k + (g,)) for g in GROUPS}
                total = sum(r["n"] for r in batch.values())
                filled = sum(r["filled"] for r in batch.values())
                lows = sum(r["low_n"] for r in batch.values())
                _check(total > 0, k)
                pnl = 0.
                for g, r in batch.items():
                    tag = k + (g,)
                    n, count, low = r["n"], r["gap_n"], r["low_n"]
                    _check(r["filled"] <= n and low <= count <= n and r["side_n"] == total
                           and r["side_filled"] == filled, tag)
                    dp, dv, gap = r["dp"], r["dv"], r["gap"]
                    if not n or g == "unknown":
                        _check(math.isnan(dp) and math.isnan(dv), tag)
                    else:
                        _check(abs(dp) <= 1 and abs(dv) <= 1, tag)
                        if g == "down_up":
                            _check(dp < -1e-12 and dv > 1e-12, tag)
                        if g == "up_down":
                            _check(dp > 1e-12 and dv < -1e-12, tag)
                    if count:
                        _check(-low/count - TOL <= gap <= (count-low)/count + TOL, tag)
                    else:
                        _check(math.isnan(gap), tag)
                    start = r["filled"] / total if age == 1 else carry[origin, g]
                    end = r["end_value"]
                    match(r["start_value"], start, tag)
                    _check(math.isfinite(end) and end >= 0 and (start > 0 or end == 0), tag)
                    carry[origin, g] = end
                    delta = end - start if side == "long" else start - end
                    unit = delta * total / n if n else math.nan
                    match(r["contribution"], delta, tag)
                    match(r["unit_pnl"], unit, tag)
                    pnl += delta
                    groups[g].append(dict(r, share=n / total, low_share=low / lows if lows else math.nan,
                                          contribution=delta, unit_pnl=unit))
                for r in batch.values():
                    match(r["side_pnl"], pnl, k)
                for other, values in differences.items():
                    a, b = batch["down_up"], batch[other]
                    if a["n"] and b["n"]:
                        # 已逐项核对一元损益。按保存精度判断严格正差，避免期末相减改变近零符号。
                        values.append(a["unit_pnl"] - b["unit_pnl"])

            for g, rows in groups.items():
                stats = dict(quarters=len(rows), nonempty=sum(r["n"] > 0 for r in rows),
                             targets=sum(r["n"] for r in rows))
                for name in ("filled", "gap_n", "low_n"):
                    stats[name] = sum(r[name] for r in rows)
                for name in ("share", "low_share", "dp", "dv", "gap", "unit_pnl",
                             "contribution", "side_pnl"):
                    stats[name] = _mean(r[name] for r in rows)
                compare(summary.pop(key + (g,)), stats, key + (g,))
            for other, values in differences.items():
                stats = dict(pairs=len(values), mean_diff=_mean(values),
                             win_rate=_mean(v > 0 for v in values))
                compare(pairs.pop(key + (other,)), stats, key + (other,))

    _check(not data and not summary and not pairs, "extra rows")
    for name, digest in hashes.items():
        _check(hashlib.sha256((out / name).read_bytes()).hexdigest() == digest, (name, "input changed"))
    report = dict(status="PASS", monthly_rows=len(m), summary_rows=288, pair_rows=144,
                  max_abs_error=worst, tolerance=TOL, sha256=hashes)
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    return report


if __name__ == "__main__":
    if len(sys.argv) > 2:
        raise SystemExit("usage: flow_audit.py [out]")
    print(json.dumps(audit(Path(sys.argv[1]) if sys.argv[1:] else OUT), indent=2))
