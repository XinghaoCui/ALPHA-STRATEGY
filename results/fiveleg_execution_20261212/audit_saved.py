"""Recompute the published statistics without importing the backtest."""
from __future__ import annotations

import argparse
import csv
import json
from math import isclose, prod, sqrt
from pathlib import Path
from statistics import fmean, stdev

HERE = Path(__file__).resolve().parent


def table(name):
    with (HERE / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def check(x, y, label, atol=5e-12):
    if not isclose(x, y, rel_tol=0, abs_tol=atol):
        raise ValueError(f"{label}: {x} != {y}")


def numbers(rows, col):
    return [float(row[col]) for row in rows]


def total(rows, col):
    return sum(numbers(rows, col))


def run():
    monthly = table("orders_monthly")
    capacity = table("capacity_monthly")
    borrow = table("borrow_monthly")
    dates = [r["formation_date"] for r in monthly]
    if (len(dates) != 130 or len(set(dates)) != 130 or dates != sorted(dates)
            or dates[0] != "2015-01-30" or dates[-1] != "2025-10-31"
            or any(dates != [r["formation_date"] for r in rows] for rows in (capacity, borrow))):
        raise ValueError("Unexpected common formation sample")
    adoption = HERE.parent / "ibes6_baseline_20261209" / "adoption_monthly_ibes6.csv"
    with adoption.open(encoding="utf-8", newline="") as file:
        frozen = list(csv.DictReader(file))
    if len(frozen) != len(monthly):
        raise ValueError("Frozen baseline row count differs")
    for m, a in zip(monthly, frozen, strict=True):
        for key in ("formation_date", "realized_month", "fallback_uniform"):
            if m[key] != a[key]:
                raise ValueError(f"Frozen {key} differs at {m['formation_date']}")
        for key, ref in (("total_net", "net"), ("rf", "rf"), ("trade_cost", "trade_cost"),
                         ("turnover", "turnover"), ("ls_net", "ls_net"), ("short_notional", "short_notional")):
            check(float(m[key]), float(a[ref]), f"frozen {key}")
        child, parent, avoided = (float(m[col]) for col in ("child_notional", "parent_notional", "canceled_notional"))
        check(child, parent + avoided, "order identity")
        check(.001 * avoided, float(m["fee_savings"]), "fee saved")
        check(.001 * parent + float(m["internal_cost"]), float(m["trade_cost"]), "paid fee")
    tail = table("capacity_tail")
    for row in tail:
        if row["participation"]:
            check(float(row["notional"]) / float(row["adv20"]), float(row["participation"]), "capacity tail ratio", atol=1e-10)
        if row["tail"] == "unfilled_exit_dollars" and (row["type"] != "exit" or float(row["unfilled_3d"]) <= 0):
            raise ValueError("Exit tail contains a filled or nonexit order")
    priced = [row for row in tail if row["tail"] == "participation"]
    check(max(numbers(priced, "participation")), max(numbers(capacity, "participation_max")), "tail max")
    for row in capacity:
        for label, agg in (("count", "order_count"), ("notional", "stock_notional"),
                           ("missing_notional", "missing_notional"), ("unfilled_3d", "unfilled_3d")):
            split = sum(float(row[f"{name}_{label}"]) for name in ("entry", "exit", "flip", "adjust"))
            check(split, float(row[agg]), f"capacity type {label}", atol=1e-6)
    for m, b in zip(monthly, borrow, strict=True):
        predicted_flag = b["tier_cutoff_fallback"] == "True" or int(b["missing_cap_count"]) > 0
        if predicted_flag != (m["fallback_uniform"] == "True"):
            raise ValueError("Borrow fallback identity failed")
        check(float(b["total_short_notional"]), float(m["short_notional"]), "short coverage")
    net = numbers(monthly, "total_net")
    e = [x - y for x, y in zip(net, numbers(monthly, "rf"), strict=True)]
    notion = total(capacity, "stock_notional")
    recalc = dict(n_months=len(monthly), sharpe=sqrt(12) * fmean(e) / stdev(e),
                  cagr=prod(1 + x for x in net) ** (12 / len(net)) - 1,
                  months_with_crossing=len([x for x in numbers(monthly, "crossed_symbols") if x > 0]),
                  crossed_security_sessions=total(monthly, "crossed_symbols"),
                  canceled_share_of_child=total(monthly, "canceled_notional") / total(monthly, "child_notional"),
                  fee_saved_bp_annual=120000 * fmean(numbers(monthly, "fee_savings")),
                  max_order_error=max(numbers(monthly, "order_error")),
                  max_fee_error=max(numbers(monthly, "fee_error")),
                  equity_orders=total(capacity, "order_count"), max_order_adv=max(numbers(capacity, "participation_max")),
                  above_adv_count=total(capacity, "above_adv_count"),
                  above_adv_notional_fraction=total(capacity, "above_adv_notional") / notion,
                  no_adv_notional_fraction=total(capacity, "missing_notional") / notion,
                  unfilled_1d_notional_fraction=total(capacity, "unfilled_1d") / notion,
                  unfilled_3d_notional_fraction=total(capacity, "unfilled_3d") / notion,
                  whole_month_tier_fallback=sum(r["tier_cutoff_fallback"] == "True" for r in borrow),
                  months_missing_short_cap=sum(int(r["missing_cap_count"]) > 0 for r in borrow),
                  missing_short_cap_notional_fraction=total(borrow, "missing_cap_notional") / total(borrow, "total_short_notional"))
    published = json.loads((HERE / "execution_summary.json").read_text(encoding="utf-8"))
    for key, value in recalc.items():
        check(value, published[key], key)
    return {"status": "PASS", "metrics_recomputed": len(recalc), "months_checked": len(monthly)}


def insiders_audit():
    rows = table("insider_monthly")
    if [r["formation_date"] for r in rows] != [r["formation_date"] for r in table("orders_monthly")]:
        raise ValueError("Insider and execution dates differ")
    for r in rows:
        for scale in ("n", "gross"):
            v = lambda field: float(r[f"{scale}_{field}"])
            check(v("treated_shorts"), v("matched_pairs") + v("no_match"), "match decomposition")
            check(v("matched_pairs"), sum(v(k) for k in ("pairs_calendar_unavailable", "pairs_missing_entry",
                                                         "pairs_missing_label", "common_pairs")), "pair decomposition")
    common = [r for r in rows if int(r["n_common_pairs"]) > 0]
    w = numbers(common, "gross_common_pairs")
    s = {int(r["horizon_sessions"]): r for r in table("insider_summary")}
    if set(s) != {5, 20} or not common:
        raise ValueError("Insider output lacks the registered horizons or matched observations")
    for h, a in s.items():
        diff = numbers(common, f"short_loss_diff_{h}d")
        for x, y, z in zip(numbers(common, f"buy_short_loss_{h}d"), numbers(common, f"control_short_loss_{h}d"), diff, strict=True):
            check(x - y, z, "event outcome difference")
        check(float(a["n_common_months"]), len(common), "event month count")
        check(float(a["n_common_pairs"]), total(common, "n_common_pairs"), "event pair count")
        check(float(a["gross_common_pairs"]), sum(w), "event pair gross")
        check(float(a["mean_monthly_short_loss_diff"]), fmean(diff), "Insider mean difference")
        check(float(a["pooled_gross_weighted_short_loss_diff"]), sum(x * y for x, y in zip(w, diff, strict=True)) / sum(w), "Insider pooled difference")
    return {"status": "PASS", "months_checked": len(rows), "common_pair_months": len(common)}


def ipca_audit():
    import numpy as np

    rows = table("ipca_monthly")
    compar = table("orders_monthly")
    dates = [r["formation_date"] for r in compar]
    by = {arm: [r for r in rows if r["arm"] == arm] for arm in ("adopted_v0", "inventory_guard")}
    risk = table("ipca_ex_ante")
    if len(rows) != len(dates) * 2 or dates != [r["formation_date"] for r in risk]:
        raise ValueError("IPCA arms or risk dates differ from common sample")
    zero, = table("ipca_zero_gate")
    for val in zero.values():
        check(float(val), 0., "IPCA zero replay P03 equivalence")
    for arm in by.values():
        if dates != [r["formation_date"] for r in arm]:
            raise ValueError("IPCA evaluation dates differ")
        for row, ref in zip(arm, compar, strict=True):
            if row["realized_month"] != ref["realized_month"]:
                raise ValueError("IPCA realized month differs from common sample")
            check(float(row["rf"]), float(ref["rf"]), "guard RF")
            check(float(row["resid_identity"]), 0., "P03 identity")
            check(float(row["resid_equity"]), 0., "P03 equity")
            if row["margin_violation"] != "False":
                raise ValueError("Guard margin violation")
    r0, r1 = (np.asarray(numbers(arm, "total_net")) for arm in by.values())
    np.testing.assert_allclose(r0, numbers(compar, "total_net"), rtol=0, atol=1e-12)
    rf = np.asarray(numbers(compar, "rf"))
    summary = table("ipca_summary")
    for arm, returns in zip(by, (r0, r1), strict=True):
        row, = [x for x in summary if x["variant"] == arm and x["period"] == "full"]
        check(float(row["sharpe_rf_excess"]), sqrt(12) * fmean(returns - rf) / stdev(returns - rf), "guard Sharpe")
        check(float(row["net_cagr"]), prod(1 + returns) ** (12 / len(returns)) - 1, "guard CAGR")
    boot, = table("ipca_bootstrap")
    n = len(r0)
    starts = np.random.default_rng(20261212).integers(0, n, size=(2000, (n + 11) // 12))
    draw = ((starts[:, :, None] + np.arange(12)) % n).reshape(2000, -1)[:, :n]
    e0, e1 = ((r - rf)[draw] for r in (r0, r1))
    ds = sqrt(12) * (e1.mean(1) / e1.std(1, ddof=1) - e0.mean(1) / e0.std(1, ddof=1))
    dc = (1 + r1[draw]).prod(1) ** (12 / n) - (1 + r0[draw]).prod(1) ** (12 / n)
    for vec, metric in ((ds, "sharpe"), (dc, "cagr")):
        for p, side in ((.025, "lo"), (.975, "hi")):
            check(float(boot[f"d_{metric}_ci_{side}"]), float(np.quantile(vec, p)), f"guard bootstrap {metric} {side}")
    return {"status": "PASS", "months_checked": n, "bootstrap_draws_checked": len(ds)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders-only", action="store_true")
    opts = parser.parse_args()
    checks = {"orders_capacity_borrow": run()}
    if not opts.orders_only:
        checks["insider"] = insiders_audit()
        checks["ipca"] = ipca_audit()
    print(json.dumps(checks, indent=2))
