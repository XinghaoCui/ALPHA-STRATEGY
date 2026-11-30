"""Timing-safe sensitivity and walk-forward choice of the core signal-weight cap."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from exp_combo_methods import build_leg_variants, fixed_weights, rolling_alloc
from exp_weight_opt import boot_diff
from holdings_ledger import combined_net
from walkforward_protocol import CAP_CANDIDATES, apply_chosen_returns, rolling_parameter_choice


RESULTS = Path(__file__).resolve().parent / "results"
LEGS = ["core", "small", "wq40Q", "neissQ", "ipca"]
BASE = ("equal", 1000, 0.60)


def metrics(series):
    series = pd.Series(series).dropna()
    curve = (1.0 + series).cumprod()
    q = series.quantile(0.05)
    return {
        "月数": len(series),
        "CAGR": float(curve.iloc[-1] ** (12 / len(series)) - 1),
        "年化均值": float(series.mean() * 12),
        "夏普": float(series.mean() / series.std() * np.sqrt(12)),
        "最大回撤": float((curve / curve.cummax().clip(lower=1.0) - 1.0).min()),
        "CVaR95": float(series[series <= q].mean()),
    }


def analyse(variants):
    baseline_legs, _, baseline_books = variants[BASE]
    leg_frame = baseline_legs[LEGS].dropna()
    baseline_alloc = rolling_alloc(leg_frame, "iv", warmup=60, reest=6)

    fixed_paths = {}
    dynamic_paths = {}
    for cap in CAP_CANDIDATES:
        key = ("equal", 1000, cap)
        legs, _, books = variants[key]
        fixed_paths[cap] = combined_net(books, baseline_alloc)
        own_legs = legs[LEGS].dropna()
        own_alloc = rolling_alloc(own_legs, "iv", warmup=60, reest=6)
        dynamic_paths[cap] = combined_net(books, own_alloc)

    fixed = pd.DataFrame(fixed_paths)
    dynamic = pd.DataFrame(dynamic_paths)
    common = fixed.dropna().index
    for frame in (fixed, dynamic):
        common = common.intersection(frame.dropna().index)
    common = common[common >= pd.Timestamp("2015-01-01")]
    baseline = fixed.loc[common, 0.60]
    rows = []
    for allocation, frame in (("固定原腿间配比", fixed), ("各cap重估腿间配比", dynamic)):
        for cap in CAP_CANDIDATES:
            sample = frame.loc[common, cap]
            lo, median, hi = boot_diff(sample, baseline)
            row = metrics(sample)
            rows.append({"cap": cap, "腿间配比": allocation, **row,
                         "夏普差对0_60": row["夏普"] - metrics(baseline)["夏普"],
                         "CI下界": lo, "CI中位": median, "CI上界": hi,
                         "评估起点": common.min(), "评估终点": common.max()})

    # Natural-month path row k-1 is known at decision k. Encode that timestamp
    # explicitly and choose once per 12 formations from a trailing 60-month set.
    realised_at = pd.Series(pd.DatetimeIndex(fixed.index).to_series().shift(-1).values,
                            index=fixed.index)
    choice = rolling_parameter_choice(fixed, realised_at, fixed.index, lookback=60,
                                      min_obs=36, reestimate_months=12, tie_anchor=0.60)
    selected = apply_chosen_returns(fixed, choice)
    selected_common = selected.dropna().index.intersection(baseline.dropna().index)
    selected_common = selected_common[selected_common >= pd.Timestamp("2015-01-01")]
    selected_sample = selected.loc[selected_common]
    selected_base = fixed.loc[selected_common, 0.60]
    lo, median, hi = boot_diff(selected_sample, selected_base, block=12)
    selection = pd.DataFrame({"decision": choice.index, "chosen_cap": choice.values})
    selection_metrics = pd.DataFrame([{
        "方案": "过去60已实现月_每12月重选",
        **metrics(selected_sample),
        "固定0_60夏普": metrics(selected_base)["夏普"],
        "夏普差": metrics(selected_sample)["夏普"] - metrics(selected_base)["夏普"],
        "12月区块CI下界": lo, "12月区块CI中位": median, "12月区块CI上界": hi,
    }])
    return pd.DataFrame(rows), selection, selection_metrics, fixed, dynamic


def main():
    variants_requested = [("equal", 1000, cap) for cap in CAP_CANDIDATES]
    print("[1/3] 一次数据加载构造6个预登记cap变体 ...", flush=True)
    variants = build_leg_variants(variants_requested, books=True)
    print("[2/3] 固定cap敏感度与滚动元选择 ...", flush=True)
    table, selection, selection_metrics, fixed, dynamic = analyse(variants)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "exp_signal_cap_sensitivity.csv", index=False)
    selection.to_csv(RESULTS / "exp_signal_cap_selection.csv", index=False)
    selection_metrics.to_csv(RESULTS / "exp_signal_cap_walkforward.csv", index=False)
    fixed.to_csv(RESULTS / "exp_signal_cap_fixed_paths.csv")
    dynamic.to_csv(RESULTS / "exp_signal_cap_dynamic_paths.csv")
    print(table.round(4).to_string(index=False), flush=True)
    print("[3/3] 滚动元选择 ...", flush=True)
    print(selection_metrics.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
