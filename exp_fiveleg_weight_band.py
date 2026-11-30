"""Five-sleeve stock-weighting and small-cap band comparisons.

This driver consumes variants produced in one shared data pass by
``exp_combo_methods.build_leg_variants``.  It tests two questions separately.

1. Equal versus lagged-market-cap weighting inside the four decile sleeves.
   IPCA retains its native continuous model weights.  We report both fixed
   capital allocation (isolating within-sleeve weights) and a fully re-estimated
   rolling inverse-vol allocation.
2. Small-sleeve bands ``(lo, 3000]``.  The smaller-stock endpoint is fixed at
   rank 3000 and only the large-stock boundary moves.  The band is selected on
   2000--2009 small-sleeve returns, checked on 2010--2014, and evaluated in the
   full system from 2015 onward.  The last period is chronological pseudo-OOS
   because the broader project has already examined it.

All targets trade through the shared delayed-execution holdings ledger.  A
result from this script is invalid unless the timing and variant gates pass.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from exp_weight_opt import boot_diff
from fiveleg_variant_utils import SMALL_BAND_LO, concentration, select_band_chronologically
from holdings_ledger import combined_net


RESULTS = Path(__file__).resolve().parent / "results"
LEGS = ["core", "small", "wq40Q", "neissQ", "ipca"]
VARIANTS = [("equal", lo) for lo in SMALL_BAND_LO] + [("cap", 1000)]


def metrics(series):
    series = pd.Series(series).dropna()
    if len(series) < 3:
        return dict(月数=len(series), CAGR=np.nan, 年化均值=np.nan,
                    夏普=np.nan, 最大回撤=np.nan)
    curve = (1.0 + series).cumprod()
    return dict(月数=len(series), CAGR=float(curve.iloc[-1] ** (12 / len(series)) - 1),
                年化均值=float(series.mean() * 12),
                夏普=float(series.mean() / series.std() * np.sqrt(12)),
                最大回撤=float((curve / curve.cummax().clip(lower=1.0) - 1).min()))


def realised_month(series):
    """Move formation labels to the calendar month in which most P&L realises."""
    result = pd.Series(series).copy()
    result.index = (pd.DatetimeIndex(result.index).to_period("M") + 1).to_timestamp(how="end").normalize()
    return result


def natural_single_sleeve(book):
    """Use the production carry-aware account, then label the realised month."""
    dates = pd.DatetimeIndex(book)
    weights = pd.DataFrame({"small": 1.0}, index=dates)
    return realised_month(combined_net({"small": book}, weights))


def rolling_strategy(legs, books):
    # Local import avoids a circular import while exp_combo_methods builds variants.
    from exp_combo_methods import rolling_alloc
    leg_frame = legs[LEGS].dropna()
    weights = rolling_alloc(leg_frame, "iv", warmup=60, reest=6)
    return combined_net(books, weights, details=True), weights


def common_slice(series, start="2015-01-01", end=None):
    common = None
    for value in series.values():
        idx = pd.Series(value).dropna().index
        common = idx if common is None else common.intersection(idx)
    common = common[common >= pd.Timestamp(start)]
    if end is not None:
        common = common[common <= pd.Timestamp(end)]
    return common


def concentration_table(books_by_weighting):
    rows = []
    for weighting, books in books_by_weighting.items():
        for sleeve in ("core", "small", "wq40Q", "neissQ"):
            observations = []
            for month in books[sleeve].values():
                target = month.target.drop(labels="index_future", errors="ignore")
                observations.append(concentration(target))
            frame = pd.DataFrame(observations)
            rows.append(dict(个股权重法=weighting, 腿=sleeve,
                             多头最大权重均值=frame["多头最大权重"].mean(),
                             多头最大权重P95=frame["多头最大权重"].quantile(.95),
                             空头最大权重均值=frame["空头最大权重"].mean(),
                             空头最大权重P95=frame["空头最大权重"].quantile(.95),
                             多头有效名数均值=frame["多头有效名数"].mean(),
                             空头有效名数均值=frame["空头有效名数"].mean()))
    return pd.DataFrame(rows)


def analyse(variants):
    missing = set(VARIANTS) - set(variants)
    if missing:
        raise ValueError(f"missing pre-registered variants: {sorted(missing)}")

    # Build each end-to-end rolling strategy once.
    strategies, allocations = {}, {}
    for key in VARIANTS:
        legs, _, books = variants[key]
        strategies[key], allocations[key] = rolling_strategy(legs, books)

    baseline = ("equal", 1000)
    cap_key = ("cap", 1000)
    ew_weights = allocations[baseline]
    ew_fixed = combined_net(variants[baseline][2], ew_weights, details=True)
    cap_fixed = combined_net(variants[cap_key][2], ew_weights, details=True)
    cap_dynamic = strategies[cap_key]
    weighting_series = {
        "等权_原资本配比": ew_fixed["net"],
        "市值权_固定原等权版资本配比": cap_fixed["net"],
        "市值权_重估资本配比": cap_dynamic["net"],
    }
    weight_common = common_slice(weighting_series)
    weight_rows = []
    base = weighting_series["等权_原资本配比"].loc[weight_common]
    for name, series in weighting_series.items():
        sample = series.loc[weight_common]
        lo, median, hi = boot_diff(sample, base)
        weight_rows.append(dict(方案=name, **metrics(sample),
                                夏普差对等权=metrics(sample)["夏普"] - metrics(base)["夏普"],
                                配对区块CI下界=lo, 配对区块CI中位=median, 配对区块CI上界=hi,
                                评估起点=weight_common.min(), 评估终点=weight_common.max()))
    weighting_table = pd.DataFrame(weight_rows)

    # Band selection uses only the small sleeve and explicit realised-month labels.
    small_series = {}
    for lo in SMALL_BAND_LO:
        key = ("equal", lo)
        label = f"{lo + 1}-3000"
        small_series[label] = natural_single_sleeve(variants[key][2]["small"])
    selected, selection_table = select_band_chronologically(small_series)
    selected_lo = int(selected.split("-")[0]) - 1

    # Full-system band comparison.  Fixed baseline allocations isolate the band.
    fixed_band, dynamic_band = {}, {}
    for lo in SMALL_BAND_LO:
        key = ("equal", lo)
        label = f"{lo + 1}-3000"
        fixed_frame = combined_net(variants[key][2], ew_weights, details=True)
        fixed_band[label] = fixed_frame["net"]
        dynamic_band[label] = strategies[key]["net"]

    band_common = common_slice({**{f"fixed_{k}": v for k, v in fixed_band.items()},
                                **{f"dynamic_{k}": v for k, v in dynamic_band.items()}})
    band_rows = []
    for lo in SMALL_BAND_LO:
        label = f"{lo + 1}-3000"
        for allocation_name, store in (("固定基准资本配比", fixed_band),
                                       ("重估滚动资本配比", dynamic_band)):
            sample = store[label].loc[band_common]
            base_band = store["1001-3000"].loc[band_common]
            lo_ci, median_ci, hi_ci = boot_diff(sample, base_band)
            row_metrics = metrics(sample)
            band_rows.append(dict(区间=label, 资本配比=allocation_name,
                                  是否开发段选中=label == selected,
                                  **row_metrics,
                                  夏普差对1001_3000=row_metrics["夏普"] - metrics(base_band)["夏普"],
                                  配对区块CI下界=lo_ci, 配对区块CI中位=median_ci,
                                  配对区块CI上界=hi_ci,
                                  评估起点=band_common.min(), 评估终点=band_common.max()))
    band_table = pd.DataFrame(band_rows)
    selection_table = selection_table.reset_index(names="区间")
    selection_table["是否选中"] = selection_table["区间"].eq(selected)
    selection_table["选中lo"] = selected_lo
    concentrations = concentration_table({"等权": variants[baseline][2],
                                          "市值权": variants[cap_key][2]})
    return weighting_table, concentrations, selection_table, band_table


def main():
    from exp_combo_methods import build_leg_variants

    print("[1/4] 一次数据加载构造预登记变体 ...", flush=True)
    variants = build_leg_variants(variants=VARIANTS, books=True)
    print("[2/4] 市值加权对照 ...", flush=True)
    weighting, concentrations, selection, bands = analyse(variants)
    RESULTS.mkdir(parents=True, exist_ok=True)
    weighting.to_csv(RESULTS / "exp_fiveleg_stock_weighting.csv", index=False)
    concentrations.to_csv(RESULTS / "exp_fiveleg_stock_weighting_concentration.csv", index=False)
    selection.to_csv(RESULTS / "exp_fiveleg_small_band_selection.csv", index=False)
    bands.to_csv(RESULTS / "exp_fiveleg_small_band.csv", index=False)
    print(weighting.round(4).to_string(index=False), flush=True)
    print(concentrations.round(4).to_string(index=False), flush=True)
    print("[3/4] 小盘区间开发/确认 ...", flush=True)
    print(selection.round(4).to_string(index=False), flush=True)
    print("[4/4] 2015+完整五腿区间对照 ...", flush=True)
    print(bands.round(4).to_string(index=False), flush=True)
    print("已存 exp_fiveleg_stock_weighting / small_band_selection / small_band CSV", flush=True)


if __name__ == "__main__":
    main()
