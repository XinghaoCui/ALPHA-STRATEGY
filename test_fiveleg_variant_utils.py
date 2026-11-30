"""Deterministic gates for five-sleeve weighting and band experiments."""
import numpy as np
import pandas as pd

from fiveleg_variant_utils import (candidate_bands, concentration,
                                   daily_returns_from_targets, decile_target,
                                   select_band_chronologically)


def test_decile_weights():
    columns = pd.Index(range(100))
    signal = pd.Series(np.arange(100.0), index=columns)
    size = pd.Series(np.arange(1.0, 101.0), index=columns)
    eligible = pd.Series(True, index=columns)
    equal = decile_target(signal, eligible, columns, size, "equal")
    cap = decile_target(signal, eligible, columns, size, "cap")
    for target in (equal, cap):
        np.testing.assert_allclose(target[target > 0].sum(), 1.0)
        np.testing.assert_allclose(target[target < 0].sum(), -1.0)
        assert len(target) == 20 and np.isfinite(target).all()
    assert equal.loc[99] == equal.loc[90]
    assert cap.loc[99] > cap.loc[90]
    assert abs(cap.loc[9]) > abs(cap.loc[0])
    # Future returns are absent from the function contract and cannot affect targets.
    altered = decile_target(signal, eligible, columns, size, "cap")
    pd.testing.assert_series_equal(cap, altered)


def test_invalid_cap_and_concentration():
    columns = pd.Index(range(100))
    signal = pd.Series(np.arange(100.0), index=columns)
    size = pd.Series(1.0, index=columns)
    size.loc[99] = np.nan
    size.loc[0] = -1
    target = decile_target(signal, True, columns, size, "cap")
    assert 99 not in target.index and 0 not in target.index
    stats = concentration(target)
    assert stats["多头有效名数"] > 1 and stats["空头有效名数"] > 1


def test_bands_and_chronology():
    bands = candidate_bands()
    assert bands["1-3000"] == (0, 3000)
    assert bands["2001-3000"] == (2000, 3000)
    dates = pd.date_range("2000-01-31", "2019-12-31", freq="ME")
    rng = np.random.default_rng(7)
    values = pd.DataFrame({
        "1-3000": rng.normal(0.001, 0.02, len(dates)),
        "1001-3000": rng.normal(0.001, 0.02, len(dates)),
    }, index=dates)
    values.loc[:"2009-12-31", "1001-3000"] += 0.02
    selected, diagnostics = select_band_chronologically(values)
    assert selected == "1001-3000"
    changed_future = values.copy()
    changed_future.loc["2015-01-01":, "1-3000"] += 10
    selected2, diagnostics2 = select_band_chronologically(changed_future)
    assert selected2 == selected
    pd.testing.assert_frame_equal(diagnostics, diagnostics2)


def test_daily_risk_series_uses_same_targets_and_delay():
    days = pd.bdate_range("2020-01-01", "2020-04-30")
    rebal = pd.DatetimeIndex(days.to_series().groupby(days.to_period("M")).max())
    returns = pd.DataFrame(0.0, index=days, columns=[1, 2])
    jan_next = days.get_loc(rebal[0]) + 1
    returns.iloc[jan_next, 0] = 9.0       # execution day is earned by cash/old target
    returns.iloc[jan_next + 1, 0] = 0.1  # first day earned by new target
    feb_next = days.get_loc(rebal[1]) + 1
    returns.iloc[feb_next, 0] = 0.2       # old target earns through switch close
    returns.iloc[feb_next, 1] = 0.5       # new target 2 does not earn its switch day
    targets = {rebal[0]: pd.Series({1: 1.0}), rebal[1]: pd.Series({2: 1.0})}
    series = daily_returns_from_targets(targets, returns, rebal, execution_lag=1)
    assert rebal[0] not in series.index and days[jan_next] not in series.index
    np.testing.assert_allclose(series.loc[days[jan_next + 1]], 0.1)
    np.testing.assert_allclose(series.loc[days[feb_next]], 0.2)
    assert 0.5 not in series.values

    # Fixed shares drift between trades. After stock 1 gains 10%, its next-day
    # contribution is 1.1/1.1 of NAV, rather than a silently rebalanced weight.
    returns2 = pd.DataFrame(0.0, index=days, columns=[1, 2])
    returns2.iloc[jan_next + 1, 0] = 0.10
    returns2.iloc[jan_next + 2, 0] = 0.10
    two_names = {rebal[0]: pd.Series({1: 0.5, 2: 0.5})}
    drifted = daily_returns_from_targets(two_names, returns2, rebal, execution_lag=1)
    np.testing.assert_allclose(drifted.loc[days[jan_next + 1]], 0.05)
    np.testing.assert_allclose(drifted.loc[days[jan_next + 2]], 0.055 / 1.05)


if __name__ == "__main__":
    test_decile_weights()
    test_invalid_cap_and_concentration()
    test_bands_and_chronology()
    test_daily_risk_series_uses_same_targets_and_delay()
    print("PASS: cap weights, concentration, chronological band selection and delayed daily risk series")
