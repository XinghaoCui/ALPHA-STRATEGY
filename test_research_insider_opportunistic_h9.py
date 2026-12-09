"""Lightweight synthetic gates for the H9 insider mechanism research."""
from __future__ import annotations

import numpy as np
import pandas as pd

import research_insider_opportunistic_h9 as h9


def test_source_order_duplicate_and_cross_year_warmup_boundaries():
    h9.selftest_source_order_dedup()
    h9.selftest_history_warmup()


def test_rolling_class_requires_each_of_three_prior_calendar_years():
    prior = {2007: {2, 8}, 2008: {2}, 2009: {2, 11}}
    assert h9._rolling_class(prior, 2010) == "routine"

    prior[2008] = {3}
    assert h9._rolling_class(prior, 2010) == "opportunistic"

    assert h9._rolling_class({2007: {2}, 2009: {2}}, 2010) == "unclassified"
    assert h9._history_years(2010) == (2007, 2008, 2009)


def test_h6_gate_uses_lag30_feature_rows_and_matches_active_controls():
    formation = pd.Timestamp("2010-01-29")
    ids = pd.Index([10, 20, 30, 40, 50], name="permno")
    universe = pd.DataFrame(True, index=pd.DatetimeIndex([formation]), columns=ids)
    frame = pd.DataFrame(
        {
            "permno": ids,
            "signal_month": [formation] * len(ids),
            "buy_count": [1, 0, 0, 0, 0],
            "sell_count": [0, 1, 0, 0, 0],
        }
    )
    reference = pd.DataFrame(
        [
            {"formation_date": formation, "lag": 30, "feature": "buy_count",
             "direction": 1, "n_active": 1, "n_control": 3},
            {"formation_date": formation, "lag": 30, "feature": "sell_count",
             "direction": -1, "n_active": 1, "n_control": 3},
            # These rows must not alter the lag-30 comparison.
            {"formation_date": formation, "lag": 7, "feature": "buy_count",
             "direction": 1, "n_active": 99, "n_control": 99},
            {"formation_date": formation, "lag": 30, "feature": "other",
             "direction": 0, "n_active": 99, "n_control": 99},
        ]
    )

    got = h9.assert_h6_ordinary_counts(
        frame, universe, reference, expected_months=1,
    )
    assert set(got.feature) == {"buy_count", "sell_count"}
    assert got.status.eq("passed").all()


def test_ibes6_guard_blocks_only_eligible_short_buys_and_renormalizes():
    rebal = pd.DatetimeIndex(
        ["2015-01-30", "2015-02-27", "2015-03-31"]
    )
    formation = rebal[0]
    long_ids = list(range(100, 122))
    short_ids = list(range(200, 222))
    base = pd.Series(
        [1.0 / len(long_ids)] * len(long_ids)
        + [-1.0 / len(short_ids)] * len(short_ids),
        index=long_ids + short_ids,
    )
    targets = {formation: base}
    source = pd.DataFrame(
        {
            "signal_month": [formation, formation, formation],
            "permno": [short_ids[0], short_ids[1], long_ids[0]],
            "opportunistic_buy_count": [1, 1, 1],
            "sell_count": [0, 1, 0],
        }
    )

    guarded, counts = h9._guard_ibes6_targets(
        targets, source, "opportunistic_buy_count", rebal,
    )
    got = guarded[formation]
    assert short_ids[0] not in got.index
    assert short_ids[1] in got.index  # a buy followed by a sale is not a guard
    assert long_ids[0] in got.index
    assert np.isclose(got.loc[got.gt(0)].sum(), 1.0)
    assert np.isclose(-got.loc[got.lt(0)].sum(), 1.0)
    assert counts.loc[0, "n_short_blocked"] == 1
    assert bool(counts.loc[0, "candidate_tradeable"])


def test_ibes6_guard_leaves_budget_cash_if_fewer_than_twenty_shorts_remain():
    rebal = pd.DatetimeIndex(
        ["2015-01-30", "2015-02-27", "2015-03-31"]
    )
    formation = rebal[0]
    base = pd.Series({1: 0.5, 2: 0.5, 3: -0.5, 4: -0.5})
    source = pd.DataFrame(
        {
            "signal_month": [formation],
            "permno": [3],
            "routine_buy_count": [1],
            "sell_count": [0],
        }
    )

    guarded, counts = h9._guard_ibes6_targets(
        {formation: base}, source, "routine_buy_count", rebal,
    )
    assert guarded[formation].empty
    assert not bool(counts.loc[0, "candidate_tradeable"])

def test_summary_subperiods_follow_realized_month_across_year_end():
    formation = pd.to_datetime(
        ["2019-10-31", "2019-11-29", "2019-12-31", "2020-01-31"]
    )
    realized = pd.to_datetime(
        ["2019-11-29", "2019-12-31", "2020-01-31", "2020-02-28"]
    )
    rows = []
    for variant, offset in (("base5", 0.0), ("rolling_test", 0.001)):
        for i, (formed, realized_month) in enumerate(zip(formation, realized)):
            rows.append({
                "formation_date": formed, "realized_month": realized_month,
                "variant": variant, "total_net": 0.01 + offset + i * 0.001,
                "rf": 0.001, "mkt": 0.002 + i * 0.001,
                "turnover": 0.1, "trade_cost": 0.0001,
                "borrow_fee": 0.0002, "n_long": 20, "n_short": 20,
            })

    summary = h9._summarize(pd.DataFrame(rows))
    candidate = summary.loc[summary.variant.eq("rolling_test")]
    counts = candidate.set_index("period").months.to_dict()
    assert counts == {"all": 4, "early": 2, "late": 2}

def test_parquet_date_objects_are_normalized_before_signal_assignment():
    h9.selftest_date_object_normalization()
