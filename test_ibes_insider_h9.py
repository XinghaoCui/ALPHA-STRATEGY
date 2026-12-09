"""Synthetic gates for H9 IBES confirmation and risk handling."""
from __future__ import annotations

import numpy as np
import pandas as pd

import research_ibes_insider_h9 as h9


def test_confirm_keeps_base_names_and_budget():
    ids = pd.Index(range(100, 200))
    signal = pd.Series(np.arange(100, dtype=float), index=ids)
    eligible = pd.Series(True, index=ids)
    base = h9.ibes_target(signal, eligible)
    buy = pd.Series({190: 1, 191: 1, 115: 1})
    sell = pd.Series({191: 1})
    got = h9.confirm_target(signal, eligible, buy, sell)
    assert got.index.equals(base.index)
    assert np.isclose(got.loc[got.gt(0)].sum(), 1.0)
    assert np.isclose(got.loc[got.lt(0)].sum(), -1.0)
    assert got.loc[190] > base.loc[190]
    assert np.isclose(got.loc[191] / got.loc[195], 1.0)
    pd.testing.assert_series_equal(got.loc[got.lt(0)], base.loc[base.lt(0)])
    same = h9.confirm_target(signal, eligible, pd.Series(dtype=float), pd.Series(dtype=float))
    pd.testing.assert_series_equal(same, base)


def test_guard_removes_only_confirmed_buys_and_preserves_short_budget():
    ids = pd.Index(range(200, 400))
    signal = pd.Series(np.arange(200, dtype=float), index=ids)
    eligible = pd.Series(True, index=ids)
    buy = pd.Series({200: 1, 201: 1, 399: 1})
    sell = pd.Series({201: 1})
    base = h9.ibes_target(signal, eligible)
    got = h9.guard_target(signal, eligible, buy, sell)
    assert 200 not in got.index and 201 in got.index
    assert 399 in got.index
    assert np.isclose(got.loc[got.gt(0)].sum(), 1.0)
    assert np.isclose(got.loc[got.lt(0)].sum(), -1.0)
    assert len(got.loc[got.lt(0)]) == len(base.loc[base.lt(0)]) - 1


def test_guard_leaves_candidate_cash_below_minimum_short_count():
    ids = pd.Index(range(100, 200))
    signal = pd.Series(np.arange(100, dtype=float), index=ids)
    eligible = pd.Series(True, index=ids)
    base = h9.ibes_target(signal, eligible)
    buys = pd.Series({name: 1 for name in base.loc[base.lt(0)].index})
    got = h9.guard_target(signal, eligible, buys, pd.Series(dtype=float))
    assert got.empty


def test_size_tail_has_balanced_group_budgets():
    ids = pd.Index(range(500))
    signal = pd.Series(np.arange(500, dtype=float), index=ids)
    caps = pd.Series(np.arange(500, 1000, dtype=float), index=ids)
    eligible = pd.Series(True, index=ids)
    got = h9.size_tail_target(signal, eligible, caps)
    bins = pd.qcut(caps.rank(method='first'), 5, labels=False)
    assert np.isclose(got.loc[got.gt(0)].sum(), 1.0)
    assert np.isclose(got.loc[got.lt(0)].sum(), -1.0)
    for group in range(5):
        ix = bins.index[bins.eq(group)]
        assert np.isclose(got.reindex(ix).clip(lower=0).sum(), .2)
        assert np.isclose(-got.reindex(ix).clip(upper=0).sum(), .2)
