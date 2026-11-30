"""Deterministic gates for cap search and nested IPCA refit chronology."""
from __future__ import annotations

import numpy as np
import pandas as pd

from walkforward_protocol import (
    CAP_CANDIDATES,
    apply_chosen_returns,
    capped_inverse_vol_asof,
    next_execution_dates,
    observed_before,
    refit_window,
    return_realization_dates,
    rolling_parameter_choice,
)


def fixture(n_months=144, seed=19):
    days = pd.bdate_range("2010-01-01", "2023-02-10")
    formations = pd.DatetimeIndex(
        days.to_series().groupby(days.to_period("M")).max().iloc[:n_months].values
    )
    realized = return_realization_dates(formations, days, lag=1)
    rng = np.random.default_rng(seed)
    returns = pd.DataFrame(
        rng.normal(0.004, 0.025, (len(formations), len(CAP_CANDIDATES))),
        index=formations,
        columns=CAP_CANDIDATES,
    )
    return days, formations, realized, returns


def test_next_session_and_realization():
    days, formations, realized, _ = fixture()
    execution = next_execution_dates(formations, days)
    assert (execution.dropna().values > execution.dropna().index.values).all()
    assert realized.iloc[0] == execution.iloc[1]
    decision = formations[60]
    # Previous formation's position exits only after this decision close, so its
    # outcome is unavailable.  The position formed two months ago is observable.
    assert realized.iloc[59] > decision
    assert realized.iloc[58] <= decision


def test_future_and_unrealized_perturbations_do_not_change_choice():
    _, formations, realized, returns = fixture()
    choice = rolling_parameter_choice(returns, realized, formations, reestimate_months=1)
    k = 100
    changed = returns.copy()
    changed.loc[realized.gt(formations[k])] += 100.0
    choice_changed = rolling_parameter_choice(changed, realized, formations, reestimate_months=1)
    np.testing.assert_allclose(choice.iloc[k], choice_changed.iloc[k], equal_nan=True)
    # A bad formation-index filter would include k-1 although its next-open exit
    # has not occurred.  Changing it must leave the decision unchanged here.
    changed2 = returns.copy()
    changed2.iloc[k - 1, -1] = -100.0
    choice_changed2 = rolling_parameter_choice(changed2, realized, formations, reestimate_months=1)
    np.testing.assert_allclose(choice.iloc[k], choice_changed2.iloc[k], equal_nan=True)
    weights = capped_inverse_vol_asof(returns.iloc[:, :3], realized, formations, min_obs=12)
    weights_changed = capped_inverse_vol_asof(changed2.iloc[:, :3], realized, formations, min_obs=12)
    np.testing.assert_allclose(weights.iloc[k], weights_changed.iloc[k], equal_nan=True)
    np.testing.assert_allclose(weights.dropna(how="all").sum(axis=1), 1.0, atol=1e-12)
    # Mutation control. A formation-index shortcut includes k-1 and therefore
    # reacts to the deliberately enormous, still-open observation.
    bad_before = returns.iloc[:k].tail(60)
    bad_after = changed2.iloc[:k].tail(60)
    bad_pick_before = float((bad_before.mean() / bad_before.std()).idxmax())
    bad_pick_after = float((bad_after.mean() / bad_after.std()).idxmax())
    assert bad_pick_before != bad_pick_after, "Mutation was too weak to expose formation-date leakage"


def test_nested_windows_use_only_realized_outcomes():
    _, formations, realized, _ = fixture()
    decision = formations[130]
    expanding = refit_window(formations, realized, decision, None, 36)
    rolling5 = refit_window(formations, realized, decision, 60, 24, min_train_months=36)
    rolling10 = refit_window(formations, realized, decision, 120, 36)
    assert expanding is not None and rolling5 is not None and rolling10 is not None
    for window in (expanding, rolling5, rolling10):
        assert window.refit.max() <= formations[128]
        assert realized.loc[window.refit].le(decision).all()
        assert window.inner_train.max() < window.validation.min()
        assert window.inner_train.union(window.validation).equals(window.refit)
    assert len(rolling5.refit) == 60 and len(rolling10.refit) == 120
    bad_refit = formations[formations < decision]
    assert bad_refit.max() == formations[129] and bad_refit.max() not in expanding.refit


def test_choice_application_and_alignment_guards():
    _, formations, realized, returns = fixture()
    choice = rolling_parameter_choice(returns, realized, formations)
    out = apply_chosen_returns(returns, choice)
    for t, cap in choice.dropna().items():
        assert out.loc[t] == returns.loc[t, cap]
    bad = realized.copy()
    bad.index = bad.index + pd.Timedelta(days=1)
    try:
        observed_before(returns, bad, formations[-1])
    except ValueError:
        pass
    else:
        raise AssertionError("Misaligned outcome timestamps were accepted")


if __name__ == "__main__":
    test_next_session_and_realization()
    test_future_and_unrealized_perturbations_do_not_change_choice()
    test_nested_windows_use_only_realized_outcomes()
    test_choice_application_and_alignment_guards()
    print("PASS next-session realization, cap selection, nested windows, alignment guards")
