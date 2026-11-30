"""Deterministic timing regressions for deferred five-sleeve execution."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from holdings_ledger import Month, combined_net, freq_dates, scaled_core, target_book
from factor_eval import forward_returns_delayed


def test_generic_target_next_close_and_carry():
    days = pd.bdate_range("2020-01-02", "2020-04-30")
    me = freq_dates(days, "M")
    cols = pd.Index([11, 22])
    ret = pd.DataFrame(0.0, index=days, columns=cols)

    jan_entry = days[days.get_loc(me[0]) + 1]
    jan_after = days[days.get_loc(me[0]) + 2]
    feb_entry = days[days.get_loc(me[1]) + 1]
    ret.loc[jan_entry, 11] = 1.00   # decision-to-execution move must not be earned
    ret.loc[jan_after, 11] = 0.10
    ret.loc[feb_entry, 11] = 0.20   # old inventory earns this before the switch
    ret.loc[feb_entry, 22] = 0.50   # new target must not earn its entry-day move
    close = (1.0 + ret).cumprod() * 100.0
    univ = pd.DataFrame(True, index=me, columns=cols)
    d = SimpleNamespace(close=close, ret=ret, univ=univ)
    targets = {me[0]: pd.Series({11: 1.0}), me[1]: pd.Series({22: 1.0})}
    book = target_book(d, lambda t, i: targets.get(t, pd.Series(dtype=float)),
                       me[:2], cost=0.0, execution_prices=close,
                       execution_clock="next_close")

    np.testing.assert_allclose(book[me[0]].gross, 1.1 * 1.2 - 1.0)
    np.testing.assert_allclose(book[me[0]].overnight_carry, 1.1 * 0.2)
    assert book[me[0]].execution_clock == "next_close"
    np.testing.assert_allclose(book[me[1]].gross, 0.0)
    # Natural-month reporting splits the post-decision/pre-execution return.
    weights = pd.DataFrame({"ipca": 1.0}, index=me[:2])
    realised = combined_net({"ipca": book}, weights, cost=0.0)
    np.testing.assert_allclose(realised.values, [0.10, 0.20], atol=1e-12)


def test_scaled_core_preserves_boundary_carry():
    t = pd.Timestamp("2020-01-31")
    m = Month(0.20, pd.Series({11: 1.0}), pd.Series({11: 1.2}),
              internal_cost=0.01, internal_turnover=0.03,
              overnight_carry=0.05, execution_clock="next_close")
    out = scaled_core({t: m}, pd.Series({t: 0.5}), pd.Series({t: 0.4}),
                      pd.Series({t: 0.10}), pd.Series({t: 0.03}))[t]
    np.testing.assert_allclose(out.gross, 0.5 * 0.20 - 0.2 * 0.10)
    np.testing.assert_allclose(out.overnight_carry, 0.5 * 0.05 - 0.2 * 0.03)
    np.testing.assert_allclose([out.internal_cost, out.internal_turnover], [0.005, 0.015])
    assert out.execution_clock == "next_close"


def test_delayed_model_label():
    days = pd.bdate_range("2020-01-02", "2020-04-30")
    formations = freq_dates(days, "M")
    returns = pd.DataFrame(0.0, index=days, columns=[11])
    first_execution = days.get_loc(formations[0]) + 1
    returns.iloc[first_execution, 0] = 9.0       # unavailable before next-close execution
    returns.iloc[first_execution + 1, 0] = 0.10
    next_execution = days.get_loc(formations[1]) + 1
    returns.iloc[next_execution, 0] = 0.20       # earned before exiting at that close
    data = SimpleNamespace(rebal=formations, ret=returns)
    delayed = forward_returns_delayed(data)
    np.testing.assert_allclose(delayed.iloc[0, 0], 1.1 * 1.2 - 1.0)
    assert pd.isna(delayed.iloc[-1, 0])


if __name__ == "__main__":
    test_generic_target_next_close_and_carry()
    test_scaled_core_preserves_boundary_carry()
    test_delayed_model_label()
    print("PASS deferred target execution, natural-month carry and scaled hedge carry")
