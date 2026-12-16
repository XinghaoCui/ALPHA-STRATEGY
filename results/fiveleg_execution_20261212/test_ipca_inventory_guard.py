from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from ipca_inventory_guard import OTHER, _build_challenger, build_challenger


def _case(tmp_path, weights=None):
    days = pd.bdate_range("2014-01-01", periods=285)
    prev, t = days[250], days[275]
    ids = pd.Index([101, 102, 103, 104, 105, 106], name="permno")
    beta = np.array([0.2, 0.5, 1.2, 0.3, 0.7, 1.5])
    mkt = 0.01 * np.sin(np.arange(len(days)))
    ret = pd.DataFrame(mkt[:, None] * beta, index=days, columns=ids)
    ret.loc[days[276]:] = np.inf  # No execution-day or later data may be consulted.
    d = SimpleNamespace(ret=ret, rebal=pd.DatetimeIndex([prev, t]),
                        ff=pd.DataFrame({"rf": 0.0, "mktrf": mkt}, index=days))
    start = pd.Series([0.20, 0.08, 0.10, -0.10, -0.17, -0.05], index=ids)
    month = SimpleNamespace(execution_clock="next_close", end_value=object(),
                            target=pd.concat([start, pd.Series({"index_future": -0.8})]))
    books = {leg: {} for leg in OTHER}
    books["core"] = {prev: month, t: object()}
    W = pd.DataFrame({"core": 0.5, "ibes": 0.0, "wq40Q": 0.0,
                      "neissQ": 0.0, "ipca": 0.5}, index=d.rebal[1:])
    art = {"z": {t: (ids.to_numpy(), np.ones((len(ids), 19)))}}
    if weights is None:
        weights = [1/6, 1/6, 1/6, -1/6, -1/6, -1/6]
    anchor = pd.Series(weights, index=ids, name="target_weight")
    path = tmp_path / "raw.csv"
    anchor.reset_index().assign(date=t, end_weight="unused").to_csv(path, index=False)
    return (d, books, W, art, _risk, path), anchor, start, beta


def _risk(art, t, K, ids):
    assert K == 6
    B = np.zeros((len(ids), K))
    B[:, 0] = 0.005 * (ids - 100)
    return B, np.eye(K), np.full(len(ids), 0.01)


def test_anchor_identity_timing_and_exposures(tmp_path):
    args, raw, start, beta = _case(tmp_path)
    d = args[0]
    t = args[2].index[0]
    identity, base = _build_challenger(*args, limit=0.0)
    goal, log = build_challenger(*args)
    base, log = base.set_index("formation_date"), log.set_index("formation_date")
    pd.testing.assert_series_equal(identity[t], raw, check_exact=True)
    assert base.at[t, "reason"] == "limit_zero"
    assert log.at[t, "reason"] == "adjusted"
    assert log.at[t, "prior_execution"] == d.ret.index[251]
    assert log.at[t, "drift_sessions"] == 24
    marked = start * (1.0 + d.ret.iloc[252:276]).prod()
    h = (0.5 * start.abs().sum() / marked.abs().sum()) * marked
    p0, p1 = h + 0.5 * raw, h + 0.5 * goal[t]
    delta = goal[t] - raw
    pd.testing.assert_index_equal(goal[t].index, raw.index)
    np.testing.assert_array_equal(np.sign(goal[t]), np.sign(raw))
    np.testing.assert_allclose([goal[t].abs().sum(), goal[t].sum(), delta @ beta, p1.abs().sum()],
                               [raw.abs().sum(), raw.sum(), 0.0, p0.abs().sum()], rtol=0, atol=1e-10)
    assert 0.0 < delta.abs().sum() <= 0.1 * raw.abs().sum()
    f = 0.005 * (raw.index.to_numpy() - 100)
    for label, x, p in (("before", raw, p0), ("after", goal[t], p1)):
        np.testing.assert_allclose(log.at[t, f"cross_cov_{label}"], 0.5 * ((x @ f) * (h @ f) + 0.01 * (x @ h)))
        np.testing.assert_allclose(log.at[t, f"stock_var_{label}"], (p @ f)**2 + 0.01 * (p @ p))
    assert log.at[t, "cross_cov_after"] < log.at[t, "cross_cov_before"]
    assert log.at[t, "stock_var_after"] <= log.at[t, "stock_var_before"]


def test_eighty_percent_is_insufficient(tmp_path):
    args, raw, _, _ = _case(tmp_path, [0.2, 0.2, 0.2, -0.2, -0.2, 0.0])
    t = args[2].index[0]
    args[3]["z"][t] = (raw.index.delete(0).to_numpy(), np.ones((5, 19)))
    goal, log = build_challenger(*args)
    log = log.set_index("formation_date")
    pd.testing.assert_series_equal(goal[t], raw, check_exact=True)
    assert log.at[t, "reason"] == "insufficient_joint_coverage"
    np.testing.assert_allclose(log.at[t, "joint_coverage_leg"], 0.80)


def test_unknown_beta_names_are_frozen(tmp_path):
    args, raw, _, _ = _case(tmp_path)
    t = args[2].index[0]
    missing = raw.index[-1]
    args[0].ret.loc[:args[0].ret.index[249], missing] = np.nan
    goal, log = build_challenger(*args)
    log = log.set_index("formation_date")
    assert log.at[t, "reason"] == "adjusted"
    assert 0.8 < log.at[t, "joint_coverage_leg"] < 1.0
    assert goal[t].loc[missing] == raw.loc[missing]


def test_duplicate_raw_security_fails(tmp_path):
    args, _, _, _ = _case(tmp_path)
    raw = pd.read_csv(args[-1])
    pd.concat([raw, raw.iloc[:1]]).to_csv(args[-1], index=False)
    with unittest.TestCase().assertRaisesRegex(ValueError, "Malformed raw K9"):
        build_challenger(*args)


def load_tests(loader, standard_tests, pattern):
    for test in (test_anchor_identity_timing_and_exposures, test_eighty_percent_is_insufficient,
                 test_unknown_beta_names_are_frozen, test_duplicate_raw_security_fails):
        def with_temp(test=test):
            with TemporaryDirectory() as tmp:
                test(Path(tmp))
        standard_tests.addTest(unittest.FunctionTestCase(with_temp, description=test.__name__))
    return standard_tests
