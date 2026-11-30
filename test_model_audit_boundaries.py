"""Small deterministic regressions for model eligibility, disclosures and portfolio accounting."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
from characteristics import build_panel, standardize, _to_rebal_frame
from characteristics_alpha import _monthly_from_daily
from data_loader import merge_comp_crsp
from factor_eval import evaluate
from ipca_portfolio import period_ledger
from characteristics_pead import build_sue_panel


def test_eligibility():
    dates = pd.to_datetime(["2020-03-31", "2020-04-30", "2020-05-29"])
    cols = np.arange(60)
    score = pd.DataFrame(np.tile(cols, (3, 1)), index=dates, columns=cols)
    d = SimpleNamespace(close=score, univ=score.ge(0), rebal=dates, mcap=score + 1)
    y = score * .0001
    def features():
        _, eligible, names, _ = build_panel(d, y, {"size": score})
        return standardize(eligible, names)[["t", "permno", "size"]]
    ref = features()
    y.iloc[0, -1] = np.nan
    pd.testing.assert_frame_equal(ref, features())
    y.iloc[-1] = np.nan
    assert list(evaluate(score, d, y, "fixture", pit_selection=True)["ls_series"].index) == list(dates[:-1])
    monthly = _monthly_from_daily(d, y)
    assert monthly.iloc[-1].isna().all() and monthly.iloc[0, 0] == 0


def test_disclosures():
    dates = pd.to_datetime(["2002-03-15", "2002-03-28", "2002-04-01", "2002-06-28"])
    comp = pd.DataFrame({"gvkey": ["a", "a"], "datadate": pd.to_datetime(["2001-12-31", "2002-03-31"]),
                         "rdq": pd.to_datetime(["2002-03-29", "2002-06-27"]), "cash": [2, 7]})
    links = pd.DataFrame({"gvkey": ["a", "a"], "permno": [1, 2],
                          "linkdt": pd.to_datetime(["1990-01-01", "2002-01-01"]),
                          "linkenddt": pd.to_datetime(["2001-12-31", "2010-12-31"])})
    me = pd.MultiIndex.from_product([dates, [1, 2]], names=["date", "permno"]).to_frame(index=False)
    out = merge_comp_crsp(comp, me, freq="q", link=links).pivot(index="date", columns="permno", values="cash")
    out = _to_rebal_frame(out, SimpleNamespace(rebal=dates, close=pd.DataFrame(columns=[1, 2])))
    assert out.iloc[:2].isna().all().all() and out.loc[dates[2], 1] == 2 and out.loc[dates[3], 2] == 7


def test_late_sue_reference():
    rows = []
    for n, d in enumerate(pd.date_range("2015-03-31", periods=18, freq="QE")):
        release = d + pd.Timedelta(days=40)
        if n == 10:
            release += pd.Timedelta(days=550)
        rows.append(("a", d, d.year, d.quarter, release, float(n*n)))
    frame = pd.DataFrame(rows, columns=["gvkey", "datadate", "fyearq", "fqtr", "rdq", "ibq"])
    with patch("characteristics_pead.load_comp", return_value=frame.copy()):
        original = build_sue_panel()
    frame.loc[10, "ibq"] = -1000
    with patch("characteristics_pead.load_comp", return_value=frame.copy()):
        changed = build_sue_panel()
    early = original.avail < frame.loc[10, "rdq"]
    assert original.loc[early, "sue"].notna().any()
    pd.testing.assert_frame_equal(original[early], changed[early])


def test_trades():
    w = pd.Series([.5, .5], index=[1, 2])
    ret, t0, end = period_ledger(w, [1., 0.])
    _, t1, _ = period_ledger(w, [0., np.nan], end)
    np.testing.assert_allclose([ret, t0, t1], [.5, .5, 1/6])


if __name__ == "__main__":
    test_eligibility()
    test_disclosures()
    test_late_sue_reference()
    test_trades()
    print("PASS: eligibility, missing months, observed horizon, holiday/midmonth, links, late SUE, turnover")
