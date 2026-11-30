"""Regression gate for WQ40 point-in-time price-level ranks."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from characteristics_alpha4 import crsp_daily_chars_alpha4


def fixture(adjusted_scale=1.0):
    days = pd.bdate_range("2020-01-02", periods=20)
    names = pd.Index(np.arange(10000, 10060), name="permno")
    raw_high = np.tile(np.linspace(5.0, 80.0, len(names)), (len(days), 1))
    adjusted = raw_high.copy()
    adjusted[:, 0] *= adjusted_scale
    volume = np.tile(np.linspace(1e5, 6e6, len(names))[::-1], (len(days), 1))
    close = pd.DataFrame(10.0, index=days, columns=names)
    d = SimpleNamespace(
        close=close,
        ret=pd.DataFrame(0.0, index=days, columns=names),
        mcap=pd.DataFrame(1e6, index=days, columns=names),
        ff=pd.DataFrame({"mktrf": 0.0}, index=days),
        rebal=pd.DatetimeIndex([days[-1]]),
        univ=pd.DataFrame(True, index=[days[-1]], columns=names),
    )
    frames = {
        "adjopen": close.to_numpy(),
        "adjhigh": adjusted,
        "adjlow": close.to_numpy(),
        "high": raw_high,
        "vol": volume,
        "turnover": volume / 1e8,
    }
    rows = []
    for field, values in frames.items():
        block = pd.DataFrame(values, index=days, columns=names).stack().rename(field)
        rows.append(block)
    px = pd.concat(rows, axis=1).reset_index().rename(columns={"level_0": "date"})
    return d, px


def compute(adjusted_scale):
    d, px = fixture(adjusted_scale)
    with patch("characteristics_alpha4.load_crsp", return_value=px):
        return crsp_daily_chars_alpha4(d)["wq_alpha40"]


if __name__ == "__main__":
    reference = compute(1.0)
    changed_adjusted_history = compute(0.01)
    pd.testing.assert_frame_equal(reference, changed_adjusted_history)
    assert reference.notna().any().any()
    print("PASS WQ40 uses raw point-in-time high; future adjusted-level rewrites do not alter history")
