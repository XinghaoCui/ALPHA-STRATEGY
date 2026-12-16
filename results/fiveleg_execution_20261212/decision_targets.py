"""Intended equity book at decision close, before next-close price screening."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fiveleg_variant_utils import daily_returns_from_targets
from momentum_targetvol import realized_vol


def raw_ipca_targets(path) -> dict:
    raw = pd.read_csv(path, usecols=["date", "permno", "target_weight"], parse_dates=["date"])
    if raw.duplicated(["date", "permno"]).any() or not np.isfinite(raw.target_weight).all():
        raise ValueError("Malformed production IPCA target file")
    return {t: frame.set_index("permno").target_weight for t, frame in raw.groupby("date")}


def mark_carry(d, earlier, t, position: pd.Series) -> pd.Series:
    days = d.ret.index
    left, right = days.get_loc(earlier) + 2, days.get_loc(t) + 1
    if left > right:
        raise ValueError("Prior sleeve execution has not occurred")
    ret = d.ret.iloc[left:right].reindex(columns=position.index).fillna(0.)
    end = position * (1 + ret).prod()
    # At a quarter carry boundary the earlier monthly start already includes
    # any opening charge in the preceding NAV, so normalize only by drift.
    nav = 1 + float((end - position).sum())
    if not np.isfinite(nav) or nav <= 0:
        raise ValueError("Non-positive sleeve NAV on formation close")
    return end / nav


def intended_net_shorts(d, books, weights, target_map, ibes_targets, old_ipca):
    core_targets = target_map["core"]
    daily = daily_returns_from_targets(core_targets, d.ret, d.rebal, execution_lag=1)
    sigma = realized_vol(daily, weights.index, 126)
    lev = (0.12 / sigma).clip(upper=1.5).where(sigma.notna(), 1.0)
    raw = {"core": core_targets, "ibes": ibes_targets, "ipca": old_ipca,
           "wq40Q": target_map["wq40Q"], "neissQ": target_map["neissQ"]}
    by_date = {}
    for t, row in weights.iterrows():
        sleeves = []
        for key, targets in raw.items():
            w = row[key]
            if not w:
                continue
            if t in targets:
                position = targets[t]
            elif key in {"wq40Q", "neissQ"}:
                prev_t = d.rebal[d.rebal.get_loc(t) - 1]
                # A previous start may use that previous execution close, now observable.
                position = mark_carry(d, prev_t, t, books[key][prev_t].target)
            elif key == "ibes":
                position = pd.Series(dtype=float)
            else:
                raise ValueError(f"No intended {key} equity book at {t}")
            scale = float(lev.loc[t]) if key == "core" else 1.0
            sleeves.append(position * (scale * w))
        target = pd.concat(sleeves).groupby(level=0, sort=False).sum()
        by_date[t] = target.loc[target.lt(-1e-12)]
    return by_date
