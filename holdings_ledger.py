"""Actual holding-period P&L and orders. A month is labelled by its opening decision date."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Month:
    gross: float
    target: pd.Series
    end_value: pd.Series  # signed end-of-period dollars per starting dollar
    internal_cost: float = 0.0
    internal_turnover: float = 0.0
    overnight_carry: float = 0.0  # last close to next open, realized in the following calendar month
    execution_clock: str | None = None


def freq_dates(index, freq):
    index = pd.DatetimeIndex(index)
    if not index.is_monotonic_increasing or not index.is_unique:
        raise ValueError("Trading calendar must be strictly increasing")
    s = index.to_series()
    if freq == "W":
        return pd.DatetimeIndex(s.groupby(index.to_period("W-FRI")).max())
    monthly = pd.DatetimeIndex(s.groupby(index.to_period("M")).max())
    if freq == "M":
        return monthly
    if freq == "Q":
        return monthly[monthly.month % 3 == 0]
    if freq == "SM":
        late = s[s.index.day >= 15]
        return monthly.union(pd.DatetimeIndex(late.groupby(late.index.to_period("M")).min()))
    raise ValueError(f"Unknown frequency {freq}")


def decile_target(signal, eligible, columns):
    w = pd.Series(dtype=float)
    if signal is None:
        return w
    s = pd.Series(signal, index=columns)
    s = s[eligible & np.isfinite(s)]
    if len(s) < 50:
        return w
    group = pd.qcut(s.rank(method="first"), 10, labels=False)
    long, short = s.index[group == 9], s.index[group == 0]
    return pd.concat([pd.Series(1 / len(long), index=long), pd.Series(-1 / len(short), index=short)])


def trade_size(target, previous):
    return float(target.subtract(previous, fill_value=0).abs().sum())


def target_book(d, target_at, rebal, cost=0.001, execution_prices=None,
                execution_clock=None):
    """Fixed-dollar targets between ordered decisions.

    ``target_at(t, i)`` is evaluated on decision date ``t``.  With no
    ``execution_prices`` the target is assumed to trade at that close.  With an
    execution-price panel it trades at row ``i + 1``.  The latter is the safe
    path for targets that use the completed decision-day close/high/volume.

    Close returns use CRSP total returns. At the next open a missing entry remains cash;
    an existing position with no exit open is marked using the close total-return bridge.
    Fees inside a calendar month are charged against cash at the order date.
    """
    days = d.close.index
    me = freq_dates(days, "M")
    rebal = pd.DatetimeIndex(rebal)
    if not rebal.is_monotonic_increasing or not rebal.is_unique or not rebal.isin(days).all():
        raise ValueError("Invalid rebalance dates")
    if execution_prices is None:
        clock = "close" if execution_clock is None else execution_clock
        if clock != "close":
            raise ValueError("A deferred execution clock requires execution prices")
    else:
        clock = "deferred" if execution_clock is None else str(execution_clock)
        if not clock or clock == "close":
            raise ValueError("Deferred execution must use a distinct non-close clock")
        execution_prices = execution_prices.reindex(index=days, columns=d.close.columns)
    calendar = set(rebal)
    prior = pd.Series(dtype=float)
    active = False
    out = {}
    for left, right in zip(me[:-1], me[1:]):
        positions = prior.copy()
        nav, paid, internal_to = 1.0, 0.0, 0.0
        start = positions.copy()
        boundary_cost = 0.0
        carry = 0.0
        i0, i1 = days.get_loc(left), days.get_loc(right)
        for i in range(i0, i1):
            t = days[i]
            if t in calendar:
                target = pd.Series(target_at(t, i), dtype=float)
                if not target.index.is_unique:
                    raise ValueError(f"Duplicate target identifiers at {t}")
                unknown = target.index.difference(d.close.columns)
                if len(unknown):
                    raise ValueError(f"Unknown target identifiers at {t}: {list(unknown[:3])}")
                target = target[np.isfinite(target) & target.ne(0.0)]
                if execution_prices is not None and len(target):
                    # Missing entry receives no allocation; other names retain their targets.
                    px = execution_prices.iloc[i + 1].reindex(target.index)
                    target = target.where(np.isfinite(px) & (px > 0), 0.0)
                desired = target * nav
                if i == i0:
                    start = desired.copy()
                    boundary_cost = cost * trade_size(desired, positions)
                    nav -= boundary_cost
                else:
                    amount = trade_size(desired, positions)
                    paid += cost * amount
                    nav -= cost * amount
                    internal_to += amount / 2
                positions = desired
                active = active or bool(len(target))
            if positions.empty:
                continue
            ret = d.ret.iloc[i + 1].reindex(positions.index).fillna(0.0)
            if execution_prices is not None:
                # Mark a missing exit at the contemporaneous closing mark. Daily
                # total returns bridge marks and preserve dividends/delisting cash.
                p0 = execution_prices.iloc[i + 1].reindex(positions.index)
                has_next = i + 2 < len(days)
                p1 = execution_prices.iloc[i + 2].reindex(positions.index) if has_next else None
                c0 = d.close.iloc[i + 1].reindex(positions.index)
                c1 = d.close.iloc[i + 2].reindex(positions.index) if has_next else None
                tr = d.ret.iloc[i + 2].reindex(positions.index) if has_next else None
                # close-to-close total return on day i+2, stripped of its intraday
                # price move, plus the intraday gain between the i+1 open and close.
                enter = (c0 / p0).where((p0 > 0) & (c0 > 0), 1.0)
                if has_next:
                    exit_ratio = (p1 / c1).where((p1 > 0) & (c1 > 0), 1.0)
                    ret = enter * (1 + tr.fillna(0.0)) * exit_ratio - 1
                else:
                    # Final NAV is observable at close; a later open has no in-sample P&L.
                    ret = enter - 1
                if i == i1 - 1:
                    carry = float(positions @ (ret - (enter - 1)))
            nav += float(positions @ ret)
            positions = positions * (1 + ret)
            if nav <= 0:
                raise ValueError(f"Portfolio exhausted capital at {t}")
        if active:
            out[left] = Month(nav - 1 + paid + boundary_cost, start, positions.copy(),
                              paid, internal_to, carry, clock)
        prior = positions / nav
    return out


def monthly_book(d, sig_at, rebal, cost=0.001, open_prices=None,
                 execution_clock=None):
    """Equal-weight decile book. ``open_prices`` means next-row execution."""
    def target_at(t, i):
        u = d.univ.index.searchsorted(t, side="right") - 1
        eligible = d.univ.iloc[u] if u >= 0 else pd.Series(False, index=d.close.columns)
        return decile_target(sig_at(t, i), eligible, d.close.columns)

    clock = ("open" if open_prices is not None else "close") if execution_clock is None else execution_clock
    return target_book(d, target_at, rebal, cost, open_prices, clock)


def book_series(book, cost=0.001):
    previous = pd.Series(dtype=float)
    vals = []
    for t, m in book.items():
        amount = trade_size(m.target, previous)
        net = m.gross - m.internal_cost - cost * amount
        if 1 + net <= 0:
            raise ValueError(f"Portfolio exhausted capital at {t}")
        vals.append((t, m.gross, net, amount / 2 + m.internal_turnover))
        previous = m.end_value / (1 + net)
    return pd.DataFrame(vals, columns=["date", "gross", "net", "turnover"]).set_index("date")


def scaled_core(book, lev, beta, market, market_carry=None):
    """Scale a stock sleeve and add its market hedge on the same execution clock.

    ``market_carry`` is the hedge P&L already included in ``market`` that occurs
    after the next decision but before its deferred execution.  It is shifted
    to the following calendar month by :func:`combined_net`, just like the
    stock sleeve's boundary carry.
    """
    out = {}
    if market_carry is None:
        market_carry = pd.Series(0.0, index=market.index)
    for t, m in book.items():
        if (t not in beta.index or t not in market.index or t not in market_carry.index
                or not np.isfinite(beta.loc[t]) or not np.isfinite(market.loc[t])
                or not np.isfinite(market_carry.loc[t])):
            continue
        l = lev.loc[t]
        hedge = -l * beta.loc[t]
        start = m.target * l
        end = m.end_value * l
        start.loc["index_future"] = hedge
        end.loc["index_future"] = hedge * (1 + market.loc[t])
        carry = l * m.overnight_carry + hedge * market_carry.loc[t]
        out[t] = Month(l * m.gross + hedge * market.loc[t], start, end,
                       abs(l) * m.internal_cost, abs(l) * m.internal_turnover,
                       carry, m.execution_clock)
    return out


def _canonical_ledger_positions(positions):
    """Normalize ledger keys before alignment across sleeves and months."""
    if not isinstance(positions.index, pd.MultiIndex):
        if len(positions):
            raise ValueError("Ledger positions must use (execution clock, permno) keys")
        positions = pd.Series(
            dtype=positions.dtype,
            index=pd.MultiIndex.from_arrays([[], []],
                                            names=["execution_clock", "permno"]),
        )
    if positions.index.nlevels != 2:
        raise ValueError("Ledger positions must use (execution clock, permno) keys")
    if not positions.index.is_unique:
        raise ValueError("Ledger positions contain duplicate execution-clock/permno keys")
    out = positions.copy()
    out.index = out.index.set_names(["execution_clock", "permno"])
    return out


def combined_net(books, weights, cost=0.001, order_cost=None, details=False):
    """Combine stock orders within each execution session; hedge is its own instrument."""
    previous = pd.Series(dtype=float)
    result = pd.DataFrame(np.nan, index=weights.index, columns=["net", "cost", "turnover"])
    realized_carry = 0.0
    for t, row in weights.iterrows():
        if row.isna().any():
            continue
        gross, internal = realized_carry, 0.0
        carry, internal_to = 0.0, 0.0
        starts, ends = [], []
        for name, w in row.items():
            if w == 0:
                continue
            m = books[name].get(t)
            if m is None:
                break
            clock = m.execution_clock or ("open" if name == "small" else "close")
            # Separate sessions even for the same permanent security identifier.
            starts.append(pd.concat({clock: m.target * w}))
            ends.append(pd.concat({clock: m.end_value * w}))
            gross += w * (m.gross - m.overnight_carry)
            carry += w * m.overnight_carry
            internal_to += abs(w) * m.internal_turnover
            internal += abs(w) * m.internal_cost
        else:
            if starts:
                start = pd.concat(starts).groupby(level=[0, 1], sort=False).sum()
                end = pd.concat(ends).groupby(level=[0, 1], sort=False).sum()
            else:
                start = previous * 0.
                end = start
            start = _canonical_ledger_positions(start)
            end = _canonical_ledger_positions(end)
            if len(previous):
                previous = _canonical_ledger_positions(previous)
            orders = start.subtract(previous, fill_value=0.) if len(previous) else start
            orders = orders[orders != 0.]
            volume = float(orders.abs().sum())
            charge = order_cost(t, orders) if order_cost is not None else cost * volume
            net = gross - internal - charge
            if net <= -1:
                raise ValueError(f"Portfolio exhausted capital at {t}")
            # Closing equity excludes the following open. Open orders are marked
            # only in the open session; their overnight P&L belongs to next month.
            previous = end / (1 + net)
            realized_carry = carry / (1 + net)
            result.loc[t] = (net, internal + charge, volume / 2 + internal_to)
            continue
        raise ValueError(f"Missing active sleeve {name} at {t}")
    return result if details else result["net"]
