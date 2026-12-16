"""Independent child-order accounting around the production parent-order callback."""
from __future__ import annotations

import numpy as np
import pandas as pd

from holdings_ledger import combined_net

TOL = 1e-12


def _keyed(values: pd.Series, clock: str) -> pd.Series:
    return pd.concat({clock: values}, names=["execution_clock", "permno"])


def _combine(children: list[pd.Series]) -> pd.Series:
    if not children:
        return _keyed(pd.Series(dtype=float), "next_close")
    return pd.concat(children).groupby(level=[0, 1], sort=False).sum()


def audit_orders(books: dict, weights: pd.DataFrame, cost: float):
    """Return per-formation accounting, parent orders and stock targets."""
    captured = {}

    def record(t: pd.Timestamp, orders: pd.Series) -> float:
        if t in captured:
            raise ValueError(f"Duplicate order session table at {t}")
        captured[t] = orders.copy()
        return cost * float(orders.abs().sum())

    prod = combined_net(books, weights, cost=cost, order_cost=record, details=True)
    if not np.isfinite(prod.to_numpy()).all() or list(captured) != list(weights.index):
        raise ValueError("The production order replay must cover every formation month")
    empty = _combine([])
    prev, monthly, order_rows, targets, borrows = {}, [], [], {}, {}
    for t, row in weights.iterrows():
        starts, ends, child, internal_cost = [], {}, [], 0.0
        for sleeve, w in row.items():
            start = empty
            if w:
                m = books[sleeve][t]
                clock = m.execution_clock or ("open" if sleeve == "small" else "close")
                start = _keyed(m.target * w, clock)
                starts.append(start)
                ends[sleeve] = _keyed(m.end_value * w / (1 + prod.loc[t, "net"]), clock)
                internal_cost += abs(w) * m.internal_cost
            child.append(start.subtract(prev.get(sleeve, empty), fill_value=0.0))
        net_target = _combine(starts)
        before = _combine(list(prev.values()))
        parent = captured[t]
        signed = _combine(child)
        err = signed.subtract(parent, fill_value=0.0).abs()
        order_error = float(err.max()) if len(err) else 0.0
        buy = _combine([q.clip(lower=0) for q in child])
        sell = _combine([-q.clip(upper=0) for q in child])
        opposing = pd.concat([buy, sell], axis=1).fillna(0).min(axis=1)
        canceled = float(2 * opposing.sum())
        child_dollars = float(buy.sum() + sell.sum())
        parent_dollars = float(parent.abs().sum())
        fee_error = abs(cost * parent_dollars + internal_cost - prod.loc[t, "cost"])
        if (not np.isfinite([order_error, canceled, fee_error]).all()
                or order_error > TOL or fee_error > TOL
                or abs(child_dollars - canceled - parent_dollars) > TOL):
            raise ValueError(f"Child/parent order reconciliation failed at {t}")
        stock = net_target[net_target.index.get_level_values("permno") != "index_future"]
        targets[t] = stock.groupby(level="permno", sort=False).sum()
        borrows[t] = stock.loc[stock.lt(0)]
        parent_df = parent.rename("signed_order").to_frame()
        parent_df["prior_position"] = before.reindex(parent.index, fill_value=0.0)
        parent_df["target_position"] = net_target.reindex(parent.index, fill_value=0.0)
        order_rows.append(parent_df.reset_index().assign(formation_date=t))
        monthly.append(dict(formation_date=t, child_notional=child_dollars,
                            parent_notional=parent_dollars, canceled_notional=canceled,
                            crossed_symbols=int(opposing.gt(TOL).sum()),
                            fee_savings=cost * canceled, internal_cost=internal_cost,
                            production_cost=prod.loc[t, "cost"], order_error=order_error,
                            fee_error=fee_error))
        prev = ends
    return pd.DataFrame(monthly), pd.concat(order_rows, ignore_index=True), targets, borrows, prod


def capacity_orders(orders: pd.DataFrame, d, aum: float = 100e6) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Study modeled trade eligibility from formation-date ADV, not fills."""
    parts = []
    for t, block in orders.groupby("formation_date", sort=True):
        g = block.loc[block.signed_order.abs().gt(TOL)].copy()
        g["notional"] = g.signed_order.abs() * aum
        stock = g.permno.ne("index_future")
        names = pd.Index(g.loc[stock, "permno"].unique())
        k = d.dollarvol.index.get_loc(t)
        hist = d.dollarvol.iloc[max(0, k - 19):k + 1].reindex(columns=names).astype("float64")
        known = hist.where(np.isfinite(hist) & hist.ge(0))
        adv = known.median().where(known.count().ge(10))
        g["adv20"] = g.permno.map(adv)
        g["adv_obs"] = g.permno.map(known.count())
        g["asof_dollarvol"] = g.permno.map(known.iloc[-1])
        g["asof_price"] = g.permno.map(d.close.loc[t].reindex(names))
        g["is_stock"] = stock
        g["known_adv"] = stock & g.adv20.gt(0)
        g["participation"] = g.notional / g.adv20.where(g.known_adv)
        capacity = g.adv20.where(g.known_adv, 0.0)
        g["unfilled_1d"] = (g.notional - 0.05 * capacity).clip(lower=0).where(stock, 0.0)
        g["unfilled_3d"] = (g.notional - 0.15 * capacity).clip(lower=0).where(stock, 0.0)
        g["type"] = np.select([g.target_position.abs().le(TOL), g.prior_position.abs().le(TOL),
                               g.target_position.mul(g.prior_position).lt(0)],
                              ["exit", "entry", "flip"], default="adjust")
        parts.append(g)
    a = pd.concat(parts, ignore_index=True)
    out = []
    for t, g in a.groupby("formation_date", sort=True):
        s = g.loc[g.is_stock]
        known = s.loc[s.known_adv]
        row = dict(formation_date=t, order_count=len(s), stock_notional=s.notional.sum(),
                        missing_count=int((~s.known_adv).sum()), missing_notional=s.loc[~s.known_adv, "notional"].sum(),
                        hedge_notional=g.loc[~g.is_stock, "notional"].sum(),
                        priced_count=len(known), participation_p95=known.participation.quantile(.95),
                        participation_max=known.participation.max(),
                        above_adv_count=int(known.participation.gt(1).sum()),
                        above_adv_notional=known.loc[known.participation.gt(1), "notional"].sum(),
                        unfilled_1d=s.unfilled_1d.sum(), unfilled_3d=s.unfilled_3d.sum())
        for typ in ("entry", "exit", "flip", "adjust"):
            group = s.loc[s.type.eq(typ)]
            row.update({f"{typ}_count": len(group), f"{typ}_notional": group.notional.sum(),
                        f"{typ}_missing_notional": group.loc[~group.known_adv, "notional"].sum(),
                        f"{typ}_unfilled_1d": group.unfilled_1d.sum(),
                        f"{typ}_unfilled_3d": group.unfilled_3d.sum()})
        out.append(row)
    tail = pd.concat([a.loc[a.is_stock & a.known_adv].nlargest(25, "participation").assign(tail="participation"),
                      a.loc[a.is_stock & a.type.eq("exit") & a.unfilled_3d.gt(0)]
                        .nlargest(25, "unfilled_3d").assign(tail="unfilled_exit_dollars")], ignore_index=True)
    return pd.DataFrame(out), tail


def audit_borrow(borrows: dict, d, size_tiers) -> pd.DataFrame:
    rows = []
    for t, short in borrows.items():
        caps = d.mcap.loc[t]
        universe = d.univ.loc[t].astype(bool)
        caps_short = caps.reindex(short.index.get_level_values("permno"))
        missing = ~np.isfinite(caps_short.to_numpy(float))
        missing_amt = float(-short.iloc[missing].sum())
        lo, hi = size_tiers(caps.where(universe))
        whole = bool(len(short) and not (np.isfinite(lo) and np.isfinite(hi)))
        rows.append(dict(formation_date=t, tier_cutoff_fallback=whole,
                         missing_cap_count=int(missing.sum()), missing_cap_notional=missing_amt,
                         total_short_notional=float(-short.sum()),
                         fallback_flag=whole or bool(missing.any())))
    return pd.DataFrame(rows)
