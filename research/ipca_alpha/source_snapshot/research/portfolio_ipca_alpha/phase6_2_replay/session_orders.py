"""Recreate the frozen combined_net session orders from replayed component marks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from replay import ROOT, RUNS, save


def main(out):
    assert Path.cwd().resolve() == ROOT and out.parent == RUNS
    capital = pd.read_csv(out / "monthly_replayed_capital.csv", index_col=0, parse_dates=True)
    w = pd.read_csv(out / "replayed_capital_weights.csv", index_col=0, parse_dates=True)
    scale = pd.read_csv(out / "core_scaling_and_hedge.csv", index_col=0, parse_dates=True)
    fills = pd.read_parquet(out / "04_executed_positions.parquet",
                            columns=["leg","book_formation_date","execution_date","permno","adjusted_execution_price"])
    prices = fills.drop_duplicates(["leg","execution_date","permno"]).set_index(
        ["leg","execution_date","permno"]).adjusted_execution_price
    marks = pq.ParquetFile(out / "marked_positions_component_books.parquet")
    groups = ["book_formation_date","leg"]
    bounds = {}
    # A mark group is a single leg and session. Read just its footer to find the two ends.
    ix = {name: marks.schema_arrow.names.index(name) for name in
          ("book_formation_date","leg","session_start","session_end")}
    for i in range(marks.num_row_groups):
        m = marks.metadata.row_group(i)
        t = pd.Timestamp(m.column(ix["book_formation_date"]).statistics.min)
        if t not in capital.index:
            continue
        leg = m.column(ix["leg"]).statistics.min
        d = pd.Timestamp(m.column(ix["session_start"]).statistics.min)
        k = (t, leg)
        if k not in bounds:
            bounds[k] = ((d, i), (d, i))
        else:
            a, b = bounds[k]
            bounds[k] = (min(a, (d,i)), max(b, (d,i)))
    assert len(bounds) == 5*len(capital)
    start, end, position_rows = {}, {}, []
    for (t, leg), ((date,i), (_,j)) in bounds.items():
        s = marks.read_row_group(i, columns=["permno","clock","opening_dollars"]).to_pandas()
        e = marks.read_row_group(j, columns=["permno","end_mark_dollars"]).to_pandas()
        sid = s.permno.to_numpy().astype(str)
        clock = s.clock.iloc[0]
        unit = w.loc[t,leg] * (scale.loc[t,"leverage"] if leg == "core" else 1.)
        x = s.set_index("permno",verify_integrity=True).opening_dollars * unit
        y = e.set_index("permno",verify_integrity=True).end_mark_dollars * unit
        if leg == "core":
            hedge = -unit * scale.loc[t,"beta"]
            x.loc["index_future"] = hedge
            y.loc["index_future"] = hedge * (1 + scale.loc[t,"market"])
        start.setdefault(t,[]).append(pd.concat({clock:x}))
        end.setdefault(t,[]).append(pd.concat({clock:y}))
        position_rows.append(pd.DataFrame(dict(formation_date=t, execution_date=date, leg=leg,
            clock=clock, security_id=x.index.astype(str), capital_share=x.to_numpy())))
    rows = []
    previous = pd.Series(dtype=float)
    for t in capital.index:
        x = pd.concat(start[t]).groupby(level=[0,1],sort=False).sum()
        y = pd.concat(end[t]).groupby(level=[0,1],sort=False).sum()
        order = x.subtract(previous,fill_value=0.) if len(previous) else x
        keys = order.index
        frame = pd.DataFrame(dict(formation_date=t, execution_date=t, clock=keys.get_level_values(0),
                                  security_id=keys.get_level_values(1).astype(str),
                                  before_capital_weight=previous.reindex(keys,fill_value=0.).to_numpy(),
                                  after_capital_weight=x.reindex(keys,fill_value=0.).to_numpy(),
                                  net_order_capital_weight=order.to_numpy(),
                                  modeled_order_cost=order.abs().to_numpy()*.001))
        for clock in frame.clock.unique():
            match = [bound[0][0] for (formation,leg),bound in bounds.items() if formation==t
                     and (clock == "next_open") == (leg == "small")]
            assert len(set(match)) == 1
            frame.loc[frame.clock.eq(clock),"execution_date"] = match[0]
        rows.append(frame)
        previous = y/(1+capital.loc[t,"ls_net"])
    sessions = pd.concat(rows,ignore_index=True)
    expected = pd.read_csv(out / "06_monthly_reconciliation.csv", parse_dates=["formation_date"])
    expected = expected[(expected.source=="P01") & (expected.metric=="combined_cost")].set_index(
        "formation_date").expected
    actual = sessions.groupby("formation_date").modeled_order_cost.sum()
    diff = actual - expected
    status = dict(months=len(diff), max_abs_order_cost_error=float(diff.abs().max()),
                  within_frozen_tolerance=int(diff.abs().le(1e-10).sum()),
                  total_order_rows=len(sessions), nonzero_order_rows=int(sessions.net_order_capital_weight.ne(0).sum()))
    pd.concat(position_rows,ignore_index=True).to_parquet(out / "executed_leg_opening_capital_weights.parquet", index=False)
    sessions.to_parquet(out / "combined_session_orders.parquet", index=False)
    pd.concat({"frozen_P01_order_and_internal_cost":expected,"session_netted_order_cost":actual,
               "difference":diff},axis=1).to_csv(out/"session_cost_reconciliation.csv")
    save(out/"session_order_checks.json",status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out.resolve())
