"""Post-selection cross-check of a 10% quiet-momentum sleeve on bounded minimum variance."""
import argparse
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from exp_combo_methods import LEGS, build_legs
from exp_ff_exposure import realized_month
from holdings_ledger import combined_net
from sleeve_study import sharpe, interval


def run(books):
    w = pd.read_csv(HERE / "alloc_weights.csv", parse_dates=["formation_date"])
    w = w[w.method.eq("bounded_minvar36")].set_index("formation_date")[LEGS]
    mixed = w * .9
    mixed["quiet_mom"] = .1
    paths = pd.read_csv(HERE / "alloc_monthly.csv")
    stats, series = [], []
    for bp in (10, 20):
        book = realized_month(combined_net(books, mixed, cost=bp/10000, details=True))
        series.append(book.assign(fee_bp=bp))
        refs = paths[paths.fee_bp.eq(bp)].pivot(index="realized_month",columns="method",values="net")
        refs.index = pd.PeriodIndex(refs.index, freq="M")
        if not book.index.equals(refs.index) or len(book) != 131:
            raise ValueError("Monthly reference mismatch")
        for name in ("iv36_6m", "bounded_minvar36"):
            for span, sub in (("all", book), ("through2020",book.loc[:"2020-12"]),
                              ("from2021",book.loc["2021-01":])):
                a = sub.net.to_numpy()
                b = refs.loc[sub.index,name].to_numpy()
                nav = np.r_[1., np.cumprod(1+a)]
                lo, hi = interval(a,b)
                stats.append(dict(fee_bp=bp, benchmark=name, window=span, n=len(a),
                                  sharpe=sharpe(a), delta=sharpe(a)-sharpe(b),
                                  ci_low=lo, ci_high=hi, cagr=nav[-1]**(12/len(a))-1,
                                  mdd=(nav/np.maximum.accumulate(nav)-1).min()))
    pd.concat(series).rename_axis("realized_month").to_csv(HERE/"joint_monthly.csv")
    out = pd.DataFrame(stats)
    out.to_csv(HERE/"joint_stats.csv", index=False)
    print(out[out.window.eq("all")].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path)
    cache = p.parse_args().cache
    if cache:
        with cache.open("rb") as stream:
            books = pickle.load(stream)[2]
    else:
        books = build_legs(books=True)[2]
    run(books)
