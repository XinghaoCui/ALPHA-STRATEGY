"""No-borrowing, backward-looking sleeve return tilt against the official IV allocation."""
from pathlib import Path
import argparse
import pickle
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from exp_combo_methods import LEGS, build_legs, rolling_alloc
from exp_ff_exposure import realized_month
from holdings_ledger import combined_net


def run(inputs):
    legs, _, books = inputs
    hist = legs.loc["2010":, LEGS].dropna()
    iv = rolling_alloc(hist, "iv").dropna()
    weights = iv.copy()
    for k in range(0, len(iv), 6):
        end = hist.index.get_loc(iv.index[k]) - 1
        trailing = hist.iloc[end-36:end]
        scores = np.log1p(trailing).mean().rank()
        weighted = iv.iloc[k] * (1 + .125 * (scores - 3))
        weights.iloc[k:k+6] = (weighted / weighted.sum()).values
    weights.to_csv(HERE/"growth_tilt_weights.csv")
    rows, paths = [], []
    for bp in (10, 20):
        base = realized_month(combined_net(books, iv, cost=bp/10000))
        alt = realized_month(combined_net(books, weights, cost=bp/10000))
        official = pd.read_csv(HERE/"alloc_monthly.csv")
        ref = official.loc[official.method.eq("iv36_6m") & official.fee_bp.eq(bp)].set_index("realized_month")
        if list(base.index.astype(str)) != list(ref.index):
            raise ValueError("Flagship dates differ")
        np.testing.assert_allclose(base, ref.net, atol=1e-12, rtol=1e-10)
        paths.append(pd.DataFrame(dict(tilt=alt, flagship=base, fee_bp=bp)))
        for window, sub in (("all", alt), ("through2020", alt.loc[:"2020-12"]), ("from2021", alt.loc["2021-01":])):
            a, b = sub.to_numpy(), base.loc[sub.index].to_numpy()
            growth = lambda x: np.expm1(np.log1p(x).mean(axis=-1)*12)
            rng = np.random.default_rng(20261126)
            starts = rng.integers(len(a), size=(5000, int(np.ceil(len(a)/6))))
            ix = ((starts[..., None]+np.arange(6))%len(a)).reshape(5000,-1)[:, :len(a)]
            lo, hi = np.quantile(growth(a[ix])-growth(b[ix]), [.025,.975])
            nav = np.r_[1.,np.cumprod(1+a)]
            rows.append(dict(fee_bp=bp,window=window,n=len(a),cagr=growth(a),base=growth(b),
                             delta=growth(a)-growth(b),lo=lo,hi=hi,sharpe=np.sqrt(12)*a.mean()/a.std(ddof=1),
                             mdd=(nav/np.maximum.accumulate(nav)-1).min()))
    pd.concat(paths).rename_axis("realized_month").to_csv(HERE/"growth_tilt_monthly.csv")
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE/"growth_tilt_stats.csv", index=False)
    print(stats.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path)
    cache = p.parse_args().cache
    if cache:
        with cache.open("rb") as stream:
            run(pickle.load(stream))
    else:
        run(build_legs(books=True))
