"""Strictly lagged industry momentum and monthly reversal on the existing flagship ledger."""
from pathlib import Path
import os
import pickle
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from holdings_ledger import Month, combined_net
from exp_ff_exposure import realized_month
from growth_financing import bootstrap_indices, cagr
from sleeve_study import sharpe
from exp_combo_methods import LEGS


def make_book(scores, panel):
    by_month = {k:g.set_index("permno") for k,g in panel.groupby("formation_date")}
    dates = sorted(by_month)
    book = {}
    for t, later in zip(dates[:-1], dates[1:]):
        if t < pd.Timestamp("2015-01-01"):
            continue
        info = by_month[t]
        s = scores.xs(t, level=0).reindex(info.index).where(info.eligible).dropna()
        if len(s) < 50:
            raise ValueError(f"Insufficient history at {t}: {len(s)}")
        count = max(1, len(s)//10)
        w = pd.Series(0., index=s.index)
        for direction in (1., -1.):
            orient = direction * s
            boundary = orient.nlargest(count).iloc[-1]
            above = orient.gt(boundary)
            tie = orient.eq(boundary)
            w[above] += direction / count
            w[tie] += direction * (count - above.sum()) / (tie.sum()*count)
        w = w[w.ne(0.) & info.tradable.reindex(w.index)]
        ret = by_month[later].ret.reindex(w.index).fillna(0.)
        book[t] = Month(float(w @ ret), w, w*(1. + ret))
    return book


def scores_for(panel):
    p = panel.copy()
    si = pd.read_parquet(ROOT/"Data/Compustat/raw/crsp_secinfo.parquet",
                         columns=["permno","siccd","secinfostartdt","secinfoenddt"])
    si = si.dropna(subset=["secinfostartdt"]).sort_values("secinfostartdt")
    p = pd.merge_asof(p.sort_values("info_date"), si, by="permno",
                      left_on="info_date", right_on="secinfostartdt")
    valid = p.siccd.between(100, 9999) & (p.secinfoenddt.isna() | p.secinfoenddt.ge(p.info_date))
    p["industry"] = (p.siccd // 100).where(valid)
    p["period"] = pd.PeriodIndex(p.month, freq="M")
    p["next_period"] = p.period + 1
    # Historical industry portfolios use then-eligible constituents and prior classifications.
    hist = p.loc[p.eligible & p.industry.notna(), ["next_period","industry","permno"]]
    hist = hist.merge(p[["period","permno","ret"]], left_on=["next_period","permno"],
                      right_on=["period","permno"], how="left", validate="one_to_one")
    hist["ret"] = hist.ret.fillna(0.)
    ind = hist.groupby(["next_period","industry"]).ret.agg(["mean","size"])
    ind = ind["mean"].where(ind["size"].ge(5)).unstack().sort_index()
    # At the end of month m exclude m itself and compound m-11,...,m-1.
    signals = (1+ind.shift(1)).rolling(11, min_periods=11).apply(np.prod, raw=True)-1
    signals = signals.stack().rename("industry_mom").rename_axis(["period","industry"])
    p = p.merge(signals, on=["period","industry"], how="left", validate="many_to_one")
    p["short_rev"] = (-p.ret_preclose).where(p.n_preclose.ge(15))
    p = p.set_index(["formation_date","permno"])
    return p[["industry_mom","short_rev"]]


def evaluate(books, names, filename_prefix):
    raw = pd.read_csv(HERE/"alloc_weights.csv",parse_dates=["formation_date"])
    w = raw.loc[raw.method.eq("iv36_6m")].set_index("formation_date")[LEGS]
    reference = pd.read_csv(HERE/"alloc_monthly.csv")
    reference = reference[reference.method.eq("iv36_6m")]
    records, monthly = [], []
    for fee in (10,20):
        b = realized_month(combined_net(books, w, cost=fee/10000, details=True))
        assert b.index.equals(pd.period_range("2015-02","2025-12",freq="M"))
        ref = reference.loc[reference.fee_bp.eq(fee)].set_index("realized_month").net
        np.testing.assert_allclose(b.net, ref.loc[b.index.astype(str)], rtol=1e-10, atol=1e-12)
        for name in names:
            for share in (.05,.10,1.):
                alloc = w * (1-share)
                alloc[name] = share
                p = realized_month(combined_net(books,alloc,cost=fee/10000,details=True))
                if not np.isfinite(p.to_numpy()).all():
                    raise ValueError(f"Invalid return: {name}")
                monthly.append(p.assign(signal=name,share=share,fee_bp=fee,baseline=b.net))
                for label,sub in [("all",p),("through2020",p.loc[:"2020-12"]),("from2021",p.loc["2021-01":])]:
                    a = np.log1p(sub.net.to_numpy())
                    v = np.log1p(b.loc[sub.index,"net"].to_numpy())
                    ix = bootstrap_indices(len(a))
                    lo,hi = np.quantile(cagr(a[ix],1)-cagr(v[ix],1),[.025,.975])
                    nav = np.exp(a.cumsum())
                    dd = (nav/np.maximum.accumulate(np.r_[1.,nav])[1:]-1).min()
                    records.append(dict(signal=name,share=share,fee_bp=fee,window=label,n=len(a),
                                        cagr=cagr(a),mdd=dd,sharpe=sharpe(sub.net.to_numpy()),
                                        delta_cagr=cagr(a)-cagr(v),ci_low=lo,ci_high=hi,
                                        turnover=sub.turnover.mean(),annual_trade_cost=12*sub.cost.mean()))
    pd.concat(monthly).rename_axis("realized_month").to_csv(HERE/f"{filename_prefix}_monthly.csv")
    pd.DataFrame(records).to_csv(HERE/f"{filename_prefix}_stats.csv",index=False)
    return pd.DataFrame(records)


if __name__ == "__main__":
    panel = pd.read_parquet(HERE/"prices_panel.parquet")
    scores = scores_for(panel)
    scores.to_parquet(HERE/"prices_scores.parquet")
    cache = Path(os.environ["TEMP"])/"alphalab_verified_books_1126_opt.pickle"
    with cache.open("rb") as source:
        books = pickle.load(source)[2]
    for col in scores:
        books[col] = make_book(scores[col],panel)
    evaluate(books,list(scores),"prices")
