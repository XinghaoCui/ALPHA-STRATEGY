"""Fixed-weight screen using published monthly long-short factor returns."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FACTORS = ["AnnouncementReturn", "CPVolSpread", "IndRetBig"]


def cagr(x):
    return np.expm1(np.log1p(x).mean(axis=-1)*12)


def main():
    source = ROOT / "DAta.updated/OpenAssetPricing"
    raw = pd.read_parquet(source/"PredictorLSretWide.parquet", columns=["date", *FACTORS])
    raw.index = pd.to_datetime(raw.pop("date")).dt.to_period("M")
    base = pd.read_csv(ROOT/"results/riskparity_baseline_series.csv",
                       index_col=0, parse_dates=True)["风险平价iv"].dropna()
    base.index = base.index.to_period("M") + 1
    if not (len(base) == 131 and base.index.is_unique and raw.index.is_unique):
        raise ValueError("Unexpected sample")
    factors = raw.loc[base.index, FACTORS] / 100
    factors["equal_three"] = factors.mean(axis=1, skipna=False)
    monthly, stats = [], []
    for name, factor in factors.items():
        factor = factor.dropna()
        if not np.isfinite(factor).all() or not factor.index.equals(pd.period_range(factor.index.min(), factor.index.max(), freq="M")):
            raise ValueError(f"Non-contiguous history for {name}")
        for drag in (0, 10, 30):
            # Incremental monthly haircut on sleeve capital; publisher turnover is unknown.
            blend = .9 * base.loc[factor.index] + .1 * (factor - drag/10000)
            monthly.append(pd.DataFrame(dict(candidate=name, monthly_drag_bp=drag,
                                             flagship=base.loc[factor.index], blend=blend, published=factor)))
            for win, sample in (("all",blend), ("through2020",blend.loc[:"2020-12"]),
                                ("from2021",blend.loc["2021-01":])):
                a, b = sample.to_numpy(), base.loc[sample.index].to_numpy()
                rng = np.random.default_rng(20261126)
                start = rng.integers(len(a),size=(5000, int(np.ceil(len(a)/6))))
                ix = ((start[...,None]+np.arange(6))%len(a)).reshape(5000,-1)[:, :len(a)]
                ci = np.quantile(cagr(a[ix])-cagr(b[ix]), [.025,.975])
                nav = np.r_[1.,np.cumprod(1+a)]
                stats.append(dict(candidate=name,monthly_drag_bp=drag,window=win,n=len(a),first=str(sample.index.min()),last=str(sample.index.max()),base_cagr=cagr(b),
                                  cagr=cagr(a),delta=cagr(a)-cagr(b),lo=ci[0],hi=ci[1],
                                  sharpe=a.mean()/a.std(ddof=1)*np.sqrt(12),
                                  mdd=(nav/np.maximum.accumulate(nav)-1).min(),corr=factor.loc[sample.index].corr(base.loc[sample.index])))
    pd.concat(monthly).rename_axis("month").to_csv(HERE/"other_proxy_monthly.csv")
    out = pd.DataFrame(stats)
    out.to_csv(HERE/"other_proxy_stats.csv",index=False)
    print(out.loc[out.monthly_drag_bp.eq(10)].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
