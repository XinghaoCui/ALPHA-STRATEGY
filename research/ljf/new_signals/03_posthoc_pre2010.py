"""事后补充描述（协议未要求，不参与判定）：各信号 2009-12 及以前建仓月的净收益表现。
OAP 那张表只看了 2010+，所以这一段相对没有被事先挑选污染；但样本短，只作参考。"""
import sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/path/to/quant_lab/class/analysis")
from ff6_alpha import forward_monthly_factors, regress, FACTORS
HERE = Path(__file__).resolve().parent
FF5 = "/path/to/quant_lab/class/data_views/full/Compustat/raw/ff_fivefactors.parquet"
ph = hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
m = pd.read_csv(HERE / "monthly_returns.csv", index_col=0, parse_dates=True)
ffd = pd.read_parquet(FF5, columns=["date"])["date"]
F = forward_monthly_factors(Path(FF5), pd.DatetimeIndex(ffd.groupby(ffd.dt.to_period("M")).max().values))
rows = []
for k in ["VolumeTrend", "VolMkt", "ExchSwitch", "AnnouncementReturn", "IntanBM"]:
    r = m[f"{k}_net"].loc[:"2009-12-31"].dropna()
    f6 = regress(r, F[FACTORS], 4)
    rows.append(dict(信号=k, 起=r.index.min().strftime("%Y-%m"), 月数=len(r), 净年化收益=r.mean() * 12,
                     净夏普=r.mean() / r.std() * np.sqrt(12), FF6_alpha年化=f6["alpha年化%"] / 100, FF6_t=f6["t(alpha)"],
                     protocol_sha256=ph))
out = pd.DataFrame(rows)
out.to_csv(HERE / "posthoc_pre2010.csv", index=False, encoding="utf-8-sig")
print(out.drop(columns="protocol_sha256").round(3).to_string(index=False))
