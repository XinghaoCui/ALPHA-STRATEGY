"""数据探查：开盘价缺失/异常比例、adj 价格是否含股息、siccd 是否随时间变化、securitybegdt 含义。只读，输出 probe_*.csv。"""
import numpy as np, pandas as pd, pyarrow.dataset as ds, pyarrow.compute as pc
from pathlib import Path
OUT = Path(__file__).resolve().parent
LEG = "/path/to/quant_lab/class/work_legacy/Data/crsp_clean_daily.parquet"
FULL = "/path/to/quant_lab/class/data_views/full/crsp_clean_daily.parquet"
t = ds.dataset(LEG).to_table(columns=["permno", "date", "open", "close", "prc", "adjopen", "adjclose", "ret", "tot_ret", "cfacpr", "exchcd", "mvel1"])
df = t.to_pandas(); del t
df = df[df.exchcd.isin([1, 2, 3])]
df["yr"] = df.date.dt.year
df["open_bad"] = ~(df.adjopen > 0)
df["open_eq_close"] = (df.open == df.close.abs()) & df.adjopen.notna()
g = df.groupby("yr").agg(行数=("permno", "size"), 开盘缺失比例=("open_bad", "mean"), 开盘等于收盘比例=("open_eq_close", "mean"))
# 仅较大股票（mvel1 前 3000 近似：mvel1>=当年 3000 名）
g.to_csv(OUT / "probe_open_missing_by_year.csv"); print(g.round(4).to_string())
# adj 价格是否含股息：adjclose_t/adjclose_{t-1}-1 vs ret
df = df.sort_values(["permno", "date"])
df["adjret"] = df.groupby("permno").adjclose.pct_change()
ok = df.ret.notna() & df.adjret.notna()
diff = (df.ret - df.adjret)[ok]
print("ret - adjclose 收益: 中位", diff.median(), " |差|>1e-3 比例", (diff.abs() > 1e-3).mean())
big = df[ok & ((df.ret - df.adjret).abs() > 0.003)][["permno", "date", "ret", "adjret"]].head(8)
print(big.to_string())
pd.DataFrame({"中位差": [diff.median()], "绝对差>1e-3比例": [(diff.abs() > 1e-3).mean()], "绝对差>1e-2比例": [(diff.abs() > 1e-2).mean()]}).to_csv(OUT / "probe_adj_vs_ret.csv", index=False)
del df
# siccd / securitybegdt
f = ds.dataset(FULL).to_table(columns=["permno", "date", "siccd", "securitybegdt"],
        filter=pc.field("date") >= pd.Timestamp("2000-01-01").to_pydatetime()).to_pandas()
nper = f.groupby("permno").siccd.nunique()
print("permno 数", len(nper), " siccd 变化过的 permno 比例", (nper > 1).mean())
print("siccd 为 0/缺失 行比例", ((f.siccd.isna()) | (f.siccd == 0)).mean())
first = f.groupby("permno").date.min(); beg = f.groupby("permno").securitybegdt.first()
print("securitybegdt < 2000 的 permno 比例", (beg < "2000-01-01").mean(), " securitybegdt 缺失", beg.isna().mean())
post = first[first > "2000-01-05"]
print("2000 后首次出现的 permno：securitybegdt 与首日相差（天）分位", (post - beg.reindex(post.index)).dt.days.describe().to_string())
for p in [10107, 14593, 12490, 11850, 10104]:  # MSFT, AAPL, IBM, XOM, ORCL
    print(p, beg.get(p))
pd.DataFrame({"permno数": [len(nper)], "siccd变化permno比例": [(nper > 1).mean()],
              "siccd0或缺失行比例": [((f.siccd.isna()) | (f.siccd == 0)).mean()],
              "securitybegdt早于2000比例": [(beg < "2000-01-01").mean()]}).to_csv(OUT / "probe_sic_age.csv", index=False)
