"""Aggregate CRSP daily total returns and dated monthly eligibility in bounded memory."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def build():
    dates = pd.read_parquet(ROOT/"Data/ff_factors_daily.parquet", columns=["date"]).date.sort_values()
    dates = dates[dates.between("2013-01-01", "2025-12-31")]
    grouped = dates.groupby(dates.dt.to_period("M"))
    ends = grouped.max().to_dict()
    previous = grouped.apply(lambda x: x.iloc[-2]).to_dict()
    source = pq.ParquetFile(ROOT/"Data/crsp_clean_daily.parquet")
    columns = ["date", "permno", "exchcd", "tot_ret", "mvel1", "prc", "adjclose", "vol"]
    aggregates, infos, closes = [], [], []
    for batch in source.iter_batches(batch_size=500000, columns=columns):
        frame = batch.to_pandas()
        frame = frame.loc[(frame.date >= "2013-01-01") & frame.exchcd.isin([1, 2, 3])].copy()
        frame["month"] = frame.date.dt.to_period("M")
        on_info = frame.date.isin(previous.values())
        on_close = frame.date.isin(ends.values())
        infos.append(frame.loc[on_info, ["month","permno","mvel1","prc","adjclose"]])
        closes.append(frame.loc[on_close, ["month","permno","prc","vol"]])
        frame["gross"] = frame.tot_ret.fillna(0.) + 1.
        frame["gross_pre"] = frame.gross.mask(on_close, 1.)
        frame["n"] = frame.tot_ret.notna()
        frame["n_preclose"] = frame.n & ~on_close
        aggregates.append(frame.groupby(["month", "permno"]).agg(
            gross=("gross", "prod"), gross_pre=("gross_pre", "prod"), n=("n","sum"),
            n_preclose=("n_preclose","sum")))
    panel = pd.concat(aggregates).groupby(level=[0,1]).agg(
        gross=("gross","prod"),gross_pre=("gross_pre","prod"),n=("n","sum"),
        n_preclose=("n_preclose","sum")).reset_index()
    info = pd.concat(infos).sort_values(["month", "permno"])
    valid = info.prc.abs().ge(5.) & info.adjclose.notna() & info.mvel1.notna()
    info["eligible"] = info.mvel1.where(valid).groupby(info.month).rank(
        method="first",ascending=False).le(3000)
    close = pd.concat(closes)
    close["tradable"] = close.prc.gt(0) & close.vol.gt(0)
    panel = panel.merge(info[["month","permno","mvel1","eligible"]], how="left",
                        on=["month","permno"], validate="one_to_one")
    panel = panel.merge(close[["month","permno","tradable"]], how="left",
                        on=["month","permno"], validate="one_to_one").rename(columns={"mvel1":"mcap_info"})
    panel["eligible"] = panel.eligible.eq(True)
    panel["tradable"] = panel.tradable.eq(True)
    panel["ret"] = panel.pop("gross") - 1.
    panel["ret_preclose"] = panel.pop("gross_pre") - 1.
    panel["formation_date"] = panel.month.map(ends)
    panel["info_date"] = panel.month.map(previous)
    panel["month"] = panel.month.astype(str)
    dest = HERE/"prices_panel.parquet"
    stage = dest.with_suffix(".parquet.tmp")
    panel.to_parquet(stage, index=False, compression="zstd")
    stage.replace(dest)
    print("security-months",len(panel), flush=True)


if __name__ == "__main__":
    build()
