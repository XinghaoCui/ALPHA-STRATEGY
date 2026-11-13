"""Fast, concise loading of the local CRSP US-equity daily dataset.

Data files (licensed, kept out of git — see .gitignore):
    Data/crsp_clean_daily.parquet   28,080,645 rows x 28 cols (~1.6 GB on disk)
    Data/ff_factors_daily.parquet   6,561 rows of Fama-French daily factors

Typical use:
    from data_loader import load_crsp, load_ff, iter_crsp

    df = load_crsp()                                    # all 28M rows (~7 GB RAM)
    df = load_crsp(columns=["permno", "date", "adjclose", "ret", "vol"],
                   start="2010-01-01", end="2020-12-31", float32=True)
    df = load_crsp(tickers=["AAPL", "MSFT"])            # a few names
    df = load_crsp(permnos=[10001, 14593])              # CRSP permanent IDs
    for batch in iter_crsp(batch_size=2_000_000):       # out-of-core scan
        ...

Column notes:
    permno   CRSP permanent security ID (stable across ticker changes)
    date     trading day (datetime64[ns])
    prc      raw close; CRSP convention: negative = bid/ask midpoint, no trade
    adj*     split/dividend-adjusted prices (use these for signals/backtests)
    ret      daily decimal return incl. dividends; delret = delisting return
    tot_ret  ret with delisting return filled in; exret = tot_ret - rf
    vol      share volume; turnover = volume / shares outstanding
    mktcap   market cap in $ thousands; mvel1 = prior-day mktcap in $ millions
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data"
CRSP_PATH = DATA_DIR / "crsp_clean_daily.parquet"
FF_PATH = DATA_DIR / "ff_factors_daily.parquet"

_STRING_COLS = ("ticker", "primaryexch", "prcflg")


def _filter(start=None, end=None, permnos=None, tickers=None):
    """Build a pyarrow filter expression (pushed down to row-group stats)."""
    expr = None
    if start is not None:
        expr = pc.field("date") >= pd.Timestamp(start).to_pydatetime()
    if end is not None:
        e = pc.field("date") <= pd.Timestamp(end).to_pydatetime()
        expr = e if expr is None else expr & e
    if permnos is not None:
        e = pc.field("permno").isin(list(permnos))
        expr = e if expr is None else expr & e
    if tickers is not None:
        e = pc.field("ticker").isin(list(tickers))
        expr = e if expr is None else expr & e
    return expr


def _to_pandas(obj, float32: bool, categorize: bool) -> pd.DataFrame:
    """Arrow Table/RecordBatch -> DataFrame, optionally halving float memory."""
    if float32:
        for i, f in enumerate(obj.schema):
            if f.type == pa.float64():
                obj = obj.set_column(i, f.name, obj.column(i).cast(pa.float32()))
    df = obj.to_pandas(self_destruct=True, split_blocks=True)
    if categorize:
        for c in _STRING_COLS:
            if c in df.columns:
                df[c] = df[c].astype("category")
    return df


def load_crsp(
    columns: Sequence[str] | None = None,
    *,
    start=None,
    end=None,
    permnos: Sequence[int] | None = None,
    tickers: Sequence[str] | None = None,
    float32: bool = False,
    categorize: bool = True,
) -> pd.DataFrame:
    """Load CRSP daily data in one call, with column/filter pushdown.

    columns    subset of the 28 columns; None = all
    start/end  date bounds, inclusive, e.g. "2015-01-01"
    permnos    keep only these CRSP permnos
    tickers    keep only these tickers (prefer permnos: tickers get reused)
    float32    cast float64 -> float32 (~halves RAM, plenty for daily prices)
    categorize string cols -> pandas 'category' (saves ~GBs on the full load)
    """
    table = ds.dataset(CRSP_PATH, format="parquet").to_table(
        columns=list(columns) if columns is not None else None,
        filter=_filter(start, end, permnos, tickers),
    )
    return _to_pandas(table, float32, categorize)


def iter_crsp(
    batch_size: int = 1_000_000,
    columns: Sequence[str] | None = None,
    *,
    start=None,
    end=None,
    permnos: Sequence[int] | None = None,
    tickers: Sequence[str] | None = None,
    float32: bool = False,
    categorize: bool = True,
) -> Iterator[pd.DataFrame]:
    """Yield the data in DataFrame batches — constant memory for any size."""
    dataset = ds.dataset(CRSP_PATH, format="parquet")
    for batch in dataset.to_batches(
        columns=list(columns) if columns is not None else None,
        filter=_filter(start, end, permnos, tickers),
        batch_size=batch_size,
    ):
        yield _to_pandas(batch, float32, categorize)


def load_ff(start=None, end=None) -> pd.DataFrame:
    """Fama-French daily factors: mktrf, smb, hml, umd, rf, mkt (decimals)."""
    df = pd.read_parquet(FF_PATH)
    if start is not None:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["date"] <= pd.Timestamp(end)]
    return df.reset_index(drop=True)


def crsp_info() -> None:
    """Print row count / columns / date span without loading the data."""
    pf = pq.ParquetFile(CRSP_PATH)
    m = pf.metadata
    di = m.schema.names.index("date")
    lo = min(m.row_group(i).column(di).statistics.min for i in range(m.num_row_groups))
    hi = max(m.row_group(i).column(di).statistics.max for i in range(m.num_row_groups))
    print(f"{CRSP_PATH.name}: {m.num_rows:,} rows x {m.num_columns} cols, "
          f"{m.num_row_groups} row groups, {lo:%Y-%m-%d} .. {hi:%Y-%m-%d}")
    print("columns:", ", ".join(m.schema.names))


if __name__ == "__main__":
    import time

    crsp_info()
    t0 = time.perf_counter()
    df = load_crsp(
        columns=["permno", "date", "ticker", "adjclose", "ret", "vol", "mktcap"],
        float32=True,
    )
    dt = time.perf_counter() - t0
    print(f"loaded {len(df):,} rows in {dt:.1f}s, "
          f"{df.memory_usage(deep=True).sum() / 1e9:.2f} GB RAM")
    print(df.head())