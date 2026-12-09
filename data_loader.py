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

import numpy as np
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


# ---------------------------------------------------------------------------
# Compustat fundamentals (annual / quarterly) + CRSP link
# ---------------------------------------------------------------------------
COMP_DIR = DATA_DIR / "Compustat"
COMP_FUNDA_PATH = COMP_DIR / "clean" / "comp_funda.parquet"
COMP_FUNDQ_PATH = COMP_DIR / "clean" / "comp_fundq.parquet"
COMP_LINK_PATH = COMP_DIR / "link.parquet"
COMP_COMPANY_PATH = COMP_DIR / "raw" / "comp_company.parquet"

_COMP_STRING_COLS = ("gvkey", "tic", "conm", "cusip", "fic",
                     "linktype", "linkprim", "match_method")
# point-in-time availability（审计 P0-2 修复，2026-11-18）：
#   年报 = datadate + 6mo（年表无 rdq；+6mo 对实际公告保守）。
#   季报 = 真实公告日 rdq。旧版固定 +4mo(120日) 对慢公告者构成【前视】：
#   实测 comp_fundq rdq−datadate 中位 40 日、p99=221 日，2.54% 季报行 >120 日
#   （characteristics_pead.py 早已实测并承认）。rdq 缺失(8.8%) → 保守回退
#   datadate+250 日（>p99，绝不前视）。avail 统一 snap 到公告月月末（月末 as-of 安全）。
COMP_AVAIL_LAG_MONTHS = {"a": 6}
NULL_RDQ_FALLBACK_DAYS = 250      # >p99(221) 公告滞后，保守绝不前视
# staleness: drop fundamentals older than this (days) at the as-of date.
# R2-A-P2-1 修复：q 旧值 274 与回退 avail 交互产生【首月即 stale】——空 rdq 回退
# datadate+250 日再 snap 到月末可达 +280 日，首个可用月 age≈275-280>274 恒被丢弃
# （实测 32314 行 3.33% 首月即 stale + 6729 行 0.69%，合计 ~4% 季报覆盖损失）。
# 放宽到 365 日：avail 已保证无前视，stale 只控制 freshness；>1 年无新报告才丢弃
# （正常公司下季报告 ~40-90 日即至，365 仅命中真正停止报告者）。年报 549 不变。
COMP_MAX_AGE_DAYS = {"a": 549, "q": 365}


def _read_comp(path, columns, expr, float32, categorize):
    table = ds.dataset(path, format="parquet").to_table(
        columns=list(columns) if columns is not None else None, filter=expr)
    if float32:
        for i, f in enumerate(table.schema):
            if f.type == pa.float64():
                table = table.set_column(i, f.name, table.column(i).cast(pa.float32()))
    df = table.to_pandas(self_destruct=True, split_blocks=True)
    if categorize:
        for c in _COMP_STRING_COLS:
            if c in df.columns:
                df[c] = df[c].astype("category")
    return df


def load_comp_link() -> pd.DataFrame:
    """CRSP<->Compustat link (gvkey string w/ leading zeros <-> permno int).

    linkdt/linkenddt = first/last matched report datadate (NOT listing dates);
    only keep reports with datadate inside [linkdt, linkenddt].
    """
    df = pd.read_parquet(COMP_LINK_PATH)
    for c in ("gvkey", "linktype", "linkprim", "match_method"):
        if c in df.columns:
            df[c] = df[c].astype("category")
    return df


def load_comp(freq: str = "a", columns: Sequence[str] | None = None, *,
              start=None, end=None, gvkeys: Sequence[str] | None = None,
              float32: bool = True, categorize: bool = True) -> pd.DataFrame:
    """Load Compustat fundamentals ('a' annual / 'q' quarterly) with pushdown.

    gvkey stays string (leading zeros matter). start/end bound datadate.
    """
    path = COMP_FUNDA_PATH if freq == "a" else COMP_FUNDQ_PATH
    expr = None
    if start is not None:
        expr = pc.field("datadate") >= pd.Timestamp(start).to_pydatetime()
    if end is not None:
        e = pc.field("datadate") <= pd.Timestamp(end).to_pydatetime()
        expr = e if expr is None else expr & e
    if gvkeys is not None:
        e = pc.field("gvkey").isin(list(gvkeys))
        expr = e if expr is None else expr & e
    return _read_comp(path, columns, expr, float32, categorize)


def add_avail(df: pd.DataFrame, freq: str = "a") -> pd.DataFrame:
    """Point-in-time availability date（月末 snap）。No look-ahead.

    年报：datadate+6mo。季报：rdq（公告日）优先，缺失回退 datadate+250日。
    季报调用方必须在 columns 中包含 rdq（否则显式报错，绝不静默退回固定滞后）。
    """
    df = df.copy()
    if freq == "q":
        if "rdq" not in df.columns:
            raise ValueError("季报 PIT 需要 rdq（公告日）列；请在 load_comp columns 中加入 rdq")
        rdq = pd.to_datetime(df["rdq"], errors="coerce")
        fallback = df["datadate"] + pd.Timedelta(days=NULL_RDQ_FALLBACK_DAYS)
        base = rdq.fillna(fallback)
        # R2-A-P2-2 修复：异常 rdq<datadate（实测 92 行 0.0095%，公告日早于季末=
        # 数据错误）会使 avail 早于报告期末 → 前视。avail 不得早于 datadate。
        base = base.where(base >= df["datadate"], df["datadate"])
    else:
        base = df["datadate"] + pd.DateOffset(months=COMP_AVAIL_LAG_MONTHS[freq])
    df["avail"] = base.dt.normalize() + (pd.Timedelta(days=1) if freq == "q" else pd.Timedelta(0))
    return df


def attach_permno(comp: pd.DataFrame, link: pd.DataFrame | None = None) -> pd.DataFrame:
    """Map gvkey->permno via link, keeping only reports inside the link window."""
    if link is None:
        link = load_comp_link()
    lk = link[["gvkey", "permno", "linkdt", "linkenddt"]].copy()
    lk["gvkey"] = lk["gvkey"].astype(str)
    lk = lk.drop_duplicates()
    df = comp.copy()
    df["gvkey"] = df["gvkey"].astype(str)
    df = df.merge(lk, on="gvkey", how="inner")
    valid = (df["linkdt"].isna() | df["datadate"].ge(df["linkdt"])) & (df["linkenddt"].isna() | df["datadate"].le(df["linkenddt"]))
    identity = ["gvkey", "permno", "datadate"] + (["avail"] if "avail" in df else [])
    return df.loc[valid].drop_duplicates(identity)


def crsp_monthend_me(start=None, end=None, decisions=None) -> pd.DataFrame:
    """Market equity on actual decision dates, in millions of dollars."""
    df = load_crsp(columns=["permno", "date", "mktcap"], start=start, end=end, float32=True)
    if decisions is None:
        dates = pd.DatetimeIndex(df["date"].unique()).sort_values()
        decisions = dates.to_series().groupby(dates.to_period("M")).max()
    me = df.loc[df["date"].isin(decisions) & df["mktcap"].notna(), ["permno", "date", "mktcap"]].copy()
    me["ME"] = me.pop("mktcap") / 1000.0
    return me


def merge_comp_crsp(comp: pd.DataFrame, me: pd.DataFrame, freq: str = "a",
                    link: pd.DataFrame | None = None) -> pd.DataFrame:
    """Month-end as-of merge: each CRSP month-end t gets latest report with avail<=t.

    Avoids joining fundamentals to daily rows (would explode ~100x). Stale
    reports (older than COMP_MAX_AGE_DAYS) are set to NaN.
    """
    df = attach_permno(comp, link)
    if "avail" not in df.columns:
        df = add_avail(df, freq)
    df = df.sort_values(["avail", "permno", "datadate"])
    me = me.sort_values(["date", "permno"])
    me["date"] = pd.to_datetime(me["date"]).astype("datetime64[ns]")
    df["avail"] = pd.to_datetime(df["avail"]).astype("datetime64[ns]")
    out = pd.merge_asof(me, df, left_on="date", right_on="avail",
                        by="permno", direction="backward")
    age = (out["date"] - out["datadate"]).dt.days
    stale = age > COMP_MAX_AGE_DAYS[freq]
    feat = [c for c in df.columns
            if c not in ("gvkey", "permno", "datadate", "avail", "linkdt", "linkenddt")]
    out.loc[stale, feat] = np.nan
    return out


# ---------------------------------------------------------------------------
# Bounded-memory inspection of newly supplied Parquet datasets
# ---------------------------------------------------------------------------
def parquet_metadata(path: str | Path) -> dict:
    """Read footer only: shape, schema and available date ranges; no data rows."""
    file_path = Path(path)
    if not file_path.is_absolute():
        file_path = ROOT / file_path
    pf = pq.ParquetFile(file_path)
    meta = pf.metadata
    ranges = {}
    for field in pf.schema_arrow:
        if not (pa.types.is_date(field.type) or pa.types.is_timestamp(field.type)):
            continue
        idx = meta.schema.names.index(field.name)
        stats = [meta.row_group(i).column(idx).statistics
                 for i in range(meta.num_row_groups)]
        valid = [s for s in stats if s is not None and s.has_min_max]
        if valid:
            ranges[field.name] = (min(s.min for s in valid),
                                  max(s.max for s in valid))
    return {"rows": meta.num_rows, "row_groups": meta.num_row_groups,
            "schema": {f.name: str(f.type) for f in pf.schema_arrow},
            "date_ranges": ranges}


def iter_parquet_slice(
    path: str | Path,
    *,
    columns: Sequence[str],
    date_column: str | None = None,
    start=None,
    end=None,
    permnos: Sequence[int] | None = None,
    batch_size: int = 100_000,
) -> Iterator[pd.DataFrame]:
    """Scan selected columns in bounded batches with optional pushed-down filters.

    Relative paths are resolved from this project. For example::

        for part in iter_parquet_slice(
            "AlphaLAB_US_Data/IBES/ibes_eps.parquet",
            columns=["permno", "statpers", "meanest", "numest"],
            date_column="statpers", start="2020-01-01", end="2020-12-31"):
            process(part)

    Choose the *availability* date for PIT research: IBES snapshots use
    statpers; IBES actuals require announcement/activation checks; insider
    records require filing/ingestion checks (fdate may be much later than
    secdate). Some IBES snapshot rows contain future actual values: selecting
    those columns does not make them historically available.
    """
    if not columns:
        raise ValueError("Specify the columns to read; avoid an all-column scan")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if (start is not None or end is not None) and date_column is None:
        raise ValueError("date_column is required for date filters")
    if start is not None and end is not None and pd.Timestamp(start) > pd.Timestamp(end):
        raise ValueError("start must not exceed end")
    file_path = Path(path)
    if not file_path.is_absolute():
        file_path = ROOT / file_path
    dataset = ds.dataset(file_path, format="parquet")
    schema = dataset.schema
    needed = set(columns)
    if date_column is not None:
        needed.add(date_column)
    if permnos is not None:
        needed.add("permno")
    absent = needed - set(schema.names)
    if absent:
        raise ValueError(f"Unknown Parquet columns: {sorted(absent)}")

    expr = None
    if start is not None or end is not None:
        kind = schema.field(date_column).type
        if pa.types.is_date(kind):
            convert = lambda x: pa.scalar(pd.Timestamp(x).date(), type=kind)
        elif pa.types.is_timestamp(kind):
            convert = lambda x: pa.scalar(pd.Timestamp(x).to_pydatetime(), type=kind)
        else:
            raise ValueError(f"{date_column} must be a date or timestamp field")
        if start is not None:
            expr = pc.field(date_column) >= convert(start)
        if end is not None:
            end_ts = pd.Timestamp(end)
            if pa.types.is_timestamp(kind) and end_ts == end_ts.normalize():
                # A calendar-date bound includes all observations on that day.
                bound = pc.field(date_column) < convert(end_ts + pd.Timedelta(days=1))
            else:
                bound = pc.field(date_column) <= convert(end)
            expr = bound if expr is None else expr & bound
    if permnos is not None:
        ids = pc.field("permno").isin(list(permnos))
        expr = ids if expr is None else expr & ids
    scanner = dataset.scanner(
        columns=list(columns), filter=expr, batch_size=batch_size,
        use_threads=False, batch_readahead=1, fragment_readahead=1,
    )
    for batch in scanner.to_batches():
        if batch.num_rows:
            yield batch.to_pandas()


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
