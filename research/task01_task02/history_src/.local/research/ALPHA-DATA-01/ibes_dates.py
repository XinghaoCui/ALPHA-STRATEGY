"""Rebuild H8 forecast inputs before vendor-cleaning tie breaks."""
import pandas as pd

FIELDS = ["ticker", "statpers", "fpi", "fpedats", "numest", "numup",
          "numdown", "meanest", "stdev"]


def select_snapshots(rows, links, decisions):
    """Preserve nearest future quarter and reject unresolved equal-priority rows."""
    rows = rows[FIELDS].copy()
    for name in ("statpers", "fpedats"):
        rows[name] = pd.to_datetime(rows[name]).astype("datetime64[ns]")
    rows["ticker"] = rows.ticker.str.strip()
    rows["fpi"] = rows.fpi.astype(str).str.strip()
    rows["signal_month"] = rows.statpers.dt.to_period("M").map(
        dict(zip(decisions.to_period("M"), decisions)))
    days = (rows.fpedats - rows.statpers).dt.days
    rows = rows.loc[rows.statpers.lt(rows.signal_month) & days.between(0, 120)
                    & rows.fpi.isin(["6", "7", "8", "9"]) & rows.meanest.notna()]
    rows = rows.drop_duplicates()
    links = links.loc[links.score.le(2)].dropna(subset=["ticker", "permno", "sdate"]).copy()
    links["ticker"] = links.ticker.str.strip()
    links["sdate"] = pd.to_datetime(links.sdate)
    links["edate"] = pd.to_datetime(links.edate)
    mapped = rows.merge(links, on="ticker")
    mapped = mapped.loc[mapped.statpers.ge(mapped.sdate)
                        & (mapped.edate.isna() | mapped.statpers.le(mapped.edate))].copy()
    source_key = ["ticker", "statpers"]
    mapped = mapped.loc[mapped.score.eq(mapped.groupby(source_key).score.transform("min"))]
    ambiguous = mapped.groupby(source_key).permno.transform("nunique").gt(1)
    rejected_links = len(mapped.loc[ambiguous, source_key].drop_duplicates())
    expired = mapped.edate.notna() & mapped.edate.lt(mapped.signal_month)
    mapped = mapped.loc[~ambiguous & ~expired, [*FIELDS, "signal_month", "permno", "score"]]
    key = ["permno", "statpers", "fpedats"]
    mapped = mapped.loc[mapped.score.eq(mapped.groupby(key).score.transform("min"))]
    values = ["fpi", "numest", "numup", "numdown", "meanest", "stdev"]
    mapped = mapped[[*key, *values, "signal_month"]].drop_duplicates()
    conflict = mapped.duplicated(key, keep=False)
    rejected_forecasts = len(mapped.loc[conflict, key].drop_duplicates())
    picked = (mapped.loc[~conflict]
              .sort_values(["permno", "signal_month", "statpers", "fpedats"],
                           ascending=[True, True, False, True])
              .drop_duplicates(["permno", "signal_month"]).reset_index(drop=True))
    picked["permno"] = picked.permno.astype("int64")
    n, up, down = [pd.to_numeric(picked[c], errors="coerce") for c in ("numest", "numup", "numdown")]
    picked["revision_breadth"] = ((up - down) / n).clip(-1, 1).where(
        n.ge(2) & up.ge(0) & down.ge(0))
    picked = picked.rename(columns={"statpers": "source_date"})
    return picked, dict(ambiguous_link_keys=rejected_links,
                        expired_link_rows=int(expired.sum()), conflicting_forecast_keys=rejected_forecasts)
