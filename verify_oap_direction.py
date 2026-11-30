"""Check the supplied OAP long-short directions against independent daily portfolios."""
from pathlib import Path

import numpy as np
import pandas as pd


def check(source):
    cases = {"Size": ("02", -1), "Mom12m": ("10", 1)}
    daily = pd.read_parquet(source / "PredictorVW.parquet", filters=[
        ("signalname", "in", list(cases)), ("port", "in", ["01", "02", "10", "LS"])])
    monthly = pd.read_parquet(source / "PredictorLSretWide.parquet", columns=["date", *cases])
    monthly.index = pd.to_datetime(monthly.pop("date")).dt.to_period("M")
    if not monthly.index.is_unique:
        raise ValueError("Duplicate provider realization month")
    doc = pd.read_csv(source / "SignalDoc.csv", index_col="Acronym")
    for name, (last, sign) in cases.items():
        assert doc.loc[name, "Sign"] == sign, name
        groups = daily[daily.signalname == name].pivot(index="date", columns="port", values="ret")
        groups = groups[["01", last, "LS"]].dropna()
        spread = groups[last] - groups["01"]
        if groups.empty or not np.allclose(spread, groups["LS"], atol=1e-10, rtol=0):
            raise AssertionError(f"{name}: daily LS fails endpoint reconstruction")
        # Daily VW and the separate monthly wide portfolios may use different
        # weights. Test the sign of their economic exposure, not equal magnitudes.
        month = pd.to_datetime(spread.index).to_period("M")
        independent = (1 + spread / 100).groupby(month).prod(min_count=1) - 1
        pair = pd.concat([independent, monthly[name]], axis=1).dropna()
        corr = pair.iloc[:, 0].corr(pair.iloc[:, 1])
        if len(pair) < 36 or not (corr > 0):
            raise AssertionError(f"{name}: monthly LS direction unresolved ({corr})")
        print(f"{name}: Sign={sign:+d}, VW LS={last}-01, days={len(groups)}, "
              f"max error={(spread - groups['LS']).abs().max():.3g}, "
              f"paired months={len(pair)}, monthly correlation={corr:.6f}")


if __name__ == "__main__":
    check(Path(__file__).resolve().parent / "DAta.updated" / "OpenAssetPricing")
