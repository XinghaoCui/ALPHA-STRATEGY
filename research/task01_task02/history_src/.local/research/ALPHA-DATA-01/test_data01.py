"""Bounded regressions for point-in-time clocks, duplicate resolution and labels."""
import argparse
import json

from annual_k9 import reports_with_clock, mapped_reports, snapshot, return_realization_dates
from run_data01 import *


def annual_test():
    date = pd.Timestamp("2020-08-31")
    reports = pd.DataFrame(dict(gvkey=["1"]*3, datadate=pd.to_datetime(
        ["2018-12-31", "2019-12-31", "2020-12-31"]), fyear=[2018, 2019, 2020],
        at=[11., 20., 30.]))
    timing = reports[["gvkey", "datadate"]].assign(
        pdate=pd.to_datetime(["2020-10-01", "2020-07-01", "2021-04-01"]),
        fdate=pd.to_datetime(["2020-10-05", "2020-07-02", "2021-04-02"]))
    links = pd.DataFrame(dict(gvkey=["1"], permno=[1], linkdt=pd.to_datetime(["2000-01-01"]),
                              linkenddt=pd.to_datetime(["2020-11-30"])))
    market = pd.DataFrame(dict(date=[date], permno=[1], ME=[2.]))

    def run(r, clock):
        a, _ = reports_with_clock(r, clock)
        a["at_lag"] = a.groupby("gvkey").at.shift()
        mapped = mapped_reports(a, links)
        return snapshot(mapped, market, date), mapped

    early, mapped = run(reports, timing)
    modified = reports.assign(at=[11., 20., 1e9])
    truncated, _ = run(reports.iloc[:2], timing.iloc[:2])
    appended, _ = run(modified.iloc[::-1], timing.iloc[::-1])
    pd.testing.assert_frame_equal(early, truncated)
    pd.testing.assert_frame_equal(early, appended)
    assert early.at_lag.isna().all() and early["at"].iloc[0] == 20.
    assert snapshot(mapped, market, pd.Timestamp("2020-11-20")).at_lag.iloc[0] == 11.
    assert snapshot(mapped, market, pd.Timestamp("2020-12-01"))["at"].isna().all()
    duplicate = pd.concat([reports, reports.iloc[[1]].assign(at=100.)], ignore_index=True)
    assert run(duplicate, timing)[0]["at"].isna().all()


def forecast_test():
    dates = pd.DatetimeIndex(["2020-01-31", "2020-02-28"])
    raw = pd.DataFrame(dict(ticker=["T", "T", "T"], statpers=pd.to_datetime(
        ["2020-01-16", "2020-01-31", "2020-02-14"]), fpi=["6", "6", "6"],
        fpedats=pd.to_datetime(["2020-03-31"]*3), numest=[5]*3,
        numup=[2, 5, 4], numdown=[0]*3, meanest=[1.]*3, stdev=[.2]*3))
    links = pd.DataFrame(dict(ticker=["T"], permno=[1], score=[0],
                              sdate=pd.to_datetime(["2019-01-01"]), edate=pd.to_datetime(["2020-12-31"])))
    cleaned, _ = select_snapshots(raw, links, dates)
    assert cleaned.revision_breadth.tolist() == [.4, .8]
    conflict = pd.concat([raw, raw.iloc[[0]].assign(numup=5)])
    bad, info = select_snapshots(conflict.sample(frac=1, random_state=7), links, dates)
    assert len(bad) == 1 and info["conflicting_forecast_keys"] == 1
    bad, info = select_snapshots(raw, pd.concat([links, links.assign(permno=2)]), dates)
    assert bad.empty and info["ambiguous_link_keys"] == 2
    bad, _ = select_snapshots(raw, links.assign(edate=pd.Timestamp("2020-01-24")), dates)
    assert bad.empty


def future_label_test(out):
    panel = pd.read_parquet(out / "OLS18_FEATURES.parquet")
    with np.load(CACHE / "keys.npz", allow_pickle=False) as keys:
        days = pd.DatetimeIndex(keys["days"])
    month = days[~days.to_period("M").duplicated(keep="last")]
    settling = panel.t.map(return_realization_dates(month, days, 1))
    cutoff = month[month >= "2007"][0]
    eligible = panel.t.lt("2007") & settling.le(cutoff)
    original = panel.loc[eligible].dropna(subset=["ret"])
    index = panel.index[~eligible & panel.ret.notna()]
    panel.loc[index, "ret"] = 25.
    pd.testing.assert_frame_equal(original, panel.loc[eligible].dropna(subset=["ret"]))
    t = pd.Timestamp("2020-12-31")
    cols = list(panel.columns[3:])
    sample = panel[panel.t.eq(t)].sort_values("permno")
    with np.load(out / "K9_FIT.npz", allow_pickle=False) as model:
        np.testing.assert_array_equal(cols, model["names"])
        score = sample[cols].to_numpy(float) @ model["ols"]
        out_score = pd.read_parquet(out / "K9_SCORES.parquet", filters=[("date", "=", t)])
        np.testing.assert_allclose(score, out_score.set_index("permno").score_new.loc[sample.permno],
                                   rtol=0, atol=1e-14)
    return len(original), len(index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out.resolve()
    out.relative_to(HERE)
    annual_test()
    forecast_test()
    train, shocked = future_label_test(out)
    result = dict(future_annual_reports="PASS", delayed_denominator="PASS",
                  expired_annual_link="PASS", annual_conflict="PASS",
                  forecast_conflict="PASS", forecast_same_day="PASS",
                  forecast_link_conflict_and_expiry="PASS", training_rows=train,
                  future_labels_shocked=shocked, saved_score_replayed="PASS")
    (out / "DATA01_TESTS.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)
