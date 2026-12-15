"""Rebuild the 18 inputs and the fixed OLS18/K9 fit under an annual date proxy."""
import argparse
import json
from unittest.mock import patch

from run_data01 import *
import characteristics as ch
import data_loader as loader
from ipca_full import covf_stable
from ipca_kselect import fit_ipca, d_to_master
from ipca_portfolio import fm_ols_b, tangency_ls
from walkforward_protocol import return_realization_dates

LEGACY = DATA / "_legacy/V1/Compustat"
TIMING = DATA / "Raw/compustat/comp_funda.parquet"


def reports_with_clock(reports, timing):
    key = ["gvkey", "datadate"]
    reports = reports.sort_values(key).drop_duplicates()
    conflict = reports.duplicated(key, keep=False)
    reports = reports.loc[~conflict].copy()
    timing = timing.copy()
    for v in (reports, timing):
        v["gvkey"] = v.gvkey.astype(str).str.zfill(6)
        v["datadate"] = pd.to_datetime(v.datadate).astype("datetime64[ns]")
    for column in ("pdate", "fdate"):
        observed = pd.to_datetime(timing[column]).astype("datetime64[ns]")
        timing[column] = observed.where(observed.ge(timing.datadate))
    stamps = timing.groupby(key)[["pdate", "fdate"]].max()
    reports = reports.join(stamps, on=key).sort_values(key)
    proxy = reports.datadate + pd.DateOffset(months=6)
    reports["avail"] = pd.concat([proxy.rename("proxy"), reports.pdate, reports.fdate], axis=1
                                 ).max(axis=1) + pd.Timedelta(days=1)
    group = reports.groupby("gvkey")
    reports["prior_avail"] = group.avail.shift()
    reports["consecutive"] = reports.fyear.sub(group.fyear.shift()).eq(1)
    return reports, dict(conflicting_rows=int(conflict.sum()),
                         dates_after_six_month_proxy=int((reports.avail > proxy + pd.Timedelta(days=1)).sum()),
                         no_pdate_or_fdate=int(reports[["pdate", "fdate"]].isna().all(axis=1).sum()))


def mapped_reports(reports, links):
    links = links[["gvkey", "permno", "linkdt", "linkenddt"]].drop_duplicates().copy()
    links["gvkey"] = links.gvkey.astype(str).str.zfill(6)
    for col in ["linkdt", "linkenddt"]:
        links[col] = pd.to_datetime(links[col])
    joined = reports.merge(links, on="gvkey")
    return joined.loc[(joined.linkdt.isna() | joined.linkdt.le(joined.datadate))
                      & (joined.linkenddt.isna() | joined.linkenddt.ge(joined.datadate))]


def snapshot(mapped, market, date):
    current = mapped.loc[mapped.avail.le(date)
                         & (mapped.linkenddt.isna() | mapped.linkenddt.ge(date))
                         & mapped.datadate.ge(date - pd.Timedelta(days=loader.COMP_MAX_AGE_DAYS["a"]))].copy()
    current = current.loc[current.permno.isin(market.permno)]
    multi = current.groupby("permno").gvkey.transform("nunique").gt(1)
    current = current.loc[~multi].sort_values("datadate").drop_duplicates("permno", keep="last")
    for col in current.filter(regex="_lag$"):
        current[col] = current[col].where(current.prior_avail.le(date) & current.consecutive)
    return market.merge(current.drop(columns="date", errors="ignore"), on="permno",
                        how="left", validate="1:1")


def build(out):
    raw = pd.read_parquet(GA / "k9/raw.parquet")
    equity = pd.read_parquet(GA / "k9/equity.parquet")
    links = pd.read_parquet(LEGACY / "link.parquet")
    names = list(raw.columns[3:])
    report_columns = list(dict.fromkeys(ch.FUND_COLS + ch.EXT_FUND_COLS + ["fyear"]))
    reports = pd.read_parquet(LEGACY / "clean/comp_funda.parquet", columns=report_columns)
    timing = pd.read_parquet(TIMING, columns=["gvkey", "datadate", "pdate", "fdate"])
    financial = list(dict.fromkeys(ch.FUND_COLS[2:] + ch.EXT_FUND_COLS))
    reports[financial] = reports[financial].astype("float32")
    reports, stats = reports_with_clock(reports, timing)

    def load(freq, columns):
        assert freq == "a"
        keep = ["avail", "prior_avail", "consecutive"]
        return reports[[*dict.fromkeys(columns), *keep]].copy()

    def merge(data, market, freq):
        assert freq == "a"
        # Reuse the production characteristic functions. The CEQ adjustment below
        # applies only to book equity, so prior CEQ used by ROE remains untouched.
        mapped = mapped_reports(data, links)
        return pd.concat([snapshot(mapped, group, date) for date, group in market.groupby("date")],
                         ignore_index=True)

    def book_equity_merge(data, market, freq):
        result = merge(data, market, freq)
        result["seq"] = result.seq - result.pstk.fillna(0)
        result["pstk"] = 0
        return result

    updates = []
    for dates in np.array_split(raw.t.drop_duplicates().sort_values().to_numpy(), 8):
        rows = raw.loc[raw.t.isin(dates), ["t", "permno"]].copy()
        ids = pd.Index(sorted(rows.permno.unique()))
        rebal = pd.DatetimeIndex(dates)
        d = SimpleNamespace(rebal=rebal, close=pd.DataFrame(columns=ids))
        market = equity[equity.date.isin(dates)]
        with patch.object(ch, "load_comp", load), patch.object(ch, "crsp_monthend_me", return_value=market):
            with patch.object(ch, "merge_comp_crsp", book_equity_merge):
                features = ch.fundamental_chars(d)
            with patch.object(ch, "merge_comp_crsp", merge):
                features.update(ch.fundamental_chars_ext(d))
        for name, values in features.items():
            rows[name] = values.to_numpy()[values.index.get_indexer(rows.t), ids.get_indexer(rows.permno)]
        updates.append(rows)
    financial_panel = pd.concat(updates, ignore_index=True)
    z = raw.drop(columns=ch.ALL_FUND_CHARS).merge(financial_panel, on=["t", "permno"],
                                                validate="1:1")[["t", "permno", "ret", *names]]
    for name in ch.ALL_FUND_CHARS:
        z[name] = z[name].fillna(z.groupby("t")[name].transform("median"))
    standardized = ch.standardize(z.dropna(subset=names).reset_index(drop=True), names)
    standardized.to_parquet(out / "OLS18_FEATURES.parquet", index=False)
    (out / "ANNUAL_CLOCK.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return standardized


def fit(z, out):
    names = list(z.columns[3:])
    expected = pd.read_csv(STRATEGY / "results/ipca_full_gamma_20100101.csv", index_col=0)
    assert names == list(expected.index) and len(names) == 18
    with np.load(CACHE / "keys.npz", allow_pickle=False) as keys:
        days = pd.DatetimeIndex(keys["days"])
    month = days[~days.to_period("M").duplicated(keep="last")]
    available = return_realization_dates(month, days, 1)
    decision = month[month >= "2007"][0]
    train = z.loc[(z.t < "2007") & z.t.map(available).le(decision)].dropna(subset=["ret"])
    train = train.sort_values(["t", "permno"]).reset_index(drop=True)
    assert train.t.map(available).max() <= decision
    master = np.sort(train.permno.unique())
    b = fm_ols_b(train, names)
    model, gamma, lam, cov, residual = fit_ipca(train, names, 9, 100)
    diagonal_with_fallback = d_to_master(residual, np.r_[master, -1],
                                         {p: i for i, p in enumerate(master)})
    diagonal, fallback = diagonal_with_fallback[:-1], diagonal_with_fallback[-1]
    cov, ridge = covf_stable(cov, 9)
    # Production d_to_master uses the training median for securities without a residual.
    np.savez(out / "K9_FIT.npz", ols=b, gamma=gamma, cov=cov, diagonal=diagonal,
             master=master, names=np.asarray(names), fallback=fallback)
    scores, targets, errors = [], [], []
    for t, group in z[z.t.between("2010-01-01", "2025-10-31")].groupby("t"):
        x = group[names].to_numpy(float)
        mu, beta = x @ b, x @ gamma
        pos = pd.Index(master).get_indexer(group.permno)
        risk = np.where(pos >= 0, diagonal[pos], fallback)
        weights = tangency_ls(mu, beta, cov, risk)
        whitened = beta @ np.linalg.cholesky(cov) / np.sqrt(risk[:, None])
        alpha = mu / np.sqrt(risk)
        coef = np.linalg.lstsq(np.vstack([whitened, np.eye(9)]),
                              np.r_[alpha, np.zeros(9)], rcond=None)[0]
        independent = (alpha - whitened @ coef) / np.sqrt(risk)
        independent /= abs(independent).sum()
        errors.append(float(np.max(abs(weights-independent))))
        scores.append(pd.DataFrame(dict(date=t, permno=group.permno, score=mu)))
        targets.append(pd.DataFrame(dict(date=t, permno=group.permno, weight=weights)))
    assert max(errors) < 1e-12
    frozen = archived("ipca")
    new = pd.concat(targets, ignore_index=True)
    compare(frozen, new[new.date.isin(frozen.date)], ["weight"]).to_parquet(
        out / "K9_TARGETS.parquet", index=False)
    old_fit = np.load(GA / "k9/original_fit.npz", allow_pickle=False)
    old = pd.read_parquet(GA / "k9/original.parquet")
    old = old[old.t.isin(new.date)].copy()
    old["score"] = old[names].to_numpy(float) @ old_fit["b"]
    compare(old.rename(columns={"t": "date"})[["date", "permno", "score"]],
            pd.concat(scores, ignore_index=True), ["score"]).to_parquet(out / "K9_SCORES.parquet", index=False)
    new.to_parquet(out / "K9_REBUILT_TARGETS.parquet", index=False)
    stats = dict(train_rows=len(train), train_months=train.t.nunique(), training_cutoff=str(decision.date()),
                 last_settlement=str(train.t.map(available).max().date()), ridge=bool(ridge),
                 target_months=new.date.nunique(), independent_max_weight_error=max(errors),
                 frozen_score_basis="GA03 original same-spec refit")
    (out / "K9_TESTS.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse-features", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.relative_to(HERE)
    out.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(out / "OLS18_FEATURES.parquet") if args.reuse_features else build(out)
    print("Features", len(panel), flush=True)
    fit(panel, out)
