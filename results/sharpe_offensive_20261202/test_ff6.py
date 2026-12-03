# -*- coding: utf-8 -*-
"""FF6 暴露模块轻量测试（不加载CRSP）。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac

import ff6_fiveleg_exposure as h


class TestFF6(unittest.TestCase):
    def test_monthly_compounding(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ff.parquet"
            d = pd.DataFrame({"date": pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-03"]),
                              **{c: [0.01, 0.02, 0.03] for c in h.FF6}})
            d.to_parquet(p, index=False)
            m = h.ff6_monthly(p)
            self.assertAlmostEqual(float(m.iloc[0]["mktrf"]), 1.01 * 1.02 - 1.0, places=12)
            self.assertAlmostEqual(float(m.iloc[1]["mktrf"]), 0.03, places=12)

    def test_missing_factor_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ff.parquet"
            pd.DataFrame({"date": pd.to_datetime(["2020-01-01"]),
                          **{c: [0.0] for c in h.FF6 if c != "umd"}}).to_parquet(p, index=False)
            with self.assertRaises(ValueError):
                h.ff6_monthly(p)

    def test_duplicate_dates_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ff.parquet"
            pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-01-01"]),
                          **{c: [0.0, 0.0] for c in h.FF6}}).to_parquet(p, index=False)
            with self.assertRaises(ValueError):
                h.ff6_monthly(p)

    def test_manual_nw_matches_statsmodels(self):
        rng = np.random.default_rng(4)
        n = 100
        X = sm.add_constant(rng.normal(size=(n, 3)))
        e = rng.normal(size=n)
        for i in range(1, n):
            e[i] += 0.6 * e[i - 1]
        fit = sm.OLS(X @ np.array([0.01, 0.5, -0.2, 0.1]) + e, X).fit()
        for lag in (3, 4, 5):
            a = h.manual_nw_cov(X, fit.resid, lag)
            b = cov_hac(fit, nlags=lag, use_correction=False)
            self.assertLess(float(np.max(np.abs(a - b))), 1e-10)

    def test_regression_known_alpha_beta(self):
        rng = np.random.default_rng(8)
        idx = pd.period_range("2015-02", periods=80, freq="M").to_timestamp(how="end")
        X = pd.DataFrame(rng.normal(0, 0.02, (80, 6)), index=idx, columns=h.FF6)
        beta = np.array([0.2, -0.1, 0.3, 0.4, -0.2, 0.15])
        y = 0.002 + X.to_numpy() @ beta + rng.normal(0, 0.01, 80)
        rows = h.regress_ff6(pd.Series(y, index=idx), X)
        self.assertEqual([r["lag"] for r in rows], [3, 4, 5])
        for r in rows:
            self.assertAlmostEqual(r["alpha_monthly"], 0.002, delta=0.004)
            self.assertAlmostEqual(r["beta_mktrf"], 0.2, delta=0.08)
            self.assertIn("alpha_se", r)
            self.assertIn("p_umd", r)
            self.assertIn("sig_umd", r)

    def test_report_contains_required_fields(self):
        idx = pd.period_range("2015-02", periods=60, freq="M").to_timestamp(how="end")
        rng = np.random.default_rng(9)
        X = pd.DataFrame(rng.normal(0, 0.02, (60, 6)), index=idx, columns=h.FF6)
        y = pd.Series(0.002 + X.to_numpy() @ np.array([0.2, -0.1, 0.3, 0.4, -0.2, 0.15])
                      + rng.normal(0, 0.01, 60), index=idx)
        names = ["PORT_fiveleg", "leg_core", "leg_small", "leg_wq40Q", "leg_neissQ", "leg_ipca"]
        reg = pd.DataFrame([{"series": nm, **r} for nm in names for r in h.regress_ff6(y, X)])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "report.md"
            h.render_report(reg, {"sharpe": 1.366248, "n": 60}, p)
            txt = p.read_text(encoding="utf-8")
            port_alpha = reg[(reg["series"] == "PORT_fiveleg") & (reg["lag"] == 5)].iloc[0]["alpha_annual_arith"]
            self.assertIn(f"{port_alpha*100:.2f}%", txt)
            for key in ("alpha", "NW SE", "mktrf", "umd", "NW3", "NW4", "NW5", "显著性",
                        "60个实现月", "adjR²", "条件数", "月频"):
                self.assertIn(key, txt)

    def test_portfolio_ledger_reproduction(self):
        port = pd.read_csv(h.PORT_LEDGER, parse_dates=["realized_month"])
        port = port.set_index("realized_month").sort_index()
        per = port.index.to_period("M")
        mask = (per >= pd.Period("2015-02", "M")) & (per <= pd.Period("2025-12", "M"))
        sub = port.loc[mask]
        sh = float(h.sharpe_excess(sub["total_net"], sub["rf"]))
        self.assertEqual(len(sub), 131)
        self.assertAlmostEqual(sh, 1.3662483821428273, places=10)

    def test_nan_factor_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ff.parquet"
            d = pd.DataFrame({"date": pd.to_datetime(["2020-01-01"]),
                              **{c: [0.0] for c in h.FF6}})
            d.loc[0, "umd"] = np.nan
            d.to_parquet(p, index=False)
            with self.assertRaises(ValueError):
                h.ff6_monthly(p)

    def test_missing_month_rejected(self):
        idx = pd.period_range("2015-02", periods=60, freq="M").to_timestamp(how="end")
        idx = idx.delete(10)
        rng = np.random.default_rng(10)
        X = pd.DataFrame(rng.normal(0, 0.02, (len(idx), 6)), index=idx, columns=h.FF6)
        y = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
        with self.assertRaises(ValueError):
            h.regress_ff6(y, X)

    def test_duplicate_month_rejected(self):
        idx = pd.period_range("2015-02", periods=60, freq="M").to_timestamp(how="end")
        idx = idx.append(pd.DatetimeIndex([idx[0]]))
        rng = np.random.default_rng(11)
        X = pd.DataFrame(rng.normal(0, 0.02, (len(idx), 6)), index=idx, columns=h.FF6)
        y = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
        with self.assertRaises(ValueError):
            h.regress_ff6(y, X)

    def test_p04_capital_wrapper(self):
        from holdings_ledger import Month
        dates = pd.to_datetime(["2015-01-30", "2015-02-27", "2015-03-31"])
        book = {t: Month(0.01, pd.Series({"a": 0.5, "b": -0.5}),
                         pd.Series({"a": 0.505, "b": -0.495}), 0.0, 0.0, 0.0, "next_close")
                for t in dates}
        rf = pd.Series([0.001, 0.002, 0.003, 0.004],
                       index=pd.period_range("2015-01", periods=4, freq="M"))
        cfg = h.p04.load_capital_config()
        s, recon = h.book_capital_series("toy", book, rf, cfg)
        W = pd.DataFrame({"toy": 1.0}, index=dates)
        direct, _ = h.p04.capital_ledger_frame({"toy": book}, W, rf, cfg)
        direct = direct.set_index("realized_month")[["total_net", "rf", "excess_total"]]
        pd.testing.assert_frame_equal(s, direct)

    def test_expected_n_guard(self):
        idx = pd.period_range("2015-02", periods=60, freq="M").to_timestamp(how="end")
        rng = np.random.default_rng(12)
        X = pd.DataFrame(rng.normal(0, 0.02, (60, 6)), index=idx, columns=h.FF6)
        y = pd.Series(rng.normal(0, 0.01, 60), index=idx)
        with self.assertRaises(ValueError):
            h.regress_ff6(y, X, expected_n=131)

    def test_nat_date_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ff.parquet"
            d = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", None]),
                              **{c: [0.0, 0.0] for c in h.FF6}})
            d.to_parquet(p, index=False)
            with self.assertRaises(ValueError):
                h.ff6_monthly(p)

    def test_required_inputs_exist(self):
        missing = [str(p) for p in h.required_inputs() if not p.exists()]
        self.assertEqual(missing, [])

    def test_publish_rollback(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"; tmp = Path(td) / "tmp"
            out.mkdir(); tmp.mkdir()
            names = ["a.csv", "b.csv", "c.csv"]
            for n in names:
                (out / n).write_text("old")
                (tmp / n).write_text("new")
            real_replace = __import__("os").replace
            calls = {"n": 0}
            def flaky(src, dst):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("injected")
                return real_replace(src, dst)
            with patch("os.replace", side_effect=flaky):
                with self.assertRaises(OSError):
                    h.publish_files(tmp, out, names)
            for n in names:
                self.assertEqual((out / n).read_text(), "old")

    def test_run_full_production_naming(self):
        from unittest.mock import patch
        port = pd.read_csv(h.PORT_LEDGER, parse_dates=["realized_month"])
        idx = pd.DatetimeIndex(port["realized_month"])
        idx = idx[(idx.to_period("M") >= pd.Period("2015-02", "M")) &
                  (idx.to_period("M") <= pd.Period("2025-12", "M"))]
        rng = np.random.default_rng(42)
        excess = 0.009 + rng.normal(0, 0.001, len(idx))
        def fake_series(nm, book, rf, cfg):
            s = pd.DataFrame({"total_net": excess + 0.001, "rf": 0.001,
                              "excess_total": excess}, index=idx)
            return s, {}
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            with patch.object(h, "reconstruct_books", return_value={nm: {} for nm in h.p04.LEGS}), \
                 patch.object(h, "book_capital_series", side_effect=fake_series), \
                 patch.object(h, "required_inputs", return_value=[h.FF6_PATH, h.PORT_LEDGER, Path(h.__file__)]):
                h.run_full(out, True)
            reg = pd.read_csv(out / "ff6_regressions.csv")
            self.assertIn("leg_core", set(reg["series"]))
            self.assertNotIn("core", set(reg["series"]))
            txt = (out / "ff6_report.md").read_text(encoding="utf-8")
            self.assertIn("leg_core", txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
