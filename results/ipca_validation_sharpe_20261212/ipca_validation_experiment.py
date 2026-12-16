# -*- coding: utf-8 -*-
"""Validation-Sharpe IPCA selection and fixed-budget IBES6 five-leg replacement."""
from __future__ import annotations
import gc
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIVE = ROOT / "results" / "fiveleg_improvement_20261201"
IPCA = ROOT / "results" / "ipca_true_20261209"
H8DIR = ROOT / "results" / "new_data_alpha_20261208"
ADOPT = ROOT / "results" / "ibes6_baseline_20261209"
for p in (ROOT, FIVE, IPCA, H8DIR, ADOPT, ROOT / "results" / "sharpe_offensive_20261202"):
    sys.path.insert(0, str(p))

import b4_quality_core as b4  # noqa: E402
import c1_capital_efficient as c1  # noqa: E402
import exp_combo_methods as ecm  # noqa: E402
import ipca_true_experiment as ite  # noqa: E402
import p01_baseline as p01  # noqa: E402
import p03_capital_ledger as p03  # noqa: E402
from characteristics_alpha import _monthly_from_daily  # noqa: E402
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3  # noqa: E402
from characteristics_alpha4 import all_chars_alpha4  # noqa: E402
from data_loader import load_crsp  # noqa: E402
from factors import FactorData, prepare, raw_momentum  # noqa: E402
from holdings_ledger import Month  # noqa: E402
from ipca_portfolio import tangency_ls  # noqa: E402
from overnight_smallcap_leg import rank_band  # noqa: E402
from portfolio_multifactor import zscore_frame  # noqa: E402
from portfolio_multifactor_strategy import build_intra_mom  # noqa: E402
from portfolio_multifactor_strategy import build_intra_mom  # noqa: E402
from research_ibes_alpha import build_ibes_monthly  # noqa: E402
from research_ibes_fiveleg_ablation import ibes_target  # noqa: E402
from research_new_data_alpha import _signal_matrix  # noqa: E402

COST = 0.001
VAL_FORM_START, VAL_FORM_END = "2010-01", "2014-12"
VAL_REAL_START, VAL_REAL_END = "2010-02", "2015-01"
FORM_START, FORM_END = "2015-01", "2025-10"
REAL_START, REAL_END = "2015-02", "2025-11"
EXPECTED_VAL, EXPECTED_FORMAL = 60, 130
NBOOT, BLOCK, SEED = 2000, 12, 20261209
PROVIDERS = ("ols_fm", "four_equal", "core", "ibes6", "wq40Q", "neissQ")
TIE_ORDER = {name: i for i, name in enumerate(PROVIDERS)}
OUT_FILES = ("validation_grid.csv", "validation_monthly.csv", "baseline_reconciliation.csv",
             "selected_targets.csv", "five_leg_monthly.csv", "five_leg_summary.csv",
             "five_leg_yearly.csv", "five_leg_segments.csv", "paired_bootstrap.csv",
             "run_manifest.json", "REPORT.md", "saved_output_audit.json")
FROZEN_IPCA_SHA256 = {
    "model_manifest.json": "764956696fe3fb8cca1369f9afdaee46305f225cf9207e3c126d93a0b75675b7",
    "z_panel.parquet": "86dfccf29eb3d3192ed13164ff26f067f7430c0132c386fcb8fcb2e8a78799cc",
    "covf_per_formation.csv": "ded9657e8a9385a1ce14f0c89fff6630870c602e093d59dfb068fa0672a6f352",
    "D_median_per_formation.csv": "b40d340beaf94fa24f9abf1c7bb1fff434bb790ab8f5764ccf6c7bcfb00f2242",
    "D_raw_long.parquet": "49f39448aae6d67b5ac694a28ddcd3e0aa643f44a22e786f117dfbec07fcae2d",
    "fm_b_regime.csv": "e2b60edff49001c75ca1f6c1d1b266dd9417d1787f9f32fbdd89b293e75b836b",
    "fidelity_report.csv": "712db8d4014108a91649bd2d8a119c1614d0c4ebfcc71e2a1f7bf7ab3706f5c1",
    "gamma_warmup_K5.npz": "3bdaa419c6bfd66d7040e6ed1abfa2331c7d81d6918dd4bcc13cd91c04abe3d5",
    "gamma_warmup_K6.npz": "2b2f08c421867811c15f4d3563840e76ebc721b2f8fcca790f8211bf01cf5dba",
    "gamma_formal_K5.npz": "3edeb3d7e532e89104382bc3d64827126535647a99687aa77cb3de2dc43f1d4c",
    "gamma_formal_K6.npz": "5cb70a861b58b3d11b0fcda85be4c9aa13df0130d092697bde6a13346ccacaf1",
    "ipca_true_model.py": "bce4016e8d5c2478626ad4451ee29ecc2facc0388178a4b663bbfb34c75f195a",
    "ipca_true_experiment.py": "a99c93079395ce5c416e90b2cb50bb6f39743a9adf6e720e35121e0d45a3b956",
    "l18_core.py": "af877fd9e063992612ff7e567a1f7f1df9b500f8559a7ccb9a9cf77e7a2d3b7f",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_prerequisites() -> str:
    needed = [*(IPCA / name for name in FROZEN_IPCA_SHA256 if name != "l18_core.py"),
              ROOT / "research" / "ipca_alpha" / "source_snapshot" / "research"
              / "ipca_alpha" / "l18_core.py",
              ROOT / "results" / "ipca_full_ols_holdings_20100101.csv",
              H8DIR / "h8_replacement_monthly.csv", H8DIR / "h7_target_counts.csv",
              ADOPT / "adoption_monthly_ibes6.csv", FIVE / "p03_config_pb.json",
              ROOT / "Data" / "ff_factors_daily.parquet",
              ROOT / "Data" / "crsp_clean_daily.parquet"]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen inputs: " + ", ".join(missing))
    for name, expected in FROZEN_IPCA_SHA256.items():
        path = (ROOT / "research" / "ipca_alpha" / "source_snapshot" / "research"
                / "ipca_alpha" / "l18_core.py") if name == "l18_core.py" else IPCA / name
        actual = _sha256(path)
        if actual != expected:
            raise RuntimeError(f"Frozen full-L18 input SHA256 mismatch for {name}: {actual}")
    manifest = json.loads((IPCA / "model_manifest.json").read_text(encoding="utf-8"))
    if any(v.get("status") != "PASS" for v in manifest.get("fidelity", {}).values()):
        raise RuntimeError("Complete L18 K5/K6 fidelity gate did not PASS")
    windows = manifest.get("train_windows", {})
    if windows.get("warmup", [])[:3] != ["2001-08", "2009-12", 101]:
        raise RuntimeError(f"Unexpected warmup training window: {windows.get('warmup')}")
    if windows.get("formal", [])[:3] != ["2001-08", "2015-01", 162]:
        raise RuntimeError(f"Unexpected formal training window: {windows.get('formal')}")
    for name in OUT_FILES:
        if (HERE / name).exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {HERE / name}")
    crsp_path = ROOT / "Data" / "crsp_clean_daily.parquet"
    if crsp_path.stat().st_size != 1_684_111_140:
        raise RuntimeError("Production CRSP input size differs from the frozen project fingerprint")
    crsp_sha = _sha256(crsp_path)
    expected_crsp_sha = "1b2441f20aee3e56ae9df6eb3170361964bfc7d8eaebda38d7b546ae58d7f7b9"
    if crsp_sha != expected_crsp_sha:
        raise RuntimeError(f"Production CRSP SHA256 differs from frozen fingerprint: {crsp_sha}")
    return crsp_sha


def _assert_dates(dates: pd.DatetimeIndex, start: str, end: str, n: int, label: str) -> None:
    dates = pd.DatetimeIndex(dates)
    periods = dates.to_period("M")
    expected = pd.period_range(start, end, freq="M")
    if len(dates) != n or not periods.equals(expected):
        got = f"{periods[0]}..{periods[-1]}" if len(periods) else "empty"
        raise RuntimeError(f"{label}: got {len(dates)} formations {got}; expected {n} {start}..{end}")
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise RuntimeError(f"{label}: duplicate or unordered formation dates")


def _period(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Select an exact, ordered realized-month slice for reported subperiods."""
    if "realized_month" not in frame:
        raise KeyError("monthly frame is missing realized_month")
    periods = pd.PeriodIndex(pd.to_datetime(frame["realized_month"]), freq="M")
    if periods.has_duplicates or not periods.is_monotonic_increasing:
        raise RuntimeError("monthly frame has duplicate or unordered realized months")
    expected = pd.period_range(start, end, freq="M")
    out = frame.loc[(periods >= expected[0]) & (periods <= expected[-1])].copy()
    actual = pd.PeriodIndex(pd.to_datetime(out["realized_month"]), freq="M")
    if not actual.equals(expected):
        raise RuntimeError(f"subperiod {start}..{end} has {len(actual)} months; expected {len(expected)}")
    return out


def _pad_book(book: dict, dates: pd.DatetimeIndex) -> dict:
    """Make deliberately empty-signal months explicit cash months for P03."""
    empty = pd.Series(dtype=float)
    for t in dates:
        if t not in book:
            book[t] = Month(0.0, empty.copy(), empty.copy(), 0.0, 0.0, 0.0, "next_close")
    return dict(sorted(book.items()))


def _trade_data(d: FactorData, start: str, end: str) -> FactorData:
    days = d.close.index[(d.close.index >= pd.Timestamp(start)) &
                         (d.close.index <= pd.Timestamp(end))]
    rebals = d.rebal[(d.rebal >= pd.Timestamp(start)) & (d.rebal <= pd.Timestamp(end))]
    if len(days) == 0 or len(rebals) == 0:
        raise RuntimeError(f"No trade data in {start}..{end}")
    return FactorData(d.close.loc[days], d.ret.loc[days], d.mcap.loc[days], d.dollarvol.loc[days],
                      d.ff.reindex(days), rebals, d.univ.reindex(rebals))


def _score_signals(d: FactorData) -> tuple[dict[str, pd.DataFrame], dict, dict, pd.DataFrame, pd.Series]:
    """Build production-aligned continuous mu providers and four production sleeve targets."""
    active = d.close.columns
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True, permnos=active)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    del px
    gc.collect()
    op = op.reindex(index=d.close.index, columns=active)

    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    neiss_raw = (ES3["net_equity_iss"] * g3["net_equity_iss"]).where(d.univ)
    with np.errstate(divide="ignore", invalid="ignore"):
        overnight = op / d.close.shift(1) - 1.0
    overnight_monthly = _monthly_from_daily(d, overnight)
    ov = overnight_monthly.to_numpy()
    on_mom = pd.DataFrame(np.nan, index=d.rebal, columns=active)
    for j in range(13, len(d.rebal)):
        block = ov[j - 12:j]
        count = np.isfinite(block).sum(axis=0)
        cumulative = np.nanprod(1.0 + block, axis=0) - 1.0
        cumulative[count < 8] = np.nan
        on_mom.iloc[j] = np.where(d.univ.iloc[j].to_numpy(bool), cumulative, np.nan)
    del overnight, overnight_monthly, ov
    gc.collect()
    g4 = all_chars_alpha4(d)
    wq_raw = g4["wq_alpha40"].where(d.univ)
    del g3, g4
    gc.collect()

    me = d.rebal
    quarters = me[me.month % 3 == 0]
    quarter_set = set(quarters)
    component_returns = {}
    for name, signal in (("m", zm), ("i", zi), ("h", zh52)):
        targets = ecm._targets(d, signal, me, "equal")
        book = ecm._target_sleeve(d, targets, me, d.close, "next_close", cost=0.0)
        component_returns[name] = ecm._natural_book_series(book, cost=0.0)["net"]
        del targets, book
    signal_weights = ecm._core_signal_weights(pd.DataFrame(component_returns), me, 36, 0.60, "iv")
    core_raw = (zm.mul(signal_weights["m"], axis=0)
                + zi.fillna(0.0).mul(signal_weights["i"], axis=0)
                + zh52.fillna(0.0).mul(signal_weights["h"], axis=0))
    core_score = zscore_frame(core_raw, d.univ)

    formations = pd.DatetimeIndex([t for t in me
                                   if pd.Period("2010-01", "M") <= t.to_period("M")
                                   <= pd.Period("2025-10", "M")])
    _assert_dates(formations, "2010-01", "2025-10", 190, "IBES6 coverage")
    source = build_ibes_monthly(d.rebal)
    if source.empty or not source.source_date.lt(source.signal_month).all():
        raise RuntimeError("IBES6 source is empty or contains a non-PIT snapshot")
    ibes_raw = _signal_matrix(source, "revision_breadth", d.rebal, active)
    del source
    # Match H8's start=2010 panel: the six-month warmup begins in 2010-01,
    # so no pre-2010 consensus observations can enter its smoothed signal.
    ibes_raw = ibes_raw.reindex(formations)
    ibes_smooth = ibes_raw.rolling(6, min_periods=3).mean().where(ibes_raw.notna())
    ibes_source_count = ibes_smooth.where(d.univ.reindex(formations)).notna().sum(axis=1).astype("int64")
    del ibes_raw
    gc.collect()
    ibes_score_window = zscore_frame(ibes_smooth, d.univ.reindex(formations))
    ibes_score = pd.DataFrame(np.nan, index=me, columns=active)
    ibes_score.loc[formations] = ibes_score_window
    del ibes_score_window
    wq_z = zscore_frame(wq_raw, d.univ)
    neiss_z = zscore_frame(neiss_raw, d.univ)
    wq_carry = ite.carry_quarterly(wq_z, me, quarter_set)
    neiss_carry = ite.carry_quarterly(neiss_z, me, quarter_set)
    score_panels = {"core": core_score, "ibes6": ibes_score,
                    "wq40Q": wq_carry, "neissQ": neiss_carry}
    score_panels["four_equal"] = sum(x.fillna(0.0) for x in score_panels.values()) / 4.0

    count_rows, ibes_targets = [], {}
    for t in formations:
        eligible = d.univ.loc[t].astype(bool) & d.mcap.loc[t].gt(0)
        target = ibes_target(ibes_smooth.loc[t], eligible)
        ibes_targets[t] = target
        count_rows.append({"formation_date": t, "signal": "ibes6",
                           "n_long": int(target.gt(0).sum()),
                           "n_short": int(target.lt(0).sum())})
    actual = pd.DataFrame(count_rows)
    frozen = pd.read_csv(H8DIR / "h7_target_counts.csv", parse_dates=["formation_date"])
    frozen = frozen.loc[frozen["signal"].eq("ibes6"),
                        ["formation_date", "n_long", "n_short"]].reset_index(drop=True)
    if (len(frozen) != 190 or len(actual) != 190
            or not np.array_equal(actual.formation_date.to_numpy("datetime64[ns]"),
                                  frozen.formation_date.to_numpy("datetime64[ns]"))
            or not np.array_equal(actual[["n_long", "n_short"]].to_numpy(),
                                  frozen[["n_long", "n_short"]].to_numpy())):
        raise RuntimeError("IBES6 monthly long/short counts do not match frozen H7/H8")
    del ibes_smooth, component_returns, signal_weights

    core_targets = ecm._targets(d, core_raw, me, "equal")
    small_signal = (-on_mom).where(rank_band(d, me, 1000, 3000, top=3000))
    small_targets = ecm._targets(d, small_signal, me, "equal")
    wq_month_targets = ecm._targets(d, wq_raw, me, "equal")
    wq_targets = {t: wq_month_targets[t] for t in quarters if t in wq_month_targets}
    neiss_targets = ecm._targets(d, neiss_raw, quarters, "equal")
    del on_mom, wq_month_targets, small_signal, core_raw
    del zm, zi, zh52, neiss_raw, wq_raw
    gc.collect()
    return score_panels, ibes_targets, {
        "core": core_targets, "small": small_targets,
        "wq40Q": wq_targets, "neissQ": neiss_targets,
    }, op, ibes_source_count


def _mu_vector(art: dict, scores: dict[str, pd.DataFrame], t: pd.Timestamp,
               K: int, provider: str):
    regime = ite.regime_of(t)
    permnos, Zt = art["z"][t]
    B, covf, D = ite.risk_inputs(art, t, K, permnos)
    if provider == "ols_fm":
        mu = Zt[:, 1:] @ art["b_fm"][regime]
    else:
        mu = scores[provider].loc[t].reindex(pd.Index(permnos)).fillna(0.0).to_numpy(float)
    if not np.isfinite(mu).all():
        raise RuntimeError(f"Non-finite expected return at {t} for {provider}")
    return permnos, mu, B, covf, D


def _targets_for(art: dict, scores: dict[str, pd.DataFrame], dates: pd.DatetimeIndex,
                 K: int, provider: str, empty_ibes_dates: set | None = None) -> dict:
    targets = {}
    empty_ibes_dates = set() if empty_ibes_dates is None else empty_ibes_dates
    for t in dates:
        if t not in art["z"]:
            raise RuntimeError(f"Missing complete L18 panel for {t}")
        permnos, mu, B, covf, D = _mu_vector(art, scores, t, K, provider)
        w = tangency_ls(mu, B, covf, D)
        gross = float(np.abs(w).sum())
        allowed_empty = provider == "ibes6" and t in empty_ibes_dates
        if not np.isfinite(w).all():
            raise RuntimeError(f"Non-finite IPCA tangency weights at {t}/{K}/{provider}")
        if allowed_empty:
            if gross > 1e-12:
                raise RuntimeError(f"IBES6 empty-signal month unexpectedly has exposure at {t}")
        elif abs(gross - 1.0) > 1e-8:
            raise RuntimeError(f"IPCA gross exposure is not one at {t}/{K}/{provider}: {gross}")
        targets[t] = pd.Series(w, index=permnos, dtype=float)
    return targets


def _single_leg_ledger(targets: dict, dates: pd.DatetimeIndex, d: FactorData,
                       trade: FactorData, rf_m: pd.Series, cfg) -> pd.DataFrame:
    book = ecm._target_sleeve(trade, targets, dates, trade.close, "next_close", cost=COST)
    book = _pad_book(book, dates)
    if any(m.execution_clock != "next_close" for m in book.values()):
        raise RuntimeError("Validation IPCA book is not next-close executed")
    weights = pd.DataFrame({"ipca": 1.0}, index=dates)
    books = {"ipca": book}
    exp, detail = p03.exposure_from_books(books, weights, cost=COST, return_details=True)
    mix = c1.measured_short_mix(books, weights, d.mcap, d.univ, dates=dates)
    exp = c1.attach_measured_mix(exp, mix)
    ledger, recon = p03.build_ledger(exp, rf_m, cfg)
    if len(ledger) != len(dates) or not ledger.index.equals(dates):
        raise RuntimeError("Validation ledger lost formation months")
    if recon["n_margin_violations"] != 0:
        raise RuntimeError("Validation PB capital ledger has margin violations")
    if not np.allclose(detail["net"], ledger["ls_net"], rtol=0, atol=1e-10):
        raise RuntimeError("Validation stock ledger differs from P03 input")
    out = ledger.join(detail[["turnover", "cost"]].rename(columns={"cost": "trade_cost"}))
    return out.join(mix[["mix_large", "mix_mid", "mix_small", "fallback_uniform"]])


def _sharpe(excess: np.ndarray) -> float:
    x = np.asarray(excess, dtype=float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Sharpe requires finite monthly observations")
    sd = x.std(ddof=1)
    return float(np.sqrt(12.0) * x.mean() / sd) if sd > 0 else float("nan")


def _stats(monthly: pd.DataFrame, label: str) -> dict:
    r = monthly["total_net"].to_numpy(float)
    rf = monthly["rf"].to_numpy(float)
    excess = r - rf
    if not np.isfinite(np.r_[r, rf]).all() or np.any(1.0 + r <= 0):
        raise RuntimeError(f"{label}: invalid return or rf series")
    nav = np.r_[1.0, np.cumprod(1.0 + r)]
    dd = nav[1:] / np.maximum.accumulate(nav)[:-1] - 1.0
    cagr = float(np.prod(1.0 + r) ** (12.0 / len(r)) - 1.0)
    rf_cagr = float(np.prod(1.0 + rf) ** (12.0 / len(rf)) - 1.0)
    return {
        "variant": label, "n_months": int(len(r)),
        "realized_start": str(pd.PeriodIndex(pd.to_datetime(monthly.realized_month), freq="M").min()),
        "realized_end": str(pd.PeriodIndex(pd.to_datetime(monthly.realized_month), freq="M").max()),
        "sharpe_rf_excess": _sharpe(excess), "net_cagr": cagr,
        "rf_cagr": rf_cagr, "cagr_minus_rf_pp": cagr - rf_cagr,
        "excess_arith_ann": float(12.0 * excess.mean()),
        "net_vol_ann": float(np.std(r, ddof=1) * np.sqrt(12.0)),
        "mdd": float(dd.min()), "avg_turnover": float(monthly.turnover.mean()),
        "avg_trade_cost": float(monthly.trade_cost.mean()),
        "sum_borrow_fee": float(monthly.borrow_fee.sum()),
        "avg_borrow_fee": float(monthly.borrow_fee.mean()),
        "margin_violations": int(monthly.margin_violation.sum()),
        "max_ledger_identity_resid": float(monthly.resid_identity.abs().max()),
        "max_ledger_equity_resid": float(monthly.resid_equity.abs().max()),
    }


def _build_production_books(d: FactorData, target_map: dict, op: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    me = d.rebal
    market_full, market_carry = ecm._delayed_market(d, me)
    core_book = ite.build_core_overlay(d, target_map["core"], me, market_full, market_carry)
    small_book = ecm._target_sleeve(d, target_map["small"], me, op, "next_open")
    wq_dates = pd.DatetimeIndex(sorted(target_map["wq40Q"]))
    neiss_dates = pd.DatetimeIndex(sorted(target_map["neissQ"]))
    wq_book = ecm._target_sleeve(d, target_map["wq40Q"], wq_dates, d.close, "next_close")
    neiss_book = ecm._target_sleeve(d, target_map["neissQ"], neiss_dates, d.close, "next_close")
    old_hold = pd.read_csv(ROOT / "results" / "ipca_full_ols_holdings_20100101.csv",
                           parse_dates=["date"])
    old_targets = {pd.Timestamp(t): g.set_index("permno", verify_integrity=True)["target_weight"].astype(float)
                   for t, g in old_hold.groupby("date", sort=True)}
    old_dates = pd.DatetimeIndex(sorted(old_targets))
    old_ipca_book = ecm._target_sleeve(d, old_targets, old_dates, d.close, "next_close")
    books = {"core": core_book, "small": small_book, "wq40Q": wq_book,
             "neissQ": neiss_book, "ipca": old_ipca_book}
    legs = pd.DataFrame({k: ecm._natural_book_series(v)["net"] for k, v in books.items()})
    legs = legs.loc["2010-01-01":].dropna()
    if tuple(legs.columns) != tuple(p01.LEGS):
        raise RuntimeError(f"Production leg order mismatch: {tuple(legs.columns)} != {tuple(p01.LEGS)}")
    w5 = ecm.rolling_alloc(legs, "iv", warmup=p01.WARMUP,
                           reest=p01.REEST, vol_win=36).loc["2015-01-01":"2025-10-31"]
    if len(w5) != EXPECTED_FORMAL or w5.isna().any().any():
        raise RuntimeError(f"Frozen five-leg allocation invalid: {len(w5)} rows")
    return books, w5


def _baseline_gate(books: dict, weights: pd.DataFrame, ibes_book: dict,
                   d: FactorData, rf_m: pd.Series, cfg) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    h8 = __import__("research_ibes_small_replacement_h8")
    W = h8.fixed_allocations(weights)["replace_small_ibes6"]
    use = {**books, "ibes": ibes_book}
    exp, detail = p03.exposure_from_books(use, W, cost=COST, return_details=True)
    mix = c1.measured_short_mix(use, W, d.mcap, d.univ, dates=exp.index)
    exp = c1.attach_measured_mix(exp, mix)
    ledger, recon = p03.build_ledger(exp, rf_m, cfg)
    if len(ledger) != EXPECTED_FORMAL or recon["n_margin_violations"] != 0:
        raise RuntimeError(f"Reconstructed IBES6 baseline invalid: {recon}")
    got = ledger.join(detail[["turnover", "cost"]].rename(columns={"cost": "trade_cost"}))
    got = got.join(mix[["mix_large", "mix_mid", "mix_small", "fallback_uniform"]])
    got = got.reset_index()
    got["variant"] = "reconstructed_old_ipca_ibes6"
    ref_specs = ((ADOPT / "adoption_monthly_ibes6.csv", "adoption"),
                 (H8DIR / "h8_replacement_monthly.csv", "h8"))
    refs = []
    for path, kind in ref_specs:
        ref = pd.read_csv(path, parse_dates=["formation_date", "realized_month"])
        if kind == "h8":
            ref = ref.loc[ref["variant"].eq("replace_small_ibes6")].copy()
        ref = ref.sort_values("formation_date").reset_index(drop=True)
        if len(ref) != EXPECTED_FORMAL:
            raise RuntimeError(f"{kind} reference has {len(ref)} months")
        for date_col in ("formation_date", "realized_month"):
            if not np.array_equal(ref[date_col].to_numpy("datetime64[ns]"),
                                  got[date_col].to_numpy("datetime64[ns]")):
                raise RuntimeError(f"{kind} baseline {date_col} differs")
        field_pairs = {"total_net": "net", "rf": "rf", "borrow_fee": "borrow_fee",
                       "long_notional": "long_notional", "short_notional": "short_notional"}
        row = {"reference": kind, "n_months": len(ref)}
        for actual, expected in field_pairs.items():
            diff = float(np.max(np.abs(got[actual].to_numpy(float) - ref[expected].to_numpy(float))))
            tol = 1e-12 if actual == "rf" else 1e-10
            row[f"max_abs_diff_{actual}"] = diff
            if not np.isfinite(diff) or diff > tol:
                raise RuntimeError(f"{kind} baseline {actual} mismatch {diff} > {tol}")
        refs.append(row)
    if recon["max_resid_identity"] >= 1e-10 or recon["max_resid_equity"] >= 1e-10:
        raise RuntimeError(f"Baseline P03 residual failed: {recon}")
    return got, pd.DataFrame(refs), recon


def _run_full() -> int:
    crsp_sha = _assert_prerequisites()
    started = time.time()
    print("[1/7] Load frozen full-L18 IPCA artifacts and one shared CRSP panel", flush=True)
    art = ite.load_model_artifacts()
    if any(v.get("status") != "PASS" for v in art["manifest"]["fidelity"].values()):
        raise RuntimeError("L18 IPCA K5/K6 fidelity gate failed")
    d0 = prepare(None, None, top_univ=3000)
    active = d0.close.columns[d0.univ.any(axis=0).to_numpy()]
    d = FactorData(d0.close[active], d0.ret[active], d0.mcap[active], d0.dollarvol[active],
                   d0.ff, d0.rebal, d0.univ[active])
    del d0
    gc.collect()
    print(f"    CRSP panel: {len(d.close):,} sessions × {len(d.close.columns):,} active permnos", flush=True)

    print("[2/7] Build four production-aligned mu signals and verify IBES6 counts", flush=True)
    scores, ibes_targets, target_map, op, ibes_source_count = _score_signals(d)
    val_forms = pd.DatetimeIndex([t for t in sorted(art["z"])
                                  if pd.Period(VAL_FORM_START, "M") <= t.to_period("M")
                                  <= pd.Period(VAL_FORM_END, "M")])
    formal_forms = pd.DatetimeIndex([t for t in sorted(art["z"])
                                     if pd.Period(FORM_START, "M") <= t.to_period("M")
                                     <= pd.Period(FORM_END, "M")])
    _assert_dates(val_forms, VAL_FORM_START, VAL_FORM_END, EXPECTED_VAL, "validation formations")
    _assert_dates(formal_forms, FORM_START, FORM_END, EXPECTED_FORMAL, "formal formations")
    for fs, rs, re, n in ((val_forms, VAL_REAL_START, VAL_REAL_END, EXPECTED_VAL),
                          (formal_forms, REAL_START, REAL_END, EXPECTED_FORMAL)):
        realized = fs.to_period("M") + 1
        if not realized.equals(pd.period_range(rs, re, freq="M")) or len(realized) != n:
            raise RuntimeError("Formation-to-realization month alignment failed")
        real_end = pd.DatetimeIndex([x.to_timestamp(how="end") for x in realized])
        if not (fs < real_end).all():
            raise RuntimeError("Formation date does not precede its realized month")

    rf_m = p01.rf_monthly(p01.load_rf_daily())
    cfg = c1.load_cap_configs()["PB"]
    trade_val = _trade_data(d, "2009-12-01", "2015-01-31")
    h8_empty_ibes_dates = {t for t, target in ibes_targets.items() if target.empty}
    all_forms = pd.DatetimeIndex(sorted(set(val_forms) | set(formal_forms)))
    ibes_availability = pd.DataFrame(index=all_forms)
    ibes_availability["universe_source_n"] = ibes_source_count.reindex(all_forms).fillna(0).astype("int64")
    ibes_availability["score_available"] = scores["ibes6"].reindex(all_forms).notna().any(axis=1)
    if (ibes_availability.universe_source_n.eq(0) & ibes_availability.score_available).any():
        raise RuntimeError("IBES6 score exists despite zero raw-source coverage")
    if (ibes_availability.universe_source_n.gt(0) & ~ibes_availability.score_available).any():
        bad = ibes_availability.index[ibes_availability.universe_source_n.gt(0)
                                      & ~ibes_availability.score_available].strftime("%Y-%m-%d").tolist()
        raise RuntimeError(f"IBES6 source exists but cross-sectional score failed: {bad}")
    no_ibes_score_dates = set(ibes_availability.index[ibes_availability.universe_source_n.eq(0)])
    ibes_availability["cash_exception"] = ibes_availability.universe_source_n.eq(0)
    print(f"    H8 empty IBES6 target months: {len(h8_empty_ibes_dates)}; "
          f"verified raw-source-missing cash months: {len(no_ibes_score_dates)}", flush=True)
    print("[3/7] Run the 12 pre-registered K×mu validation ledgers", flush=True)
    grid_rows, monthly_rows = [], []
    for K in (5, 6):
        for provider in PROVIDERS:
            targets = _targets_for(art, scores, val_forms, K, provider, no_ibes_score_dates)
            led = _single_leg_ledger(targets, val_forms, d, trade_val, rf_m, cfg)
            led["ibes_source_n"] = ibes_availability.reindex(led.index).universe_source_n.astype("int64")
            led["ibes_score_available"] = ibes_availability.reindex(led.index).score_available.to_numpy(bool)
            led["ibes_cash_exception"] = ibes_availability.reindex(led.index).cash_exception.to_numpy(bool)
            if provider == "ibes6":
                empty_rows = led.loc[led.index.intersection(pd.DatetimeIndex(no_ibes_score_dates))]
                if len(empty_rows) and (empty_rows[["long_notional", "short_notional"]].abs().to_numpy() > 1e-12).any():
                    raise RuntimeError("IBES6 empty snapshot months were not booked as cash")
            excess = led["total_net"] - led["rf"]
            grid_rows.append({
                "K": K, "mu_provider": provider, "n_months": len(led),
                "validation_excess_sharpe": _sharpe(excess.to_numpy(float)),
                "mean_excess_monthly": float(excess.mean()),
                "net_cagr": float(np.prod(1.0 + led.total_net.to_numpy(float)) **
                                   (12.0 / len(led)) - 1.0),
                "avg_turnover": float(led.turnover.mean()),
                "avg_trade_cost": float(led.trade_cost.mean()),
                "borrow_fee_sum": float(led.borrow_fee.sum()),
                "margin_violations": int(led.margin_violation.sum()),
                "max_resid_identity": float(led.resid_identity.abs().max()),
            })
            out = led.reset_index().rename(columns={"index": "formation_date"})
            out.insert(0, "mu_provider", provider)
            out.insert(0, "K", K)
            monthly_rows.append(out)
            del targets, led, out
            gc.collect()
    grid = pd.DataFrame(grid_rows)
    monthly_val = pd.concat(monthly_rows, ignore_index=True)
    if (grid.n_months.ne(EXPECTED_VAL).any() or grid.margin_violations.ne(0).any()
            or not np.isfinite(grid.validation_excess_sharpe).all()):
        raise RuntimeError("Validation grid incomplete, invalid or margin-violating")
    grid["tie_priority"] = grid.mu_provider.map(TIE_ORDER)
    best_sharpe = float(grid.validation_excess_sharpe.max())
    tied = grid.loc[grid.validation_excess_sharpe.ge(best_sharpe - 1e-12)]
    chosen = tied.sort_values(["K", "tie_priority"], kind="stable").iloc[0]
    grid = grid.sort_values(["validation_excess_sharpe", "K", "tie_priority"],
                            ascending=[False, True, True], kind="stable").reset_index(drop=True)
    selected_K, selected_provider = int(chosen.K), str(chosen.mu_provider)
    print(f"    Selected K{selected_K}/{selected_provider}; validation excess Sharpe="
          f"{chosen.validation_excess_sharpe:.8f}", flush=True)
    grid.to_csv(HERE / "validation_grid.csv", index=False)
    monthly_val.to_csv(HERE / "validation_monthly.csv", index=False)
    del monthly_val, trade_val
    gc.collect()

    print("[4/7] Rebuild frozen H8 base weights and six-month IBES book", flush=True)
    old_books, w5 = _build_production_books(d, target_map, op)
    h8mod = __import__("research_ibes_small_replacement_h8")
    h8_alloc = h8mod.fixed_allocations(w5)["replace_small_ibes6"]
    ibes_forms = pd.DatetimeIndex([t for t in d.rebal
                                   if pd.Timestamp("2010-01-01") <= t <= pd.Timestamp("2025-10-31")])
    ibes_book = ecm._target_sleeve(d, ibes_targets, ibes_forms, d.close, "next_close", cost=COST)
    ibes_book = _pad_book(ibes_book, ibes_forms)
    monthly_base, base_recon, recon = _baseline_gate(old_books, w5, ibes_book, d, rf_m, cfg)
    base_summary = _stats(monthly_base, "IBES6_base_rebuilt_old_IPCA")
    print(f"    H8 baseline exact reconstruction PASS; Sharpe={base_summary['sharpe_rf_excess']:.8f}",
          flush=True)
    base_recon.to_csv(HERE / "baseline_reconciliation.csv", index=False)

    print("[5/7] Replace only the IPCA sleeve with the selected full-L18 specification", flush=True)
    chosen_targets = _targets_for(art, scores, formal_forms, selected_K, selected_provider, no_ibes_score_dates)
    trade_formal = _trade_data(d, "2014-12-01", "2025-11-30")
    new_ipca = ecm._target_sleeve(trade_formal, chosen_targets, formal_forms,
                                  trade_formal.close, "next_close", cost=COST)
    new_ipca = _pad_book(new_ipca, formal_forms)
    if any(m.execution_clock != "next_close" for m in new_ipca.values()):
        raise RuntimeError("Selected formal IPCA book is not next-close executed")
    new_books = {"core": old_books["core"], "small": old_books["small"],
                 "wq40Q": old_books["wq40Q"], "neissQ": old_books["neissQ"],
                 "ipca": new_ipca, "ibes": ibes_book}
    Wnew = h8_alloc.copy()
    if Wnew["small"].ne(0).any() or not np.array_equal(Wnew["ibes"].to_numpy(),
                                                       w5["small"].to_numpy()):
        raise RuntimeError("H8 fixed-budget IBES6 allocation changed")
    exp_new, detail_new = p03.exposure_from_books(new_books, Wnew, cost=COST, return_details=True)
    mix_new = c1.measured_short_mix(new_books, Wnew, d.mcap, d.univ, dates=exp_new.index)
    exp_new = c1.attach_measured_mix(exp_new, mix_new)
    ledger_new, recon_new = p03.build_ledger(exp_new, rf_m, cfg)
    if (len(ledger_new) != EXPECTED_FORMAL or recon_new["n_margin_violations"] != 0
            or not ledger_new.index.equals(w5.index)):
        raise RuntimeError(f"Selected five-leg candidate ledger failed: {recon_new}")
    if not np.allclose(detail_new.net, ledger_new.ls_net, rtol=0, atol=1e-10):
        raise RuntimeError("Selected five-leg stock net and P03 exposure differ")
    challenger = ledger_new.join(detail_new[["turnover", "cost"]].rename(columns={"cost": "trade_cost"}))
    challenger = challenger.join(mix_new[["mix_large", "mix_mid", "mix_small", "fallback_uniform"]])
    challenger["ibes_source_n"] = ibes_availability.reindex(formal_forms).universe_source_n.to_numpy("int64")
    challenger["ibes_score_available"] = ibes_availability.reindex(formal_forms).score_available.to_numpy(bool)
    challenger["ibes_cash_exception"] = ibes_availability.reindex(formal_forms).cash_exception.to_numpy(bool)
    challenger = challenger.reset_index()
    challenger["variant"] = "selected_ipca_replacement"
    challenger["selected_K"] = selected_K
    challenger["selected_mu_provider"] = selected_provider
    baseline = monthly_base.copy()
    baseline["variant"] = "ibes6_current_ipca_baseline"
    baseline["selected_K"] = np.nan
    baseline["selected_mu_provider"] = "current_production_OLS"
    all_monthly = pd.concat([baseline, challenger], ignore_index=True, sort=False)
    base_row = all_monthly.loc[all_monthly.variant.eq("ibes6_current_ipca_baseline")].sort_values("realized_month")
    new_row = all_monthly.loc[all_monthly.variant.eq("selected_ipca_replacement")].sort_values("realized_month")
    if (len(base_row) != EXPECTED_FORMAL or len(new_row) != EXPECTED_FORMAL
            or not np.array_equal(base_row.realized_month.to_numpy("datetime64[ns]"),
                                  new_row.realized_month.to_numpy("datetime64[ns]"))
            or not np.array_equal(base_row.rf.to_numpy(float), new_row.rf.to_numpy(float))):
        raise RuntimeError("Baseline and challenger do not share exact months and rf")
    stats = pd.DataFrame([_stats(base_row, "ibes6_current_ipca_baseline"),
                          _stats(new_row, "selected_ipca_replacement")])
    yearly_rows = []
    segment_rows = []
    for name, frame in (("ibes6_current_ipca_baseline", base_row),
                        ("selected_ipca_replacement", new_row)):
        for year, group in frame.groupby(pd.to_datetime(frame.realized_month).dt.year):
            row = _stats(group.reset_index(drop=True), name)
            row["segment"] = f"year_{year}"
            yearly_rows.append(row)
        for label, start, end in (("early_2015-02_to_2020-01", "2015-02", "2020-01"),
                                  ("late_2020-02_to_2025-11", "2020-02", "2025-11")):
            group = _period(frame, start, end)
            row = _stats(group.reset_index(drop=True), name)
            row["segment"] = label
            segment_rows.append(row)
    yearly = pd.DataFrame(yearly_rows)
    segments = pd.DataFrame(segment_rows)
    pair = _paired_bootstrap(
        new_row.total_net.to_numpy(float) - new_row.rf.to_numpy(float),
        base_row.total_net.to_numpy(float) - base_row.rf.to_numpy(float),
        new_row.total_net.to_numpy(float), base_row.total_net.to_numpy(float),
        reps=NBOOT, block=BLOCK, seed=SEED,
    )
    pair_df = pd.DataFrame([{"comparison": "selected_IPCA_vs_current_IBES6_baseline",
                             "n_months": EXPECTED_FORMAL, "bootstrap_reps": NBOOT,
                             "block_months": BLOCK, "seed": SEED, **pair}])
    targets_out = []
    for t, target in chosen_targets.items():
        targets_out.extend({"formation_date": t, "permno": int(p), "target_weight": float(w)}
                           for p, w in target.items() if float(w) != 0.0)
    targets_df = pd.DataFrame(targets_out)
    if targets_df.empty or not np.isfinite(targets_df.target_weight.to_numpy(float)).all():
        raise RuntimeError("Selected formal targets are missing or non-finite")
    targets_df.to_csv(HERE / "selected_targets.csv", index=False)
    all_monthly.to_csv(HERE / "five_leg_monthly.csv", index=False)
    stats.to_csv(HERE / "five_leg_summary.csv", index=False)
    yearly.to_csv(HERE / "five_leg_yearly.csv", index=False)
    segments.to_csv(HERE / "five_leg_segments.csv", index=False)
    pair_df.to_csv(HERE / "paired_bootstrap.csv", index=False)

    print("[6/7] Save input manifest and report", flush=True)
    inputs = [
        IPCA / "model_manifest.json", IPCA / "z_panel.parquet", IPCA / "covf_per_formation.csv",
        IPCA / "D_median_per_formation.csv", IPCA / "D_raw_long.parquet", IPCA / "fm_b_regime.csv",
        IPCA / "fidelity_report.csv", IPCA / "ipca_true_model.py", IPCA / "ipca_true_experiment.py",
        *(IPCA / f"gamma_{regime}_K{k}.npz" for regime in ("warmup", "formal") for k in (5, 6)),
        ROOT / "results" / "ipca_full_ols_holdings_20100101.csv",
        H8DIR / "h8_replacement_monthly.csv", H8DIR / "h7_target_counts.csv",
        ADOPT / "adoption_monthly_ibes6.csv", FIVE / "p03_capital_ledger.py",
        FIVE / "c1_capital_efficient.py", FIVE / "p03_config_pb.json",
        ROOT / "exp_combo_methods.py", ROOT / "research_ibes_small_replacement_h8.py",
        ROOT / "research_ibes_alpha.py", ROOT / "research_ibes_fiveleg_ablation.py",
        ROOT / "research_new_data_alpha.py", ROOT / "characteristics_alpha.py",
        ROOT / "characteristics_alpha3.py", ROOT / "characteristics_alpha4.py",
        ROOT / "portfolio_multifactor.py", ROOT / "portfolio_multifactor_strategy.py",
        ROOT / "factors.py", ROOT / "data_loader.py", ROOT / "ipca_portfolio.py",
        ROOT / "holdings_ledger.py", IPCA / "ipca_true_model.py",
        IPCA / "ipca_true_experiment.py", FIVE / "p01_baseline.py",
        FIVE / "p03_capital_ledger.py", FIVE / "c1_capital_efficient.py",
        ROOT / "Data" / "ff_factors_daily.parquet",
        HERE / "PREREG.md", HERE / "ipca_validation_experiment.py",
    ]
    input_meta = {}
    for path in inputs:
        input_meta[str(path)] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
    crsp_path = ROOT / "Data" / "crsp_clean_daily.parquet"
    input_meta[str(crsp_path)] = {"bytes": crsp_path.stat().st_size, "sha256": crsp_sha}
    manifest = {
        "version": "ipca-validation-sharpe-full-l18-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection": {"metric": "PB total_net - realized_month rf; sample sd ddof=1; annualized sqrt(12)",
                      "selected_K": selected_K, "selected_mu_provider": selected_provider,
                      "selected_validation_excess_sharpe": float(chosen.validation_excess_sharpe),
                      "all_12_grid_rows": len(grid), "tie_tolerance": 1e-12,
                      "K_tie_rule": "smaller K",
                      "provider_tie_order": list(PROVIDERS)},
        "time_boundary": {
            "warmup_last_label_month": "2009-12 (formation 2009-11; observed by 2010-01 decision)",
            "validation_first_formation": "2010-01; validation outcomes begin 2010-02",
            "formal_last_training_label_month": "2015-01 (formation 2014-12; observed by 2015-01-30 close)",
            "formal_first_formation": "2015-01-30 close; execution begins next trading session",
            "assertion": "every realized month equals formation month plus one; no current/future realized return enters a target",
        },
        "windows": {"validation_formation": [VAL_FORM_START, VAL_FORM_END, EXPECTED_VAL],
                    "validation_realization": [VAL_REAL_START, VAL_REAL_END, EXPECTED_VAL],
                    "formal_formation": [FORM_START, FORM_END, EXPECTED_FORMAL],
                    "formal_realization": [REAL_START, REAL_END, EXPECTED_FORMAL]},
        "capital_ledger": {"engine": "P03 PB + C1 measured short mix", "trade_cost": COST,
                           "margin_violations_validation": int(grid.margin_violations.sum()),
                           "margin_violations_formal": int(ledger_new.margin_violation.sum()),
                           "baseline_reconciliation": base_recon.to_dict("records"),
                           "baseline_p03_reconciliation": recon,
                           "challenger_p03_reconciliation": recon_new},
        "ipca": {"specification": "complete colleague L18 restricted KPS; K5/K6; no feature reduction",
                 "model_fidelity": art["manifest"]["fidelity"],
                 "risk_windows": art["manifest"]["risk_inputs"],
                 "frozen_input_sha256": FROZEN_IPCA_SHA256},
        "ibes_signal_availability": [
            {"formation_date": t.strftime("%Y-%m-%d"),
             "universe_source_n": int(row.universe_source_n),
             "score_available": bool(row.score_available),
             "cash_exception": bool(row.cash_exception)}
            for t, row in ibes_availability.iterrows()],
        "bootstrap": {"method": "paired circular block", "reps": NBOOT,
                      "block_months": BLOCK, "seed": SEED},
        "inputs": input_meta,
        "elapsed_seconds": round(time.time() - started, 2),
        "caveats": [
            "2010-2014 is an already-viewed development validation window, not pristine holdout",
            "2015-2025 is repeatedly used development history; full backtest is pseudo-OOS",
            "RESTATED fundamentals and local colleague-data/link reconstruction caveats are inherited from model_manifest",
            "2025-12 is excluded to preserve the 130-month H8 common window",
            "IBES score availability is checked separately from H8 tail-list counts; only genuinely unavailable continuous scores map to cash",
            "IBES snapshot-date PIT is checked; IBES-permno link-history PIT is inherited from H8 and remains unverified",
            "WQ40 uses the production wiring: raw wq_alpha40 high values long despite EXPECT_SIGN=-1 not being applied",
        ],
    }
    (HERE / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    s0 = stats.set_index("variant")
    pr = pair_df.iloc[0]
    lines = [
        "# 验证期超额夏普选择：完整 L18 IPCA 替换五腿实验", "",
        f"- 选择结果：K{selected_K} + {selected_provider}；2010-02 至 2015-01 验证期 PB 总资本 RF 超额 Sharpe = {chosen.validation_excess_sharpe:.6f}。",
        "- 五腿主回测：2015-02 至 2025-11，共 130 个实现月；固定 H8 IBES6 预算，替换 IPCA 腿，其余腿权重逐月保持原值。",
        "- 口径：P03 PB 资本总收益减实现月 rf；C1 按 top3000 实测空头市值档；单边成本 10bp。",
        "- 基线逐月复现 H8 与 IBES6 adoption 月表，net/rf/借券费/多空名义对账闸门见 baseline_reconciliation.csv。",
        "- 2010–2014 与 2015–2025 都是反复使用过的开发历史；下列结果不构成独立样本外确认。",
        "- IBES 快照时间满足 statpers < 形成日；IBES-PERMNO 历史链接 PIT 尚未终验。",
        "", "## 验证网格", "",
        "| K | μ 来源 | 验证期超额 Sharpe | 年化算术超额 | 净 CAGR | 平均换手 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in grid.sort_values(["K", "tie_priority"]).itertuples():
        lines.append(f"| {row.K} | {row.mu_provider} | {row.validation_excess_sharpe:.6f} | "
                     f"{row.mean_excess_monthly*12:.2%} | {row.net_cagr:.2%} | {row.avg_turnover:.4f} |")
    lines += ["", "## 正式五腿回测", "",
              "| 组合 | RF 超额 Sharpe | 净 CAGR | CAGR−rf | MDD | 年化波动 | 平均换手 | 借券费合计 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ("ibes6_current_ipca_baseline", "selected_ipca_replacement"):
        r = s0.loc[name]
        lines.append(f"| {name} | {r.sharpe_rf_excess:.4f} | {r.net_cagr:.2%} | "
                     f"{r.cagr_minus_rf_pp:.2%} | {r.mdd:.2%} | {r.net_vol_ann:.2%} | "
                     f"{r.avg_turnover:.4f} | {r.sum_borrow_fee:.4f} |")
    for row in segments.itertuples():
        lines.append(f"| {row.segment} / {row.variant} | {row.sharpe_rf_excess:.4f} | {row.net_cagr:.2%} | "
                     f"{row.cagr_minus_rf_pp:.2%} | {row.mdd:.2%} | {row.net_vol_ann:.2%} | "
                     f"{row.avg_turnover:.4f} | {row.sum_borrow_fee:.4f} |")
    lines += ["", f"配对 12 月圆块 bootstrap：ΔSharpe = {pr['d_sharpe']:+.4f}，95% CI "
              f"[{pr['d_sharpe_ci_lo']:+.4f}, {pr['d_sharpe_ci_hi']:+.4f}]；ΔCAGR = {pr['d_cagr']:+.2%}，"
              f"95% CI [{pr['d_cagr_ci_lo']:+.2%}, {pr['d_cagr_ci_hi']:+.2%}]。",
              "", "## 可复算工件", "",
              "validation_grid.csv、validation_monthly.csv、selected_targets.csv、",
              "five_leg_monthly.csv、five_leg_summary.csv、five_leg_yearly.csv、",
              "five_leg_segments.csv、paired_bootstrap.csv、baseline_reconciliation.csv、run_manifest.json。"]
    (HERE / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[7/7] Complete in {time.time()-started:.0f}s. Results: {HERE}", flush=True)
    print(stats[["variant", "sharpe_rf_excess", "net_cagr", "mdd"]].to_string(index=False), flush=True)
    print(pair_df.to_string(index=False), flush=True)
    del op, d, art
    gc.collect()
    return 0




def _cagr(returns: np.ndarray) -> float:
    x = np.asarray(returns, dtype=float)
    if not len(x) or not np.isfinite(x).all() or np.any(1.0 + x <= 0):
        return float("nan")
    return float(np.prod(1.0 + x) ** (12.0 / len(x)) - 1.0)


def _paired_bootstrap(excess_a: np.ndarray, excess_b: np.ndarray,
                      net_a: np.ndarray, net_b: np.ndarray,
                      reps: int, block: int, seed: int) -> dict:
    """Paired circular blocks: Sharpe uses RF excess; CAGR uses total net returns."""
    ea, eb = np.asarray(excess_a, float), np.asarray(excess_b, float)
    ra, rb = np.asarray(net_a, float), np.asarray(net_b, float)
    if not (ea.shape == eb.shape == ra.shape == rb.shape) or ea.ndim != 1:
        raise ValueError("paired bootstrap inputs must be aligned one-dimensional arrays")
    n = len(ea)
    if n < block + 2 or not np.isfinite(np.r_[ea, eb, ra, rb]).all():
        raise ValueError("paired bootstrap requires finite aligned series and enough months")
    ds = np.empty(reps, dtype=float)
    dc = np.empty(reps, dtype=float)
    rng = np.random.default_rng(seed)
    nblocks = int(np.ceil(n / block))
    offsets = np.arange(block)[None, :]
    for j in range(reps):
        starts = rng.integers(0, n, size=nblocks)
        idx = ((starts[:, None] + offsets) % n).ravel()[:n]
        ds[j] = _sharpe(ea[idx]) - _sharpe(eb[idx])
        dc[j] = _cagr(ra[idx]) - _cagr(rb[idx])
    ds, dc = ds[np.isfinite(ds)], dc[np.isfinite(dc)]
    if not len(ds) or not len(dc):
        raise RuntimeError("paired bootstrap produced no finite draws")
    return {
        "d_sharpe": _sharpe(ea) - _sharpe(eb),
        "d_sharpe_ci_lo": float(np.percentile(ds, 2.5)),
        "d_sharpe_ci_hi": float(np.percentile(ds, 97.5)),
        "d_cagr": _cagr(ra) - _cagr(rb),
        "d_cagr_ci_lo": float(np.percentile(dc, 2.5)),
        "d_cagr_ci_hi": float(np.percentile(dc, 97.5)),
        "valid_sharpe_draws": int(len(ds)), "valid_cagr_draws": int(len(dc)),
    }


def main() -> int:
    return _run_full()


if __name__ == "__main__":
    raise SystemExit(main())
