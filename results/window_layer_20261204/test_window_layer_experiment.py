import tempfile
import unittest
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import window_layer_experiment as e
import audit_saved_outputs as audit
from holdings_ledger import Month


def synthetic_legs(periods=144):
    index = pd.date_range("2000-01-31", periods=periods, freq="ME")
    rng = np.random.default_rng(20261204)
    raw = rng.normal(size=(periods, len(e.p04.LEGS)))
    raw[:84] *= np.array([0.02, 0.03, 0.04, 0.05, 0.06])
    raw[84:] *= np.array([0.06, 0.05, 0.04, 0.03, 0.02])
    return pd.DataFrame(raw, index=index, columns=e.p04.LEGS)


def valid_ledger():
    dates = e.EXPECTED_PERIODS.to_timestamp(how="end")
    return pd.DataFrame({
        "formation_date": dates - pd.offsets.MonthEnd(1),
        "realized_month": dates,
        "total_net": np.linspace(-0.01, 0.02, len(dates)),
        "rf": np.linspace(0.0, 0.003, len(dates)),
    })


def synthetic_signal_panel(dates=2, names=100):
    formation = pd.date_range("2010-01-29", periods=dates, freq="ME")
    identifiers = np.array([f"int:{value}" for value in range(names)], dtype=object)
    rows = []
    for date in formation:
        rows.append(pd.DataFrame({
            "formation_date": date,
            "column_position": np.arange(names, dtype=np.int64),
            "instrument_id": identifiers,
            "eligible": True,
            "m": np.linspace(-2.0, 2.0, names),
            "i": np.linspace(2.0, -2.0, names),
            "h": np.sin(np.arange(names)),
            "next_close_valid": True,
        }))
    return pd.concat(rows, ignore_index=True)


def synthetic_book_frames():
    date = pd.Timestamp("2015-01-30")

    def month(clock):
        target = pd.Series({1: 0.25})
        return Month(
            gross=0.01, target=target, end_value=target * 1.01,
            internal_cost=0.0, internal_turnover=0.0,
            overnight_carry=0.0, execution_clock=clock,
        )

    common = {
        "small": {date: month("next_open")},
        "wq40Q": {date: month("next_close")},
        "neissQ": {date: month("next_close")},
        "ipca": {date: month("next_close")},
    }
    holdings = {
        inner: {"core": {date: month("next_close")}, **common}
        for inner in e.WINDOWS
    }
    raw = {inner: {date: month("next_close")} for inner in e.WINDOWS}
    return e.serialize_audit_books(holdings, raw)


class TestRegistry(unittest.TestCase):
    def test_primary_grid_is_exactly_four_by_four(self):
        e.validate_registry()
        grid = e.primary_grid()
        self.assertEqual(len(grid), 16)
        self.assertEqual(len(set(grid)), 16)
        self.assertEqual({row[0] for row in grid}, set(e.WINDOWS))
        self.assertEqual({row[1] for row in grid}, set(e.WINDOWS))

    def test_full_grid_contains_three_reest_surfaces(self):
        grid = e.all_grid()
        self.assertEqual(len(grid), 48)
        self.assertEqual({row[2] for row in grid}, {3, 6, 12})

    def test_inner_and_outer_parameters_do_not_swap_in_identifier(self):
        self.assertEqual(e.spec_id(24, 18, 6), "inner24_outer18_reest6")
        self.assertNotEqual(e.spec_id(24, 18, 6), e.spec_id(18, 24, 6))

    def test_registered_internal_minimum_observations(self):
        self.assertEqual(e.INNER_MIN_OBS, {36: 24, 24: 24, 18: 18, 12: 12})

    def test_internal_builder_receives_all_four_exact_specs(self):
        sentinel = object()
        with patch.object(e, "build_leg_variants", return_value=sentinel) as mocked:
            got = e.build_internal_variants()
        self.assertIs(got, sentinel)
        mocked.assert_called_once_with(
            list(e.INNER_SPECS.values()), books=True, diagnostics=True
        )

    def test_grid_allocator_calls_every_registered_outer_configuration(self):
        legs_by_inner = {window: synthetic_legs(80) for window in e.WINDOWS}
        sentinel = pd.DataFrame()
        with patch.object(e, "allocate_outer", return_value=sentinel) as mocked:
            got = e.allocate_grid(legs_by_inner)
        self.assertEqual(set(got), set(e.all_grid()))
        calls = {
            (call.args[1], call.kwargs["reest"])
            for call in mocked.call_args_list
        }
        self.assertEqual(calls, {(outer, reest) for outer in e.WINDOWS
                                 for reest in e.ALL_REEST})
        self.assertEqual(mocked.call_count, 48)

    def test_internal_distinctness_catches_hardcoded_36_mutation(self):
        legs = {window: synthetic_legs(80) for window in e.WINDOWS}
        signals = {
            window: frame[["core", "small", "wq40Q"]].rename(
                columns={"core": "m", "small": "i", "wq40Q": "h"}
            )
            for window, frame in legs.items()
        }
        for window in e.WINDOWS[1:]:
            legs[window] = legs[36].copy()
            signals[window] = signals[36].copy()
        with self.assertRaises(RuntimeError):
            e.validate_internal_distinctness(legs, signals)

    def test_internal_distinctness_catches_pairwise_reuse_not_equal_to_36(self):
        base = synthetic_legs(80)
        legs = {}
        signals = {}
        for position, window in enumerate(e.WINDOWS):
            frame = base.copy()
            frame["core"] += position * 1e-4
            legs[window] = frame
            signals[window] = pd.DataFrame({
                "m": 0.2 + position * 0.01,
                "i": 0.3 - position * 0.005,
                "h": 0.5 - position * 0.005,
            }, index=frame.index)
        legs[18] = legs[24].copy()
        signals[18] = signals[24].copy()
        with self.assertRaisesRegex(RuntimeError, "24/18"):
            e.validate_internal_distinctness(legs, signals)


class TestOuterParameterPropagation(unittest.TestCase):
    def test_allocate_outer_passes_requested_window_explicitly(self):
        legs = synthetic_legs(80)
        expected = pd.DataFrame(0.2, index=legs.index, columns=legs.columns)
        with patch.object(e, "rolling_alloc", return_value=expected) as mocked:
            got = e.allocate_outer(legs, 18, warmup=60, reest=6)
        pd.testing.assert_frame_equal(got, expected)
        mocked.assert_called_once_with(
            legs, "iv", warmup=60, reest=6, vol_win=18
        )

    def test_each_window_uses_exact_trailing_history(self):
        legs = synthetic_legs()
        for window in e.WINDOWS:
            with self.subTest(window=window):
                weights = e.allocate_outer(legs, window)
                k = e.WARMUP
                history = legs.iloc[:k].tail(window)
                sd = history.std(ddof=1)
                expected = (1.0 / sd) / (1.0 / sd).sum()
                np.testing.assert_allclose(
                    weights.iloc[k], expected, atol=1e-14, rtol=0.0
                )

    def test_windows_are_not_silently_hardcoded_to_36(self):
        legs = synthetic_legs()
        w12 = e.allocate_outer(legs, 12)
        w36 = e.allocate_outer(legs, 36)
        self.assertGreater(
            float(np.max(np.abs(w12.iloc[e.WARMUP:].to_numpy()
                                - w36.iloc[e.WARMUP:].to_numpy()))),
            1e-6,
        )

    def test_missing_natural_month_is_rejected(self):
        legs = synthetic_legs().drop(synthetic_legs().index[40])
        with self.assertRaisesRegex(RuntimeError, "consecutive natural month"):
            e.allocate_outer(legs, 24)
        with self.assertRaisesRegex(RuntimeError, "consecutive natural month"):
            audit.allocate(legs, 24, 6)

    def test_current_and_future_returns_cannot_change_past_weights(self):
        legs = synthetic_legs()
        cutoff = 96
        changed = legs.copy()
        changed.iloc[cutoff:] *= 1000.0
        before = e.allocate_outer(legs, 18)
        after = e.allocate_outer(changed, 18)
        pd.testing.assert_frame_equal(
            before.iloc[:cutoff + 1], after.iloc[:cutoff + 1], check_exact=True
        )

    def test_weights_hold_between_reestimation_dates(self):
        legs = synthetic_legs()
        for reest in (3, 6, 12):
            with self.subTest(reest=reest):
                weights = e.allocate_outer(legs, 24, reest=reest)
                e.validate_outer_weights(legs, weights, 24, e.WARMUP, reest)

    def test_risk_contributions_sum_to_one(self):
        legs = synthetic_legs()
        weights = e.allocate_outer(legs, 24)
        risk = e.outer_decision_diagnostics(
            legs, weights, 24, e.WARMUP, e.PRIMARY_REEST
        )
        self.assertTrue((risk["n_obs"] == 24).all())
        np.testing.assert_allclose(
            risk.groupby("decision_date")["risk_contribution"].sum(),
            1.0,
            atol=1e-10,
            rtol=0.0,
        )

    def test_warmup_phase_invariance_after_sixty_months(self):
        legs = synthetic_legs()
        dates = legs.index[72:]
        reference = e.allocate_outer(legs, 18, warmup=60, reest=6).reindex(dates)
        for warmup in e.WARMUP_CHECKS:
            with self.subTest(warmup=warmup):
                candidate = e.allocate_outer(
                    legs, 18, warmup=warmup, reest=6
                ).reindex(dates)
                pd.testing.assert_frame_equal(candidate, reference, check_exact=True)


class TestNoncoreHoldingIdentity(unittest.TestCase):
    def test_full_month_fields_are_compared_not_only_returns(self):
        date = pd.Timestamp("2015-01-30")
        target = pd.Series({1: 0.5, 2: -0.5})
        month = Month(
            gross=0.01,
            target=target,
            end_value=target * 1.01,
            internal_cost=0.001,
            internal_turnover=0.5,
            overnight_carry=0.002,
            execution_clock="close",
        )
        baseline = {leg: {date: month} for leg in e.p04.LEGS[1:]}
        candidate = {leg: {date: month} for leg in e.p04.LEGS[1:]}
        changed = Month(**{**month.__dict__, "execution_clock": "open"})
        candidate[e.p04.LEGS[1]] = {date: changed}
        with self.assertRaisesRegex(RuntimeError, "execution clock"):
            e.validate_noncore_holdings(baseline, candidate)


class TestFormalWindow(unittest.TestCase):
    def test_exact_contiguous_window_passes(self):
        self.assertEqual(len(e.main_window(valid_ledger())), e.EXPECTED_N)

    def test_duplicate_natural_month_fails(self):
        frame = valid_ledger()
        frame.loc[frame.index[-1], "realized_month"] = frame.loc[
            frame.index[-2], "realized_month"
        ]
        with self.assertRaises(RuntimeError):
            e.main_window(frame)

    def test_nonfinite_return_fails(self):
        frame = valid_ledger()
        frame.loc[5, "total_net"] = np.nan
        with self.assertRaises(RuntimeError):
            e.main_window(frame)

    def test_rf_identity_is_exact(self):
        baseline = valid_ledger()
        changed = baseline.copy()
        changed.loc[5, "rf"] += 1e-15
        with self.assertRaises(RuntimeError):
            e._same_months_and_rf(changed, baseline, "test")

    def test_formation_month_shift_fails_even_if_realized_month_is_unchanged(self):
        changed = valid_ledger()
        changed["formation_date"] = changed["formation_date"] - pd.offsets.MonthEnd(1)
        with self.assertRaises(RuntimeError):
            e.main_window(changed)

    def test_path_comparison_requires_exact_formation_dates(self):
        baseline = valid_ledger()
        changed = baseline.copy()
        changed.loc[5, "formation_date"] -= pd.Timedelta(days=1)
        with self.assertRaises(RuntimeError):
            e._same_months_and_rf(changed, baseline, "test")

    def test_frozen_baseline_rejects_missing_candidate_column(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            frozen = valid_ledger()
            frozen["borrow_fee"] = 0.0
            frozen["margin_violation"] = False
            frozen.to_csv(root / "ledger.csv", index=False)
            weights = pd.DataFrame(
                0.2,
                index=pd.DatetimeIndex(frozen["formation_date"]),
                columns=e.p04.LEGS,
            )
            frozen_weights = weights.reset_index().rename(
                columns={"index": "formation_date"}
            )
            frozen_weights.insert(0, "outer_mode", "adaptive_outer")
            frozen_weights.insert(0, "variant", "iv36_prod")
            frozen_weights.to_csv(root / "weights.csv", index=False)
            candidate = frozen.drop(columns=["borrow_fee"])
            with patch.object(e, "FROZEN_LEDGER", root / "ledger.csv"), \
                 patch.object(e, "FROZEN_OUTER_WEIGHTS", root / "weights.csv"):
                with self.assertRaisesRegex(RuntimeError, "missing frozen columns"):
                    e._verify_frozen_baseline(candidate, weights)


class TestReviewGate(unittest.TestCase):
    def test_review_hash_gate_accepts_current_files_and_rejects_stale_hash(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            directory = root / "results" / "window_layer_20261204"
            directory.mkdir(parents=True)
            for name in e.REVIEW_GATE_INPUTS:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"reviewed {name}\n", encoding="utf-8")
            (directory / "code_review.md").write_text("approved\n", encoding="utf-8")
            gate = {
                "status": "approved",
                "p0": 0,
                "p1": 0,
                "reviewers": ["review_a", "review_b"],
                "reviewed_sha256": {
                    name: e._sha256_path(root / name)
                    for name in e.REVIEW_GATE_INPUTS
                },
            }
            (directory / "code_review.json").write_text(
                json.dumps(gate), encoding="utf-8"
            )
            self.assertEqual(
                e._verify_review_gate(directory=directory, root=root)["status"],
                "approved",
            )
            stale = root / e.REVIEW_GATE_INPUTS[0]
            stale.write_text(
                "changed after review\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(RuntimeError, "stale"):
                e._verify_review_gate(directory=directory, root=root)

    def test_registered_input_snapshot_rejects_midrun_change(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            registered = ("one.py", "two.dat")
            roles = {"one.py": "python_source", "two.dat": "data"}
            for name in registered:
                path = root / name
                path.write_text(f"frozen {name}\n", encoding="utf-8")
            resolver = lambda relative_path, root=root: root / relative_path
            with patch.object(e, "MANIFEST_INPUTS", registered), \
                 patch.object(e, "INPUT_ROLES", roles), \
                 patch.object(e, "resolve_input", side_effect=resolver):
                snapshot = e._snapshot_registered_inputs(root=root)
                e._assert_registered_inputs_unchanged(snapshot, root=root)
                (root / "two.dat").write_text("changed\n", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "two.dat"):
                    e._assert_registered_inputs_unchanged(snapshot, root=root)

    def test_run_full_rejects_change_between_review_and_snapshot(self):
        reviewed = {name: f"hash-{position}" for position, name in
                    enumerate(e.REVIEW_GATE_INPUTS)}
        gate = {
            "status": "approved", "p0": 0, "p1": 0,
            "reviewers": ["review_a", "review_b"],
            "reviewed_sha256": reviewed,
        }
        snapshot = [
            {
                "relative_path": name,
                "role": e.INPUT_ROLES[name],
                "exists": True,
                "sha256": digest,
            }
            for name, digest in reviewed.items()
        ]
        changed = [dict(record) for record in snapshot]
        changed[0]["sha256"] = "changed-after-review"
        with tempfile.TemporaryDirectory() as td, \
             patch.object(e, "validate_registry"), \
             patch.object(e, "_verify_review_gate", return_value=gate), \
             patch.object(e, "_guard_outputs"), \
             patch.object(e, "_snapshot_registered_inputs", return_value=changed), \
             patch.object(e, "_run_full_pipeline") as pipeline:
            with self.assertRaisesRegex(RuntimeError, "changed before the run snapshot"):
                e.run_full(Path(td) / "out", force=False)
            pipeline.assert_not_called()


class TestIndependentAuditMath(unittest.TestCase):
    def test_signal_allocator_is_past_only_and_capped(self):
        index = pd.date_range("2000-01-31", periods=72, freq="ME")
        rng = np.random.default_rng(7)
        component = pd.DataFrame(
            rng.normal(size=(len(index), 3)), index=index, columns=["m", "i", "h"]
        )
        reference = audit.capped_signal_weights(component, 18)
        changed = component.copy()
        changed.iloc[50:] *= 1000.0
        candidate = audit.capped_signal_weights(changed, 18)
        pd.testing.assert_frame_equal(reference.iloc[:51], candidate.iloc[:51], check_exact=True)
        self.assertLessEqual(float(reference.to_numpy().max()), 0.60 + 1e-14)

    def test_security_level_replay_nets_only_within_execution_clock(self):
        date = pd.Timestamp("2015-01-30")
        months = {
            ("a", date): SimpleNamespace(
                execution_clock="close", gross=0.02, internal_cost=0.0,
                internal_turnover=0.0, overnight_carry=0.0,
            ),
            ("b", date): SimpleNamespace(
                execution_clock="close", gross=0.03, internal_cost=0.0,
                internal_turnover=0.0, overnight_carry=0.0,
            ),
        }
        vectors = {
            ("a", date): [("stock", "int:1", 0.5, 0.51)],
            ("b", date): [("stock", "int:1", -0.5, -0.49)],
        }
        weights = pd.DataFrame({"a": [0.5], "b": [0.5]}, index=[date])
        got = audit.replay_books(weights, {"a": "a", "b": "b"}, months, vectors)
        self.assertAlmostEqual(float(got.loc[date, "turnover"]), 0.0)
        self.assertAlmostEqual(float(got.loc[date, "net"]), 0.025)
        months[("b", date)].execution_clock = "open"
        separated = audit.replay_books(weights, {"a": "a", "b": "b"}, months, vectors)
        self.assertAlmostEqual(float(separated.loc[date, "turnover"]), 0.25)
        self.assertAlmostEqual(float(separated.loc[date, "net"]), 0.0245)

    def test_pb_month_is_rebuilt_from_exposure_and_config(self):
        cfg = {
            "margin_long": 0.15,
            "margin_short": 0.15,
            "margin_futures": 0.10,
            "financing_spread_bp": 50.0,
            "borrow_tiers_bp": {"large": 50.0, "mid": 150.0, "small": 350.0},
            "short_mix": {"large": 0.4, "mid": 0.3, "small": 0.3},
            "unborrowable_frac": 0.02,
            "unborrowable_policy": "penalty",
            "unborrowable_penalty_bp": 200.0,
            "futures_basis_roll_bp": 20.0,
            "proceeds_earns_rf": True,
            "short_margin_earns_rf": True,
            "futures_margin_earns_rf": True,
            "margin_violation_policy": "raise",
        }
        exposure = pd.Series({
            "ls_net": 0.01,
            "long_notional": 0.5,
            "short_notional": 0.4,
            "futures_notional": 0.1,
        })
        got = audit.ledger_month(exposure, 0.002, cfg)
        self.assertAlmostEqual(got["borrowing"], 0.0)
        self.assertAlmostEqual(got["free_cash"], 0.43)
        identity = (
            got["ls_net"] + got["cash_interest"] + got["proceeds_interest"]
            + got["short_margin_interest"] + got["futures_margin_interest"]
            - got["financing_cost"] - got["violation_spread_cost"]
            - got["borrow_fee"] - got["unborrowable_cost"]
            - got["futures_basis_roll_cost"]
        )
        self.assertAlmostEqual(got["total_net"], identity)

    def test_assert_close_rejects_shared_nan(self):
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            audit.assert_close([np.nan], [np.nan], "nan mutation")

    def test_strict_bool_rejects_unknown_tokens(self):
        np.testing.assert_array_equal(
            audit.strict_bool([True, False, ' TRUE ', 'false'], 'valid flags'),
            np.array([True, False, True, False]),
        )
        for invalid in (['truthy'], [''], [np.nan]):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(RuntimeError, 'invalid boolean'):
                    audit.strict_bool(invalid, 'mutated flags')

    def test_signal_panel_rejects_truncation_and_identifier_misalignment(self):
        panel = synthetic_signal_panel()
        truncated = panel.drop(panel.index[0])
        with self.assertRaisesRegex(RuntimeError, "column order"):
            audit.load_core_signal_panel(truncated)
        misaligned = panel.copy()
        second = misaligned["formation_date"].eq(
            misaligned["formation_date"].drop_duplicates().iloc[1]
        )
        values = misaligned.loc[second, "instrument_id"].to_numpy(copy=True)
        values[[0, 1]] = values[[1, 0]]
        misaligned.loc[second, "instrument_id"] = values
        with self.assertRaisesRegex(RuntimeError, "instrument order"):
            audit.load_core_signal_panel(misaligned)

    def test_core_target_keeps_m_missing_excluded_but_neutralizes_i_h(self):
        panel = synthetic_signal_panel(dates=1)
        first_date = pd.Timestamp(panel["formation_date"].iloc[0])
        panel.loc[panel["column_position"].eq(0), "m"] = np.nan
        panel.loc[panel["column_position"].eq(99), ["i", "h"]] = np.nan
        by_date, dates, _ = audit.load_core_signal_panel(panel)
        weights = pd.DataFrame(
            {"m": [1.0], "i": [0.0], "h": [0.0]}, index=dates
        )
        target = audit.reconstruct_core_targets(by_date, weights)[first_date]
        self.assertNotIn("int:0", target.index)
        self.assertIn("int:99", target.index)

    def test_pre_execution_target_is_not_filtered_by_next_close_validity(self):
        panel = synthetic_signal_panel(dates=1)
        panel.loc[panel["column_position"].eq(99), "next_close_valid"] = False
        by_date, dates, _ = audit.load_core_signal_panel(panel)
        weights = pd.DataFrame(
            {"m": [1.0], "i": [0.0], "h": [0.0]}, index=dates
        )
        target = audit.reconstruct_core_targets(by_date, weights)[dates[0]]
        self.assertIn("int:99", target.index)

    def test_stock_return_loader_requires_float32_roundtrip(self):
        frame = pd.DataFrame({
            "date": [pd.Timestamp("2015-02-03")],
            "instrument_id": ["int:1"],
            "ret": np.array([0.01], dtype=np.float32),
        })
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "returns.parquet"
            frame.to_parquet(path, index=False)
            loaded = pd.read_parquet(path)
        result = audit.load_core_stock_returns(loaded)
        self.assertEqual(result[pd.Timestamp("2015-02-03")].dtype, np.dtype("float32"))
        mutated = loaded.astype({"ret": "float64"})
        with self.assertRaisesRegex(RuntimeError, "float32"):
            audit.load_core_stock_returns(mutated)

    def test_raw_book_separates_execution_filter_and_float32_bridge(self):
        left = pd.Timestamp("2015-01-30")
        earning = pd.Timestamp("2015-02-03")
        right = pd.Timestamp("2015-02-27")
        calendar = pd.DatetimeIndex([left, pd.Timestamp("2015-02-02"), earning, right])
        targets = {left: pd.Series({"int:1": 0.5, "int:2": -0.5})}
        signal_by_date = {
            left: pd.DataFrame(
                {"next_close_valid": [True, False]}, index=["int:1", "int:2"]
            ),
            right: pd.DataFrame(
                {"next_close_valid": [True, True]}, index=["int:1", "int:2"]
            ),
        }
        raw = np.float32(0.123456789)
        returns = {
            earning: pd.Series(
                np.array([raw, np.float32(-0.75)], dtype=np.float32),
                index=["int:1", "int:2"],
            ),
            right: pd.Series(
                np.array([0.0, 0.0], dtype=np.float32),
                index=["int:1", "int:2"],
            ),
        }
        book = audit.reconstruct_raw_core_book(
            targets, signal_by_date, [left, right], calendar, returns
        )[left]
        effective = float((np.float32(1.0) + raw) - np.float32(1.0))
        self.assertEqual(book["target"]["int:2"], 0.0)
        self.assertAlmostEqual(book["gross"], 0.5 * effective, places=15)
        self.assertNotEqual(book["gross"], 0.5 * float(raw))

    def test_final_sample_month_has_zero_carry_without_a_next_trading_day(self):
        left = pd.Timestamp("2025-11-28")
        execution = pd.Timestamp("2025-12-01")
        right = pd.Timestamp("2025-12-31")
        calendar = pd.DatetimeIndex([left, execution, right])
        targets = {left: pd.Series({"int:1": 1.0})}
        signal_by_date = {
            left: pd.DataFrame({"next_close_valid": [True]}, index=["int:1"]),
            right: pd.DataFrame({"next_close_valid": [True]}, index=["int:1"]),
        }
        returns = {
            right: pd.Series(np.array([0.25], dtype=np.float32), index=["int:1"])
        }
        month = audit.reconstruct_raw_core_book(
            targets, signal_by_date, [left, right], calendar, returns
        )[left]
        self.assertAlmostEqual(month["gross"], 0.25)
        self.assertEqual(month["overnight_carry"], 0.0)

    def test_swapping_i_and_h_changes_reconstructed_targets(self):
        panel = synthetic_signal_panel(dates=1)
        panel["m"] = 0.0
        panel["i"] = np.linspace(-3.0, 3.0, len(panel))
        panel["h"] = np.linspace(3.0, -3.0, len(panel))
        by_date, dates, _ = audit.load_core_signal_panel(panel)
        weights = pd.DataFrame(
            {"m": [0.0], "i": [0.8], "h": [0.2]}, index=dates
        )
        original = audit.reconstruct_core_targets(by_date, weights)[dates[0]]
        swapped_panel = panel.copy()
        swapped_panel[["i", "h"]] = swapped_panel[["h", "i"]].to_numpy()
        swapped, _, _ = audit.load_core_signal_panel(swapped_panel)
        mutated = audit.reconstruct_core_targets(swapped, weights)[dates[0]]
        self.assertFalse(original.equals(mutated))

    def test_internal_window_allocator_catches_reuse_of_36_month_weights(self):
        index = pd.date_range("2000-01-31", periods=96, freq="ME")
        rng = np.random.default_rng(18)
        component = pd.DataFrame({
            "m": rng.normal(0.0, np.r_[np.repeat(0.01, 60), np.repeat(0.08, 36)]),
            "i": rng.normal(0.0, np.r_[np.repeat(0.07, 60), np.repeat(0.015, 36)]),
            "h": rng.normal(0.0, 0.04, 96),
        }, index=index)
        w36 = audit.capped_signal_weights(component, 36)
        w12 = audit.capped_signal_weights(component, 12)
        self.assertGreater(
            float(np.max(np.abs(w36.to_numpy() - w12.to_numpy()))), 1e-6
        )

    def test_outer_allocator_matches_production_for_a_zero_volatility_leg(self):
        index = pd.date_range("2010-01-31", periods=10, freq="ME")
        legs = pd.DataFrame({
            "zero": np.zeros(10),
            "a": np.arange(10, dtype=float) / 100.0,
            "b": np.sin(np.arange(10)) / 100.0,
        }, index=index)
        production = e.rolling_alloc(
            legs, "iv", warmup=4, reest=1, vol_win=3
        )
        e.validate_outer_weights(legs, production, 3, 4, 1)
        independent = audit.allocate(legs, 3, 1, warmup=4)
        pd.testing.assert_frame_equal(independent, production, check_exact=True)
        self.assertTrue(production.loc[index[4]:, "zero"].eq(0.0).all())

    def test_warmup_audit_replays_partial_preformal_history_only_when_explicit(self):
        legs = synthetic_legs(80)
        for outer in e.WINDOWS:
            reference = e.allocate_outer(legs, outer, warmup=60, reest=6)
            for warmup in e.WARMUP_CHECKS:
                with self.subTest(outer=outer, warmup=warmup):
                    if warmup < outer:
                        with self.assertRaisesRegex(RuntimeError, "exact outer window"):
                            audit.allocate(legs, outer, 6, warmup=warmup)
                    production = e.allocate_outer(
                        legs, outer, warmup=warmup, reest=6
                    )
                    replay = audit.allocate(
                        legs, outer, 6, warmup=warmup,
                        allow_partial_history=True,
                    )
                    pd.testing.assert_frame_equal(
                        replay, production, check_exact=True
                    )
                    pd.testing.assert_frame_equal(
                        replay.iloc[60:], reference.iloc[60:], check_exact=True
                    )

        with self.assertRaisesRegex(RuntimeError, "exact outer window"):
            audit.allocate(
                legs, 36, 6, warmup=1, allow_partial_history=True
            )

        missing_formal_history = legs.copy()
        missing_formal_history.iloc[59, 0] = np.nan
        with self.assertRaisesRegex(RuntimeError, "exact outer window"):
            audit.allocate(
                missing_formal_history, 36, 6, warmup=12,
                allow_partial_history=True,
            )

    def test_source_return_dtype_gate_rejects_silent_downcast(self):
        valid = pd.DataFrame({
            1: np.array([0.01, np.nan], dtype=np.float32),
            2: np.array([0.02, 0.03], dtype=np.float32),
        })
        self.assertTrue(e.validate_core_stock_return_source(valid))
        with self.assertRaisesRegex(RuntimeError, "float32"):
            e.validate_core_stock_return_source(valid.astype(np.float64))

    def test_stock_return_coverage_rejects_one_missing_security_row(self):
        date = pd.Timestamp("2015-02-03")
        expected = {date: {"int:1", "int:2"}}
        actual = {date: pd.Series({"int:1": 0.01})}
        with self.assertRaisesRegex(RuntimeError, "name coverage"):
            audit.validate_core_return_coverage(actual, expected)

    def test_core_risk_registry_rejects_unknown_and_duplicate_windows(self):
        rows = []
        for inner in audit.WINDOWS:
            rows.append({
                "inner_window": inner,
                "formation_date": pd.Timestamp("2015-01-30"),
                "raw_core_gross": 0.01,
                "sigma": np.nan,
                "leverage": 1.0,
                "beta_market": np.nan,
                "beta": np.nan,
                "market_full": 0.02,
                "market_carry": 0.001,
            })
        valid = pd.DataFrame(rows)
        audit.validate_core_risk_diagnostics(valid)
        unknown = valid.copy()
        unknown.loc[0, "inner_window"] = 99
        with self.assertRaisesRegex(RuntimeError, "risk diagnostics"):
            audit.validate_core_risk_diagnostics(unknown)
        duplicate = pd.concat([valid, valid.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(RuntimeError, "risk diagnostics"):
            audit.validate_core_risk_diagnostics(duplicate)

    def test_outer_risk_selector_rejects_core_risk_table_shadowing(self):
        core_risk = pd.DataFrame({
            "inner_window": [36],
            "formation_date": [pd.Timestamp("2015-01-30")],
            "raw_core_gross": [0.01],
        })
        with self.assertRaisesRegex(RuntimeError, "outer-risk table schema"):
            audit.select_saved_outer_risk(core_risk, "inner36_outer36_reest6")

        outer_risk = pd.DataFrame({
            "spec_id": ["inner36_outer36_reest6", "other"],
            "analysis_tier": ["primary", "primary"],
            "inner_window": [36, 36],
            "outer_window": [36, 36],
            "warmup": [60, 60],
            "reest": [6, 6],
            "decision_date": pd.to_datetime(["2015-01-30", "2015-01-30"]),
            "estimation_start": pd.to_datetime(["2012-01-31", "2012-01-31"]),
            "estimation_end": pd.to_datetime(["2014-12-31", "2014-12-31"]),
            "n_obs": [36, 36],
            "leg": ["core", "core"],
            "estimated_vol_monthly": [0.03, 0.04],
            "weight": [0.2, 0.3],
            "risk_contribution": [0.2, 0.3],
            "is_formal_window": [True, True],
        })[list(audit.OUTER_RISK_COLUMNS)]
        selected = audit.select_saved_outer_risk(
            outer_risk, "inner36_outer36_reest6"
        )
        self.assertEqual(selected["spec_id"].tolist(), ["inner36_outer36_reest6"])
        with self.assertRaisesRegex(RuntimeError, "schema"):
            audit.select_saved_outer_risk(
                outer_risk.assign(unexpected=1), "inner36_outer36_reest6"
            )

    def test_core_risk_nan_pattern_is_exact(self):
        index = pd.date_range("2015-01-31", periods=2, freq="ME")
        expected = pd.DataFrame({"sigma": [np.nan, 0.2]}, index=index)
        mutated = pd.DataFrame({"sigma": [0.2, 0.2]}, index=index)
        with self.assertRaisesRegex(RuntimeError, "missing-value pattern"):
            audit.assert_frame_with_nan(mutated, expected, "risk warmup")

    def test_book_clock_mutation_and_csv_parquet_roundtrip(self):
        book_map, book_months, book_vectors = synthetic_book_frames()
        for label, position in (("book map", 0), ("book month", 1), ("book vector", 2)):
            frames = [book_map.copy(), book_months.copy(), book_vectors.copy()]
            frames[position]["unexpected"] = 1
            with self.subTest(label=label, mutation="extra"):
                with self.assertRaisesRegex(RuntimeError, "schema differs"):
                    audit.load_book_inputs(*frames)
            frames = [book_map.copy(), book_months.copy(), book_vectors.copy()]
            frames[position] = frames[position].drop(columns=frames[position].columns[-1])
            with self.subTest(label=label, mutation="missing"):
                with self.assertRaisesRegex(RuntimeError, "schema differs"):
                    audit.load_book_inputs(*frames)
        mutated = book_months.copy()
        mutated.loc[mutated["book_id"].eq("common_small"), "execution_clock"] = (
            "next_close"
        )
        with self.assertRaisesRegex(RuntimeError, "execution clock differs"):
            audit.load_book_inputs(book_map, mutated, book_vectors)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            book_map.to_csv(root / "map.csv", index=False)
            book_months.to_csv(root / "months.csv", index=False)
            book_vectors.to_parquet(root / "vectors.parquet", index=False)
            loaded_map = pd.read_csv(root / "map.csv")
            loaded_months = pd.read_csv(root / "months.csv", parse_dates=["formation_date"])
            loaded_vectors = pd.read_parquet(root / "vectors.parquet")
            loaded_vectors["formation_date"] = pd.to_datetime(
                loaded_vectors["formation_date"]
            )
            pd.testing.assert_frame_equal(loaded_map, book_map, check_exact=True)
            pd.testing.assert_frame_equal(loaded_months, book_months, check_exact=True)
            pd.testing.assert_frame_equal(loaded_vectors, book_vectors, check_exact=True)
            map_lookup, month_lookup, vector_lookup = audit.load_book_inputs(
                loaded_map, loaded_months, loaded_vectors
            )
            self.assertEqual(len(map_lookup), 20)
            self.assertEqual(len(month_lookup), 12)
            self.assertEqual(len(vector_lookup), 12)

    def test_attestation_wrapper_uses_shared_transaction(self):
        with tempfile.TemporaryDirectory() as td:
            outdir = Path(td)
            with patch.object(audit, 'publish_text_files') as publisher:
                audit.publish_attestations(outdir, 'new json', 'new markdown')
            publisher.assert_called_once_with(outdir, {
                'saved_output_audit.json': 'new json',
                'saved_output_audit.md': 'new markdown',
            })


class TestPublicationRollback(unittest.TestCase):
    def test_successful_force_publish_invalidates_old_audit_attestations(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            staging = root / "staging"
            outdir = root / "out"
            staging.mkdir()
            outdir.mkdir()
            for name in e.OUTPUTS:
                (staging / name).write_text("new", encoding="utf-8")
                (outdir / name).write_text("old", encoding="utf-8")
            for name in e.AUDIT_ATTESTATIONS:
                (outdir / name).write_text("stale pass", encoding="utf-8")
            e._publish(staging, outdir, force=True)
            self.assertTrue(all((outdir / name).read_text(encoding="utf-8") == "new"
                                for name in e.OUTPUTS))
            self.assertTrue(all(not (outdir / name).exists()
                                for name in e.AUDIT_ATTESTATIONS))

if __name__ == "__main__":
    unittest.main(verbosity=2)
