"""Focused synthetic checks for the rolling execution replay."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "results" / "fiveleg_improvement_20261201"))

import audit_saved  # noqa: E402
import run_replay  # noqa: E402
import p03_capital_ledger as p03  # noqa: E402
import rolling_execution as replay  # noqa: E402


class ReplayPrimitiveTests(unittest.TestCase):
    def test_saved_audit_parses_boolean_csv_values(self):
        self.assertEqual(audit_saved.number("False"), 0.0)
        self.assertEqual(audit_saved.number("True"), 1.0)
        self.assertEqual(audit_saved.number(False), 0.0)
        self.assertEqual(audit_saved.number(True), 1.0)

    def test_last_session_selector_works_with_pandas_datetime_index(self):
        index = pd.DatetimeIndex(["2025-10-30", "2025-10-31", "2025-11-03"])
        self.assertEqual(run_replay._last_session_of_period(index, "2025-10"),
                         pd.Timestamp("2025-10-31"))
        with self.assertRaises(ValueError):
            run_replay._last_session_of_period(index, "2025-12")

    def test_two_half_day_charges_equal_one_daily_annualized_borrow_charge(self):
        cfg = p03.CapitalConfig(unborrowable_frac=0.0, unborrowable_penalty_bp=0.0)
        daily = replay.daily_config(cfg)
        self.assertAlmostEqual(daily.borrow_tiers_bp["small"], 350.0 * 6.0 / 252.0)
        half = p03.ledger_month(
            0.0, 0.0, 1.0, 0.0, 0.0, daily,
            short_mix={"large": 0.0, "mid": 0.0, "small": 1.0},
            unborrowable_frac=0.0,
        )
        self.assertAlmostEqual(2.0 * half["borrow_fee"], 350.0 / 10000.0 / 252.0, places=14)

    def test_adv_uses_only_prior_sessions_and_requires_ten_observations(self):
        values = pd.DataFrame({"permno": [float(x) for x in range(1, 12)] + [1e9]})
        adv = replay.trailing_adv20(values, 11, np.array([0]))
        self.assertEqual(float(adv[0]), 6.0)
        short = pd.DataFrame({"permno": [float(x) for x in range(1, 10)] + [1e9]})
        self.assertEqual(float(replay.trailing_adv20(short, 9, np.array([0]))[0]), 0.0)

    def test_cross_clock_summary_counts_only_opposing_same_security_orders(self):
        orders = pd.DataFrame([
            {"formation_date": "2015-01-30", "execution_clock": replay.OPEN_CLOCK,
             "permno": 10001, "signed_order": 5.0},
            {"formation_date": "2015-01-30", "execution_clock": replay.CLOSE_CLOCK,
             "permno": 10001, "signed_order": -2.0},
            {"formation_date": "2015-01-30", "execution_clock": replay.OPEN_CLOCK,
             "permno": 10002, "signed_order": 3.0},
            {"formation_date": "2015-01-30", "execution_clock": replay.CLOSE_CLOCK,
             "permno": 10002, "signed_order": 1.0},
        ])
        summary, detail = replay.order_clock_summary(orders)
        self.assertEqual(len(detail), 1)
        self.assertEqual(int(summary.loc[0, "crossed_names"]), 1)
        self.assertAlmostEqual(float(summary.loc[0, "cancelable_weight"]), 4.0)
        self.assertAlmostEqual(float(summary.loc[0, "fee_saved_bp_annual_static"]), 480.0)

    def test_delisting_settles_net_position_to_cash_without_a_trade(self):
        state = replay._make_state(replay.ExecutionArm("synthetic", False, None, 1e6), 2)
        state.positions[:, 0] = [60.0, -20.0]
        state.positions[:, 1] = [30.0, 10.0]
        state.desired_dollars[:, 0] = [50.0, -10.0]
        state.target_shares[:, 0] = [0.5, -0.1]
        settled, count = replay._settle_delistings(state, np.array([0]), 100.0)
        self.assertAlmostEqual(settled, 0.4)
        self.assertEqual(count, 1)
        self.assertTrue(np.all(state.positions[:, 0] == 0.0))
        self.assertTrue(np.all(state.desired_dollars[:, 0] == 0.0))
        self.assertTrue(np.all(state.target_shares[:, 0] == 0.0))
        self.assertAlmostEqual(float(state.positions[:, 1].sum()), 40.0)

    def test_marking_nets_opposite_clock_positions_before_pnl_and_exposure(self):
        spec = replay.ExecutionArm("synthetic", False, None, 1e6)
        state = replay._make_state(spec, 1)
        state.positions[:, 0] = [100.0, -100.0]
        cfg = replay.daily_config(p03.CapitalConfig(unborrowable_frac=0.0))
        nav, _, long, short, future, _ = replay._mark_segment(
            state, 1.0, np.array([0.25]), 0.0, 0.0, cfg, False
        )
        self.assertAlmostEqual(nav, 1.0)
        self.assertEqual(long, 0.0)
        self.assertEqual(short, 0.0)
        self.assertEqual(future, 0.0)
        self.assertAlmostEqual(float(state.positions[:, 0].sum()), 0.0)

    def test_saved_delisting_audit_reconciles_settlements_and_rejects_fees(self):
        names = {f"arm_{i}" for i in range(9)}
        daily = [{"arm": arm, "date": "2015-01-02", "delisted_held_count": "1",
                  "delisted_settlement_notional": "0.4"} for arm in names]
        fills = [{"arm": arm, "date": "2015-01-02", "session": "delisting_cash_settlement",
                  "permno": "10001", "pre_settlement_net_value": "40", "nav_at_settlement": "100",
                  "settlement_notional": "0.4", "held_count": "1", "filled_base": "0",
                  "fee_base": "0", "fill_count": "0", "same_close_fill_count": "0",
                  "same_close_fee_base": "0"} for arm in names]
        manifest = {"delisting_event_count": 1,
                    "delisting_event_sha256": audit_saved.delisting_event_digest(
                        [("2015-01-02", 10001)])}
        self.assertEqual(
            audit_saved.delisting_event_digest([("2015-01-02", "10001.0")]),
            manifest["delisting_event_sha256"],
        )
        with self.assertRaises(ValueError):
            audit_saved.delisting_event_digest([("2015-01-02", "10001.5")])
        self.assertEqual(audit_saved.validate_delisting_records(manifest, names, daily, fills), 9)
        fills[0]["fee_base"] = "0.001"
        with self.assertRaises(ValueError):
            audit_saved.validate_delisting_records(manifest, names, daily, fills)
        fills[0]["fee_base"] = "0"
        fills[0]["permno"] = "10002"
        with self.assertRaises(ValueError):
            audit_saved.validate_delisting_records(manifest, names, daily, fills)

    def test_manifest_arm_names_are_unique_and_match_daily_arm_set(self):
        names = [f"arm_{i}" for i in range(9)]
        code_files = ("run_replay.py", "rolling_execution.py", "audit_saved.py", "test_replay.py")
        fingerprints = {
            name: audit_saved.hashlib.sha256((HERE / name).read_bytes()).hexdigest()
            for name in code_files
        }
        manifest = {"arms": [{"name": name} for name in names],
                    "review_completed_before_run": True, "code_sha256": fingerprints}
        audit_saved.validate_manifest_arms(manifest, set(names))
        with self.assertRaises(ValueError):
            audit_saved.validate_manifest_arms(
                {"arms": [{"name": name} for name in names[:-1] + [names[0]]],
                 "review_completed_before_run": True}, set(names)
            )
        with self.assertRaises(ValueError):
            audit_saved.validate_manifest_arms(manifest, set(names[:-1]))

    def test_simulation_trades_futures_only_after_target_install_and_closes_old_target_first(self):
        days = pd.bdate_range("2015-01-01", "2025-11-28")
        months = pd.period_range("2015-01", "2025-11", freq="M")
        forms = pd.DatetimeIndex([
            days[days.to_period("M") == month][0]
            for month in months[:-1]
        ])
        columns = pd.Index([10001], name="permno")
        price = pd.DataFrame(100.0, index=days, columns=columns)
        returns = pd.DataFrame(0.0, index=days, columns=columns)
        dollarvol = pd.DataFrame(1_000_000.0, index=days, columns=columns)
        market = pd.DataFrame({"mktrf": np.full(len(days), 0.01)}, index=days)
        returns.loc[forms[1], 10001] = -0.5
        data = SimpleNamespace(close=price, ret=returns, dollarvol=dollarvol, ff=market)
        mcap = pd.DataFrame(1.0, index=forms, columns=columns)
        univ = pd.DataFrame(True, index=forms, columns=columns)
        targets = {}
        index = pd.MultiIndex.from_tuples([
            (replay.CLOSE_CLOCK, 10001), (replay.CLOSE_CLOCK, replay.FUTURE_KEY)
        ])
        for i, date in enumerate(forms):
            targets[date] = pd.Series([0.5 if i % 2 == 0 else -0.5, 0.1], index=index)

        arm = replay.ExecutionArm("synthetic", True, None, 1e6)
        state_before_stock_trade = []
        future_trade_observations = []
        mark_calls = [0]
        original_stock = replay._execute_stock
        original_future = replay._execute_future
        original_mark = replay._mark_segment

        def observe_stock(state, bucket, px, capacity, nav):
            state_before_stock_trade.append((state.active_formation,
                                             float(state.desired_dollars[bucket, 0])))
            return original_stock(state, bucket, px, capacity, nav)

        def observe_mark(*args, **kwargs):
            result = original_mark(*args, **kwargs)
            mark_calls[0] += 1
            return result

        def observe_future(state, nav):
            current_day_index = mark_calls[0] // 2 - 1
            future_trade_observations.append((state.active_formation, days[current_day_index]))
            return original_future(state, nav)

        with patch.object(replay, "_classify_shorts",
                          return_value=(np.zeros(1, dtype=np.int8), False)), \
             patch.object(replay, "_execute_stock", side_effect=observe_stock), \
             patch.object(replay, "_execute_future", side_effect=observe_future), \
             patch.object(replay, "_mark_segment", side_effect=observe_mark):
            monthly, daily, fills = replay.simulate_arms(
                data, price, targets, mcap, univ,
                pd.Series(0.0, index=days), p03.CapitalConfig(), [arm], str(days[-1].date()),
                delisting_by_day={forms[1]: np.array([0], dtype=np.int64)},
            )

        self.assertEqual(len(monthly), 130)
        self.assertEqual(len(state_before_stock_trade), len(days))
        feb_row = days.get_loc(forms[1])
        self.assertEqual(state_before_stock_trade[feb_row][0], forms[0])
        self.assertGreater(state_before_stock_trade[feb_row][1], 0.0)
        diagnostics = daily.loc[(daily.event_type == "daily_diagnostic") &
                                (daily.date == forms[1])]
        self.assertEqual(len(diagnostics), 1)
        self.assertEqual(int(diagnostics.iloc[0].delisted_held_count), 1)
        settlement_rows = fills.loc[fills.session == "delisting_cash_settlement"]
        self.assertEqual(len(settlement_rows), 1)
        settlement_row = settlement_rows.iloc[0]
        self.assertAlmostEqual(
            abs(float(settlement_row.pre_settlement_net_value)) /
            float(settlement_row.nav_at_settlement),
            float(settlement_row.settlement_notional), places=12,
        )
        self.assertGreater(float(diagnostics.iloc[0].delisted_settlement_notional), 0.0)
        self.assertEqual(float(diagnostics.iloc[0].delisted_settlement_notional),
                         float(settlement_row.settlement_notional))
        self.assertEqual(float(settlement_row.fee_base), 0.0)
        self.assertEqual(int(settlement_row.same_close_fill_count), 0)
        self.assertEqual(float(settlement_row.same_close_fee_base), 0.0)
        self.assertEqual(float(diagnostics.iloc[0].gross_stock), 0.0)
        self.assertEqual(float(diagnostics.iloc[0].entry_gap), 0.0)
        expected_future_trades = [
            (formation, days[days.get_loc(formation) + 1]) for formation in forms
        ]
        self.assertEqual(future_trade_observations, expected_future_trades)


if __name__ == "__main__":
    unittest.main()
