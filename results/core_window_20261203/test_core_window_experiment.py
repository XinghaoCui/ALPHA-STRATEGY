import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core_window_experiment as e


def valid_ledger():
    dates = e.EXPECTED_PERIODS.to_timestamp(how="end")
    return pd.DataFrame({
        "formation_date": dates - pd.offsets.MonthEnd(1),
        "realized_month": dates,
        "total_net": np.linspace(-0.01, 0.02, len(dates)),
        "rf": np.linspace(0.0, 0.003, len(dates)),
    })


class TestFormalWindow(unittest.TestCase):
    def test_exact_contiguous_months_pass(self):
        self.assertEqual(len(e.main_window(valid_ledger())), e.EXPECTED_N)

    def test_two_timestamps_in_same_natural_month_fail(self):
        frame = valid_ledger()
        frame.loc[frame.index[-1], "realized_month"] = (
            frame.loc[frame.index[-2], "realized_month"] - pd.Timedelta(hours=1)
        )
        with self.assertRaises(RuntimeError):
            e.main_window(frame)

    def test_nonfinite_returns_fail(self):
        frame = valid_ledger()
        frame.loc[10, "total_net"] = np.nan
        with self.assertRaises(RuntimeError):
            e.main_window(frame)

    def test_rf_identity_is_exact(self):
        baseline = valid_ledger()
        changed = baseline.copy()
        changed.loc[10, "rf"] += 1e-12
        with self.assertRaises(RuntimeError):
            e._assert_same_rf(changed, baseline, "test")


class TestPublish(unittest.TestCase):
    def test_interrupt_after_new_file_move_restores_staging(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            staging = root / "staging"
            outdir = root / "out"
            backup = root / "known_backup"
            staging.mkdir()
            outdir.mkdir()
            backup.mkdir()
            for name in e.OUTPUTS:
                (staging / name).write_text("new", encoding="utf-8")
            first = e.OUTPUTS[0]

            real_replace = e.os.replace
            calls = {"n": 0}

            def promote_then_interrupt(src, dst):
                calls["n"] += 1
                result = real_replace(src, dst)
                if calls["n"] == 1:
                    raise KeyboardInterrupt("injected after promotion")
                return result

            with patch.object(e.tempfile, "mkdtemp", return_value=str(backup)), \
                 patch.object(e.os, "replace", side_effect=promote_then_interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    e._publish(staging, outdir, force=True)
            self.assertFalse((outdir / first).exists())
            self.assertEqual((staging / first).read_text(encoding="utf-8"), "new")
            self.assertFalse(backup.exists())

    def test_interrupt_after_move_restores_old_output(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            staging = root / "staging"
            outdir = root / "out"
            backup = root / "known_backup"
            staging.mkdir()
            outdir.mkdir()
            backup.mkdir()
            for name in e.OUTPUTS:
                (staging / name).write_text("new", encoding="utf-8")
            first = e.OUTPUTS[0]
            (outdir / first).write_text("old", encoding="utf-8")

            real_replace = e.os.replace
            calls = {"n": 0}

            def move_then_interrupt(src, dst):
                calls["n"] += 1
                result = real_replace(src, dst)
                if calls["n"] == 1:
                    raise KeyboardInterrupt("injected after move")
                return result

            with patch.object(e.tempfile, "mkdtemp", return_value=str(backup)), \
                 patch.object(e.os, "replace", side_effect=move_then_interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    e._publish(staging, outdir, force=True)
            self.assertEqual((outdir / first).read_text(encoding="utf-8"), "old")
            self.assertFalse(backup.exists())

    def test_failed_publish_and_failed_rollback_preserve_backup(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            staging = root / "staging"
            outdir = root / "out"
            backup = root / "known_backup"
            staging.mkdir()
            outdir.mkdir()
            backup.mkdir()
            for name in e.OUTPUTS:
                (staging / name).write_text("new", encoding="utf-8")
            first = e.OUTPUTS[0]
            (outdir / first).write_text("old", encoding="utf-8")

            real_replace = e.os.replace
            calls = {"n": 0}

            def fail_publish_and_restore(src, dst):
                calls["n"] += 1
                if calls["n"] == 1:
                    return real_replace(src, dst)
                raise OSError(f"injected {calls['n']}")

            with patch.object(e.tempfile, "mkdtemp", return_value=str(backup)), \
                 patch.object(e.os, "replace", side_effect=fail_publish_and_restore):
                with self.assertRaisesRegex(RuntimeError, "backup preserved"):
                    e._publish(staging, outdir, force=True)
            self.assertTrue((backup / first).exists())
            self.assertEqual((backup / first).read_text(encoding="utf-8"), "old")

    def test_guard_happens_before_heavy_work(self):
        with tempfile.TemporaryDirectory() as td:
            outdir = Path(td)
            (outdir / e.OUTPUTS[0]).write_text("old", encoding="utf-8")
            with patch.object(e, "build_leg_variants") as build:
                with self.assertRaises(FileExistsError):
                    e.run_full(outdir, force=False)
                build.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
