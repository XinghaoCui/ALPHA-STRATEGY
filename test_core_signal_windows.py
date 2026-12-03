import unittest

import numpy as np
import pandas as pd

from exp_combo_methods import _core_signal_weights, _normalise_variants
from sota_additions import iv3_weights


class TestVariantNormalization(unittest.TestCase):
    def test_backward_compatible_defaults(self):
        got = _normalise_variants([("equal", 1000), ("cap", 1200, 0.5)])
        self.assertEqual(got[0], (("equal", 1000), "equal", 1000, 0.6, 36, "iv"))
        self.assertEqual(got[1], (("cap", 1200, 0.5), "cap", 1200, 0.5, 36, "iv"))

    def test_extended_variant(self):
        got = _normalise_variants([("equal", 1000, 0.7, 24, "ewma")])[0]
        self.assertEqual(got[-3:], (0.7, 24, "ewma"))

    def test_invalid_three_signal_cap_rejected(self):
        for cap in (0.2, 1.1):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                _normalise_variants([("equal", 1000, cap, 24, "iv")])


class TestCoreSignalWeights(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range("2000-01-31", periods=90, freq="ME")
        rng = np.random.default_rng(20261203)
        self.frame = pd.DataFrame(
            rng.normal(0.005, [0.03, 0.05, 0.08], (len(self.index), 3)),
            index=self.index, columns=["m", "i", "h"])

    def test_production_36_month_path_is_exactly_identical(self):
        got = _core_signal_weights(self.frame, self.index, 36, 0.60, "iv")
        expected = iv3_weights({c: self.frame[c] for c in self.frame}, 36, 0.60)
        pd.testing.assert_frame_equal(got, expected, check_exact=True)

    def test_weights_sum_to_one_and_respect_cap(self):
        for method, window in (("iv", 12), ("iv", 24), ("iv", 60),
                               ("ewma", 12), ("ewma", 24), ("equal", 36)):
            with self.subTest(method=method, window=window):
                got = _core_signal_weights(self.frame, self.index, window, 0.60, method)
                np.testing.assert_allclose(got.sum(axis=1), 1.0, atol=1e-12, rtol=0.0)
                self.assertGreaterEqual(float(got.min().min()), 0.0)
                self.assertLessEqual(float(got.max().max()), 0.60 + 1e-12)

    def test_future_perturbation_cannot_change_past_weights(self):
        cutoff = self.index[60]
        changed = self.frame.copy()
        changed.loc[changed.index > cutoff] *= 1000.0
        for method, window in (("iv", 24), ("ewma", 12)):
            with self.subTest(method=method):
                before = _core_signal_weights(self.frame, self.index, window, 0.60, method)
                after = _core_signal_weights(changed, self.index, window, 0.60, method)
                pd.testing.assert_frame_equal(before.loc[:cutoff], after.loc[:cutoff],
                                              check_exact=True)

    def test_current_return_is_shifted_out_of_current_weight(self):
        changed = self.frame.copy()
        t = self.index[50]
        changed.loc[t, "m"] = 999.0
        for method, window in (("iv", 24), ("ewma", 12)):
            with self.subTest(method=method):
                before = _core_signal_weights(self.frame, self.index, window, 0.60, method)
                after = _core_signal_weights(changed, self.index, window, 0.60, method)
                pd.testing.assert_series_equal(before.loc[t], after.loc[t], check_exact=True)

    def test_partially_missing_history_preserves_unallocated_budget(self):
        partial = self.frame.copy()
        partial.loc[:, ["i", "h"]] = np.nan
        got = _core_signal_weights(partial, self.index, 36, 0.60, "iv")
        t = self.index[40]
        self.assertEqual(float(got.loc[t, "m"]), 0.60)
        self.assertEqual(float(got.loc[t, ["i", "h"]].sum()), 0.0)
        self.assertEqual(float(got.loc[t].sum()), 0.60)


if __name__ == "__main__":
    unittest.main(verbosity=2)
