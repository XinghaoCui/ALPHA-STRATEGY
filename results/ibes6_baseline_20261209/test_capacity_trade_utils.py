import unittest

from capacity_trade_utils import trade_deltas


class TradeDeltasTests(unittest.TestCase):
    def test_trade_deltas_includes_full_exit_and_new_entry(self):
        previous = {101: 0.4, 102: -0.2}
        current = {101: 0.1, 103: -0.3}

        deltas = trade_deltas(current, previous)

        self.assertEqual(set(deltas), {101, 102, 103})
        self.assertAlmostEqual(deltas[101], -0.3)
        self.assertAlmostEqual(deltas[102], 0.2)
        self.assertAlmostEqual(deltas[103], -0.3)
        self.assertAlmostEqual(sum(abs(delta) for delta in deltas.values()), 0.8)


if __name__ == "__main__":
    unittest.main()
