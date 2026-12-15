import unittest
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

import fiveleg_current as current
from .audit import keys
from .release import FILES, fingerprints, reset, verified


class ChoiceTests(unittest.TestCase):
    def test_no_substituted_pairs(self):
        rows=pd.DataFrame({"period":["v0_10_full"]*2})
        with self.assertRaises(ValueError):
            keys(rows,["period"],{("v0_10_full",),("v10_10_full",)})

    def test_stale_audit(self):
        with tempfile.TemporaryDirectory() as name:
            base=Path(name)
            for f in FILES:
                (base/f).write_bytes(b"original")
            stamp=base/"audit.json"
            stamp.write_text(json.dumps(dict(status="PASS", outputs=fingerprints(base))))
            verified(base)
            (base/"pairs.csv").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verified(base)
            reset(base)
            self.assertFalse(stamp.exists())

    def test_no_future_and_anchor(self):
        dates = pd.date_range("2001-01-31", periods=50, freq="ME")
        z = {k: pd.DataFrame([vals]*3, index=dates[-3:]) for k, vals in
             [("m",[0., 2., np.nan, 1.]), ("i",[2., np.nan, 1., np.nan]),
              ("h",[np.nan, -1., 1., np.nan])]}
        history = pd.DataFrame(np.random.default_rng(8).normal(size=(50,2)), index=dates, columns=["i","h"])
        history["h"] *= 10
        s, w = current.core_scores(z, history)
        np.testing.assert_allclose(s.iloc[0], [1.2, -.4, np.nan, np.nan])
        history.iloc[-3:, 0] = 1000.
        alt, changed = current.core_scores(z, history.iloc[:-1])
        pd.testing.assert_series_equal(s.iloc[0], alt.iloc[0])
        self.assertLess(changed.i.iloc[1], w.i.iloc[1])
        with self.assertRaises(ValueError):
            current.core_scores(z, history.drop(dates[-5]))
        with self.assertRaises(ValueError):
            current.core_scores(z, history.iloc[-12:])

    def test_budget_sources(self):
        pnl = pd.DataFrame(np.random.default_rng(5).normal(0,.01,(60,5)),
                           index=pd.period_range("2010-02", periods=60, freq="M"),
                           columns=current.SOURCES)
        for key, stale in [("ih","core"),("ibes","small"),("pit","wq40Q")]:
            with self.assertRaises(ValueError):
                current.sleeve_weights(pnl.rename(columns={key:stale}))
        w = current.sleeve_weights(pnl.iloc[:,::-1])
        self.assertEqual(str(w.index[0]), "2015-01")
        inv = 1 / pnl.iloc[-36:].std()
        np.testing.assert_allclose(w.iloc[0], inv / inv.sum())
        later=pnl.iloc[:6].copy()
        later.index=pd.period_range("2015-02",periods=6,freq="M")
        later["ih"] *= 8
        refreshed=current.sleeve_weights(pd.concat([pnl,later]))
        np.testing.assert_allclose(refreshed.iloc[:6],np.repeat(w.to_numpy(),6,axis=0))
        self.assertLess(refreshed.core.iloc[6],w.core.iloc[0])
