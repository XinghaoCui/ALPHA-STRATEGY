"""Replay only new top-level budgets, using the audited K6 engine and controls."""
import gc
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, minimize
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE / "out"
sys.path.insert(0, str(ROOT))
from results.ipca_budget_20261215 import run as b
from results.ipca_overlay_20261215 import run as overlay

BASE, MAIN, need = b.BASE, "strategic", b.need
POLICIES = {
    MAIN: (.125, .005, 5/9, False),
    "no_anchor": (0., .005, 5/9, False),
    "no_turn": (.125, 0., 5/9, False),
    "no_cap": (.125, .005, 1., False),
    "half_anchor": (.0625, .005, 5/9, False),
    "double_anchor": (.25, .005, 5/9, False),
    "hard_turn": (.125, .005, 5/9, True),
}
CONTROLS = (BASE, "half_nav", "power00")
SPECS = (BASE, *POLICIES, *CONTROLS[1:])
EDGES = [(BASE, s) for s in SPECS[1:]] + [
    (s, MAIN) for s in ("half_nav", "power00", "no_anchor", "no_turn", "no_cap")
] + [(MAIN, "hard_turn")]


def solve(cov, prev, a, fee, cap, hard):
    """Variables are capital weights and nonnegative bounds on |w - prev|."""
    scale = cov.trace()/4
    need(cov.shape == (4, 4) and np.linalg.eigvalsh(cov).min() > 0, "invalid covariance")
    risk = cov / scale
    if prev is None:
        prev, fee, hard = np.full(4, .25), 0., False
    eye = np.eye(4)
    limits = [
        LinearConstraint(np.r_[np.ones(4), np.zeros(4)], 1, 1),
        LinearConstraint(np.block([[eye, -eye], [-eye, -eye]]), -np.inf, np.r_[prev, -prev]),
    ]
    if hard:
        limits.append(LinearConstraint(np.r_[np.zeros(4), np.ones(4)], -np.inf, .10))

    def objective(z):
        w, u = z[:4], z[4:]
        d = w - .25
        return (.5*w@risk@w + a*d@d + fee*u.sum(),
                np.r_[risk@w + 2*a*d, np.full(4, fee)])

    def optimize(upper):
        sol = minimize(objective, np.r_[prev, np.zeros(4)], method="SLSQP", jac=True,
                       bounds=[(0., upper)]*4 + [(0., 1.)]*4, constraints=limits,
                       options={"ftol": 1e-14, "maxiter": 300})
        need(sol.success and np.isfinite(sol.x).all(), str(sol.message))
        return sol.x[:4]

    # Keep exactly the same solution on paths where a relaxed cap never binds.
    w = optimize(1.)
    if w.max() > cap:
        w = optimize(cap)
    need(w.min() >= 0 and w.max() <= cap + 1e-12 and abs(w.sum()-1.) < 1e-12, "simplex")
    need(not hard or np.abs(w-prev).sum() <= .10 + 1e-12, "turnover limit")
    return w


def allocate(legs, targets):
    """Reuse the official clock, covariance, WQ placeholder and risk diagnostics."""
    previous = {}

    def decisions(iv, cov):
        for spec, params in POLICIES.items():
            previous[spec] = solve(cov, previous.get(spec), *params)
        return np.stack([iv, *previous.values(), b.capped(iv, 5/9), np.full(4, .25)])

    with patch.object(b, "policies", decisions), patch.object(b, "SPECS", SPECS):
        return b.allocate(legs, targets)


def archived(name):
    data = pd.read_csv(b.OUT/(name+".csv"), float_precision="round_trip")
    return data.loc[data.spec.isin(CONTROLS)].copy()


def main(out):
    with patch.object(overlay, "HERE", HERE):
        src, ref, inherited, key = overlay.frozen()
    for path in [overlay.HERE/(n+".py") for n in ("run", "publish", "risk")] + [b.OUT/"budget.csv"]:
        src[path.relative_to(ROOT).as_posix()] = b.sha(path)
    need(b.sha(b.OUT/"budget.csv") == json.loads((b.OUT/"manifest.json").read_bytes())["outputs"]["budget.csv"],
         "upstream budget signature")
    b.e.log("Loading one shared execution panel and verified K6 exposure cache")
    d, base, periods = b.ch.shared(ref, inherited)
    legs = overlay.inputs(d, ref.index, base, periods, key)[0].drop(columns="ols")
    need(tuple(legs) == tuple(b.e.SOURCES), "sleeve order")
    np.testing.assert_allclose(legs[list(b.official.SOURCES)], b.official.risk_history(), atol=1e-12, rtol=0)
    b.e.log("Solving seven policies and checking the control budgets")
    alloc, budget = allocate(legs, base)
    ids = ["spec", "month"]
    saved = archived("budget").set_index(ids, verify_integrity=True)
    live = budget.set_index(ids, verify_integrity=True).loc[saved.index, saved.columns]
    np.testing.assert_allclose(live, saved, rtol=0, atol=1e-11)
    b.e.log("Replaying net stock and futures orders at 10 and 20 bp")
    with (patch.object(b.prior, "SPECS", tuple(POLICIES)),
          patch.object(b.prior, "budgets", return_value=alloc[1:1+len(POLICIES)])):
        monthly, checks = b.prior.replay(d, base, periods, legs)
    del d, base, periods
    gc.collect()
    monthly["formation_date"] = monthly.formation_date.dt.strftime("%Y-%m-%d")
    monthly = pd.concat([archived("monthly"), monthly], ignore_index=True)
    checks = pd.concat([archived("checks"), checks], ignore_index=True)
    need(len(monthly) == len(checks) == len(SPECS)*260, "account coverage")
    b.e.log("Pairing 15 contrasts, including the same-cap comparison")
    b.finish(out, OUT, monthly, dict(legs=legs.reset_index(), budget=budget, checks=checks),
             src, key, SPECS, EDGES)


def test():
    b.q.ex.test()
    ident = np.eye(4)
    skew = np.diag([1., 1., 1., .001])
    old = np.array([.10, .15, .20, .55])
    np.testing.assert_allclose(solve(ident, old, .125, 2., 5/9, False), old, atol=1e-8)
    np.testing.assert_allclose(solve(ident, None, *POLICIES[MAIN]), .25, atol=1e-9)
    np.testing.assert_allclose(solve(skew, None, *POLICIES["no_anchor"]),
                               [4/27]*3+[5/9], rtol=0, atol=1e-7)
    w = solve(ident, old, *POLICIES["hard_turn"])
    np.testing.assert_allclose(abs(w-old).sum(), .1, rtol=0, atol=1e-7)
    np.testing.assert_allclose(w, solve(ident/100, old, *POLICIES["hard_turn"]), atol=1e-8)
    rng = np.random.default_rng(88)
    hist = pd.DataFrame(rng.normal(0, .02, (73, 5)), columns=b.e.SOURCES,
                        index=pd.date_range("2010-01-31", periods=73, freq="ME"))
    targets = np.zeros((len(hist), 5, 4))
    orig, _ = allocate(hist, targets)
    hist.loc[hist.index[60]:, "ipca"] *= 15
    changed, _ = allocate(hist, targets)
    np.testing.assert_array_equal(orig[:, :6], changed[:, :6])
    need(abs(orig[1, 6, 4] - changed[1, 6, 4]) > .01 and not orig[:, :, 2].any(), "clock")
    print("Passed execution, known optima, scale invariance, hard turnover and future-shock tests")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1:] == ["--test"]:
            test()
        else:
            need(len(sys.argv) == 1 and not OUT.exists(), "arguments or existing results")
            main(Path(tempfile.mkdtemp(prefix="stage_", dir=HERE)))
