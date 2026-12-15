"""Monthly decisions use only completed sleeve P&Ls. The index is realization month."""
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from exp_combo_methods import erc_weights, rolling_alloc
from fiveleg_current import SOURCES, sleeve_weights
from fiveleg_ibes_allocation import LEGS, LOOKBACK, STEP, WARMUP

SPECS = ("base", "erc36", "corr36", "iv60", "diag60", "erc60")


def risk_share(w, cov):
    terms = w * (cov @ w)
    if not np.isfinite(terms).all() or terms.sum() <= 0:
        raise ValueError("Invalid portfolio variance")
    return terms / terms.sum()


def models(x):
    short = x[-LOOKBACK:]
    sd = short.std(axis=0)
    if (sd <= 0).any() or (x.std(axis=0) <= 0).any():
        raise ValueError("Constant return series")
    z = (short - short.mean(axis=0)) / sd
    corr = LedoitWolf().fit(z)
    full = LedoitWolf().fit(x)
    raw = np.cov(short.T)
    cov = dict(base=np.diag(raw.diagonal()), erc36=raw,
               corr36=corr.covariance_ * np.outer(sd, sd),
               iv60=np.diag(x.var(axis=0)), diag60=np.diag(full.covariance_.diagonal()),
               erc60=full.covariance_)
    for a in cov.values():
        if not np.isfinite(a).all() or np.linalg.eigvalsh(a).min() <= 0:
            raise ValueError("Covariance not positive definite")
    return cov, dict(corr36=corr.shrinkage_, diag60=full.shrinkage_, erc60=full.shrinkage_)


def decisions(realized):
    if (WARMUP, LOOKBACK, STEP) != (60, 36, 6) or tuple(realized) != SOURCES:
        raise ValueError("Unexpected allocation settings")
    # The production allocator verifies calendar, lengths, active legs and finite values.
    baseline = sleeve_weights(realized)
    x = realized.to_numpy(float)
    # Last row is a decision placeholder, never used as a return by rolling_alloc.
    grid = realized.set_axis(LEGS, axis=1).reindex(
        pd.period_range(realized.index[0], periods=len(x)+1, freq="M"))
    old = rolling_alloc(grid, "erc", warmup=60, reest=6, cov_win=60).iloc[60:]
    if not (old.index-1).equals(baseline.index) or tuple(baseline) != LEGS:
        raise ValueError("Decision labels")
    rows, history = [], []
    for j in range(0, len(baseline), STEP):
        end = WARMUP + j
        cov, shrink = models(x[j:end])
        alloc = dict(base=baseline.iloc[j].to_numpy(), erc60=old.iloc[j].to_numpy())
        for key in ("erc36", "corr36"):
            a = cov[key]
            alloc[key] = erc_weights(a / a.diagonal().mean())
        for key in ("iv60", "diag60"):
            inv = 1 / np.sqrt(cov[key].diagonal())
            alloc[key] = inv / inv.sum()
        history.append(np.stack([alloc[s] for s in SPECS]))
        for spec in SPECS:
            w = alloc[spec]
            own = risk_share(w, cov[spec])
            sample = risk_share(w, cov["erc36"])
            if (not (w > 0).all() or abs(w.sum()-1) > 1e-12 or
                    np.max(abs(own-.2)) > 1e-7):
                raise ValueError(f"Invalid risk budget: {spec} {baseline.index[j]}")
            n = 36 if spec in SPECS[:3] else 60
            for i, leg in enumerate(LEGS):
                rows.append(dict(spec=spec, decision=str(baseline.index[j]), leg=leg,
                    start=str(realized.index[end-n]), end=str(realized.index[end-1]),
                    shrinkage=shrink.get(spec, 0.), weight=w[i], model_rc=own[i],
                    sample36_rc=sample[i]))
    weights = np.repeat(np.stack(history, axis=1), STEP, axis=1)[:, :len(baseline)]
    np.testing.assert_allclose(weights[0], baseline.to_numpy(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(weights[-1], old.to_numpy(), atol=1e-12, rtol=0)
    return baseline.index, weights, pd.DataFrame(rows)


def selftest():
    # Two correlated units and three independent units. Verify the analytic ratio.
    rng = np.random.default_rng(74)
    u = rng.normal(size=(36, 5))
    q = np.linalg.qr(u-u.mean(axis=0))[0]
    q[:, 1] = .75*q[:, 0] + np.sqrt(1-.75**2)*q[:, 1]
    x = pd.DataFrame(rng.normal(0, .01, (78, 5)), columns=SOURCES,
                     index=pd.period_range("2010-02", periods=78, freq="M"))
    x.iloc[24:60] = .05*q
    ix, w, _ = decisions(x)
    assert str(ix[0]) == "2015-01" and ix[-1] == x.index[-1]
    np.testing.assert_allclose(w[0,0], .2, atol=1e-12, rtol=0)
    np.testing.assert_allclose(w[1,0,:2]/w[1,0,2], 1/np.sqrt(1.75), atol=1e-7, rtol=0)
    np.testing.assert_allclose(decisions(x.iloc[:60])[1], w[:,:1], atol=1e-12, rtol=0)
    changed = x.copy()
    changed.iloc[60:,1] *= 8
    later = decisions(changed)[1]
    np.testing.assert_allclose(later[:,:6], w[:,:6], atol=1e-12, rtol=0)
    assert (later[:3,6,1] < w[:3,6,1]).all()
    for bad in (x.drop(index=x.index[50]), x.rename(columns={"ibes":"small"}),
                x.assign(pit=np.nan), x.assign(ih=0.), x.iloc[:59]):
        try:
            decisions(bad)
        except ValueError:
            continue
        raise AssertionError("Invalid history accepted")
