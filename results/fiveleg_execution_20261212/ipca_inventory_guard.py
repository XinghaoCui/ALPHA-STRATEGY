"""Ex ante K6 risk guard around the raw production K9 targets.

Mark the previous next-close stock targets from the session *after* execution
through the formation close. Mark missing daily returns flat as in the ledger,
restore each sleeve's starting stock gross, and apply today's frozen allocation.
This inventory proxy excludes futures, capital drift between sleeves, and pending
orders. Its exposure constraints precede the next-close tradability filter.
The two coverage gates use gross on the raw fifth leg and the netted stock
proxy, respectively. Missing-beta or off-panel names cannot change. The risk
accessor supplies its standard off-panel fallback for computing book risk.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


OTHER = ("core", "ibes", "wq40Q", "neissQ")
K = 6
MAX_L1 = 0.10
MIN_COVERAGE = 0.80
BETA_WINDOW = 252
MIN_BETA_OBS = 126
EXPOSURE_ATOL = 1e-10
ZERO_NOTIONAL = 1e-12
_BACKOFF = 1.0 - 1e-8
_OPTIONAL_DIAGNOSTICS = (
    "drift_sessions", "mark_missing_weight", "mark_missing_cells", "held_gross", "n_inventory",
    "risk_coverage_leg", "risk_coverage_stock", "risk_coverage_held",
    "beta_coverage_leg", "beta_coverage_stock", "joint_coverage_leg", "joint_coverage_stock",
    "beta_min_eligible_obs", "n_eligible", "constraint_rank",
    "stock_gross_before", "stock_gross_after", "stock_net_before", "stock_net_after",
    "leg_known_beta_before", "leg_known_beta_after", "stock_known_beta_before", "stock_known_beta_after",
    "cross_cov_before", "cross_cov_after", "stock_var_before", "stock_var_after",
    "cross_slope", "stock_var_half_slope", "stock_var_curvature",
)


def _calendar(idx, name):
    if (not isinstance(idx, pd.DatetimeIndex) or idx.tz is not None or idx.hasnans
            or not idx.is_unique or not idx.is_monotonic_increasing):
        raise ValueError(f"{name}: expected sorted unique timezone-naive dates")


def _ids(idx, name):
    if (not idx.is_unique or not pd.api.types.is_integer_dtype(idx.dtype)
            or idx.hasnans or (idx <= 0).any()):
        raise ValueError(f"{name}: expected unique positive integer PERMNOs")


def _load_targets(path, dates):
    raw = pd.read_csv(path, usecols=["date", "permno", "target_weight"],
                      dtype={"permno": "int64", "target_weight": "float64"},
                      float_precision="round_trip")
    raw["date"] = pd.to_datetime(raw["date"], errors="raise")
    if (raw["date"].isna().any() or raw["date"].dt.tz is not None
            or raw.duplicated(["date", "permno"]).any() or raw["permno"].le(0).any()
            or not np.isfinite(raw["target_weight"]).all()):
        raise ValueError("Malformed raw K9 target archive")
    targets = {t: g.set_index("permno")["target_weight"]
               for t, g in raw[raw["date"].isin(dates)].groupby("date", sort=False)}
    if any(t not in targets for t in dates):
        raise ValueError("Raw K9 targets do not cover every allocation date")
    return targets


def _ret_slice(ret, start, stop, symbols):
    out = ret.iloc[start:stop].loc[:, symbols].to_numpy(dtype=float)
    if np.isinf(out).any() or (out < -1.0).any():
        raise ValueError("Invalid daily stock returns in the consulted slice")
    return out


def _inventory(d, books, row, previous, execution_i, current_i):
    positions = []
    missing_gross = 0.0
    missing_cells = 0
    for name in OTHER:
        if not row[name]:
            continue
        month = books[name].get(previous)
        if month is None:
            return None, "missing_prior_book", missing_gross, missing_cells
        if month.execution_clock != "next_close" or not isinstance(month.target, pd.Series):
            raise ValueError(f"{previous.date()}/{name}: expected a next-close Month target")
        if not month.target.index.is_unique or not np.isfinite(month.target).all():
            raise ValueError(f"{previous.date()}/{name}: malformed Month target")
        s = month.target.drop(index="index_future", errors="ignore")
        if not len(s):
            continue
        # The Core hedge shares a mixed-type index with integer stock IDs.
        s.index = pd.Index(list(s.index))
        _ids(s.index, f"{previous.date()}/{name}")
        s = s[s.ne(0.0)].astype(float)
        if s.empty:
            continue
        r = _ret_slice(d.ret, execution_i + 1, current_i + 1, s.index)
        missing = np.isnan(r)
        missing_cells += int(missing.sum())
        missing_gross += float(row[name] * s[missing.any(axis=0)].abs().sum())
        marked = s * np.prod(1.0 + np.where(missing, 0.0, r), axis=0)
        gross = float(marked.abs().sum())
        if not np.isfinite(gross):
            raise ValueError(f"{previous.date()}/{name}: non-finite inventory mark")
        if gross <= ZERO_NOTIONAL:
            return None, "inventory_gross_lost", missing_gross, missing_cells
        positions.append(marked * (row[name] * s.abs().sum() / gross))
    if not positions:
        return pd.Series(dtype=float, index=pd.Index([], dtype="int64")), None, 0.0, 0
    held = pd.concat(positions).groupby(level=0, sort=False).sum()
    return held[held.ne(0.0)], None, missing_gross, missing_cells


def _stock_beta(d, current_i, symbols):
    start = max(0, current_i + 1 - BETA_WINDOW)
    dates = d.ret.index[start:current_i + 1]
    x, rf = d.ff.reindex(dates)[["mktrf", "rf"]].to_numpy(dtype=float).T
    if np.isinf(x).any() or np.isinf(rf).any():
        raise ValueError("Infinite market or risk-free returns in beta window")
    y = _ret_slice(d.ret, start, current_i + 1, symbols) - rf[:, None]
    usable = np.isfinite(y) & np.isfinite(x[:, None])
    n = usable.sum(axis=0)
    xm = np.where(usable, x[:, None], 0.0)
    ym = np.where(usable, y, 0.0)
    sx = xm.sum(axis=0)
    var = (xm * xm).sum(axis=0) - sx * sx / np.maximum(n, 1)
    cov = (xm * ym).sum(axis=0) - sx * ym.sum(axis=0) / np.maximum(n, 1)
    beta = np.full(len(symbols), np.nan)
    np.divide(cov, var, out=beta, where=(n >= MIN_BETA_OBS) & (var > 1e-12))
    return beta, n, dates[0]


def _coverage(weights, known):
    gross = np.abs(weights).sum()
    return float(np.abs(weights[known]).sum() / gross) if gross > 0 else 0.0


def _risk_arrays(art, risk_inputs, t, symbols):
    B, C, D = (np.asarray(v, dtype=float)
               for v in risk_inputs(art, t, K, symbols.to_numpy(dtype="int64")))
    if (B.shape != (len(symbols), K) or C.shape != (K, K) or D.shape != (len(symbols),)
            or not all(np.isfinite(v).all() for v in (B, C, D)) or (D <= 0).any()
            or not np.allclose(C, C.T, rtol=1e-10, atol=1e-12)):
        raise ValueError(f"{t.date()}: malformed K6 risk inputs")
    try:
        chol = np.linalg.cholesky((C + C.T) * 0.5)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{t.date()}: K6 factor covariance is not positive definite") from exc
    return B @ chol, D


def _direction(U, D, g, constraints):
    scale = np.linalg.norm(constraints, axis=0)
    A = constraints[:, scale > 0] / scale[scale > 0]
    q, s, _ = np.linalg.svd(A, full_matrices=False)
    rank = int((s > 1e-12 * s[0]).sum())
    if rank == len(D):
        return None, rank
    q = q[:, :rank]
    # Unnormalized Woodbury solve: tangency gross scaling cannot be used to
    # combine several inverse-covariance products.
    DU = U / D[:, None]
    rhs = np.column_stack((g, q)) / D[:, None]
    inv_rhs = rhs - DU @ np.linalg.solve(np.eye(K) + U.T @ DU, U.T @ rhs)
    v, IQ = inv_rhs[:, 0], inv_rhs[:, 1:]
    return -(v - IQ @ np.linalg.solve(q.T @ IQ, q.T @ v)), rank


def _crossing_limit(position, change):
    toward_zero = np.sign(position) * change < 0.0
    return float(np.min(-position[toward_zero] / change[toward_zero])) if toward_zero.any() else np.inf


def _monthly_guard(d, books, row, anchor, art, risk_inputs, prev, current_i, limit, diag):
    t = row.name
    a = float(row.ipca)
    if a == 0.0:
        return anchor, "no_ipca_allocation"
    if prev is None:
        return anchor, "no_prior_formation"
    exec_i = d.ret.index.get_loc(prev) + 1
    if exec_i > current_i:
        return anchor, "prior_execution_not_known"
    diag.update(prior_execution=d.ret.index[exec_i], drift_sessions=current_i - exec_i)
    held, reason, marked_missing, missing_cells = _inventory(d, books, row, prev, exec_i, current_i)
    diag.update(mark_missing_weight=marked_missing, mark_missing_cells=missing_cells)
    if reason:
        return anchor, reason
    symbols = anchor.index.union(held.index, sort=False)
    h = held.reindex(symbols, fill_value=0.0).to_numpy(dtype=float)
    x = anchor.reindex(symbols, fill_value=0.0).to_numpy(dtype=float)
    p = h + a * x
    live_risk = art["z"].get(t)
    if live_risk is None:
        return anchor, "missing_risk_panel"
    zids, Z = live_risk
    panel_ids = pd.Index(zids)
    _ids(panel_ids, f"{t.date()} L18 panel")
    if np.shape(Z) != (len(panel_ids), 19) or not np.isfinite(Z).all():
        raise ValueError(f"{t.date()}: malformed L18 panel (expected intercept and 18 features)")
    covered = symbols.isin(panel_ids)
    beta, obs, beta_start = _stock_beta(d, current_i, symbols)
    beta_known = np.isfinite(beta)
    joint = covered & beta_known
    eligible = joint & (x != 0.0) & (np.abs(p) > ZERO_NOTIONAL)
    b = np.where(beta_known, beta, 0.0)  # Aggregate known-beta diagnostic only.
    diag.update(
        held_gross=float(np.abs(h).sum()), stock_gross_before=float(np.abs(p).sum()),
        stock_gross_after=float(np.abs(p).sum()), stock_net_before=float(p.sum()),
        stock_net_after=float(p.sum()), stock_known_beta_before=float(b @ p),
        stock_known_beta_after=float(b @ p), leg_known_beta_before=float(b @ x),
        leg_known_beta_after=float(b @ x), risk_coverage_leg=_coverage(x, covered),
        risk_coverage_stock=_coverage(p, covered), risk_coverage_held=_coverage(h, covered),
        beta_coverage_leg=_coverage(x, beta_known), beta_coverage_stock=_coverage(p, beta_known),
        joint_coverage_leg=_coverage(x, joint), joint_coverage_stock=_coverage(p, joint),
        beta_start=beta_start, beta_min_eligible_obs=int(obs[eligible].min()) if eligible.any() else 0,
        n_eligible=int(eligible.sum()), n_inventory=int(np.count_nonzero(h)),
    )
    # Require joint L18-panel and observed-beta coverage in both gross books.
    if min(diag["joint_coverage_leg"], diag["joint_coverage_stock"]) <= MIN_COVERAGE + ZERO_NOTIONAL:
        return anchor, "insufficient_joint_coverage"
    U, D = _risk_arrays(art, risk_inputs, t, symbols)

    def apply_risk(v):
        return U @ (U.T @ v) + D * v

    g = apply_risk(h)
    cov0, var0 = float(a * (x @ g)), float(p @ apply_risk(p))
    if not (np.isfinite(cov0) and np.isfinite(var0)):
        raise ValueError(f"{t.date()}: non-finite estimated risk for anchor")
    diag.update(cross_cov_before=cov0, cross_cov_after=cov0,
                stock_var_before=var0, stock_var_after=var0)
    if limit == 0.0:
        return anchor, "limit_zero"
    if not eligible.any():
        return anchor, "no_eligible_names"
    A = np.column_stack((np.sign(x[eligible]), np.ones(eligible.sum()),
                         b[eligible], np.sign(p[eligible])))
    try:
        dz, rank = _direction(U[eligible], D[eligible], g[eligible], A)
    except np.linalg.LinAlgError:
        return anchor, "projection_solve_failure"
    diag["constraint_rank"] = rank
    if dz is None or not np.isfinite(dz).all() or np.abs(dz).sum() <= ZERO_NOTIONAL:
        return anchor, "no_feasible_direction"
    v = np.zeros_like(x)
    v[eligible] = dz / np.abs(dz).sum()
    u = a * v
    var_slope = float(u @ apply_risk(p))  # Half the variance derivative at zero.
    var_curve = float(u @ apply_risk(u))
    cross_slope = float(u @ g)
    diag.update(cross_slope=cross_slope, stock_var_half_slope=var_slope,
                stock_var_curvature=var_curve)
    if cross_slope >= 0.0:
        return anchor, "no_cross_cov_reduction"
    if var_slope >= 0.0 or var_curve <= 0.0:
        return anchor, "no_total_variance_reduction"
    step = _BACKOFF * min(diag["l1_cap"], _crossing_limit(x, v),
                          _crossing_limit(p, u), -2.0 * var_slope / var_curve)
    if step <= ZERO_NOTIONAL:
        return anchor, "step_too_small"
    x1 = x + step * v
    p1 = h + a * x1
    delta = x1 - x
    leg_gross, leg_net = float(np.abs(x1).sum()), float(x1.sum())
    stock_gross, stock_net = float(np.abs(p1).sum()), float(p1.sum())
    l1 = float(np.abs(delta).sum())
    beta_change = float(b @ delta)
    cov1, var1 = float(a * (x1 @ g)), float(p1 @ apply_risk(p1))
    if (np.any(delta[~eligible] != 0.0) or np.any(np.sign(x) * x1 < 0.0)
            or np.any(np.sign(p) * p1 < 0.0) or l1 > diag["l1_cap"]
            or max(abs(leg_gross - diag["leg_gross_before"]), abs(leg_net - diag["leg_net_before"]),
                   abs(stock_gross - diag["stock_gross_before"]), abs(stock_net - diag["stock_net_before"]),
                   abs(beta_change)) > EXPOSURE_ATOL):
        return anchor, "constraint_precision_failure"
    if not (np.isfinite(cov1) and np.isfinite(var1) and cov1 < cov0 and var1 <= var0):
        return anchor, "risk_precision_failure"
    diag.update(l1_change=l1, leg_gross_after=leg_gross, leg_net_after=leg_net,
                stock_gross_after=stock_gross, stock_net_after=stock_net,
                leg_known_beta_after=float(b @ x1), stock_known_beta_after=float(b @ p1),
                cross_cov_after=cov1, stock_var_after=var1, n_changed=int(np.count_nonzero(delta)))
    target = pd.Series(x1[symbols.get_indexer(anchor.index)], index=anchor.index, name=anchor.name)
    return target, "adjusted"


def _build_challenger(d, books, W, art, risk_inputs, old_hold_path, *, limit):
    if not 0.0 <= limit <= MAX_L1:
        raise ValueError("Invalid L1 limit")
    _calendar(d.ret.index, "returns")
    _calendar(d.rebal, "formations")
    _calendar(d.ff.index, "factors")
    _calendar(W.index, "allocations")
    _ids(d.ret.columns, "returns")
    required = set(OTHER) | {"ipca"}
    if (W.empty or not W.columns.is_unique or not required <= set(W.columns)
            or not set(W.columns) <= required | {"small"} or not set(OTHER) <= books.keys()
            or not {"mktrf", "rf"} <= set(d.ff.columns) or not d.ff.columns.is_unique
            or not d.rebal.isin(d.ret.index).all() or not W.index.isin(d.rebal).all()):
        raise ValueError("Invalid five-leg allocations, books or calendars")
    weights = W.to_numpy(dtype=float)
    if (not np.isfinite(weights).all() or (weights < 0).any()
            or (weights.sum(axis=1) > 1.0 + EXPOSURE_ATOL).any()
            or ("small" in W and W["small"].ne(0.0).any())):
        raise ValueError("Expected frozen H8 allocations with no active Small budget")
    raw = _load_targets(old_hold_path, W.index)
    targets, diagnostics = {}, []
    for t, row in W.iterrows():
        anchor = raw[t]
        gross = float(anchor.abs().sum())
        if not np.isfinite(gross) or gross <= ZERO_NOTIONAL or not anchor.index.isin(d.ret.columns).all():
            raise ValueError(f"{t.date()}: invalid raw K9 gross or unknown PERMNO")
        pos = d.rebal.get_loc(t)
        prev = d.rebal[pos - 1] if pos else None
        net = float(anchor.sum())
        diag = dict(formation_date=t, prior_formation=prev, risk_k=K, weight_ipca=float(row.ipca),
                    limit_fraction=limit, l1_cap=limit * gross, l1_change=0.0, n_changed=0,
                    leg_gross_before=gross, leg_gross_after=gross, leg_net_before=net, leg_net_after=net)
        diag.update(prior_execution=pd.NaT, beta_start=pd.NaT)
        diag.update(dict.fromkeys(_OPTIONAL_DIAGNOSTICS, np.nan))
        candidate, reason = _monthly_guard(d, books, row, anchor, art, risk_inputs, prev,
                                           d.ret.index.get_loc(t), limit, diag)
        targets[t] = candidate
        diagnostics.append(dict(diag, reason=reason, adjusted=reason == "adjusted"))
    return targets, pd.DataFrame(diagnostics)


def build_challenger(
    d, books, W, art, risk_inputs, old_hold_path,
) -> tuple[dict[pd.Timestamp, pd.Series], pd.DataFrame]:
    """Return K9-anchored target Series and decision-time diagnostics.

    The caller supplies frozen L18 artifacts. This function reads only the raw
    target archive. The private builder's limit=0 gives a paired identity arm.
    """
    return _build_challenger(d, books, W, art, risk_inputs, old_hold_path, limit=MAX_L1)
