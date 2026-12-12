"""Daily partial-fill replay for the adopted five-leg account."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "results" / "fiveleg_improvement_20261201"))
import p03_capital_ledger as p03  # noqa: E402

FUTURE_KEY = "index_future"
OPEN_CLOCK = "next_open"
CLOSE_CLOCK = "next_close"
COST = 0.001
ADV_WINDOW = 20
ADV_MIN_OBS = 10
TRADING_DAYS = 252


@dataclass(frozen=True)
class ExecutionArm:
    name: str
    combine_clocks: bool
    cap_fraction: float | None
    aum: float


@dataclass
class ArmState:
    spec: ExecutionArm
    clocks: tuple[str, ...]
    positions: np.ndarray
    futures: np.ndarray
    desired_dollars: np.ndarray
    target_shares: np.ndarray
    desired_futures: np.ndarray
    tier_code: np.ndarray
    active_formation: pd.Timestamp | None = None
    period_start_nav: float = 1.0
    period_trade_base: float = 0.0
    period_turnover_base: float = 0.0
    period_filled_base: float = 0.0
    period_wait_days: int = 0
    future_pending: bool = False
    period_components: dict[str, float] = field(default_factory=dict)
    period_margin_violations: int = 0
    period_max_identity_resid: float = 0.0
    period_max_equity_resid: float = 0.0


def daily_config(cfg):
    """Scale annual rates to each of the two half-day P03 ledger applications."""
    out = deepcopy(cfg)
    # ledger_month divides annual bps by 12. Each trading day is split into two
    # calls, so each call must receive half of the 1/252 daily charge.
    scale = 6.0 / TRADING_DAYS
    out.financing_spread_bp *= scale
    out.borrow_tiers_bp = {key: value * scale for key, value in out.borrow_tiers_bp.items()}
    out.unborrowable_penalty_bp *= scale
    out.futures_basis_roll_bp *= scale
    out.validate()
    return out


def trailing_adv20(dollarvol: pd.DataFrame, row: int, columns: np.ndarray) -> np.ndarray:
    """Dollar ADV known before this session; the current session is excluded."""
    if row < 1 or len(columns) == 0:
        return np.zeros(len(columns), dtype=np.float64)
    lo = max(0, row - ADV_WINDOW)
    values = dollarvol.iloc[lo:row, columns].to_numpy(dtype=np.float64, copy=False)
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    with np.errstate(all="ignore"):
        adv = np.nanmedian(np.where(finite, values, np.nan), axis=0)
    adv[(count < ADV_MIN_OBS) | ~np.isfinite(adv) | (adv <= 0.0)] = 0.0
    return adv


def order_clock_summary(order_rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure same-date opposite signed orders across the production clocks."""
    required = {"formation_date", "execution_clock", "permno", "signed_order"}
    if not required.issubset(order_rows.columns):
        raise ValueError(f"Order table lacks {sorted(required - set(order_rows.columns))}")
    x = order_rows.loc[order_rows.permno.ne(FUTURE_KEY),
                       ["formation_date", "execution_clock", "permno", "signed_order"]].copy()
    by_clock = x.groupby(["formation_date", "permno", "execution_clock"], sort=True,
                         as_index=False).signed_order.sum()
    gross_by_name = by_clock.assign(abs_order=by_clock.signed_order.abs()).groupby(
        ["formation_date", "permno"], sort=True).abs_order.sum().rename("separate_gross")
    net_by_name = by_clock.groupby(["formation_date", "permno"], sort=True).signed_order.sum().rename("combined_net")
    wide = pd.concat([gross_by_name, net_by_name], axis=1).reset_index()
    wide["cancelable_weight"] = (wide.separate_gross - wide.combined_net.abs()).clip(lower=0.0)
    wide["opposite_clocks"] = wide.cancelable_weight.gt(1e-12)
    crossed = wide.loc[wide.opposite_clocks].copy()
    by_month = wide.groupby("formation_date", sort=True).agg(
        names=("permno", "size"),
        crossed_names=("opposite_clocks", "sum"),
        separate_clock_notional=("separate_gross", "sum"),
        global_close_notional=("combined_net", lambda s: float(s.abs().sum())),
        cancelable_weight=("cancelable_weight", "sum"),
    ).reset_index()
    by_month["fee_saved_bp_annual_static"] = 120.0 * by_month.cancelable_weight
    return by_month, crossed


def _build_targets(net_targets: dict, columns: pd.Index):
    id_to_col = {int(value): i for i, value in enumerate(columns)}
    out = {}
    for formation, series in net_targets.items():
        targets = np.zeros((2, len(columns)), dtype=np.float64)
        future = np.zeros(2, dtype=np.float64)
        if not isinstance(series.index, pd.MultiIndex) or series.index.nlevels != 2:
            raise ValueError(f"Targets at {formation} must be (clock, PERMNO) indexed")
        for (clock, security), weight in series.items():
            if not np.isfinite(weight):
                raise ValueError(f"Non-finite target at {formation}/{clock}/{security}")
            bucket = 0 if clock == OPEN_CLOCK else 1 if clock == CLOSE_CLOCK else None
            if bucket is None:
                raise ValueError(f"Unexpected execution clock {clock!r}")
            if security == FUTURE_KEY:
                future[bucket] += float(weight)
            else:
                j = id_to_col.get(int(security))
                if j is None:
                    raise KeyError(f"Target PERMNO {security} missing from daily price panel")
                targets[bucket, j] += float(weight)
        out[pd.Timestamp(formation)] = (targets, future)
    return out


def _classify_shorts(mcap: pd.Series, univ: pd.Series) -> tuple[np.ndarray, bool]:
    """C1's formation-date size tiers; missing cap goes to small."""
    m = mcap.to_numpy(dtype=np.float64)
    u = univ.reindex(mcap.index).fillna(False).to_numpy(dtype=bool)
    # Use the production C1 helper to keep exactly its finite-cap and quantile rules.
    from c1_capital_efficient import size_tiers
    q33, q66 = size_tiers(pd.Series(m, index=mcap.index).where(u))
    fallback = not (np.isfinite(q33) and np.isfinite(q66))
    code = np.full(len(m), 2, dtype=np.int8)
    if not fallback:
        code = np.where(m < q33, 2, np.where(m < q66, 1, 0)).astype(np.int8)
        code[~np.isfinite(m)] = 2
    return code, fallback


def _short_mix(values: np.ndarray, tier_code: np.ndarray, fallback: bool, cfg) -> dict:
    short = np.clip(-values, 0.0, None)
    amount = float(short.sum())
    if amount <= 1e-14:
        return {"large": 1.0, "mid": 0.0, "small": 0.0}
    if fallback:
        return {key: 1.0 / 3.0 for key in cfg.borrow_tiers_bp}
    return {
        "large": float(short[tier_code == 0].sum() / amount),
        "mid": float(short[tier_code == 1].sum() / amount),
        "small": float(short[tier_code == 2].sum() / amount),
    }


def _mark_segment(state: ArmState, nav: float, stock_returns: np.ndarray,
                  futures_return: float, rf: float, cfg, fallback: bool):
    # Execution clocks are order-timing buckets within one account. Net
    # positions by security before P&L, capital, and borrow accounting.
    stock_values = state.positions.sum(axis=0)
    stock_pnl = float(stock_values @ stock_returns)
    future_value = float(state.futures.sum())
    future_pnl = float(future_value * futures_return)
    long = float(np.clip(stock_values, 0.0, None).sum() / nav)
    short = float(np.clip(-stock_values, 0.0, None).sum() / nav)
    fut = abs(future_value) / nav
    mix = _short_mix(stock_values, state.tier_code, fallback, cfg)
    rec = p03.ledger_month((stock_pnl + future_pnl) / nav, long, short, fut, rf, cfg,
                           short_mix=mix)
    if rec["margin_violation"]:
        raise RuntimeError(f"Margin violation in {state.spec.name}")
    if not np.isfinite(rec["total_net"]) or 1.0 + rec["total_net"] <= 0:
        raise RuntimeError(f"Invalid daily capital return in {state.spec.name}")
    for key in ("ls_net", "cash_interest", "proceeds_interest", "short_margin_interest",
                "futures_margin_interest", "financing_cost", "violation_spread_cost",
                "borrow_fee", "unborrowable_cost", "futures_basis_roll_cost"):
        state.period_components[key] = state.period_components.get(key, 0.0) + nav * rec[key]
    state.period_margin_violations += int(rec["margin_violation"])
    state.period_max_identity_resid = max(state.period_max_identity_resid,
                                          abs(float(rec["resid_identity"])))
    state.period_max_equity_resid = max(state.period_max_equity_resid,
                                        abs(float(rec["resid_equity"])))
    state.positions *= (1.0 + stock_returns)[None, :]
    state.futures *= 1.0 + futures_return
    nav *= 1.0 + rec["total_net"]
    return nav, rec, long, short, fut, stock_pnl / nav if nav else np.nan


def _check_margin(state: ArmState, nav: float, cfg, fallback: bool) -> dict:
    """Check post-trade account margin without booking another return or fee."""
    stock_values = state.positions.sum(axis=0)
    long = float(np.clip(stock_values, 0.0, None).sum() / nav)
    short = float(np.clip(-stock_values, 0.0, None).sum() / nav)
    future_value = float(state.futures.sum())
    fut = abs(future_value) / nav
    mix = _short_mix(stock_values, state.tier_code, fallback, cfg)
    rec = p03.ledger_month(0.0, long, short, fut, 0.0, cfg, short_mix=mix)
    if rec["margin_violation"]:
        raise RuntimeError(f"Post-trade margin violation in {state.spec.name}")
    return rec


def _install_target(state: ArmState, formation: pd.Timestamp,
                    target_pair, nav: float, mcap: pd.DataFrame, univ: pd.DataFrame,
                    columns: pd.Index) -> bool:
    stock_weights, future_weights = target_pair
    if state.spec.combine_clocks:
        dollars = stock_weights.sum(axis=0, keepdims=True) * nav
    else:
        dollars = stock_weights * nav
    # All sleeves trade the same index future in one account. Net the hedge
    # targets and route the single order through the close execution bucket.
    futures = np.zeros(len(state.clocks), dtype=np.float64)
    close_bucket = state.clocks.index(CLOSE_CLOCK) if CLOSE_CLOCK in state.clocks else 0
    futures[close_bucket] = float(future_weights.sum() * nav)
    # Tradability is checked only against the actual execution-session price.
    state.desired_dollars = dollars
    state.target_shares = np.full_like(dollars, np.nan)
    state.target_shares[dollars == 0.0] = 0.0
    state.desired_futures = futures
    state.future_pending = True
    state.active_formation = formation
    state.period_start_nav = nav
    state.period_trade_base = 0.0
    state.period_turnover_base = 0.0
    state.period_filled_base = 0.0
    state.period_wait_days = 0
    state.period_components = {}
    state.period_margin_violations = 0
    state.period_max_identity_resid = 0.0
    state.period_max_equity_resid = 0.0
    codes, fallback = _classify_shorts(mcap.loc[formation], univ.loc[formation])
    state.tier_code = codes
    return fallback


def _execute_stock(state: ArmState, bucket: int, price: np.ndarray,
                   capacity_left: np.ndarray | None, nav: float) -> tuple[float, float, int]:
    valid_price = np.isfinite(price) & (price > 0)
    initialize = np.isnan(state.target_shares[bucket]) & valid_price
    state.target_shares[bucket, initialize] = (
        state.desired_dollars[bucket, initialize] / price[initialize]
    )
    valid = valid_price & np.isfinite(state.target_shares[bucket])
    if not valid.any():
        return nav, 0.0, 0
    current_shares = np.zeros_like(price)
    current_shares[valid] = state.positions[bucket, valid] / price[valid]
    delta = state.target_shares[bucket] - current_shares
    delta[~valid | ~np.isfinite(delta)] = 0.0
    requested = np.abs(delta) * np.where(valid_price, price, 0.0)
    if capacity_left is None:
        fill = requested
    else:
        fill = np.minimum(requested, capacity_left)
        capacity_left[:] = np.maximum(capacity_left - fill, 0.0)
    signed_fill = np.sign(delta) * np.divide(fill, price, out=np.zeros_like(fill), where=valid_price)
    state.positions[bucket] += signed_fill * np.where(valid_price, price, 0.0)
    filled = float(fill.sum())
    cost_base = COST * filled
    if cost_base:
        nav -= cost_base
        state.period_trade_base += cost_base
        state.period_turnover_base += filled / 2.0
        state.period_filled_base += filled
    return nav, cost_base, int(np.count_nonzero(fill > 1e-12))


def _execute_future(state: ArmState, nav: float) -> tuple[float, float, int]:
    delta = state.desired_futures - state.futures
    amount = float(np.abs(delta).sum())
    cost_base = COST * amount
    if amount:
        state.futures += delta
        nav -= cost_base
        state.period_trade_base += cost_base
        state.period_turnover_base += amount / 2.0
        state.period_filled_base += amount
    state.future_pending = False
    return nav, cost_base, int(np.count_nonzero(np.abs(delta) > 1e-12))


def _settle_delistings(state: ArmState, columns: np.ndarray, nav: float) -> tuple[float, int]:
    """Move delisted securities to cash after their CRSP total return is marked."""
    if len(columns) == 0:
        return 0.0, 0
    net_values = state.positions.sum(axis=0)
    held = np.abs(net_values[columns]) > 1e-12
    notional = float(np.abs(net_values[columns[held]]).sum() / max(nav, 1e-12))
    count = int(np.count_nonzero(held))
    state.positions[:, columns] = 0.0
    state.desired_dollars[:, columns] = 0.0
    state.target_shares[:, columns] = 0.0
    return notional, count


def _unfilled(state: ArmState, close_price: np.ndarray, nav: float) -> tuple[float, float, float, int]:
    valid = np.isfinite(close_price) & (close_price > 0)
    gaps = np.zeros_like(state.positions)
    for bucket in range(len(state.clocks)):
        qty = state.target_shares[bucket]
        missing_target = np.isnan(qty)
        current = np.divide(state.positions[bucket], close_price,
                            out=np.zeros_like(close_price), where=valid)
        gap_qty = np.where(missing_target, np.divide(state.desired_dollars[bucket], close_price,
                            out=np.zeros_like(close_price), where=valid), qty - current)
        gaps[bucket] = np.abs(gap_qty) * np.where(valid, close_price, 0.0)
        # With no current quote, use the last marked position value against
        # the fixed-dollar target; never infer a fill from a missing price.
        gaps[bucket, ~valid] = np.abs(
            state.desired_dollars[bucket, ~valid] - state.positions[bucket, ~valid])
    total = float(gaps.sum())
    entries = exits = 0.0
    if total > 0:
        for bucket in range(len(state.clocks)):
            desired = state.desired_dollars[bucket]
            current_value = state.positions[bucket]
            entry_mask = (np.abs(current_value) < 1e-12) & (np.abs(desired) > 1e-12)
            exit_mask = (np.abs(desired) < 1e-12) & (np.abs(current_value) > 1e-12)
            entries += float(gaps[bucket, entry_mask].sum())
            exits += float(gaps[bucket, exit_mask].sum())
    return total, entries, exits, int(np.count_nonzero(gaps > 1e-10))


def _make_state(spec: ExecutionArm, n_stock: int) -> ArmState:
    clocks = (CLOSE_CLOCK,) if spec.combine_clocks else (OPEN_CLOCK, CLOSE_CLOCK)
    return ArmState(spec=spec, clocks=clocks,
                    positions=np.zeros((len(clocks), n_stock), dtype=np.float64),
                    futures=np.zeros(len(clocks), dtype=np.float64),
                    desired_dollars=np.zeros((len(clocks), n_stock), dtype=np.float64),
                    target_shares=np.zeros((len(clocks), n_stock), dtype=np.float64),
                    desired_futures=np.zeros(len(clocks), dtype=np.float64),
                    tier_code=np.full(n_stock, 2, dtype=np.int8))


def simulate_arms(d, op: pd.DataFrame, net_targets: dict, mcap: pd.DataFrame,
                  univ: pd.DataFrame, rf_daily: pd.Series, cfg, arms: list[ExecutionArm],
                  end_date: str,
                  delisting_by_day: dict[pd.Timestamp, np.ndarray] | None = None
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Single daily sweep; emit account-period events, 130 monthly paths, and fill diagnostics."""
    if not arms or any(a.aum <= 0 or (a.cap_fraction is not None
                                        and not 0.0 < a.cap_fraction <= 1.0)
                       for a in arms):
        raise ValueError("Invalid execution arm")
    columns = d.close.columns
    targets = _build_targets(net_targets, columns)
    forms = pd.DatetimeIndex(sorted(targets))
    if len(forms) != 130 or not forms.is_monotonic_increasing or forms.has_duplicates:
        raise ValueError(f"Unexpected formation calendar: {len(forms)}")
    days = pd.DatetimeIndex(d.close.index)
    start_i = days.get_loc(forms[0])
    end_positions = np.flatnonzero(days <= pd.Timestamp(end_date))
    if len(end_positions) == 0:
        raise ValueError("No simulation dates")
    end_i = int(end_positions[-1])
    if days[end_i].to_period("M") != (forms[-1].to_period("M") + 1):
        raise ValueError("Simulation end does not cover the final realized month")
    close_all = d.close.iloc[start_i:end_i + 1].to_numpy(dtype=np.float64, copy=False)
    open_all = op.reindex(index=days[start_i:end_i + 1], columns=columns).to_numpy(dtype=np.float64, copy=False)
    ret_all = d.ret.iloc[start_i:end_i + 1].to_numpy(dtype=np.float64, copy=False)
    dollarvol = d.dollarvol
    mktrf = d.ff["mktrf"].reindex(days).to_numpy(dtype=np.float64)
    rf = rf_daily.reindex(days).to_numpy(dtype=np.float64)
    if not np.isfinite(rf[start_i:end_i + 1]).all():
        raise ValueError("Daily RF missing in replay window")
    if not np.isfinite(mktrf[start_i:end_i + 1]).all():
        raise ValueError("Daily market factor missing in replay window")
    p03day = daily_config(cfg)
    states = [_make_state(arm, len(columns)) for arm in arms]
    form_lookup = {days.get_loc(t): t for t in forms}
    fallback_flags: dict[str, bool] = {}
    daily_events: list[dict] = []
    monthly_rows: list[dict] = []
    fill_rows: list[dict] = []
    # The capacity window is shared across arms; only target and held names are read.
    previous_close = np.full(len(columns), np.nan, dtype=np.float64)

    for row in range(start_i, end_i + 1):
        local = row - start_i
        date = days[row]
        day_nav_start = np.array([s.period_start_nav for s in states])
        nav_before_day = np.array([getattr(s, "nav", 1.0) for s in states], dtype=np.float64)
        if row == start_i:
            nav_before_day[:] = 1.0
        for s, nav in zip(states, nav_before_day, strict=True):
            s.nav = float(nav)
        total_ret = ret_all[local]
        missing_return = ~np.isfinite(total_ret)
        total_ret = np.where(np.isfinite(total_ret), total_ret, 0.0)
        todays_close, todays_open = close_all[local], open_all[local]
        prior_close = previous_close
        valid_pair = (np.isfinite(todays_open) & (todays_open > 0)
                      & np.isfinite(prior_close) & (prior_close > 0))
        overnight_gross = np.ones(len(columns), dtype=np.float64)
        overnight_gross[valid_pair] = todays_open[valid_pair] / prior_close[valid_pair]
        fallback_open = ~valid_pair
        overnight_gross[fallback_open] = 1.0
        invalid_gross = ~np.isfinite(overnight_gross) | (overnight_gross <= 0)
        overnight_gross[invalid_gross] = 1.0
        intraday_gross = 1.0 + total_ret
        intraday_gross[valid_pair & ~invalid_gross] /= overnight_gross[valid_pair & ~invalid_gross]
        intraday_gross = np.where(np.isfinite(intraday_gross) & (intraday_gross >= 0.0),
                                  intraday_gross, 1.0 + total_ret)
        overnight_ret = overnight_gross - 1.0
        intraday_ret = intraday_gross - 1.0
        day_rf = float(rf[row]) if row != start_i else 0.0
        half_rf = np.sqrt(max(0.0, 1.0 + day_rf)) - 1.0 if day_rf > -1.0 else day_rf / 2.0
        day_mktrf = float(mktrf[row])
        if day_mktrf <= -1.0:
            raise ValueError(f"Invalid daily market excess return on {date}: {day_mktrf}")
        half_mktrf = np.sqrt(1.0 + day_mktrf) - 1.0
        formation = form_lookup.get(row)
        delisting_columns = np.asarray(
            (delisting_by_day or {}).get(pd.Timestamp(date), np.empty(0, dtype=np.int64)),
            dtype=np.int64,
        )
        if (delisting_columns.size and
                (delisting_columns.min() < 0 or delisting_columns.max() >= len(columns))):
            raise ValueError(f"Delisting column index out of bounds on {date}")

        # Capacity is computed once for the date, using only the 20 prior sessions.
        needs_capacity = any(s.spec.cap_fraction is not None for s in states)
        active_mask = np.zeros(len(columns), dtype=bool)
        if needs_capacity:
            for s in states:
                if s.spec.cap_fraction is not None:
                    active_mask |= np.any(np.abs(s.positions) > 1e-12, axis=0)
                    active_mask |= np.any(np.abs(s.desired_dollars) > 1e-12, axis=0)
                    active_mask |= np.any(np.isfinite(s.target_shares), axis=0) & np.any(
                        np.abs(np.nan_to_num(s.target_shares, nan=0.0)) > 1e-12, axis=0)
            cap_cols = np.flatnonzero(active_mask)
            adv_needed = np.zeros(len(columns), dtype=np.float64)
            adv_needed[cap_cols] = trailing_adv20(dollarvol, row, cap_cols)
        else:
            adv_needed = np.zeros(len(columns), dtype=np.float64)

        for state_i, s in enumerate(states):
            day_filled_notional = 0.0
            day_fee = 0.0
            missing_return_held_names = int(np.count_nonzero(
                missing_return & np.any(np.abs(s.positions) > 1e-12, axis=0)))
            # Two half-day capital periods make daily RF compound exactly to the input RF.
            s.nav, _, _, _, _, _ = _mark_segment(s, s.nav, overnight_ret, half_mktrf, half_rf,
                                                  p03day, fallback_flags.get(s.spec.name, False))
            if s.spec.cap_fraction is not None:
                cap_left = s.spec.cap_fraction * adv_needed / s.spec.aum
            else:
                cap_left = None
            open_bucket = s.clocks.index(OPEN_CLOCK) if OPEN_CLOCK in s.clocks else None
            if open_bucket is not None:
                nav_before = s.nav
                s.nav, open_fee, open_count = _execute_stock(
                    s, open_bucket, todays_open, cap_left, s.nav)
                if open_fee:
                    day_filled_notional += open_fee / COST
                    day_fee += open_fee
                    fill_rows.append({"arm": s.spec.name, "date": date, "session": OPEN_CLOCK,
                                      "filled_base": open_fee / COST, "fee_base": open_fee,
                                      "fill_count": open_count})
            s.nav, _, _, _, _, _ = _mark_segment(s, s.nav, intraday_ret, half_mktrf,
                                                  half_rf, p03day,
                                                  fallback_flags.get(s.spec.name, False))

            close_bucket = s.clocks.index(CLOSE_CLOCK) if CLOSE_CLOCK in s.clocks else 0
            # A prior target stays live through the close on a new formation date.
            # Attempt that order first, then measure and replace its residual.
            close_execution_price = todays_close
            delisted_positions_before_close = None
            if delisting_columns.size:
                close_execution_price = todays_close.copy()
                close_execution_price[delisting_columns] = np.nan
                delisted_positions_before_close = s.positions[:, delisting_columns].copy()
            s.nav, close_fee, close_count = _execute_stock(
                s, close_bucket, close_execution_price, cap_left, s.nav)
            if (delisted_positions_before_close is not None and
                    not np.array_equal(s.positions[:, delisting_columns],
                                       delisted_positions_before_close)):
                raise RuntimeError(f"Same-close order unexpectedly filled a delisting security on {date}")
            day_filled_notional += close_fee / COST
            day_fee += close_fee
            pre_settlement_values = s.positions.sum(axis=0)[delisting_columns].copy()
            settlement_nav = s.nav
            delisted_settlement_notional, delisted_held_count = _settle_delistings(
                s, delisting_columns, settlement_nav)
            for column, value in zip(delisting_columns, pre_settlement_values, strict=True):
                fill_rows.append({"arm": s.spec.name, "date": date,
                                  "session": "delisting_cash_settlement",
                                  "filled_base": 0.0, "fee_base": 0.0, "fill_count": 0,
                                  "permno": int(columns[column]),
                                  "pre_settlement_net_value": float(value),
                                  "nav_at_settlement": float(settlement_nav),
                                  "settlement_notional": abs(float(value)) / max(settlement_nav, 1e-12),
                                  "held_count": int(abs(float(value)) > 1e-12),
                                  "same_close_fill_count": 0, "same_close_fee_base": 0.0})
            future_fee = 0.0
            future_count = 0
            if s.future_pending:
                s.nav, future_fee, future_count = _execute_future(s, s.nav)
                day_filled_notional += future_fee / COST
                day_fee += future_fee
            if close_fee or future_fee:
                fill_rows.append({"arm": s.spec.name, "date": date, "session": CLOSE_CLOCK,
                                  "filled_base": (close_fee + future_fee) / COST,
                                  "fee_base": close_fee + future_fee,
                                  "fill_count": close_count + future_count})

            if formation is not None:
                if s.active_formation is not None:
                    residual_before_replace, _, _, _ = _unfilled(s, todays_close, s.nav)
                    if residual_before_replace > 1e-10:
                        s.period_wait_days += 1
                    period_net = s.nav / s.period_start_nav - 1.0
                    if not np.isfinite(period_net) or period_net <= -1.0:
                        raise RuntimeError(f"Invalid period return for {s.spec.name}/{formation}")
                    monthly_rows.append({"arm": s.spec.name,
                                         "formation_date": s.active_formation,
                                         "realized_month": (s.active_formation.to_period("M") + 1).to_timestamp(how="end"),
                                         "total_net": period_net,
                                         "period_trade_cost": s.period_trade_base / s.period_start_nav,
                                         "turnover": s.period_turnover_base / s.period_start_nav,
                                         "filled_notional": s.period_filled_base / s.period_start_nav,
                                         "superseded_notional": residual_before_replace / s.period_start_nav,
                                         "residual_wait_sessions": s.period_wait_days,
                                         **{key: value / s.period_start_nav
                                            for key, value in s.period_components.items()},
                                         "margin_violation": s.period_margin_violations,
                                         "resid_identity": s.period_max_identity_resid,
                                         "resid_equity": s.period_max_equity_resid,
                                         "nav_start": s.period_start_nav, "nav_end": s.nav})
                    old_factor = s.nav / nav_before_day[state_i] if nav_before_day[state_i] > 0 else 1.0
                    daily_events.append({"arm": s.spec.name, "date": date,
                                         "formation_date": s.active_formation,
                                         "event_type": "prior_period_close",
                                         "account_factor": old_factor})
                pair = targets[formation]
                fallback = _install_target(s, formation, pair, s.nav, mcap, univ, columns)
                if delisting_columns.size:
                    s.desired_dollars[:, delisting_columns] = 0.0
                    s.target_shares[:, delisting_columns] = 0.0
                fallback_flags[s.spec.name] = fallback
                s.period_start_nav = s.nav
                s.active_formation = formation
                s.period_wait_days = 0
            elif s.active_formation is not None:
                daily_events.append({"arm": s.spec.name, "date": date,
                                     "formation_date": s.active_formation,
                                     "event_type": "daily_period_return",
                                     "account_factor": s.nav / nav_before_day[state_i]})
                residual_after_fill, _, _, _ = _unfilled(s, todays_close, s.nav)
                if residual_after_fill > 1e-10:
                    s.period_wait_days += 1

            post_trade_margin = _check_margin(
                s, s.nav, p03day, fallback_flags.get(s.spec.name, False))
            residual, entry_gap, exit_gap, residual_count = _unfilled(s, todays_close, s.nav)
            day_turnover = day_filled_notional / 2.0 / max(nav_before_day[state_i], 1e-12)
            day_cost = day_fee / max(nav_before_day[state_i], 1e-12)
            stock_values = s.positions.sum(axis=0)
            future_value = float(s.futures.sum())
            daily_events.append({"arm": s.spec.name, "date": date,
                                 "formation_date": s.active_formation,
                                 "event_type": "daily_diagnostic",
                                 "account_factor": s.nav / max(nav_before_day[state_i], 1e-12),
                                 "rf": day_rf, "residual_notional": residual / max(s.nav, 1e-12),
                                 "entry_gap": entry_gap / max(s.nav, 1e-12),
                                 "exit_gap": exit_gap / max(s.nav, 1e-12),
                                 "residual_count": residual_count,
                                 "residual_wait_sessions": s.period_wait_days,
                                 "gross_stock": float(np.abs(stock_values).sum() / max(s.nav, 1e-12)),
                                 "net_stock": float(stock_values.sum() / max(s.nav, 1e-12)),
                                 "long_stock": float(np.clip(stock_values, 0.0, None).sum() / max(s.nav, 1e-12)),
                                 "short_stock": float(np.clip(-stock_values, 0.0, None).sum() / max(s.nav, 1e-12)),
                                 "hedge": float(abs(future_value) / max(s.nav, 1e-12)),
                                 "margin_violation": False, "margin_status": "PASS",
                                 "margin_required": post_trade_margin["margin_required"],
                                 "margin_actual": post_trade_margin["margin_actual"],
                                 "missing_return_held_names": missing_return_held_names,
                                 "delisted_held_count": delisted_held_count,
                                 "delisted_settlement_notional": delisted_settlement_notional,
                                 "trade_cost": day_cost, "turnover": day_turnover})

        previous_close = todays_close.copy()

    last_date = days[end_i]
    for s in states:
        if s.active_formation is None:
            raise RuntimeError(f"Arm {s.spec.name} never received a target")
        final_net = s.nav / s.period_start_nav - 1.0
        if not np.isfinite(final_net) or final_net <= -1.0:
            raise RuntimeError(f"Invalid final-period return for {s.spec.name}")
        monthly_rows.append({"arm": s.spec.name,
                             "formation_date": s.active_formation,
                             "realized_month": (s.active_formation.to_period("M") + 1).to_timestamp(how="end"),
                             "total_net": final_net,
                             "period_trade_cost": s.period_trade_base / s.period_start_nav,
                             "turnover": s.period_turnover_base / s.period_start_nav,
                             "filled_notional": s.period_filled_base / s.period_start_nav,
                             "superseded_notional": 0.0,
                             "residual_wait_sessions": s.period_wait_days,
                             **{key: value / s.period_start_nav
                                for key, value in s.period_components.items()},
                             "margin_violation": s.period_margin_violations,
                             "resid_identity": s.period_max_identity_resid,
                             "resid_equity": s.period_max_equity_resid,
                             "nav_start": s.period_start_nav, "nav_end": s.nav,
                             "final_date": last_date})
        residual, entry_gap, exit_gap, residual_count = _unfilled(
            s, close_all[-1], s.nav)
        fill_rows.append({"arm": s.spec.name, "date": last_date, "session": "ending_residual",
                          "filled_base": 0.0, "fee_base": 0.0, "fill_count": residual_count,
                          "residual_notional": residual / max(s.nav, 1e-12),
                          "residual_entry": entry_gap / max(s.nav, 1e-12),
                          "residual_exit": exit_gap / max(s.nav, 1e-12)})
    monthly = pd.DataFrame(monthly_rows)
    daily = pd.DataFrame(daily_events)
    fills = pd.DataFrame(fill_rows)
    if monthly.groupby("arm").size().ne(130).any():
        raise RuntimeError("One or more arms did not produce all 130 months")
    if not np.isfinite(monthly[["total_net", "period_trade_cost", "turnover"]].to_numpy()).all():
        raise RuntimeError("Non-finite monthly replay output")
    return monthly.sort_values(["arm", "formation_date"]).reset_index(drop=True), daily, fills
