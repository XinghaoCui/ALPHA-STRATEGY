"""Annual walk-forward OLS expectation + IPCA covariance window comparison.

The experiment compares the published fixed-early model with three annual
refit rules.  All labels are next-close returns and every fit/validation filter
uses the date on which that return is fully realized.

Usage:
    py -3.14 -B ipca_window_compare.py
    py -3.14 -B ipca_window_compare.py --reuse-dynamic
    py -3.14 -B ipca_window_compare.py --self-test
"""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from characteristics import all_chars_ext, build_panel, standardize
from factor_eval import COST, forward_returns_delayed
from factors import FactorData, prepare
from holdings_ledger import book_series, target_book
from ipca_full import covf_stable
from ipca_kselect import d_to_master, fit_ipca
from ipca_portfolio import fm_ols_b, period_ledger, tangency_ls
from walkforward_protocol import annual_decisions, refit_window, return_realization_dates


RESULTS = Path(__file__).resolve().parent / "results"
K_CANDIDATES = (2, 4, 6, 8, 10)
METHODS = {
    "expanding": None,
    "rolling120": 120,
    "rolling60": 60,
}


def sharpe(series):
    x = pd.Series(series).dropna()
    sd = x.std()
    return float(x.mean() / sd * np.sqrt(12)) if len(x) > 2 and sd > 0 else np.nan


def metrics(net, turnover):
    x = pd.Series(net).dropna()
    curve = (1.0 + x).cumprod()
    drawdown = curve / curve.cummax().clip(lower=1.0) - 1.0
    threshold = x.quantile(0.05)
    return {
        "months": int(len(x)),
        "ann_return": float(x.mean() * 12),
        "sharpe": sharpe(x),
        "mdd": float(drawdown.min()),
        "cvar95": float(x[x <= threshold].mean()),
        "turnover": float(pd.Series(turnover).reindex(x.index).mean()),
    }


def paired_block_ci(candidate, baseline, block=12, draws=4000, seed=20261130):
    pair = pd.concat([candidate.rename("candidate"), baseline.rename("baseline")], axis=1).dropna()
    n = len(pair)
    if n < 36:
        return {"delta_sharpe_lo": np.nan, "delta_sharpe_hi": np.nan,
                "delta_ann_lo": np.nan, "delta_ann_hi": np.nan}
    rng = np.random.default_rng(seed)
    starts = np.arange(n)
    delta_sharpe, delta_ann = [], []
    values = pair.to_numpy(float)
    for _ in range(draws):
        selected = []
        while len(selected) < n:
            start = int(rng.choice(starts))
            selected.extend((start + np.arange(block)) % n)
        sample = values[np.asarray(selected[:n])]
        c, b = sample[:, 0], sample[:, 1]
        cs, bs = np.std(c, ddof=1), np.std(b, ddof=1)
        if cs > 0 and bs > 0:
            delta_sharpe.append(np.mean(c) / cs * np.sqrt(12)
                                - np.mean(b) / bs * np.sqrt(12))
        delta_ann.append((np.mean(c) - np.mean(b)) * 12)
    return {
        "delta_sharpe_lo": float(np.quantile(delta_sharpe, 0.025)),
        "delta_sharpe_hi": float(np.quantile(delta_sharpe, 0.975)),
        "delta_ann_lo": float(np.quantile(delta_ann, 0.025)),
        "delta_ann_hi": float(np.quantile(delta_ann, 0.975)),
    }


def slice_months(frame, months):
    months = pd.DatetimeIndex(months)
    return frame[frame["t"].isin(months)].reset_index(drop=True)


def fit_candidate_named(train, names, K, master, mpos, max_iter):
    model, gamma, lam, covf, residual_var = fit_ipca(train, names, K, max_iter)
    covf, ridged = covf_stable(covf, K)
    return model, gamma, lam, covf, d_to_master(residual_var, master, mpos), ridged


def validation_ols_ipca(validation, months, d, names, gamma, lam, covf,
                        d_master, mpos, b_ols):
    """Exact-period validation ledger for the strategy being selected.

    Entry eligibility is checked at the next trading close. Returns are the
    matching delayed labels. OLS expected returns and IPCA covariance are both
    fitted on the inner training set.
    """
    gross, turnover, used = [], [], []
    previous = None
    sse, sst = 0.0, 0.0
    weak = False
    days = d.close.index
    for t in pd.DatetimeIndex(months):
        group = validation[validation["t"] == t]
        if len(group) < 100:
            continue
        permnos = group["permno"].to_numpy()
        instruments = group[names].to_numpy(float)
        outcome = group["ret"].to_numpy(float)
        if not np.isfinite(instruments).all() or np.isfinite(outcome).sum() < 50:
            continue
        positions = np.array([mpos[p] for p in permnos])
        beta = instruments @ gamma
        ipca_mu = beta @ lam
        if float(np.sqrt(np.mean(ipca_mu ** 2))) > 0.5:
            weak = True
        predicted = ipca_mu
        ok = np.isfinite(outcome)
        try:
            condition = float(np.linalg.cond(beta[ok].T @ beta[ok]))
        except np.linalg.LinAlgError:
            condition = np.inf
        if not np.isfinite(condition) or condition > 1e12:
            weak = True
        sse += float(np.sum((outcome[ok] - predicted[ok]) ** 2))
        sst += float(np.sum((outcome[ok] - outcome[ok].mean()) ** 2))
        target = tangency_ls(instruments @ b_ols, beta, covf, d_master[positions])
        target = pd.Series(target, index=permnos)
        location = days.get_loc(t) + 1
        if location >= len(days):
            continue
        executable = d.close.iloc[location].reindex(target.index)
        target = target.where(executable.notna() & executable.gt(0), 0.0)
        period_gross, traded, previous = period_ledger(target, outcome, previous)
        used.append(t)
        gross.append(period_gross)
        turnover.append(traded)
    idx = pd.DatetimeIndex(used)
    ret = pd.Series(gross, index=idx, dtype=float)
    traded = pd.Series(turnover, index=idx, dtype=float)
    pred_r2 = 1.0 - sse / sst if sst > 0 and not weak else np.nan
    return ret, traded, pred_r2, weak


def choose_k(inner_train, validation, validation_months, d, names, master, mpos,
             max_iter, candidates=K_CANDIDATES):
    rows = []
    b_ols = fm_ols_b(inner_train, names)
    for K in candidates:
        started = time.time()
        try:
            model, gamma, lam, covf, d_master, ridged = fit_candidate_named(
                inner_train, names, K, master, mpos, max_iter
            )
            val_ret, val_to, pred_r2, weak = validation_ols_ipca(
                validation, validation_months, d, names, gamma, lam, covf,
                d_master, mpos, b_ols
            )
            net = val_ret - 2 * COST * val_to
            score = sharpe(net)
            error = ""
        except Exception as exc:
            score, pred_r2, weak, ridged = np.nan, np.nan, True, False
            val_ret, val_to = pd.Series(dtype=float), pd.Series(dtype=float)
            error = f"{type(exc).__name__}: {exc}"
        rows.append({
            "K": K,
            "val_net_sharpe": score,
            "val_pred_r2": pred_r2,
            "val_turnover": float(val_to.mean()) if len(val_to) else np.nan,
            "val_months": int(len(val_ret)),
            "weak_id": bool(weak),
            "ridged": bool(ridged),
            "seconds": time.time() - started,
            "error": error,
        })
    table = pd.DataFrame(rows)
    eligible = table[table["val_net_sharpe"].notna() & ~table["weak_id"]]
    if eligible.empty:
        raise ValueError("No eligible K in validation")
    best_score = eligible["val_net_sharpe"].max()
    # Deterministic simplicity tie-break. It matters when numerical scores are
    # equal, and never consults deployment/test returns.
    chosen = int(eligible[np.isclose(eligible["val_net_sharpe"], best_score,
                                      rtol=1e-12, atol=1e-14)]["K"].min())
    return chosen, table


def targets_for_model(z, months, names, gamma, covf, d_master, mpos, b_ols):
    targets = {}
    for t in pd.DatetimeIndex(months):
        group = z[z["t"] == t]
        if len(group) < 100:
            continue
        permnos = group["permno"].to_numpy()
        positions = np.array([mpos[p] for p in permnos])
        instruments = group[names].to_numpy(float)
        if not np.isfinite(instruments).all():
            continue
        beta = instruments @ gamma
        target = tangency_ls(instruments @ b_ols, beta, covf, d_master[positions])
        if np.isfinite(target).all():
            targets[t] = pd.Series(target, index=permnos)
    return targets


def annual_walkforward(z, d, names, master, mpos, formations, realized_at, method,
                       history_months, start_year, max_iter):
    decisions = annual_decisions(formations, f"{start_year}-01-01")
    targets, audits, grids = {}, [], []
    for number, decision in enumerate(decisions, 1):
        validation_months = 24 if history_months == 60 else 36
        window = refit_window(formations, realized_at, decision, history_months,
                              validation_months, min_train_months=36)
        if window is None:
            continue
        inner = slice_months(z, window.inner_train).dropna(subset=["ret"])
        validation = slice_months(z, window.validation)
        print(f"  {method} {decision.date()} [{number}/{len(decisions)}] "
              f"train={len(window.inner_train)} val={len(window.validation)}", flush=True)
        chosen, grid = choose_k(inner, validation, window.validation, d, names,
                                master, mpos, max_iter)
        grid.insert(0, "method", method)
        grid.insert(1, "decision", decision)
        grids.append(grid)

        refit = slice_months(z, window.refit).dropna(subset=["ret"])
        _, gamma, _, covf, d_master, ridged = fit_candidate_named(
            refit, names, chosen, master, mpos, max_iter
        )
        b_ols = fm_ols_b(refit, names)
        next_decision = decisions[number] if number < len(decisions) else formations.max() + pd.Timedelta(days=1)
        deployment = formations[(formations >= decision) & (formations < next_decision)]
        targets.update(targets_for_model(z, deployment, names, gamma, covf,
                                         d_master, mpos, b_ols))
        audits.append({
            "method": method,
            "decision": decision,
            "train_start": window.inner_train.min(),
            "train_end": window.inner_train.max(),
            "validation_start": window.validation.min(),
            "validation_end": window.validation.max(),
            "refit_start": window.refit.min(),
            "refit_end": window.refit.max(),
            "latest_realized_at": realized_at.loc[window.refit].max(),
            "K": chosen,
            "ridged": ridged,
            "deployment_start": deployment.min() if len(deployment) else pd.NaT,
            "deployment_end": deployment.max() if len(deployment) else pd.NaT,
            "n_targets": sum(t in targets for t in deployment),
        })
        gc.collect()
    return targets, pd.DataFrame(audits), pd.concat(grids, ignore_index=True)


def fixed_nested_once(z, d, names, master, mpos, formations, realized_at,
                      start_year, max_iter):
    """Select K once at the first deployment date, then freeze the model.

    This is the attribution-matched fixed-window benchmark: it uses the same
    realized-label filter, K grid, validation objective and post-selection
    refit as the annual methods.  The only intended difference is that it is
    never updated after the first decision.
    """
    decisions = annual_decisions(formations, f"{start_year}-01-01")
    if len(decisions) == 0:
        raise ValueError("No fixed-nested decision is available")
    decision = decisions[0]
    window = refit_window(formations, realized_at, decision, None, 36,
                          min_train_months=36)
    if window is None:
        raise ValueError(f"Insufficient history for fixed_nested at {decision}")

    inner = slice_months(z, window.inner_train).dropna(subset=["ret"])
    validation = slice_months(z, window.validation)
    chosen, grid = choose_k(inner, validation, window.validation, d, names,
                            master, mpos, max_iter)
    grid.insert(0, "method", "fixed_nested")
    grid.insert(1, "decision", decision)

    refit = slice_months(z, window.refit).dropna(subset=["ret"])
    _, gamma, _, covf, d_master, ridged = fit_candidate_named(
        refit, names, chosen, master, mpos, max_iter
    )
    b_ols = fm_ols_b(refit, names)
    deployment = formations[formations >= decision]
    targets = targets_for_model(z, deployment, names, gamma, covf,
                                d_master, mpos, b_ols)
    audit = pd.DataFrame([{
        "method": "fixed_nested",
        "decision": decision,
        "train_start": window.inner_train.min(),
        "train_end": window.inner_train.max(),
        "validation_start": window.validation.min(),
        "validation_end": window.validation.max(),
        "refit_start": window.refit.min(),
        "refit_end": window.refit.max(),
        "latest_realized_at": realized_at.loc[window.refit].max(),
        "K": chosen,
        "ridged": ridged,
        "deployment_start": deployment.min(),
        "deployment_end": deployment.max(),
        "n_targets": sum(t in targets for t in deployment),
    }])
    return targets, audit, grid


def fixed_targets(path):
    raw = pd.read_csv(path, parse_dates=["date"])
    out = {}
    for t, group in raw.groupby("date", sort=True):
        target = group.set_index("permno")["target_weight"].astype(float)
        if not target.index.is_unique:
            raise ValueError(f"Duplicate fixed-target identifiers at {t}")
        out[pd.Timestamp(t)] = target[np.isfinite(target) & target.ne(0.0)]
    return out


def exact_book(d, targets):
    dates = pd.DatetimeIndex(sorted(targets))
    empty = pd.Series(dtype=float)
    book = target_book(d, lambda t, i: targets.get(t, empty), dates, COST,
                       execution_prices=d.close, execution_clock="next_close")
    return book_series(book, COST)


def fully_realized_common(books, realized_at):
    """Common finite book rows whose delayed target period is complete."""
    common = None
    for book in books.values():
        valid = book["net"].dropna().index
        common = valid if common is None else common.intersection(valid)
    complete = pd.DatetimeIndex(realized_at[realized_at.notna()].index)
    return pd.DatetimeIndex(common).intersection(complete).sort_values()


def self_test():
    idx = pd.date_range("2010-01-31", periods=120, freq="ME")
    rng = np.random.default_rng(8)
    baseline = pd.Series(rng.normal(0.003, 0.02, len(idx)), index=idx)
    candidate = baseline + rng.normal(0.001, 0.005, len(idx))
    ci1 = paired_block_ci(candidate, baseline, draws=300, seed=4)
    ci2 = paired_block_ci(candidate, baseline, draws=300, seed=4)
    assert ci1 == ci2 and ci1["delta_ann_hi"] > ci1["delta_ann_lo"]
    # Target construction uses model parameters and never reads realized returns.
    names = ["a", "b"]
    z = pd.DataFrame({"t": [idx[0]] * 100, "permno": np.arange(100),
                      "a": np.linspace(-1, 1, 100), "b": np.linspace(1, -1, 100)})
    gamma = np.eye(2)
    target = targets_for_model(z, [idx[0]], names, gamma, np.eye(2),
                               np.ones(100) * 0.01, {p: p for p in range(100)},
                               np.array([0.01, -0.01]))
    assert idx[0] in target and np.isclose(target[idx[0]].abs().sum(), 1.0)
    # A finite terminal book row is still invalid when its delayed exit is not
    # observable.  This guards against silently annualizing a partial period.
    toy_index = pd.date_range("2025-09-30", periods=3, freq="ME")
    toy_books = {
        "a": pd.DataFrame({"net": [0.01, 0.02, 0.03]}, index=toy_index),
        "b": pd.DataFrame({"net": [0.00, 0.01, 0.02]}, index=toy_index),
    }
    toy_realized = pd.Series([toy_index[1], toy_index[2], pd.NaT], index=toy_index)
    kept = fully_realized_common(toy_books, toy_realized)
    assert kept.equals(toy_index[:-1])
    print("PASS deterministic block CI and return-free target deployment")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--univ", type=int, default=3000)
    parser.add_argument("--start-year", type=int, default=2010)
    parser.add_argument("--max-iter", type=int, default=60)
    parser.add_argument("--bootstrap", type=int, default=4000)
    parser.add_argument("--reuse-dynamic", action="store_true",
                        help="reuse previously completed annual dynamic books")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return

    RESULTS.mkdir(exist_ok=True)
    started = time.time()
    print("[1/5] 一次加载数据并构造L=18次日成交PIT面板", flush=True)
    d = prepare(top_univ=args.univ)
    active = d.close.columns[d.univ.any(axis=0).to_numpy()]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active], d.dollarvol[active],
                   d.ff, d.rebal, d.univ[active])
    chars = all_chars_ext(d)
    _, complete, names, coverage = build_panel(d, forward_returns_delayed(d), chars,
                                                impute_fund=True)
    z = standardize(complete, names)
    del chars, complete
    gc.collect()
    formations = pd.DatetimeIndex(sorted(z["t"].unique()))
    realized_at = return_realization_dates(d.rebal, d.close.index, lag=1).reindex(formations)
    master = np.sort(z["permno"].unique())
    mpos = {permno: i for i, permno in enumerate(master)}
    print(f"    {len(formations)}形成月，{len(z):,}股月，特征{len(names)}，"
          f"ret覆盖{coverage['ret']:.3f}", flush=True)

    print("[2/5] 历史发布固定基准 + 同规则fixed_nested基准", flush=True)
    fixed = fixed_targets(RESULTS / "ipca_full_ols_holdings_20100101.csv")
    books = {"published_fixed": exact_book(d, fixed)}
    nested_targets, nested_audit, nested_grid = fixed_nested_once(
        z, d, names, master, mpos, formations, realized_at,
        args.start_year, args.max_iter
    )
    books["fixed_nested"] = exact_book(d, nested_targets)
    audit_frames, grid_frames = [nested_audit], [nested_grid]
    del nested_targets
    gc.collect()

    print("[3/5] 年度 expanding / rolling120 / rolling60", flush=True)
    if args.reuse_dynamic:
        if (args.univ, args.start_year, args.max_iter) != (3000, 2010, 60):
            raise ValueError("--reuse-dynamic is only valid for the completed default run")
        old_returns = pd.read_csv(RESULTS / "ipca_window_compare_returns.csv",
                                  index_col=0, parse_dates=True)
        old_turns = pd.read_csv(RESULTS / "ipca_window_compare_turnover.csv",
                                index_col=0, parse_dates=True)
        missing = set(METHODS).difference(old_returns.columns).union(
            set(METHODS).difference(old_turns.columns)
        )
        if missing:
            raise ValueError(f"Reusable dynamic output is incomplete: {sorted(missing)}")
        for method in METHODS:
            books[method] = pd.DataFrame({
                "net": old_returns[method],
                "turnover": old_turns[method],
            })
        old_audit = pd.read_csv(RESULTS / "ipca_window_compare_refits.csv",
                                parse_dates=["decision", "train_start", "train_end",
                                             "validation_start", "validation_end",
                                             "refit_start", "refit_end",
                                             "latest_realized_at", "deployment_start",
                                             "deployment_end"])
        old_grid = pd.read_csv(RESULTS / "ipca_window_compare_kgrid.csv",
                               parse_dates=["decision"])
        audit_frames.append(old_audit[old_audit["method"].isin(METHODS)])
        grid_frames.append(old_grid[old_grid["method"].isin(METHODS)])
        print("    已复用完成的三条动态路径；仅重建两个固定基准", flush=True)
    else:
        for method, history in METHODS.items():
            targets, audit, grid = annual_walkforward(
                z, d, names, master, mpos, formations, realized_at, method, history,
                args.start_year, args.max_iter
            )
            books[method] = exact_book(d, targets)
            audit_frames.append(audit)
            grid_frames.append(grid)
            del targets
            gc.collect()

    print("[4/5] 共同窗统计与配对12月区块CI", flush=True)
    # A target book can report a partial terminal month when the data end
    # before that formation's scheduled next-month exit.  Only compare months
    # whose delayed forward return is fully realized.
    common = fully_realized_common(books, realized_at)
    if len(common) < 36:
        raise ValueError(f"Common evaluation window too short: {len(common)}")
    returns = pd.DataFrame({name: book["net"].reindex(common) for name, book in books.items()})
    turns = pd.DataFrame({name: book["turnover"].reindex(common) for name, book in books.items()})
    rows = []
    baseline = returns["fixed_nested"]
    for number, name in enumerate(returns):
        row = {"method": name, **metrics(returns[name], turns[name])}
        row["delta_sharpe"] = row["sharpe"] - sharpe(baseline)
        row["delta_ann_return"] = row["ann_return"] - float(baseline.mean() * 12)
        if name == "fixed_nested":
            row.update({"delta_sharpe_lo": 0.0, "delta_sharpe_hi": 0.0,
                        "delta_ann_lo": 0.0, "delta_ann_hi": 0.0})
        else:
            row.update(paired_block_ci(returns[name], baseline, draws=args.bootstrap,
                                       seed=20261130 + number))
        rows.append(row)
    summary = pd.DataFrame(rows)

    print("[5/5] 输出审计明细", flush=True)
    returns.to_csv(RESULTS / "ipca_window_compare_returns.csv")
    turns.to_csv(RESULTS / "ipca_window_compare_turnover.csv")
    summary.to_csv(RESULTS / "ipca_window_compare_summary.csv", index=False)
    pd.concat(audit_frames, ignore_index=True).to_csv(
        RESULTS / "ipca_window_compare_refits.csv", index=False
    )
    pd.concat(grid_frames, ignore_index=True).to_csv(
        RESULTS / "ipca_window_compare_kgrid.csv", index=False
    )
    pd.Series({
        "common_start": common.min(),
        "common_end": common.max(),
        "common_months": len(common),
        "K_candidates": ",".join(map(str, K_CANDIDATES)),
        "execution": "formation close -> next trading close",
        "terminal_filter": "formation retained only when delayed return is fully realized",
        "selection": "validation net Sharpe; realized_at <= decision; refit after K selection",
        "comparison_baseline": "fixed_nested (same selection rule, frozen after 2010)",
        "published_fixed": "historical published static target; descriptive only",
        "dynamic_reused": bool(args.reuse_dynamic),
        "bootstrap": f"paired circular blocks, 12 months, {args.bootstrap} draws",
        "elapsed_seconds": time.time() - started,
    }, name="value").to_csv(RESULTS / "ipca_window_compare_meta.csv")
    print(summary.round(4).to_string(index=False), flush=True)
    print(f"共同窗 {common.min().date()} -- {common.max().date()}，{len(common)}月；"
          f"总用时{time.time()-started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
