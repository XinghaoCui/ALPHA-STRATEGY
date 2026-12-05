"""多种组合方法找最佳配比（夜任务3，负责人「风险平价/AP-tree/随机森林都试一试」）。

复用 exp_weight_opt 已验证的 5 腿（core M overlay / small M / WQ40 Q / neiss Q / OLS+IPCA M），
腿本身已扣 flat10bp 成本。本脚本只比较【资本配比方法】，不改动腿构造。

方法分两类，严格区分（防"全样本择优"前视）：
  A. in-sample 锚点（仅参照，不可直接采纳）：
     - equal 等权
     - iv_full 全样本逆波动（用整段 σ → 含前视，只作锚点）
     - grid 网格最优（exp_weight_grid.csv 全样本择优 → 含选择偏差，只作锚点）
  B. 滚动 OOS（可信证据，权重只用 ≤t 数据，每 6 月重估，持有到下次重估）：
     - iv_roll 滚动逆波动风险平价（trailing 36mo σ，shift(1)）
     - erc_roll 真·等风险贡献 ERC（trailing 60mo Ledoit-Wolf 协方差，scipy 解 RC 相等）
     - mv_roll 滚动均值方差（trailing 60mo LW 协方差 + 均值，max-Sharpe 切线，long-only）
     - rf_roll 随机森林（扩展窗训练，预测各腿下月收益 → 正预测归一配比；浅树防过拟合）
     - tree_roll 回归树（AP-tree 代理：浅层 CART 条件配比；注：真 AP-tree 是横截面选股工具，
       此处用作腿配比的条件代理，如实标注，不等同于论文 AP-tree）

OOS 纪律：t 月权重只用 <t 月的腿收益估计；rf/tree 训练样本的目标月必须 <t；
特征全为 trailing（≤t）。热身期（前 60mo）不交易 → OOS 序列从首个有效权重月起。

评价（预登记）：主指标净夏普，全样本/近年2021+/弱段2016-20 三段都报；
另报【共同窗】（所有 OOS 方法都有效的月份）公平对比。采纳判据＝OOS 净夏普>新基线
且配对区块自助 CI 排除 0 且弱段不恶化。in-sample 锚点不参与采纳判定。
腿已净成本；配比再平衡的额外换手单列（固定权重法≈0，滚动法每 6 月一次）。

用法：py exp_combo_methods.py
"""
from __future__ import annotations
import gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import _leg_to
from characteristics_alpha import _monthly_from_daily
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4
from momentum_targetvol import realized_vol
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom
from overnight_smallcap_leg import rank_band
from sota_additions import iv3_weights
from capped_weights import capped_inverse_vol
from fiveleg_variant_utils import decile_target as weighted_decile_target, daily_returns_from_targets
from holdings_ledger import target_book, scaled_core, combined_net as apply_books
from exp_weight_opt import boot_diff

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010
LEGS = ["core", "small", "wq40Q", "neissQ", "ipca"]


def sh(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 2 and x.std() > 0 else float("nan")


def _targets(d, signal, dates, weighting):
    """Decision-date decile targets using only the lagged-cap universe."""
    out = {}
    for t in pd.DatetimeIndex(dates):
        if t not in signal.index:
            continue
        target = weighted_decile_target(signal.loc[t], d.univ.loc[t], d.close.columns,
                                         d.mcap.loc[t], weighting)
        out[t] = target
    return out


def _target_sleeve(d, targets, dates, execution_prices, clock, cost=C10):
    empty = pd.Series(dtype=float)
    return target_book(d, lambda t, i: targets.get(t, empty), dates, cost,
                       execution_prices=execution_prices, execution_clock=clock)


def _natural_book_series(book, cost=C10):
    """Calendar P&L known at each next decision close, including prior boundary carry."""
    if not book:
        return pd.DataFrame(columns=["net", "cost", "turnover"])
    index = pd.DatetimeIndex(book)
    weights = pd.DataFrame({"sleeve": 1.0}, index=index)
    return apply_books({"sleeve": book}, weights, cost=cost, details=True)


def _delayed_market(d, formations):
    """Synthetic market return on the same next-close execution clock as close sleeves."""
    daily = d.ff["mktrf"].reindex(d.close.index).fillna(0.0)
    full, carry = {}, {}
    days = d.close.index
    for left, right in zip(formations[:-1], formations[1:]):
        i0, i1 = days.get_loc(left), days.get_loc(right)
        stop = min(i1 + 2, len(days))
        path = daily.iloc[i0 + 2:stop]
        full[left] = float((1.0 + path).prod() - 1.0)
        through_close = daily.iloc[i0 + 2:i1 + 1]
        base = float((1.0 + through_close).prod() - 1.0)
        carry[left] = full[left] - base
    return pd.Series(full), pd.Series(carry)


def _normalise_variants(variants):
    normalised = []
    for key in variants:
        if len(key) == 2:
            weighting, small_lo = key
            signal_cap = 0.60
            signal_window = 36
            signal_method = "iv"
        elif len(key) == 3:
            weighting, small_lo, signal_cap = key
            signal_window = 36
            signal_method = "iv"
        elif len(key) == 4:
            weighting, small_lo, signal_cap, signal_window = key
            signal_method = "iv"
        elif len(key) == 5:
            weighting, small_lo, signal_cap, signal_window, signal_method = key
        else:
            raise ValueError(
                "Variant must be (weighting, small_lo[, signal_cap[, "
                f"signal_window[, signal_method]]]): {key}"
            )
        if weighting not in ("equal", "cap"):
            raise ValueError(f"Unknown weighting {weighting}")
        if not 0 <= int(small_lo) < 3000:
            raise ValueError(f"Invalid small-cap boundary {small_lo}")
        if signal_method not in ("iv", "ewma", "equal"):
            raise ValueError(f"Unknown signal weighting method {signal_method}")
        if int(signal_window) <= 0:
            raise ValueError(f"Invalid signal window {signal_window}")
        if not 1.0 / 3.0 <= float(signal_cap) <= 1.0:
            raise ValueError(f"Invalid three-signal cap {signal_cap}")
        normalised.append((tuple(key), weighting, int(small_lo), float(signal_cap),
                           int(signal_window), str(signal_method)))
    return normalised


def _core_signal_weights(component_frame, index, window=36, cap=0.60, method="iv"):
    """Past-only weights for the three signals inside the core momentum sleeve.

    The production path is exactly ``iv/window=36/cap=.60`` and deliberately
    delegates to :func:`sota_additions.iv3_weights`.  Other settings are research
    variants.  Short rolling windows require their full window before leaving the
    equal-weight warm-up; longer windows keep the production 24-month minimum.
    """
    cols = ["m", "i", "h"]
    ls = pd.DataFrame(component_frame)[cols].sort_index()
    if method == "equal":
        weights = pd.DataFrame(1.0 / len(cols), index=ls.index, columns=cols)
    elif method == "iv" and window == 36:
        weights = iv3_weights({name: ls[name] for name in cols}, window, cap)
    else:
        if method == "iv":
            min_periods = min(24, int(window))
            sigma = ls.rolling(int(window), min_periods=min_periods).std().shift(1)
        elif method == "ewma":
            sigma = ls.ewm(halflife=float(window), min_periods=24,
                           adjust=False).std().shift(1)
        else:
            raise ValueError(f"Unknown signal weighting method {method}")
        weights = capped_inverse_vol(sigma, cap, warmup_equal=True)
    weights = weights.reindex(index)
    finite = weights.dropna(how="all")
    if not finite.empty:
        row_sum = finite.sum(axis=1)
        if (finite < -1e-12).any().any() or (finite > cap + 1e-12).any().any():
            raise RuntimeError("core signal weights violate nonnegative/cap bounds")
        # Preserve capped_inverse_vol's established semantics: if only one or
        # two signal volatilities are estimable, the cap can leave part of the
        # signal budget unallocated.  With all three active the row sums to one.
        if (row_sum <= 0).any() or (row_sum > 1.0 + 1e-10).any():
            raise RuntimeError("core signal weights have an invalid allocated sum")
    return weights


def build_leg_variants(variants, books=False, diagnostics=False):
    """Build timing-safe five-leg variants in one data/feature pass.

    Signals finalized with the formation day's complete close/high/volume trade
    at the following close. The overnight small-cap sleeve retains its following
    open execution. IPCA reuses only formation targets and rebuilds returns and
    drift on the shared daily ledger.
    """
    requested = _normalise_variants(variants)
    d = prepare(None, None, top_univ=3000)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active], d.dollarvol[active],
                   d.ff, d.rebal, d.univ[active])
    args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    del px
    gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)

    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    neiss = (ES3["net_equity_iss"] * g3["net_equity_iss"]).where(d.univ)
    cand_idio = (ES3["idio_vol"] * g3["idio_vol"]).where(d.univ)
    del g3
    gc.collect()

    with np.errstate(divide="ignore", invalid="ignore"):
        overnight = op / d.close.shift(1) - 1.0
    overnight_monthly = _monthly_from_daily(d, overnight)
    values = overnight_monthly.values
    on_mom = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        if j < 13:
            continue
        block = values[j - 12:j]
        count = (~np.isnan(block)).sum(0)
        cumulative = np.nanprod(1.0 + block, axis=0) - 1.0
        cumulative[count < 8] = np.nan
        on_mom.iloc[j] = np.where(d.univ.iloc[j].values, cumulative, np.nan)
    del overnight, overnight_monthly, values

    g4 = all_chars_alpha4(d)
    w40 = g4["wq_alpha40"].where(d.univ)
    from characteristics_alpha4 import EXPECT_SIGN as ES4
    candidate_signals = {
        "pv_diverge": (ES4["pv_diverge"] * g4["pv_diverge"]).where(d.univ),
        "quiet_mom": (ES4["quiet_mom"] * g4["quiet_mom"]).where(d.univ),
        "idio_vol": cand_idio,
    }
    del g4
    gc.collect()

    me = d.rebal
    quarterly = me[me.month % 3 == 0]
    market_full, market_carry = _delayed_market(d, me)

    # The IPCA CSV end weights belong to the old same-close ledger and are
    # intentionally ignored. Only formation targets survive into the new book.
    positions = pd.read_csv(R / "ipca_full_ols_holdings_20100101.csv", parse_dates=["date"])
    ipca_targets = {}
    for t, group in positions.groupby("date"):
        target = group.set_index("permno", verify_integrity=True)["target_weight"].astype(float)
        ipca_targets[pd.Timestamp(t)] = target
    ipca_dates = pd.DatetimeIndex(sorted(ipca_targets))
    ipca_book = _target_sleeve(d, ipca_targets, ipca_dates, d.close, "next_close")

    results = {}
    by_weighting = {}
    for weighting in sorted({item[1] for item in requested}):
        # Signal-risk histories use the same within-decile stock weighting and
        # the same deferred execution as the eventual composite core.
        component_returns = {}
        for name, signal in {"m": zm, "i": zi, "h": zh52}.items():
            component_targets = _targets(d, signal, me, weighting)
            component_book = _target_sleeve(d, component_targets, me, d.close, "next_close", cost=0.0)
            component_returns[name] = _natural_book_series(component_book, cost=0.0)["net"]

        wq_targets_m = _targets(d, w40, me, weighting)
        wq_targets_q = {t: wq_targets_m[t] for t in quarterly if t in wq_targets_m}
        neiss_targets_q = _targets(d, neiss, quarterly, weighting)
        common_books = {
            "wq40M": _target_sleeve(d, wq_targets_m, me, d.close, "next_close"),
            "wq40Q": _target_sleeve(d, wq_targets_q, quarterly, d.close, "next_close"),
            "neissQ": _target_sleeve(d, neiss_targets_q, quarterly, d.close, "next_close"),
            "ipca": ipca_book,
        }
        candidate_books = {}
        for name, signal in candidate_signals.items():
            targets = _targets(d, signal, me, weighting)
            candidate_books[name] = _target_sleeve(d, targets, me, d.close, "next_close")
        by_weighting[weighting] = (pd.DataFrame(component_returns), common_books, candidate_books)

    core_cache = {}
    core_weight_cache = {}
    core_audit_cache = {}
    diagnostic_payloads = []
    small_cache = {}
    for (original_key, weighting, small_lo, signal_cap,
         signal_window, signal_method) in requested:
        component_frame, common_books, candidate_books = by_weighting[weighting]
        core_key = (weighting, signal_cap, signal_window, signal_method)
        if core_key not in core_cache:
            signal_weights = _core_signal_weights(
                component_frame, me, signal_window, signal_cap, signal_method)
            core_weight_cache[core_key] = signal_weights.copy()
            composite = (zm.mul(signal_weights["m"], axis=0)
                         + zi.fillna(0.0).mul(signal_weights["i"], axis=0)
                         + zh52.fillna(0.0).mul(signal_weights["h"], axis=0))
            core_targets = _targets(d, composite, me, weighting)
            raw_core = _target_sleeve(d, core_targets, me, d.close, "next_close")
            core_gross = _natural_book_series(raw_core, cost=0.0)["net"]
            # ``core_gross`` is carry-aware natural-month P&L. After the first
            # startup row it includes the prior target's boundary carry plus the
            # current target's main segment, matching the complete next-month
            # market series returned by the shared hedge helper.
            beta_market, beta = hedge_series(core_gross, d, args.beta_win)
            daily_core = daily_returns_from_targets(core_targets, d.ret, me, execution_lag=1)
            sigma = realized_vol(daily_core, core_gross.index, args.window)
            leverage = (args.target / sigma).clip(upper=args.cap).where(sigma.notna(), 1.0)
            aligned_market_full = market_full.reindex(core_gross.index)
            aligned_market_carry = market_carry.reindex(core_gross.index)
            core_cache[core_key] = scaled_core(
                raw_core, leverage, beta, aligned_market_full, aligned_market_carry
            )
            if diagnostics:
                # Keep the complete inner-core construction chain available to
                # the saved-output audit.  These objects are cached by core_key,
                # so variants that share a core do not duplicate the large book
                # or target dictionaries in memory.
                core_audit_cache[core_key] = {
                    "core_raw_book": raw_core,
                    "core_targets": core_targets,
                    "core_raw_gross": core_gross,
                    "core_daily_returns": daily_core,
                    "core_sigma": sigma,
                    "core_leverage": leverage,
                    "core_beta_market": beta_market,
                    "core_beta": beta,
                    "core_market_full": aligned_market_full,
                    "core_market_carry": aligned_market_carry,
                }

        small_key = (weighting, small_lo)
        if small_key not in small_cache:
            band = rank_band(d, me, small_lo, 3000, top=3000)
            small_signal = (-on_mom).where(band)
            small_targets = _targets(d, small_signal, me, weighting)
            small_cache[small_key] = _target_sleeve(d, small_targets, me, op, "next_open")

        holdings = dict(common_books)
        holdings["core"] = core_cache[core_key]
        holdings["small"] = small_cache[small_key]
        holdings.update(candidate_books)
        leg_names = ["core", "small", "wq40M", "wq40Q", "neissQ", "ipca"]
        legs = pd.DataFrame({name: _natural_book_series(holdings[name])["net"] for name in leg_names})
        cand = pd.DataFrame({name: _natural_book_series(holdings[name])["net"]
                             for name in candidate_signals})
        payload = (legs, cand, holdings) if books else (legs, cand)
        if diagnostics:
            diagnostic = {
                "core_signal_weights": core_weight_cache[core_key].copy(),
                # Raw, pre-combination component returns are exposed only for
                # downstream audit. Returning them does not alter targets,
                # holdings, or any production P&L path.
                "core_component_returns": component_frame.copy(),
                **core_audit_cache[core_key],
            }
            diagnostic_payloads.append(diagnostic)
            payload = (*payload, diagnostic)
        results[original_key] = payload

    if diagnostics:
        # The following inputs are common to every inner-window variant.  Each
        # diagnostics dictionary receives references to the same objects rather
        # than four physical copies.  The stock-return panel is restricted to
        # names that appear in at least one *pre-execution* candidate Core target.
        # This deliberately includes names whose next-close execution price is
        # unavailable: target_book zeros those names for the tradable raw book,
        # while daily_returns_from_targets uses the original target for the
        # target-vol proxy.  Preserve the source float32 returns (including NaNs)
        # so an independent audit can replay both paths exactly.
        targeted = set()
        for artifact in core_audit_cache.values():
            for target in artifact["core_targets"].values():
                targeted.update(pd.Index(target.index).tolist())
        audit_columns = d.ret.columns[d.ret.columns.isin(targeted)]
        next_close = d.close.shift(-1).reindex(index=me, columns=d.close.columns)
        shared_audit = {
            "core_signal_scores": {"m": zm, "i": zi, "h": zh52},
            "core_eligible": d.univ.reindex(
                index=me, columns=d.close.columns
            ).fillna(False).astype(bool),
            "core_column_order": pd.Index(d.close.columns, copy=True),
            "core_next_close_valid": (
                next_close.notna() & np.isfinite(next_close) & next_close.gt(0.0)
            ),
            "core_stock_daily_returns": d.ret.loc[:, audit_columns].copy(),
            "core_trading_calendar": pd.DatetimeIndex(d.ret.index, copy=True),
            "core_market_daily": d.ff["mktrf"].reindex(d.close.index).fillna(0.0).copy(),
        }
        for diagnostic in diagnostic_payloads:
            diagnostic.update(shared_audit)
    return results


def build_legs(books=False):
    """Default equal-weight, ranks 1001--3000, 60% signal-cap five-leg build."""
    return build_leg_variants([("equal", 1000)], books=books)[("equal", 1000)]


def fixed_weights(index, weights):
    return pd.DataFrame({key: float(value) for key, value in weights.items()}, index=index)


def erc_weights(cov):
    """等风险贡献（真·风险平价）：Spinu 对数障碍公式 min 0.5·w'Σw − (1/n)Σlog w_i，
    梯度 Σw − (1/n)/w 良态；解归一化后 RC_i=w_i(Σw)_i 相等。long-only。"""
    n = cov.shape[0]
    iv = 1.0 / np.sqrt(np.diag(cov)); x0 = iv / iv.sum() * n   # 量级~1，log 障碍良态

    def obj(w):
        return 0.5 * float(w @ cov @ w) - np.log(w).sum() / n

    def grad(w):
        return cov @ w - 1.0 / (n * w)

    res = minimize(obj, x0, jac=grad, method="L-BFGS-B",
                   bounds=[(1e-6, None)] * n, options={"maxiter": 1000, "ftol": 1e-15, "gtol": 1e-12})
    w = np.clip(res.x, 1e-6, None)
    return w / w.sum()


def mv_weights(mu, cov):
    """max-Sharpe 切线组合（long-only）：w ∝ Σ⁻¹μ，截负归一。"""
    try:
        raw = np.linalg.solve(cov, mu)
    except np.linalg.LinAlgError:
        raw = np.linalg.pinv(cov) @ mu
    w = np.clip(raw, 0.0, None)
    return w / w.sum() if w.sum() > 0 else np.ones(len(mu)) / len(mu)


def rolling_alloc(legs, method, warmup=60, reest=6, vol_win=36, cov_win=60):
    """滚动 OOS 配比：t 月权重只用 <t 数据；每 reest 月重估，期间持有。热身期 NaN。"""
    idx = legs.index
    W = pd.DataFrame(np.nan, index=idx, columns=legs.columns)
    cur = None
    for k in range(len(idx)):
        if k < warmup:
            continue
        if cur is None or (k - warmup) % reest == 0:
            # Rows are calendar-realised sleeve P&L. Row k-1 is complete at the
            # decision close for row k, including the previous sleeve's deferred
            # boundary carry, so it is observable and belongs in the history.
            hist = legs.iloc[:k]
            if method == "iv":
                sd = hist.tail(vol_win).std()
                inv = 1.0 / sd.replace(0.0, np.nan)
                cur = (inv / inv.sum()).fillna(0.0).values
            elif method in ("erc", "mv"):
                h = hist.tail(cov_win).dropna()
                if len(h) < 24:                    # 样本不足→等权回退（防 LedoitWolf 空样本崩溃）
                    cur = np.ones(len(legs.columns)) / len(legs.columns)
                else:
                    cov = LedoitWolf().fit(h.values).covariance_
                    if method == "erc":
                        cur = erc_weights(cov)
                    else:
                        cur = mv_weights(h.mean().values, cov)
        if cur is not None:
            W.iloc[k] = cur
    return W


def make_xy(legs):
    """特征全 trailing（≤t）；目标 Y.loc[t]=leg.loc[t+1]（下月收益）。"""
    X = pd.DataFrame(index=legs.index)
    for c in legs.columns:
        s = legs[c]
        X[f"{c}_m3"] = s.rolling(3).mean()
        X[f"{c}_m6"] = s.rolling(6).mean()
        X[f"{c}_m12"] = s.rolling(12).mean()
        X[f"{c}_vol"] = s.rolling(12).std()
    Y = legs.shift(-1)
    return X, Y


def rolling_ml(legs, kind, warmup=60, reest=6):
    """扩展窗 ML 配比：训练目标月严格 ≤k-1（不含当月 legs[k]）；预测用 X.iloc[k-1]。"""
    X, Y = make_xy(legs)
    lag = 1
    Y = legs.shift(-lag)
    idx = legs.index
    W = pd.DataFrame(np.nan, index=idx, columns=legs.columns)
    model = None
    for k in range(len(idx)):
        if k < warmup:
            continue
        if model is None or (k - warmup) % reest == 0:
            # Known outcomes end before the active opening session.
            mask = Y.index <= idx[k - 2 * lag]
            Xtr = X.loc[mask].dropna()
            Ytr = Y.loc[Xtr.index].dropna()
            common = Xtr.index.intersection(Ytr.index)
            if len(common) >= 36:
                if kind == "rf":
                    model = RandomForestRegressor(n_estimators=120, max_depth=3,
                                                  min_samples_leaf=8, random_state=3, n_jobs=1)
                else:
                    model = DecisionTreeRegressor(max_depth=3, min_samples_leaf=12, random_state=3)
                model.fit(Xtr.loc[common].values, Ytr.loc[common].values)
        if model is not None:
            xk = X.iloc[k - lag].values
            if np.isfinite(xk).all():
                pred = model.predict(xk.reshape(1, -1))[0]
                pos = np.clip(pred, 0.0, None)
                W.iloc[k] = pos / pos.sum() if pos.sum() > 0 else np.ones(len(legs.columns)) / len(legs.columns)
    return W


def apply_w(legs, W):
    return (legs * W).sum(axis=1).where(W.notna().all(axis=1))


def main():
    print("[1/4] 构造 5 腿（同 exp_weight_opt 口径）...", flush=True)
    legs_all, cand, books = build_legs(books=True)
    legs_all.to_csv(R / "combo_legs.csv")
    # 分析期＝2010+（ipca 腿 2010 起才有数据；与已采纳基线评估窗 191 月一致，
    # 避免早期月 ipca 全 NaN 致 LedoitWolf 空样本崩溃）
    legs_all = legs_all.loc["2010-01-01":]
    cand = cand.loc["2010-01-01":]
    legs = legs_all[LEGS].dropna()                          # 配比只用 5 腿；wq40M 仅供基线
    print(f"    腿月数 {len(legs)}，{legs.index.min().date()} → {legs.index.max().date()}", flush=True)
    # 已采纳新基线（旗舰 WQ40 为 M 月频，与 exp_weight_opt 完全一致）——含频率差，作总效应参照
    prior = {"core": 0.448, "small": 0.192, "wq40M": 0.16, "ipca": 0.2}
    base = apply_books(books, fixed_weights(legs.index, prior))
    # P1-2 修复：配比腿含 wq40Q/neissQ（Q频），已采纳基线用 wq40M（M频）→"OOS>基线"混入频率选择效应。
    # 增设【同腿等权基线】（与配比法用完全相同的 Q 腿），CI_vs同腿等权 隔离纯配比法效应（无频率混淆）；
    # CI_vs已采纳基线 保留作总效应（含频率差）参照。两者并报，结论以同腿对比为准。
    base_sameleg = apply_books(books, fixed_weights(legs.index, dict.fromkeys(LEGS, 1 / len(LEGS))))

    print("[2/4] in-sample 锚点 ...", flush=True)
    series = {}
    series["equal"] = apply_books(books, fixed_weights(legs.index, dict.fromkeys(LEGS, 1 / len(LEGS))))
    sd_full = legs.std()
    iv_full = (1.0 / sd_full) / (1.0 / sd_full).sum()
    series["iv_full(IS锚点)"] = apply_books(books, fixed_weights(legs.index, iv_full))
    grid = pd.read_csv(R / "exp_weight_grid.csv")
    b = grid.iloc[0]
    series["grid(IS锚点)"] = apply_books(books, fixed_weights(legs.index, b[LEGS]))

    print("[3/4] 滚动 OOS 配比 ...", flush=True)
    oos = {}
    oos["iv_roll"] = apply_books(books, rolling_alloc(legs, "iv"))
    oos["erc_roll"] = apply_books(books, rolling_alloc(legs, "erc"))
    oos["mv_roll"] = apply_books(books, rolling_alloc(legs, "mv"))
    oos["rf_roll"] = apply_books(books, rolling_ml(legs, "rf"))
    oos["tree_roll(AP代理)"] = apply_books(books, rolling_ml(legs, "tree"))
    series.update(oos)

    # 共同窗：所有 OOS 方法都有效的月份（公平对比）
    common = oos["iv_roll"].dropna().index
    for s in oos.values():
        common = common.intersection(s.dropna().index)
    print(f"    OOS 共同窗 {len(common)} 月：{common.min().date()} → {common.max().date()}", flush=True)

    print("[4/4] 评价 + CI ...", flush=True)
    rows = []
    for nm, s in series.items():
        ss = pd.Series(s)
        lo, med, hi = boot_diff(ss, base_sameleg)      # 同腿等权：纯配比法效应（无频率混淆）
        lo2, med2, hi2 = boot_diff(ss, base)           # 已采纳基线：总效应（含Q/M频率差）
        rows.append(dict(方法=nm, 全样本=sh(ss), 近年=sh(ss.loc["2021-01-01":]),
                         弱段=sh(ss.loc["2016-01-01":"2020-12-31"]),
                         共同窗=sh(ss.loc[common]),
                         CI同腿_lo=lo, CI同腿_hi=hi,
                         CI采纳_lo=lo2, CI采纳_hi=hi2,
                         月数=int(ss.dropna().shape[0])))
    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / "exp_combo_methods.csv", index=False)
    print(tbl.round(4).to_string(index=False), flush=True)
    print("    注：CI同腿=vs同腿等权（纯配比效应，无频率混淆，采纳判据以此为准）；"
          "CI采纳=vs已采纳基线（含Q/M频率差，总效应参照）", flush=True)

    # 逐一移除（固定 grid 锚点上做，量各腿边际；OOS 采纳另判）
    print("    逐一移除（grid 锚点）:", flush=True)
    loo = []
    gseries = series["grid(IS锚点)"]
    for c in LEGS:
        others = [x for x in LEGS if x != c]
        w = b[others] / b[others].sum()
        s = apply_books(books, fixed_weights(legs.index, w))
        loo.append(dict(移除=c, 全样本=sh(s), Δvs含该腿=sh(s) - sh(gseries)))
    pd.DataFrame(loo).to_csv(R / "exp_combo_loo.csv", index=False)
    print(pd.DataFrame(loo).round(4).to_string(index=False), flush=True)

    # 夜任务1：近年强势/稳健新腿并入基线增量（w=10%/20%，其余腿按基线比例缩放）
    # P2-1 修复：列名"单独全样本"误导——+w% 行实为【组合】序列且窗为 2010+。改"全样本2010+"＋"类型"列。
    print("    新腿并入基线增量:", flush=True)
    add_rows = []
    for c in cand.columns:
        cs = cand[c]
        add_rows.append(dict(新腿=c, 类型="单独腿", 全样本2010=sh(cs), 近年=sh(cs.loc["2021-01-01":]),
                             弱段=sh(cs.loc["2016-01-01":"2020-12-31"]),
                             与基线相关=float(cs.corr(base))))
        for w in [0.10, 0.20]:
            alloc = {key: val * (1 - w) for key, val in prior.items()}
            alloc[c] = w
            idx = base.dropna().index.intersection(cs.dropna().index)
            s = apply_books(books, fixed_weights(idx, alloc))
            lo, med, hi = boot_diff(s, base)
            add_rows.append(dict(新腿=f"{c}+{int(w*100)}%", 类型="组合", 全样本2010=sh(s),
                                 近年=sh(s.loc["2021-01-01":]), 弱段=sh(s.loc["2016-01-01":"2020-12-31"]),
                                 与基线相关=np.nan, CI_lo=lo, CI_hi=hi))
    add = pd.DataFrame(add_rows)
    add.to_csv(R / "exp_combo_addleg.csv", index=False)
    print(add.round(4).to_string(index=False), flush=True)
    print("已存 results/exp_combo_methods.csv / exp_combo_loo.csv / exp_combo_addleg.csv / combo_legs.csv", flush=True)


if __name__ == "__main__":
    main()
