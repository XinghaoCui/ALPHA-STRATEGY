"""只统计已生成的月账本。V0 为 PB 总资本净收益，V10 为 90% V0 加 10% 市场。

ls_net 已扣交易费，换手为净额成交名义之和的一半。账本流量和换手均为
账户月均值，V10 按 90% 折算。风险乘数、预测波动和信号权重为核心腿原值。
所有收益及差值用小数，夏普仅对实现月净收益减同期 rf 计算。
"""
from __future__ import annotations

from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd


BASE = "mih_12_15"
MODES = ("fixed", "adaptive", "stress", "core")
FULL = pd.period_range("2015-02", "2025-11", freq="M").astype(str)
CORE = pd.period_range("2005-01", "2025-11", freq="M").astype(str)
FLOWS = (
    "turnover", "trade_cost", "borrow_fee", "financing_cost", "cash_interest",
    "proceeds_interest", "short_margin_interest", "futures_margin_interest",
    "violation_spread_cost", "unborrowable_cost", "futures_basis_roll_cost",
    "ls_net", "long_notional", "short_notional", "futures_notional",
)
FIELDS = ("v0", "v10", "rf", "mkt", *FLOWS, "margin_violation", "core_weight",
          "lev", "sigma", "beta", "cap_hit", "wm", "wi", "wh")


def _validate(monthly):
    keys = ["mode", "spec", "month"]
    cols = [*keys, "formation_date", *FIELDS]
    if not monthly.columns.is_unique or not set(cols).issubset(monthly.columns):
        raise ValueError(f"Duplicate columns or missing {set(cols) - set(monthly.columns)}")
    x = monthly.loc[:, cols]
    if x[keys].isna().any().any() or x.duplicated(keys).any() or set(x["mode"]) != set(MODES):
        raise ValueError("Invalid or duplicate mode/spec/month keys")
    if x.formation_date.isna().any() or not (
        (x.formation_date.dt.to_period("M") + 1).astype(str) == x.month
    ).all():
        raise ValueError("Realization month must immediately follow formation month")
    for col in FIELDS:
        if not np.isfinite(x[col].to_numpy(float, na_value=np.nan)).all():
            raise ValueError(f"Nonfinite monthly {col}")
    for flag in ("cap_hit", "margin_violation"):
        if not x[flag].isin([0, 1]).all():
            raise ValueError(f"Invalid {flag}")
    common = x[["month", "formation_date", "rf", "mkt"]].drop_duplicates()
    if common.month.duplicated().any():
        raise ValueError("Formation dates, rf or mkt differ across paths")
    if (x[["v0", "v10", "rf", "mkt"]] <= -1).any().any():
        raise ValueError("Nonpositive monthly gross return")
    core = x["mode"].eq("core")
    expected = np.where(core, x.v0, .9 * x.v0 + .1 * x.mkt)
    if not np.allclose(x.v10, expected, rtol=0, atol=1e-12):
        raise ValueError("V10 does not match the registered blend")
    specs = set(x.loc[core, "spec"])
    if len(specs) != 132 or BASE not in specs or "cash" in specs:
        raise ValueError("Invalid core spec set")
    for mode, part in x.groupby("mode", sort=False, observed=True):
        names = specs | {"cash"} if mode in ("fixed", "stress") else specs
        months = CORE if mode == "core" else FULL
        if (set(part.spec) != names or not part.month.isin(months).all()
                or len(part) != len(names) * len(months)):
            raise ValueError(f"Incomplete or unexpected spec/month grid for {mode}")
    return x


def _sharpe(e):
    sd = e.std(axis=-1, ddof=1)
    if (np.ptp(e, axis=-1) == 0).any() or not (sd > 0).all():
        raise ValueError("Undefined Sharpe for constant monthly excess returns")
    return np.sqrt(12.) * e.mean(axis=-1) / sd


def _cagr(r):
    return np.expm1(12 * np.log1p(r).mean(axis=-1))


def _mdd(r):
    nav = np.cumprod(1 + r, axis=1)
    peak = np.maximum(1., np.maximum.accumulate(nav, axis=1))
    return (nav / peak - 1).min(axis=1)


def _summary(mode, names, portfolio, period, data, window):
    """矩阵每行为一个规格。滚动窗口限于本段，严格高于同组基准才记胜。"""
    r = data[portfolio.lower()][:, window]
    rf, mkt = data["rf"][0, window], data["mkt"][0, window]
    e, active = r - rf, r - mkt
    market = mkt - rf
    centered = market - market.mean()
    if np.ptp(market) == 0:
        raise ValueError(f"Undefined market beta in {period}")
    cagr = _cagr(r)
    tail = r <= np.quantile(r, .05, axis=1, keepdims=True)
    scale = .9 if portfolio == "V10" else 1.
    avg = {k: v[:, window].mean(axis=1) for k, v in data.items()}
    rolling = _sharpe(np.lib.stride_tricks.sliding_window_view(e, 36, axis=1))
    te = np.sqrt(12.) * active.std(axis=1, ddof=1)
    # 连续单月跑输市场的最长月数，平局结束连续期。
    t = np.arange(1, r.shape[1] + 1)
    last = np.maximum.accumulate(np.where(active >= 0, t, 0), axis=1)
    return pd.DataFrame(dict(
        mode=mode, spec=names, portfolio=portfolio, period=period, n=r.shape[1],
        sharpe=_sharpe(e), cagr=cagr, vol=np.sqrt(12.) * r.std(axis=1, ddof=1),
        mdd=_mdd(r), cvar05=r.mean(axis=1, where=tail), excess_ann=12 * e.mean(axis=1),
        geo_rf=cagr - _cagr(rf), geo_market=cagr - _cagr(mkt),
        beta=((e - e.mean(axis=1, keepdims=True)) @ centered) / (centered @ centered),
        **{k: scale * avg[k] for k in FLOWS},
        market_weight=1 - scale, market_contribution=(1 - scale) * mkt.mean(),
        margin_violations=data["margin_violation"][:, window].sum(axis=1).astype(int),
        mean_lev=avg["lev"], mean_sigma=avg["sigma"], mean_hedge_beta=avg["beta"],
        cap_hits=data["cap_hit"][:, window].sum(axis=1).astype(int),
        core_weight=scale * avg["core_weight"], pb_core_weight=avg["core_weight"],
        wm=avg["wm"], wi=avg["wi"], wh=avg["wh"],
        roll36_sharpe_win=(rolling > rolling[names.get_loc(BASE)]).mean(axis=1),
        ir=np.divide(12 * active.mean(axis=1), te, out=np.full(len(r), np.nan), where=te > 0),
        te=te, longest_under=(t - last).max(axis=1),
    ))


def _counts(n):
    """先按生成顺序拼接圆块并截断，再把每次抽样压成各实现月出现次数。"""
    starts = np.random.default_rng(20261214).integers(0, n, size=(5000, ceil(n / 12)))
    draws = ((starts[:, :, None] + np.arange(12)) % n).reshape(5000, -1)[:, :n]
    bins = draws + n * np.arange(5000)[:, None]
    return np.bincount(bins.ravel(), minlength=5000 * n).reshape(5000, n).astype(float)


def _holm(p):
    # 仅为 Holm 递推排序 p 值，输出恢复输入顺序。
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def _pairs(mode, names, portfolio, r, rf, counts):
    """同一组所有规格共享抽样月份。仅在 full 窗计算相对基准的配对差。"""
    ref = names.get_loc(BASE)
    keep = names != BASE
    n = r.shape[1]
    e = r - rf
    s, c = _sharpe(e), _cagr(r)
    ds, dc = s[keep] - s[ref], c[keep] - c[ref]
    # 先中心化以减小二阶矩相减的误差。每批同时计算全部规格，含基准。
    center = e.mean(axis=1)
    x = e - center[:, None]
    moments = np.ascontiguousarray(np.vstack((x, x*x, np.log1p(r))).T)
    boot_s = np.empty((len(counts), len(ds)))
    boot_c = np.empty_like(boot_s)
    for start in range(0, len(counts), 1000):
        batch = slice(start, start + 1000)
        sx, ss, logs = np.split(counts[batch] @ moments, 3, axis=1)
        var = (ss - sx*sx / n) / (n - 1)
        if not (var > 0).all():
            raise ValueError(f"Undefined bootstrap Sharpe in {mode}/{portfolio}")
        bs = np.sqrt(12.) * (center + sx / n) / np.sqrt(var)
        bc = np.expm1(logs * (12. / n))
        boot_s[batch] = bs[:, keep] - bs[:, [ref]]
        boot_c[batch] = bc[:, keep] - bc[:, [ref]]
    sl, sh = np.quantile(boot_s, [.025, .975], axis=0)
    cl, ch = np.quantile(boot_c, [.025, .975], axis=0)
    # Unchanged months alone can give an exact zero delta on resampling.
    # Include ties to 1e-12 on the Sharpe scale, also used for zero deltas.
    p = (1 + (np.abs(boot_s - ds) >= np.abs(ds)-1e-12).sum(axis=0)) / (len(counts) + 1)
    p[np.abs(ds) < 1e-12] = 1.
    holm = _holm(p) if (mode, portfolio) == ("fixed", "V10") else np.nan
    return pd.DataFrame(dict(
        mode=mode, spec=names[keep], portfolio=portfolio, period="full",
        ds=ds, ds_lo=sl, ds_hi=sh, dc=dc, dc_lo=cl, dc_hi=ch, p=p, holm=holm,
    ))


def _yearly(mode, names, portfolio, data, months):
    """自然实现年内按实际覆盖月复利，首尾不足一年不外推。core 包括 2015-01。"""
    years = pd.PeriodIndex(months, freq="M").year
    ref = names.get_loc(BASE)
    for year in years.unique():
        mask = years == year
        r = data[portfolio.lower()][:, mask]
        rf, mkt = data["rf"][0, mask], data["mkt"][0, mask]
        net = (1 + r).prod(axis=1) - 1
        cash, market = (1 + rf).prod() - 1, (1 + mkt).prod() - 1
        yield pd.DataFrame(dict(
            mode=mode, spec=names, portfolio=portfolio, year=year, n=r.shape[1],
            net=net, rf=cash, mkt=market, base=net[ref], delta_base=net - net[ref],
            excess_rf=net - cash, active_market=net - market,
            active_sum_vs_base=(r - r[ref]).sum(axis=1),
            sharpe=_sharpe(r - rf), vol=np.sqrt(12.) * r.std(axis=1, ddof=1), mdd=_mdd(r),
        ))


def evaluate(monthly: pd.DataFrame, out: Path):
    """读取调用方提供的完整月表，按输入规格顺序写三张统计表。"""
    frame = _validate(monthly)
    counts = _counts(len(FULL))
    summary, pairs, yearly = [], [], []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for mode in MODES:
            part = frame.loc[frame["mode"] == mode]
            names = pd.Index(part.spec.unique())
            months = CORE if mode == "core" else FULL
            grid = pd.MultiIndex.from_product([names, months], names=["spec", "month"])
            aligned = part.set_index(["spec", "month"]).reindex(grid)
            data = {k: aligned[k].to_numpy(float).reshape(len(names), len(months)) for k in FIELDS}
            first = months.get_loc("2015-02")
            windows = {"full": slice(first, None), "early": slice(first, first + 60),
                       "late": slice(first + 60, None)}
            if mode == "core":
                windows.update(validation=slice(60, 120), train=slice(0, 60))
            for portfolio in (("V0",) if mode == "core" else ("V0", "V10")):
                for period, window in windows.items():
                    summary.append(_summary(mode, names, portfolio, period, data, window))
                pairs.append(_pairs(mode, names, portfolio, data[portfolio.lower()][:, first:],
                                    data["rf"][0, first:], counts))
                yearly.extend(_yearly(mode, names, portfolio, data, months))

    tables = {"summary": pd.concat(summary, ignore_index=True),
              "pairs": pd.concat(pairs, ignore_index=True),
              "yearly": pd.concat(yearly, ignore_index=True)}
    for name, table in tables.items():
        for col in table.select_dtypes(include="number"):
            values = table[col]
            if col == "holm":
                values = values[table["mode"].eq("fixed") & table.portfolio.eq("V10")]
            elif col == "ir":
                values = values[table.te > 0]
            if not np.isfinite(values.to_numpy()).all():
                raise ValueError(f"Nonfinite output in {name}.{col}")
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
