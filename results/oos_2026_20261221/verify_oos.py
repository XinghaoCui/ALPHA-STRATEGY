"""Independent saved-output recomputation for the 2026 OOS sensitivity replay.

This script deliberately does not import oos_r1 or the portfolio constructor.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "output/oos_2026_20261221"
OOS = ROOT / "AlphaLAB_US_OOS"
REL = HERE / "release"
REL.mkdir(exist_ok=True)
MONTHS = pd.period_range("2026-01", "2026-09", freq="M")
FF6 = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False, default=lambda x: x.item()), encoding="utf-8")


def markdown(frame, digits=4):
    frame = frame.copy()
    for col in frame.columns:
        if pd.api.types.is_float_dtype(frame[col]):
            frame[col] = frame[col].map(lambda x: "" if pd.isna(x) else f"{x:.{digits}f}")
    return "| " + " | ".join(map(str, frame.columns)) + " |\n|" + "|".join(["---"]*len(frame.columns)) + "|\n" + "\n".join(
        "| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False, name=None))


def cagr(r):
    r = np.asarray(r, dtype=float)
    return float(np.prod(1+r)**(12/len(r))-1)


def mdd(r):
    wealth = np.r_[1., np.cumprod(1+np.asarray(r, dtype=float))]
    return float(np.min(wealth/np.maximum.accumulate(wealth)-1))


def metric_row(r, rf, mkt, **keys):
    r, rf, mkt = (np.asarray(x, dtype=float) for x in (r, rf, mkt))
    n = len(r)
    excess, active = r-rf, r-mkt
    sd = np.std(excess, ddof=1) if n > 1 else np.nan
    te = np.std(active, ddof=1) if n > 1 else np.nan
    market_excess = mkt-rf
    beta = np.cov(excess, market_excess, ddof=1)[0, 1]/np.var(market_excess, ddof=1) if n > 1 and np.var(market_excess, ddof=1) > 0 else np.nan
    return dict(**keys, n=n, total_return=float(np.prod(1+r)-1), cagr=cagr(r),
                ann_vol=float(np.std(r, ddof=1)*np.sqrt(12)) if n > 1 else np.nan,
                excess_vol=float(sd*np.sqrt(12)) if n > 1 else np.nan,
                sharpe=float(np.sqrt(12)*np.mean(excess)/sd) if n > 1 and sd > 0 else np.nan,
                mdd=mdd(r), rf_cagr=cagr(rf), market_cagr=cagr(mkt),
                geo_excess=cagr(r)-cagr(rf), market_relative=cagr(r)-cagr(mkt),
                excess_ann=float(12*np.mean(excess)),
                ir=float(np.sqrt(12)*np.mean(active)/te) if n > 1 and te > 0 else np.nan,
                te=float(te*np.sqrt(12)) if n > 1 else np.nan, beta=beta)


def make_summary(monthly):
    rows = []
    samples = [("development_history", monthly.month.isin(pd.period_range("2015-02", "2025-11", freq="M").astype(str))),
               ("bridge_2025_12", monthly.month.eq("2025-12")),
               ("official_2026_01", monthly.month.eq("2026-01")),
               ("provisional_oos_2026_01_09", monthly.month.isin(MONTHS.astype(str))),
               ("provisional_only_2026_02_09", monthly.month.between("2026-02", "2026-09"))]
    for sample, mask in samples:
        for mode in ["fixed", "stress"]:
            base = monthly.loc[mask & monthly["mode"].eq(mode)].sort_values("month")
            if base.empty:
                continue
            rf, mkt = base.rf.to_numpy(), base.mkt.to_numpy()
            for name, r in [("V0", base.v0.to_numpy()), ("V10", base.v10.to_numpy()),
                            ("RF", rf), ("Market", mkt), ("Passive10", .9*rf+.1*mkt)]:
                row = metric_row(r, rf, mkt, sample=sample, mode=mode, portfolio=name,
                                 start=base.month.iloc[0], end=base.month.iloc[-1])
                if name in ("V0", "V10"):
                    scale = .9 if name == "V10" else 1.
                    row.update(turnover=float(base.turnover.mean()*scale),
                               trade_cost=float(base.trade_cost.mean()*scale),
                               borrow_fee=float(base.borrow_fee.mean()*scale),
                               margin_violations=int(base.margin_violation.sum()))
                rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(REL / "summary.csv", index=False)
    return result


def make_wealth(monthly):
    x = monthly.loc[monthly["mode"].eq("fixed") & monthly.month.isin(MONTHS.astype(str))].sort_values("month")
    wealth = pd.DataFrame({"month": ["start", *x.month]})
    for name, r in [("V0", x.v0), ("V10", x.v10), ("RF", x.rf), ("Market", x.mkt),
                    ("Passive10", .9*x.rf+.1*x.mkt)]:
        wealth[name] = np.r_[1., (1+np.asarray(r)).cumprod()]
    wealth.to_csv(REL / "wealth.csv", index=False)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for name in ["V10", "V0", "Market", "Passive10", "RF"]:
        ax.plot(range(len(wealth)), wealth[name], marker="o", label=name)
    ax.set_xticks(range(len(wealth)), wealth.month, rotation=45, ha="right")
    ax.set_ylabel("Wealth per $1")
    ax.set_title("2026 OOS provisional-link sensitivity replay (10 bp)")
    ax.grid(alpha=.25)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(REL / "wealth.png", dpi=180)
    plt.close(fig)
    return wealth


def ff_monthly():
    daily = pd.read_parquet(OOS / "CRSP/ff_fivefactors.parquet")
    np.testing.assert_allclose(daily.mkt, daily.mktrf+daily.rf, atol=1e-12, rtol=0)
    daily["month"] = pd.to_datetime(daily.date).dt.to_period("M").astype(str)
    return daily.groupby("month")[FF6+["rf", "mkt"]].apply(lambda x: (1+x).prod()-1)


def regress(y, factors, model_name, portfolio, mode):
    y = np.asarray(y, dtype=float)
    x = np.asarray(factors, dtype=float)
    names = ["alpha"] + [f"F{i+1}" for i in range(x.shape[1])] if model_name == "IPCA6" else ["alpha"]+FF6
    design = sm.add_constant(x, has_constant="add")
    rank = np.linalg.matrix_rank(design)
    rows = []
    for lag in [3, 4, 5]:
        fit = sm.OLS(y, design).fit(cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": True})
        for j, term in enumerate(names):
            est, se = fit.params[j], fit.bse[j]
            if term == "alpha":
                est, se = est*12, se*12
            t = est/se if se > 0 else np.nan
            rows.append(dict(model=model_name, portfolio=portfolio, mode=mode, lag=lag, term=term,
                             estimate=est, se=se, t=t, p=2*norm.sf(abs(t)) if np.isfinite(t) else np.nan,
                             lo=est-1.96*se, hi=est+1.96*se, n=len(y), df_resid=len(y)-design.shape[1],
                             design_rank=rank, annualized_alpha=(term == "alpha")))
    return rows


def stock_forward_returns():
    """Independently reproduce the R1 valid-entry, pre-first-event return label."""
    with np.load(OUT / "tape_oos.npz", allow_pickle=False) as tape:
        days = pd.DatetimeIndex(tape["days"])
        ids = pd.Index(tape["ids"], name="permno")
        valid, events = tape["valid"], tape["events"]
    daily = pd.read_parquet(OOS / "CRSP/crsp_clean_daily.parquet", columns=["permno", "date", "tot_ret"])
    daily["date"] = pd.to_datetime(daily.date)
    panel = daily.pivot(index="date", columns="permno", values="tot_ret").reindex(index=days, columns=ids)
    values = panel.to_numpy()
    calendar = pd.read_csv(OOS / "oos_calendar.csv", parse_dates=["holding_month", "signal_date", "first_trade", "last_trade"])
    result = {}
    for i, row in calendar.iterrows():
        start = days.get_loc(row.first_trade)
        stop = days.get_loc(calendar.iloc[i+1].first_trade if i+1 < len(calendar) else row.last_trade)
        r = values[start+1:stop+1]
        ev = events[start+1:stop+1]
        hit = np.maximum.accumulate(ev, axis=0)
        before = np.vstack([np.ones(len(ids), dtype=bool), ~hit[:-1]])
        observed = before & np.isfinite(r)
        use = valid[start] & observed.any(axis=0)
        y = np.prod(1+np.where(observed, r, 0.), axis=0)-1
        y[~use] = np.nan
        result[row.signal_date] = pd.Series(y, index=ids, name="ret")
    return result


def make_pricing(monthly):
    factors = ff_monthly()
    fixed = monthly.loc[monthly.month.isin(MONTHS.astype(str))].copy()
    for mode in ["fixed", "stress"]:
        x = fixed.loc[fixed["mode"].eq(mode)].sort_values("month").set_index("month")
        common = factors.loc[x.index]
        np.testing.assert_allclose(common.rf, x.rf, atol=1e-12, rtol=0)
        np.testing.assert_allclose(common.mkt, x.mkt, atol=1e-12, rtol=0)
        rows = []
        for portfolio in ["V0", "V10"]:
            rows += regress(x[portfolio.lower()].to_numpy()-x.rf.to_numpy(), common[FF6].to_numpy(), "FF6", portfolio, mode)
        rows += regress(x.v10.to_numpy()-x.v0.to_numpy(), common[FF6].to_numpy(), "FF6", "V10-V0", mode)
        if mode == "fixed":
            ff_rows = rows
        else:
            ff_rows += rows
    pd.DataFrame(ff_rows).to_csv(REL / "ff6.csv", index=False)

    z = pd.read_parquet(OUT / "ipca_z_oos.parquet")
    z["t"] = pd.to_datetime(z.t)
    names = [c for c in z.columns if c not in ["t", "permno", "ret"]]
    restore = np.load(OUT / "model_restore.npz", allow_pickle=False)
    gamma = restore["gamma"]
    forward = stock_forward_returns()
    realized = []
    for t, g in z.groupby("t"):
        if t not in forward:
            continue
        y = forward[t].reindex(g.permno).to_numpy()
        x = g[names].to_numpy(float) @ gamma
        ok = np.isfinite(y)
        f, _, rank, _ = np.linalg.lstsq(x[ok], y[ok], rcond=None)
        if rank < 6 or ok.sum() < 50:
            raise ValueError(f"IPCA realized factor rank {t}")
        realized.append(dict(month=str(t.to_period("M")+1), n=int(ok.sum()), **{f"F{i+1}": f[i] for i in range(6)}))
    realized = pd.DataFrame(realized).set_index("month").loc[MONTHS.astype(str)]
    realized.to_csv(REL / "ipca_factors_monthly.csv")
    x = fixed.loc[fixed["mode"].eq("fixed")].sort_values("month").set_index("month")
    ipca_rows = []
    for portfolio in ["V0", "V10"]:
        ipca_rows += regress(x[portfolio.lower()].to_numpy(), realized[[f"F{i}" for i in range(1, 7)]].to_numpy(), "IPCA6", portfolio, "fixed")
    pd.DataFrame(ipca_rows).to_csv(REL / "ipca_pricing.csv", index=False)
    return pd.DataFrame(ff_rows), pd.DataFrame(ipca_rows)


def paired_bootstrap(monthly):
    x = monthly.loc[monthly["mode"].eq("fixed") & monthly.month.isin(MONTHS.astype(str))].sort_values("month")
    arrays = {"V10-V0": (x.v10.to_numpy(), x.v0.to_numpy()),
              "V10-Passive10": (x.v10.to_numpy(), .9*x.rf.to_numpy()+.1*x.mkt.to_numpy())}
    rng = np.random.default_rng(20261221)
    rows = []
    n = len(x)
    for contrast, (a, b) in arrays.items():
        point_sharpe = np.sqrt(12)*np.mean(a-x.rf)/np.std(a-x.rf, ddof=1)-np.sqrt(12)*np.mean(b-x.rf)/np.std(b-x.rf, ddof=1)
        point_cagr = cagr(a)-cagr(b)
        for block in [3]:
            starts = rng.integers(n, size=(20000, (n+block-1)//block, 1))
            ix = (starts+np.arange(block)).reshape(20000, -1)[:, :n] % n
            for metric, point in [("sharpe", point_sharpe), ("cagr", point_cagr)]:
                draws = []
                for sample in ix:
                    aa, bb, rr = a[sample], b[sample], x.rf.to_numpy()[sample]
                    if metric == "sharpe":
                        ea, eb = aa-rr, bb-rr
                        draws.append(np.sqrt(12)*np.mean(ea)/np.std(ea, ddof=1)-np.sqrt(12)*np.mean(eb)/np.std(eb, ddof=1))
                    else:
                        draws.append(cagr(aa)-cagr(bb))
                draws = np.asarray(draws, dtype=float)
                valid_draws = draws[np.isfinite(draws)]
                lo, hi = np.quantile(valid_draws, [.025, .975])
                rows.append(dict(contrast=contrast, metric=metric, block=block, point=point, lo=lo, hi=hi,
                                 requested_draws=len(draws), draws=len(valid_draws),
                                 degenerate_discarded=len(draws)-len(valid_draws),
                                 note="9个月描述性循环区块重抽，非确认性检验"))
    result = pd.DataFrame(rows)
    result.to_csv(REL / "paired.csv", index=False)
    return result


def make_mechanism(monthly):
    legs = pd.read_csv(OUT / "legs.csv")
    legs = legs.rename(columns={legs.columns[0]: "formation_date"})
    legs["formation_date"] = pd.to_datetime(legs.formation_date)
    legs["month"] = (legs.formation_date.dt.to_period("M")+1).astype(str)
    x = monthly.loc[monthly["mode"].eq("fixed") & monthly.month.isin(MONTHS.astype(str))].copy()
    weights = x.set_index("month")[["core_weight", "weight_ibes", "weight_neissQ", "weight_ipca"]]
    panel = legs.set_index("month").loc[MONTHS.astype(str), ["ih", "ibes", "neissQ", "ipca"]]
    panel.columns = weights.columns
    rows = []
    for leg in weights:
        pnl = panel[leg].to_numpy()
        rows.append(dict(leg=leg, average_budget=weights[leg].mean(),
                         pnl_sharpe=np.sqrt(12)*np.mean(pnl)/np.std(pnl, ddof=1) if np.std(pnl, ddof=1) > 0 else np.nan,
                         annual_arith_pnl=12*np.mean(pnl), weighted_annual_contribution=12*np.mean(weights[leg].to_numpy()*pnl),
                         correlation_with_V0=np.corrcoef(pnl, x.sort_values("month").v0)[0, 1]))
    pd.DataFrame(rows).to_csv(REL / "mechanism.csv", index=False)
    panel.corr().to_csv(REL / "sleeve_correlations.csv")


def make_capacity():
    trades = pd.read_parquet(OUT / "capacity_trades.parquet")
    trades["formation_date"] = pd.to_datetime(trades.formation_date)
    trades = trades.loc[(trades.formation_date >= "2025-12-31") & trades.trade.ne(0)].copy()
    warm = pd.read_parquet(OOS / "Warmup/2025.parquet", columns=["permno", "date", "prc", "vol"])
    new = pd.read_parquet(OOS / "CRSP/crsp_clean_daily.parquet", columns=["permno", "date", "prc", "vol"])
    daily = pd.concat([warm, new], ignore_index=True)
    daily["date"] = pd.to_datetime(daily.date)
    daily = daily.loc[daily.date >= "2025-11-01"].sort_values(["permno", "date"])
    daily["adv20"] = daily.assign(dollar=daily.prc.abs()*daily.vol).groupby("permno")["dollar"].transform(
        lambda x: x.rolling(20, min_periods=10).mean())
    adv = daily[["permno", "date", "adv20"]].dropna()
    trades = trades.merge(adv, left_on=["permno", "formation_date"], right_on=["permno", "date"], how="left", validate="m:1")
    ratio = (trades.trade.abs()/trades.adv20).dropna()
    assert len(ratio), "no nonzero orders with ADV"
    weights = trades.trade.abs().reindex(ratio.index).to_numpy()
    order = np.argsort(ratio.to_numpy())
    sorted_ratio = ratio.to_numpy()[order]
    sorted_weights = weights[order]
    centers = (np.cumsum(sorted_weights)-.5*sorted_weights)/sorted_weights.sum()
    weighted_q90 = float(np.interp(.9, centers, sorted_ratio))
    conditional_aum = .05/weighted_q90 if weighted_q90 > 0 else np.inf
    worst_order_aum = .05/sorted_ratio[-1] if sorted_ratio[-1] > 0 else np.inf
    rows = []
    for aum in [1e6, 1e7, 1e8, 1e9]:
        participation = trades.trade.abs()*aum/trades.adv20
        rows.append(dict(aum=aum, orders=len(trades), gross_notional=trades.trade.abs().sum()*aum,
                         missing_adv_notional=trades.trade.abs()[trades.adv20.isna()].sum()*aum,
                         participation_median=participation.median(), participation_p90=participation.quantile(.9),
                         participation_p99=participation.quantile(.99), participation_max=participation.max(),
                         notional_over_5pct=trades.trade.abs()[participation > .05].sum()*aum,
                         weighted_participation_p90=weighted_q90*aum,
                         conditional_aum_5pct_p90=conditional_aum,
                         worst_order_aum_5pct=worst_order_aum,
                         note="V0非零订单；20日ADV线性情景，不含冲击/借券，不是真实容量上限"))
    result = pd.DataFrame(rows)
    result.to_csv(REL / "capacity.csv", index=False)
    return result


def insider_diagnostics():
    features = pd.read_csv(OUT / "other_data/insider_features.csv", parse_dates=["signal_month"])
    formation = pd.read_parquet(OOS / "formation.parquet")
    formation["signal_date"] = pd.to_datetime(formation.signal_date)
    warm = pd.read_parquet(OOS / "Warmup/2025.parquet", columns=["permno", "date", "mktcap"])
    new = pd.read_parquet(OOS / "CRSP/crsp_clean_daily.parquet", columns=["permno", "date", "mktcap"])
    caps = pd.concat([warm, new], ignore_index=True)
    caps["date"] = pd.to_datetime(caps.date)
    f = features.merge(formation[["signal_date", "permno", "holding_month"]],
                       left_on=["signal_month", "permno"], right_on=["signal_date", "permno"], how="inner")
    f = f.merge(caps, left_on=["signal_month", "permno"], right_on=["date", "permno"], how="left", validate="m:1")
    f["buy_per_mcap"] = f.buy_notional/(f.mktcap*1000)
    f["exec_buy_per_mcap"] = f.exec_buy_notional/(f.mktcap*1000)
    forward = stock_forward_returns()
    rows, coverage = [], []
    for signal in ["buyer_count", "buy_per_mcap", "exec_buy_per_mcap"]:
        previous = pd.Series(dtype=float)
        for t in sorted(forward):
            g = f.loc[f.signal_month.eq(t)]
            ret = forward[t]
            v = g.set_index("permno")[signal].replace([np.inf, -np.inf], np.nan).dropna() if len(g) else pd.Series(dtype=float)
            v = v[np.isfinite(v) & ret.reindex(v.index).notna().to_numpy()]
            lo, hi = v.quantile([.2, .8]) if len(v) else (np.nan, np.nan)
            # Sparse Form 4 signals often have a zero lower quintile; include the
            # lower boundary and ties or no short leg can ever be formed.
            long, short = v.index[v > hi], v.index[v <= lo]
            month = str(t.to_period("M")+1)
            coverage.append(dict(signal=signal, month=month, finite=len(v), long=len(long), short=len(short)))
            if min(len(long), len(short)) >= 20:
                target = pd.concat([pd.Series(1/len(long), index=long), pd.Series(-1/len(short), index=short)])
            else:
                target = pd.Series(dtype=float)
            aligned = target.index.union(previous.index)
            cost = .001*target.reindex(aligned, fill_value=0).sub(previous.reindex(aligned, fill_value=0)).abs().sum()
            gross = float((target*ret.reindex(target.index)).sum()) if len(target) else 0.
            rows.append(dict(signal=signal, month=month, gross=gross, cost=cost, net=gross-cost,
                             long=len(long), short=len(short)))
            previous = target
    monthly = pd.DataFrame(rows)
    monthly.to_csv(REL / "insider_diagnostic_monthly.csv", index=False)
    pd.DataFrame(coverage).to_csv(REL / "insider_diagnostic_coverage.csv", index=False)
    if monthly.empty:
        summary = pd.DataFrame(columns=["signal", "n", "annual_arith_net", "pnl_sharpe"])
    else:
        summary = monthly.groupby("signal").net.agg(["count", "mean", "std"]).reset_index()
        summary["annual_arith_net"] = 12*summary["mean"]
        summary["pnl_sharpe"] = np.sqrt(12)*summary["mean"]/summary["std"]
        summary = summary[["signal", "count", "annual_arith_net", "pnl_sharpe"]].rename(columns={"count": "n"})
    summary.to_csv(REL / "insider_diagnostic_summary.csv", index=False)
    return summary


def make_report(monthly, summary, ff6, ipca, paired, capacity, insider):
    oos = summary.query("sample == 'provisional_oos_2026_01_09' and mode == 'fixed'").set_index("portfolio")
    stress = summary.query("sample == 'provisional_oos_2026_01_09' and mode == 'stress'").set_index("portfolio")
    jan = summary.query("sample == 'official_2026_01' and mode == 'fixed'").set_index("portfolio")
    ff = ff6.query("portfolio == 'V10' and mode == 'fixed' and lag == 5").copy()
    ip = ipca.query("portfolio == 'V10' and lag == 5 and term == 'alpha'").iloc[0]
    cap = capacity.loc[capacity.aum.eq(1e8)].iloc[0]
    table = oos.loc[["V10", "V0", "Market", "Passive10", "RF"],
                    ["total_return", "cagr", "sharpe", "ann_vol", "mdd"]].reset_index()
    ff_table = ff[["term", "estimate", "se", "t", "p", "lo", "hi"]]
    insider_table = insider.copy()
    text = f"""# 2026 年样本外回放与评分细则对照

## 结论先行

冻结 R1 的九个月 **provisional-link 敏感性回放**已完成，未调整信号、模型、权重或成本参数。10bp 下 V10 累计收益 **{oos.loc['V10','total_return']:.2%}**、复合年化 **{oos.loc['V10','cagr']:.2%}**、RF 超额夏普 **{oos.loc['V10','sharpe']:.3f}**、月末最大回撤 **{oos.loc['V10','mdd']:.2%}**；20bp 夏普为 **{stress.loc['V10','sharpe']:.3f}**。这些数字只覆盖 2026-01 至 2026-09，且 2–9 月 IBES 使用包内 provisional 链接，不能称官方链接认证结果。

2026-01 的形成月为 2025-12，使用官方链接，V10 单月收益 **{jan.loc['V10','total_return']:.2%}**。单月不计算夏普或显著性。九个月 FF6/IPCA 回归均只有 **2 个残差自由度**，所有 NW 结果仅机械报告，不能据此宣称稳健 alpha 或策略升级。

## 4｜同窗累计收益与基准

{markdown(table)}

基准为同一自然实现月的 RF、项目美国市场总收益和 90% 现金 + 10% 市场。V10 与 Passive10 只匹配资金配置，不保证 beta 匹配。[财富数据](release/wealth.csv) · [累计收益图](release/wealth.png) · [完整汇总](release/summary.csv)

![2026 样本外累计财富](release/wealth.png)

## 5｜FF6：V10、10bp、NW5

alpha 及其标准误按月度估计乘 12；因子载荷不年化。完整表含 V0、V10、V10−V0、10/20bp 和 NW3/4/5。

{markdown(ff_table)}

[完整 FF6 表](release/ff6.csv) · [描述性配对重抽](release/paired.csv)

## 6｜冻结 IPCA6 定价因子下的补充 alpha

使用冻结 Γ 和每个形成月已知的 18 特征，以下月股票收益逐月截面回归得到六个实现因子；没有用 2026 收益更新 Γ、OLS 或 K。V10 的 NW5 年化算术 alpha 为 **{ip.estimate:.2%}**，t={ip.t:.3f}，但同样只有 2 个残差自由度。该模型沿用 R1 的原始收益标签，不能与 FF6 的超额回归混名。[IPCA 月因子](release/ipca_factors_monthly.csv) · [完整 IPCA 回归](release/ipca_pricing.csv)

## 1、3、7｜投资思路、冻结规则与机制

策略仍由 Core V2、IBES6、季度净发行和冻结 OLS18+IPCA6 构成：价格/日内/高点信息、分析师上下修、股本稀释和风险分散分别对应不同交易机会。四腿按过去 36 个月各自 10bp 净交易损益逆波动配权，60 月预热、每半年重估；V10 每月固定为 90% V0 + 10% 市场。信号月末形成、下一交易日收盘成交，股票订单先跨腿净额再扣费。

经济解释沿用冻结文献与反例，而不是从九个月结果倒讲故事。[四腿机制](../r1_evidence_20261217/MECHANISMS.md) · [参数与反证](../r1_evidence_20261217/PARAMETERS.md) · [本轮腿预算、贡献与相关](release/mechanism.csv)。单腿 P&L 夏普没有再次减 RF，组合贡献是月度权重乘独立腿损益的描述性分解，不等同逐美元 PB 归因。

## 8｜交易成本与容量情景

正式回放使用单边 10bp，20bp 独立重放库存和费用但不进入 IV 配权。1 亿美元情景下，V0 非零订单 20 日 ADV 参与率中位数为 **{cap.participation_median:.3%}**、P90 为 **{cap.participation_p90:.3%}**，超过 5% ADV 的订单名义合计 **${cap.notional_over_5pct:,.0f}**。按订单名义加权 90% 不超过 5% ADV 的条件化 AUM 估计为 **${cap.conditional_aum_5pct_p90:,.0f}**，最差单笔约束为 **${cap.worst_order_aum_5pct:,.0f}**。这只是线性规模诊断，不含非线性冲击、真实借券和结算，不是已认证容量上限。[AUM 情景](release/capacity.csv)

## 其他新数据诊断

Form 4 使用既有公开日、30 日延迟和去重规则，三个事前候选为独立买入人数、买入金额/市值、CEO/CFO 买入金额/市值；仅在非空事件内做等权五分位多空诊断（下五分位包含零值和并列边界），扣 10bp 目标权重差近似成本，不是 R1 变体，也不与总资本夏普直接比较。IBES actuals 只报告覆盖，未在公告、首次披露、币种与调整口径核验前生成信号。

{markdown(insider_table)}

[Form 4 月表](release/insider_diagnostic_monthly.csv) · [覆盖](release/insider_diagnostic_coverage.csv) · [IBES actuals 覆盖](../../output/oos_2026_20261221/other_data/ibes_actuals_coverage.csv)

## 2、9、10｜数据、判断边界与复算附录

- CRSP 为 2026-01-02 至 2026-09-30 的季度版，187 日、679,623 行；2025-12 是桥接月，不计入九个月评分。跨季复权价按 2025 年末比例 rebased，收益和原始价格不变。
- 2026-02 至 2026-09 缺官方 IBES–CRSP 链接。本轮没有延长官方 edate、没有前向填充旧 breadth；provisional 链接的生成逻辑和当时有效性仍未认证。取得官方链接后应另目录重跑。
- 标准 Compustat 可能事后修订，R1 本身是 DATA01 部分重建而非完整真 PIT；实际交割、退市付款、借券解除、市场冲击也未认证。
- 九个月是短样本。FF6/IPCA 的 NW3/4/5、三月循环区块 bootstrap 均为描述性，不能排除运气，也不能以点估计选择新参数或替换正式 R1。
- 正式旧 130 个月月账和 190 期订单在扩展前已逐值对账。独立复算从保存月账重建财富、绩效、回归和图表。[运行输入与审计](../../output/oos_2026_20261221/run_provenance.json) · [复算回执](release/audit.json) · [预登记](PREREG.md)

本轮回不更改正式策略入口，也不把 provisional 结果写成实盘可交易证明。
"""
    (HERE / "REPORT.md").write_text(text, encoding="utf-8")


def main():
    monthly = pd.read_csv(OUT / "monthly.csv", float_precision="round_trip")
    monthly["formation_date"] = pd.to_datetime(monthly.formation_date)
    monthly["margin_violation"] = monthly.margin_violation.astype(bool)
    np.testing.assert_allclose(monthly.v10, .9*monthly.v0+.1*monthly.mkt, atol=1e-12, rtol=0)
    assert len(monthly) == 280 and monthly.loc[monthly.month.isin(MONTHS.astype(str))].shape[0] == 18
    evaluation_counts = {}
    for mode in ["fixed", "stress"]:
        observed = monthly.loc[monthly["mode"].eq(mode) & monthly.month.isin(MONTHS.astype(str)), "month"]
        assert observed.is_unique and sorted(observed) == list(MONTHS.astype(str))
        evaluation_counts[mode] = len(observed)
    assert set(monthly.loc[monthly.month.eq("2026-01"), "ibes_link"]) == {"official"}
    assert set(monthly.loc[monthly.month.between("2026-02", "2026-09"), "ibes_link"]) == {"provisional"}
    risk = pd.read_csv(OUT / "risk_history.csv")
    assert len(risk) == 200 and risk.month.iloc[-1] == "2026-09"
    with np.load(OUT / "orders.npz", allow_pickle=False) as x:
        assert x["panel"].shape[0] == 200 and np.isfinite(x["panel"]).all()
    summary = make_summary(monthly)
    wealth = make_wealth(monthly)
    ff6, ipca = make_pricing(monthly)
    paired = paired_bootstrap(monthly)
    make_mechanism(monthly)
    capacity = make_capacity()
    insider = insider_diagnostics()
    make_report(monthly, summary, ff6, ipca, paired, capacity, insider)
    # Independent wealth identity from the saved monthly table.
    x = monthly.loc[monthly["mode"].eq("fixed") & monthly.month.isin(MONTHS.astype(str))].sort_values("month")
    for col in ["V0", "V10", "RF", "Market", "Passive10"]:
        source = {"V0": x.v0, "V10": x.v10, "RF": x.rf, "Market": x.mkt,
                  "Passive10": .9*x.rf+.1*x.mkt}[col]
        np.testing.assert_allclose(wealth[col].iloc[1:].to_numpy(), (1+np.asarray(source)).cumprod(), atol=1e-12, rtol=0)
    assert set(ff6.n) == {9} and set(ff6.df_resid) == {2} and set(ff6.design_rank) == {7}
    assert set(ipca.n) == {9} and set(ipca.df_resid) == {2} and set(ipca.design_rank) == {7}
    residual_df = sorted(set(ff6.df_resid) | set(ipca.df_resid))
    audit = {"status": "PASS", "monthly_rows": len(monthly), "risk_months": len(risk),
             "evaluation_rows_per_mode": evaluation_counts,
             "v10_identity_max_error": float(np.max(np.abs(monthly.v10-(.9*monthly.v0+.1*monthly.mkt)))),
             "ff6_rows": len(ff6), "ipca_rows": len(ipca), "residual_df": residual_df,
             "official_evaluation_months": ["2026-01"], "provisional_evaluation_months": "2026-02..2026-09",
             "historical_prefix": json.loads((OUT / "prefix_check.json").read_text()),
             "independent_recomputation": ["summary", "wealth", "FF6_NW3_4_5", "IPCA6_NW3_4_5",
                                            "paired_bootstrap", "capacity", "insider_diagnostics"]}
    save_json(REL / "audit.json", audit)
    outputs = {p.name: sha(p) for p in sorted(REL.iterdir()) if p.is_file() and p.name != "manifest.json"}
    inputs = {name: sha(OUT / name) for name in ["monthly.csv", "risk_history.csv", "orders.npz", "legs.csv",
              "capacity_trades.parquet", "ipca_z_oos.parquet", "model_restore.npz", "tape_oos.npz",
              "other_data/insider_features.csv"]}
    inputs["PREREG.md"] = sha(HERE / "PREREG.md")
    save_json(REL / "manifest.json", {"spec": "four_iv_k6_r1_oos_provisional", "outputs": outputs,
                                      "inputs": inputs, "generator": sha(HERE / "verify_oos.py"),
                                      "archive_sha256": sha(ROOT / "AlphaLAB_US_OOS.zip")})
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
