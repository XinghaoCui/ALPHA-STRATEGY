"""只读日账和 FF 日表，独立核算四户资金、事件与实现月总收益。

逐券股数、成交价、普通损益和事件费档没有明细。核验聚合守恒和费档
可行性，不从账户余额反推逐券成交、付款或解除日期。
"""
from pathlib import Path

import numpy as np
import pandas as pd


FF = Path(__file__).resolve().parents[2] / "Data" / "ff_factors_daily.parquet"
INITIAL = 1_000_000.
USD = 1e-6
BPS = {"fixed": 10, "stress": 20}
MIX = {"V0": 0., "V10": .10}
RATES = (.005, .015, .035)
MONTHS = pd.period_range("2015-02", "2025-11", freq="M").astype(str)

ORDERS = """requested unfilled unsized blocked_stock traded signed_trade
            market_transfer future_trade blocked_market blocked_future""".split()
COUNTS = "new_events pending_events retired_loans unknown_events stale_count".split()
NONNEGATIVE = COUNTS + """
    long short market borrow post_delist_borrow roll trade_fee market_fee hedge_fee
    requested unfilled unsized blocked_stock traded blocked_market blocked_future
    new_receivable new_payable new_retired_basis new_retired_shares exit_long exit_short
    receivable payable retired_basis retired_shares retired_annual_fee
    unknown_receivable unknown_payable unknown_retired_basis
    stale_long stale_short missing_return_value nontradable_value ba_value missing_factor_value
    loan restricted shortfall short_collateral short_margin future_margin loan_open shortfall_open
    short_large short_mid short_small retired_basis_open retired_annual_fee_open market_open
""".split()
NUMERIC = NONNEGATIVE + """
    bps execution nav_open nav pnl ret error cash_open cash future rf market_return hedge_return
    stock_gain delist_gain market_gain hedge_gain interest distribution financing signed_trade
    market_transfer future_trade free_cash H Q future_open
""".split()


def _calendar():
    ff = pd.read_parquet(FF, columns=["date", "rf", "mkt", "mktrf"])
    ff.index = pd.DatetimeIndex(ff.pop("date"))
    ff = ff.sort_index().loc["2015-01":"2025-11"].astype(float)
    if (not ff.index.is_unique or not ff.index.equals(ff.index.normalize())
            or not np.isfinite(ff.to_numpy()).all()
            or not np.allclose(ff.rf + ff.mktrf, ff.mkt, rtol=0, atol=1e-10)
            or (ff <= -1).any().any()):
        raise ValueError("FF 交易日或日收益异常")
    ff["month"] = ff.index.strftime("%Y-%m")
    ff.index = ff.index.strftime("%Y-%m-%d")
    closes = ff.index.to_series().groupby(ff.month).last()
    ff["formation_date"] = ff.month.map(closes.shift())
    ff["execution"] = ~ff.month.duplicated()
    ff = ff.loc[ff.month != "2015-01"]
    if (len(ff) != 2724 or not closes.index[1:].equals(MONTHS)
            or (closes.iloc[0], closes.iloc[-2]) != ("2015-01-30", "2025-10-31")
            or (ff.index[0], ff.index[-1]) != ("2015-02-02", "2025-11-28")):
        raise ValueError("FF 形成日或实现日窗口不完整")
    return ff


class _Audit:
    def __init__(self, mode, version):
        self.account = f"{mode}/{version}"
        self.errors = {}

    def require(self, ok, label):
        bad = ~ok.fillna(False)
        if bad.any():
            raise ValueError(f"{self.account} {bad.idxmax()} {label}")

    def match(self, label, actual, expected, tol=USD):
        diff = (actual - expected).abs()
        maximum = float(diff.max())
        self.require(diff <= tol, f"{label} 超差（最大 {maximum:.12g}，容限 {tol:g}）")
        self.errors[label] = maximum


def _prev(x, initial=0.):
    return x.shift(fill_value=initial)


def _inputs(x, ff, bps, audit):
    audit.require(x.month.eq(ff.month) & x.formation_date.eq(ff.formation_date), "实现月或形成日")
    audit.require(x.execution.eq(ff.execution.astype(int)) & x.bps.eq(bps), "执行日或费率")
    audit.require((x.nav_open > 0) & (x.nav > 0), "非正 NAV")
    audit.require((x[NONNEGATIVE] >= 0).all(axis=1), "非负字段")
    audit.require((x[COUNTS] % 1 == 0).all(axis=1), "事件或持仓计数")
    for name, ref in (("rf", ff.rf), ("market_return", ff.mkt), ("hedge_return", ff.mktrf)):
        audit.match(name, x[name], ref, 1e-12)
    audit.require(ff.execution | x[ORDERS].eq(0).all(axis=1), "非执行日出现订单")
    audit.require((x.unsized <= x.unfilled + USD) & (x.unfilled <= x.requested + USD)
                  & (x.signed_trade.abs() <= x.traded + USD), "需求、未成交或净成交金额")
    audit.require((x.blocked_stock == 0) | (x.H <= USD) | (x.Q <= USD), "增仓受限但仍有额度")
    gross = x.long + x.short
    audit.require((x.stale_long <= x.long + USD) & (x.stale_short <= x.short + USD)
                  & ((x.stale_count > 0) | (x.stale_long + x.stale_short == 0))
                  & (x.stale_long + x.stale_short <= x.nontradable_value + USD)
                  & (x.ba_value <= x.nontradable_value + USD)
                  & (x.nontradable_value <= gross + USD)
                  & (x.missing_return_value <= gross + USD)
                  & (x.missing_factor_value <= gross + USD), "缺价或不可成交名义")


def _events(x, audit):
    for balance, addition in (("receivable", "new_receivable"), ("payable", "new_payable"),
                              ("retired_basis", "new_retired_basis"),
                              ("retired_shares", "new_retired_shares"),
                              ("pending_events", "new_events")):
        audit.match(balance, x[balance], x[addition].cumsum(), 0 if addition == "new_events" else USD)
    audit.match("retired_basis_open", x.retired_basis_open, _prev(x.retired_basis))
    audit.match("retired_annual_fee_open", x.retired_annual_fee_open, _prev(x.retired_annual_fee))

    loans = x.retired_loans - _prev(x.retired_loans)
    basis = x.new_retired_basis
    audit.require(loans.between(0, x.new_events)
                  & ((loans > 0) == (x.new_retired_shares > 0))
                  & ((loans > 0) | (basis == 0))
                  & ((loans < x.new_events) | (x.exit_long == 0))
                  & ((loans > 0) | (x.exit_short == 0)), "退市事件与空头笔数、股数")
    # 退出市值为零时，借券基数可沿用拆股调整后的前价。零对价不解除义务。
    audit.require((basis + USD >= x.exit_short)
                  & ((loans != 1) | (x.exit_short == 0) | ((basis - x.exit_short).abs() <= USD))
                  & ((x.exit_long > 0) | (x.new_receivable == 0))
                  & ((x.exit_short > 0) | (x.new_payable == 0)), "退出名义与新增债权债务")
    annual = x.retired_annual_fee - _prev(x.retired_annual_fee)
    # 单笔可核到离散费档，多笔同日退出只能验证加权费率边界。
    closest = np.minimum.reduce([abs(annual - rate * basis) for rate in RATES])
    audit.require((annual >= 0) & (annual >= RATES[0] * basis - USD)
                  & (annual <= RATES[-1] * basis + USD)
                  & ((loans > 1) | (closest <= USD)), "退市借券年费增量")

    unknown = x.unknown_events - _prev(x.unknown_events)
    audit.require(unknown.between(0, x.new_events), "未知事件新增笔数")
    increments = {}
    for name, limit in (("receivable", x.exit_long), ("payable", x.exit_short),
                        ("retired_basis", basis)):
        subtotal = x["unknown_" + name]
        inc = subtotal - _prev(subtotal)
        increments[name] = inc
        added = x["new_" + name]
        audit.require((subtotal <= x[name] + USD) & (inc >= 0) & (inc <= added + USD)
                      & (inc <= limit + USD) & ((unknown > 0) | (inc == 0))
                      & ((unknown < x.new_events) | (((inc - added).abs() <= USD)
                                                     & ((inc - limit).abs() <= USD))),
                      "未知事件分项 " + name)
    # 混合日中，未知空头按退出估值原额入账，超出应付的部分只能来自零估值回退。
    fallback = increments["retired_basis"] - increments["payable"]
    audit.require(fallback.between(-USD, basis - x.exit_short + USD), "未知空头借券基数与应付")
    sides = (increments["receivable"] > USD).astype(int) + (increments["retired_basis"] > USD)
    audit.require(unknown >= sides, "未知事件笔数不足以覆盖多空两侧")
    gain = x.new_receivable - x.new_payable - x.exit_long + x.exit_short
    audit.match("delist_gain", x.delist_gain, gain)
    return gain


def _instrument(x, name, gain_name, changes, rate, audit):
    # 先按累计指数折算每笔收盘交易的份额。当天收益仅属于昨日持有的份额。
    index = (1 + rate).cumprod()
    balance = index * (changes / index).cumsum()
    opening = _prev(balance)
    gain = opening * rate
    audit.match(name, x[name], balance)
    audit.match(name + "_open", x[name + "_open"], opening)
    audit.match(gain_name, x[gain_name], gain)
    return balance, gain


def _funding(x, ff, future, flow, audit):
    collateral = x.short + x.retired_basis
    im = .10 * future.abs()
    restricted = collateral + .15 * collateral + im
    audit.match("short_collateral", x.short_collateral, collateral)
    audit.match("short_margin", x.short_margin, .15 * collateral)
    audit.match("future_margin", x.future_margin, im)
    audit.match("restricted", x.restricted, restricted)

    # 毛现金利息抵消贷款的 RF 部分。融资利差基数为期初贷款和缺口之和，
    # 因而只需上一日重建的现金及受限额，无需使用保存的贷款或期初现金。
    balances = [INITIAL]
    for rate, locked, change in zip(ff.rf, _prev(restricted), flow, strict=True):
        cash0 = balances[-1]
        spread = max(locked - cash0, 0.) * .005 / 252
        balances.append(cash0 * (1 + rate) - spread + change)
    cash = pd.Series(balances[1:], index=x.index)
    audit.match("cash", x.cash, cash)
    audit.match("cash_open", x.cash_open, _prev(cash, INITIAL))

    q = cash + .85 * x.long - restricted
    shortage = (-q).clip(lower=0.)
    loan = (restricted - cash).clip(lower=0.) - shortage
    free = cash + loan - restricted
    audit.match("Q", x.Q, q)
    audit.match("shortfall", x.shortfall, shortage)
    audit.match("loan", x.loan, loan)
    audit.match("free_cash", x.free_cash, free)
    audit.match("loan_open", x.loan_open, _prev(loan))
    audit.match("shortfall_open", x.shortfall_open, _prev(shortage))
    interest = _prev(free + restricted, INITIAL) * ff.rf
    financing = _prev(loan) * ff.rf + _prev(loan + shortage) * .005 / 252
    audit.match("interest", x.interest, interest)
    audit.match("financing", x.financing, financing)
    return cash, interest - financing


def _account(x, ff, mode, version, audit):
    _inputs(x, ff, BPS[mode], audit)
    delist = _events(x, audit)
    market, market_gain = _instrument(x, "market", "market_gain", x.market_transfer, ff.mkt, audit)
    future, hedge_gain = _instrument(x, "future", "hedge_gain", x.future_trade, ff.mktrf, audit)

    # 形成日只有现金。普通分配从股票转入现金，退出款转入未决余额。
    first = x.iloc[0]
    if (first.new_events or first.stock_gain or first.distribution
            or first.traded<=0 or first.requested<=first.unfilled
            or abs(first.market_transfer-INITIAL*MIX[version])>USD
            or abs(first.market_fee-INITIAL*MIX[version]*.0001)>USD
            or abs(first.long + first.short - first.traded) > USD):
        raise ValueError(f"{audit.account} 首日零库存不符")
    net = x.long - x.short
    change = x.stock_gain - x.distribution - x.exit_long + x.exit_short + x.signed_trade
    audit.match("stock_change", net - _prev(net), change)
    audit.match("stock_net", net, change.cumsum())
    audit.match("short_open", x.short_large + x.short_mid + x.short_small, _prev(x.short))
    borrow = (x.short_large * RATES[0] + x.short_mid * RATES[1] + x.short_small * RATES[2]) / 252
    post = _prev(x.retired_annual_fee) / 252
    roll = _prev(future).abs() * .002 / 252
    audit.match("borrow", x.borrow, borrow)
    audit.match("post_delist_borrow", x.post_delist_borrow, post)
    audit.match("roll", x.roll, roll)
    rate = BPS[mode] / 10_000
    stock_fee = x.traded * rate
    hedge_fee = x.future_trade.abs() * rate
    market_fee = x.market_transfer.abs() * .0001
    audit.match("trade_fee", x.trade_fee, stock_fee)
    audit.match("hedge_fee", x.hedge_fee, hedge_fee)
    audit.match("market_fee", x.market_fee, market_fee)
    costs = borrow + post + roll + stock_fee + hedge_fee + market_fee
    flow = hedge_gain + x.distribution - x.signed_trade - x.market_transfer - costs
    cash, net_interest = _funding(x, ff, future, flow, audit)
    audit.match("cash_change", x.cash - x.cash_open, net_interest + flow)

    # 同时沿资产负债表和损益表核算，期货仅计盯市现金，未知项已在总额内。
    nav = cash + net + market + x.receivable - x.payable
    opening = _prev(nav, INITIAL)
    pnl = x.stock_gain + delist + market_gain + hedge_gain + net_interest - costs
    audit.require(nav > 0, "复算 NAV 非正")
    audit.match("nav", x.nav, nav)
    audit.match("nav_open", x.nav_open, opening)
    audit.match("pnl", x.pnl, pnl)
    audit.match("nav_from_pnl", nav, INITIAL + pnl.cumsum())
    audit.match("nav_change", nav - opening, pnl)
    audit.match("error", x.error, x.nav - x.nav_open - x.pnl)
    audit.match("error_zero", x.error, 0.)
    audit.match("saved_nav_change", x.nav - x.nav_open, x.pnl)
    daily = pnl / opening
    audit.match("ret", x.ret, daily, 1e-12)
    audit.match("ret_from_nav", x.ret, nav / opening - 1, 1e-12)

    margin = .15 * (x.long + x.short + x.retired_basis) + .10 * future.abs()
    audit.match("H", x.H, nav - market - x.receivable - margin)
    audit.match("H_minus_Q", x.H - x.Q, x.retired_basis - x.payable)
    # 执行日先盯市，再向本户上月末权益的目标比例划转。只可能限制净买入。
    request = (MIX[version] * opening - _prev(market) - market_gain).where(ff.execution, 0.)
    audit.require(x.blocked_market <= request.clip(lower=0.) + USD, "市场划转受限额")
    audit.match("market_request", x.market_transfer + x.blocked_market, request)
    return daily, nav


def _compound(values, months):
    return (1 + values).groupby(months).prod() - 1


def _shared_targets(data):
    # 四户共享目标和形成日可定股范围。期货限额只能缩小目标绝对值，不能反向。
    orders = data.loc[data.execution == 1]
    mix = orders.index.get_level_values("version").map(MIX).to_numpy()
    active = orders.nav_open * (1 - mix)
    audit = _Audit("四户", "形成目标")
    for name, value in (("unsized_target", orders.unsized),
                        ("future_target", orders.future.abs() + orders.blocked_future)):
        unit = (value / active).groupby(level="date").transform("first")
        audit.match(name, value, active * unit)
    sides = orders.future.groupby(level="date")
    audit.require((sides.min() >= 0) | (sides.max() <= 0), "期货方向相反")
    return audit.errors


def _performance(r, rf, market, nav):
    def growth(values):
        return float(np.expm1(12 * np.log1p(values).mean()))

    def risk(values):
        return float(np.sqrt(12) * values.std(ddof=1))

    def drawdown(wealth):
        return float((wealth / wealth.cummax().clip(lower=1.) - 1).min())

    excess, active = r - rf, r - market
    cagr, cash, benchmark = map(growth, (r, rf, market))
    excess_ann, active_ann = float(12 * excess.mean()), float(12 * active.mean())
    excess_vol, te = risk(excess), risk(active)
    wealth = (1 + r).cumprod()
    return dict(n=len(r), total_return=float(wealth.iloc[-1] - 1),
                cagr=cagr, rf_cagr=cash, market_cagr=benchmark,
                geo_rf=cagr - cash, geo_market=cagr - benchmark,
                vol=risk(r), excess_ann=excess_ann, excess_vol=excess_vol,
                sharpe=excess_ann / excess_vol if excess_vol else None,
                active_ann=active_ann, te=te, ir=active_ann / te if te else None,
                mdd=drawdown(wealth), daily_mdd=drawdown(nav / INITIAL),
                worst_month=str(r.idxmin()), worst_return=float(r.min()))


def _summary(x, returns, benchmarks, nav, audit):
    charges = ["trade_fee", "market_fee", "hedge_fee", "borrow", "post_delist_borrow",
               "roll", "financing", "interest", "distribution", "delist_gain",
               "requested", "unfilled", "unsized", "traded", "blocked_stock",
               "blocked_market", "blocked_future"]
    balances = ["cash", "long", "short", "market", "future", "receivable", "payable",
                "retired_basis", "retired_shares", "retired_annual_fee", "unknown_receivable",
                "unknown_payable", "unknown_retired_basis"]
    end = {name: float(x[name].iloc[-1]) for name in balances}
    for name in ("pending_events", "retired_loans", "unknown_events"):
        end[name] = int(x[name].iloc[-1])
    return dict(days=len(x), executions=int(x.execution.sum()), end_nav=float(nav.iloc[-1]),
                performance=_performance(returns, benchmarks.rf, benchmarks.mkt, nav),
                totals_usd={name: float(x[name].sum()) for name in charges},
                ending=end, peak_loan=float(x.loan.max()), peak_shortfall=float(x.shortfall.max()),
                shortfall_days=int((x.shortfall > USD).sum()),
                min_H=float(x.H.min()), min_Q=float(x.Q.min()), max_abs_errors=audit.errors)


def check(out: Path) -> tuple[dict, pd.DataFrame]:
    """按账户、日期校验 out/daily.csv。异常抛出 ValueError，成功仅返回报告和月表。"""
    ff = _calendar()
    data = pd.read_csv(out / "daily.csv", float_precision="round_trip")
    keys = ["mode", "version", "date"]
    missing = set(keys + ["month", "formation_date"] + NUMERIC).difference(data.columns)
    if missing:
        raise ValueError(f"日账缺列 {sorted(missing)}")
    data = data.set_index(keys, verify_integrity=True).sort_index()
    expected = pd.MultiIndex.from_product([list(BPS), list(MIX), ff.index], names=keys)
    if not data.index.equals(expected):
        raise ValueError("日账主键与四户 FF 交易日不一致")
    data[NUMERIC] = data[NUMERIC].astype(float)
    if not np.isfinite(data[NUMERIC].to_numpy()).all():
        raise ValueError("日账含缺失或非有限数值")

    benchmarks = _compound(ff[["rf", "mkt"]], ff.month)
    initial = [data.loc[(mode,v,ff.index[0]),"requested"]/(1-MIX[v]) for mode in BPS for v in MIX]
    if max(initial)-min(initial)>USD:
        raise ValueError("首笔股票需求与账户本金不成比例")
    accounts, tables = {}, []
    maxima = {}
    for mode in BPS:
        accounts[mode] = {}
        table = benchmarks.copy()
        for version in MIX:
            x = data.loc[(mode, version), :]
            audit = _Audit(mode, version)
            daily, nav = _account(x, ff, mode, version, audit)
            returns = _compound(daily, ff.month)
            ends = x.nav.groupby(ff.month).last()
            audit.match("monthly_ret", returns, _compound(x.ret, ff.month), 1e-10)
            audit.match("monthly_nav", returns, ends / _prev(ends, INITIAL) - 1, 1e-10)
            audit.match("monthly_wealth", INITIAL * (1 + returns).cumprod(), ends)
            table[version.lower()] = returns
            accounts[mode][version] = _summary(x, returns, benchmarks, nav, audit)
            for name, error in audit.errors.items():
                maxima[name] = max(maxima.get(name, 0.), error)
        tables.append(table.assign(mode=mode).reset_index())
    monthly = pd.concat(tables, ignore_index=True)[["mode", "month", "v0", "v10", "rf", "mkt"]]
    if len(monthly) != 260 or not np.isfinite(monthly.iloc[:, 2:].to_numpy()).all():
        raise ValueError("月表不完整")
    maxima.update(_shared_targets(data))
    report = dict(rows=len(data), monthly_rows=len(monthly), accounts=accounts,
                  max_abs_errors=maxima, max_monthly_error=max(maxima["monthly_ret"],
                                                              maxima["monthly_nav"]))
    return report, monthly
