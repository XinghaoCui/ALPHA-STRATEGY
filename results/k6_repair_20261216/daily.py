"""K6 supplemental share ledger. Import from the repository root after review."""
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import iter_crsp
from research.task01_task02.ledger import MARKET_FEE, margin, stock_mark


INITIAL = 1_000_000.
RATES = np.array([.005, .015, .035])
TR, BA, OTHER = 1, 2, 3


def _need(ok, label):
    if not ok:
        raise ValueError(label)


def _quotes(days, ids):
    """Only raw marks, split factors and quote status. No returns or events."""
    shape = (len(days), len(ids))
    price, factor = np.full(shape, np.nan), np.full(shape, np.nan)
    flag = np.zeros(shape, np.uint8)
    fields = ["date", "permno", "prc", "cfacshr", "prcflg"]
    for batch in iter_crsp(columns=fields, start=days[0], end=days[-1],
                           batch_size=100_000, permnos=ids, categorize=False):
        if batch.empty:
            continue
        i, j = days.get_indexer(batch.date), ids.get_indexer(batch.permno)
        _need(min(i.min(), j.min()) >= 0 and not flag[i, j].any()
              and not batch.duplicated(["date", "permno"]).any(), "CRSP keys")
        p, f = (batch[k].to_numpy(dtype=float, na_value=np.nan) for k in ("prc", "cfacshr"))
        tr = batch.prcflg.eq("TR").fillna(False).to_numpy(bool)
        ba = batch.prcflg.eq("BA").fillna(False).to_numpy(bool)
        flag[i, j] = np.where(tr & np.isfinite(p) & (p > 0), TR, np.where(ba, BA, OTHER))
        price[i, j] = np.where(np.isfinite(p) & (p != 0), abs(p), np.nan)
        factor[i, j] = np.where(np.isfinite(f) & (f > 0), f, np.nan)
    _need(flag.any(axis=1).all(), "missing whole CRSP session")
    return price, factor, flag


def _funding(cash, long, short, basis, future):
    proceeds = short + basis
    im = .10 * abs(future)
    restricted = 1.15 * proceeds + im
    need = max(0., restricted - cash)
    loan = min(.85 * long, need)
    return dict(loan=loan, shortfall=need-loan, free_cash=cash+loan-restricted,
                restricted=restricted, short_collateral=proceeds,
                short_margin=.15*proceeds, future_margin=im)


def _limits(cash, stock, future, basis, payable):
    # FINAL-R admission.limits. Unknown receipts/releases are never resources.
    h = cash + stock.sum() - payable - .15*basis - margin(stock, future)
    return h, h - basis + payable


def _hedge(old, goal, capacity, fee):
    """FINAL-R piecewise margin cap with the account's own transaction fee."""
    if .10*abs(goal) + fee*abs(goal-old) <= capacity:
        return goal
    if goal*old > 0:
        if abs(goal) <= abs(old):
            return goal
        cap = max(abs(old), (capacity + fee*abs(old))/(.10+fee))
    else:
        cap = max(0., (capacity - fee*abs(old))/(.10+fee))
    return np.copysign(min(abs(goal), cap), goal)


def _order(nav, mix, target, price, event, factor):
    """Freeze share instructions before the next session is observed."""
    active = nav*(1-mix)
    dollars = active*target[:-1]
    valid = np.isfinite(price) & (price > 0) & ~event & np.isfinite(factor) & (factor>0)
    unknown = ~valid & (dollars != 0)
    goal = np.divide(dollars, price, out=np.zeros_like(dollars), where=valid)
    return goal, abs(dollars[unknown]).sum(), nav*mix, active*target[-1], unknown


def _fill(held, mark, eligible, cash, market, future, basis, payable, fee,
          order, split, previous):
    """Net by security. Reserve tools first, reduce, then scale all increases."""
    goal, unsized, m_target, f_target, unknown = order
    eligible = eligible & ~unknown
    stock = held*mark
    h, q = _limits(cash, stock, future, basis, payable)
    request = m_target-market
    transfer = min(request, max(0., min(h, q))/(1+MARKET_FEE))
    mf = abs(transfer)*MARKET_FEE
    cash -= transfer+mf
    resources = min(h, q)-transfer-mf+.10*abs(future)
    new_future = _hedge(future, f_target, resources, fee)
    hf = abs(new_future-future)*fee
    cash -= hf

    qty = np.where(unknown,0.,goal*split-held)
    allowed = np.where(eligible, qty, 0.)
    reduce = np.where(allowed*held < 0, np.copysign(np.minimum(abs(held), abs(allowed)), allowed), 0.)
    grow = allowed-reduce
    left = cash - (reduce*mark).sum() - fee*abs(reduce*mark).sum()
    cap = min(_limits(left, (held+reduce)*mark, new_future, basis, payable))
    inc = abs(grow*mark).sum()
    scale = min(1., max(0., cap)/((.15+fee)*inc)) if inc else 1.
    fill = reduce+scale*grow
    traded = fill*mark
    volume = abs(traded).sum()
    cost = volume*fee
    cash -= traded.sum()+cost
    # Exact goals avoid residual shares on a completed liquidation.
    end = np.where(eligible & ((scale == 1) | (grow == 0)), goal*split, held+fill)
    _need(not fill[~eligible].any() and
          min(_limits(cash, end*mark, new_future, basis, payable)) >= min(0., cap)-1e-6,
          "ineligible trade or excessive growth")
    ref = previous/split
    info = dict(requested=abs(qty*ref).sum()+unsized,
                unfilled=abs((qty-fill)*ref).sum()+unsized, unsized=unsized,
                blocked_stock=(1-scale)*inc, traded=volume, signed_trade=traded.sum(),
                trade_fee=cost, market_transfer=transfer, market_fee=mf,
                future_trade=new_future-future, hedge_fee=hf,
                blocked_market=abs(request-transfer), blocked_future=abs(f_target-new_future))
    return end, cash, market+transfer, new_future, info


def _no_trade():
    return dict.fromkeys(("requested", "unfilled", "unsized", "blocked_stock", "traded",
                          "signed_trade", "trade_fee", "market_transfer", "market_fee",
                          "future_trade", "hedge_fee", "blocked_market", "blocked_future"), 0.)


def _account(days, starts, targets, tier, ff, quotes, tape, mode, bps, version):
    price, factor, flag = quotes
    ordinary, terminal, events, valid = tape
    mix = {"V0": 0., "V10": .10}[version]
    fee = bps/10_000
    held = np.zeros(price.shape[1])
    mark = np.nan_to_num(price[0])
    last_factor = factor[0].copy()
    nav = cash = INITIAL
    long = short = market = future = 0.
    receivable = payable = basis = annual = retired_shares = 0.
    pending = loans = unknown_events = 0
    unknown_a = unknown_p = unknown_basis = 0.
    pb = _funding(cash, long, short, basis, future)
    for j, start in enumerate(starts):
        t = days[start]
        order = _order(nav, mix, targets[j], price[start], events[start], factor[start])
        buckets = tier[j]
        rates = RATES[buckets]
        stop = starts[j+1]+1 if j+1 < len(starts) else len(days)
        for k in range(start+1, stop):
            date = days[k]
            rf, mr, fr = ff[k-1]
            before, cash0, m0, f0 = nav, cash, market, future
            loan, shortage = pb["loan"], pb["shortfall"]
            basis0, annual0 = basis, annual
            old = held*mark
            shorts = np.bincount(buckets, weights=np.maximum(-old, 0.), minlength=3)
            interest = (cash+loan)*rf
            financing = loan*(rf+.005/252) + shortage*.005/252
            borrow = (shorts*RATES).sum()/252
            post = annual0/252
            roll = abs(f0)*.002/252
            hedge_gain, market_gain = f0*fr, m0*mr
            carry = interest-financing-borrow-post-roll
            cash += carry+hedge_gain
            future += hedge_gain
            market += market_gain

            # Ordinary P&L first. Exit proceeds become signed claims, never cash.
            px, fac, tag = price[k], factor[k], flag[k]
            r, er = ordinary[k].astype(float, copy=False), terminal[k].astype(float, copy=False)
            event = events[k]
            seen = np.isfinite(fac)
            split = np.divide(last_factor, fac, out=np.ones_like(fac),
                              where=seen & np.isfinite(last_factor))
            last_factor[seen] = fac[seen]
            previous = mark
            shares, mark, dist, claim, combined = stock_mark(
                held[None, :], previous, split, px, r, event, er)
            distribution = dist.sum()
            cash += distribution
            exit_qty = held[event]*split[event]
            exit_value = exit_qty*mark[event]
            exit_long = np.maximum(exit_value, 0.).sum()
            exit_short = np.maximum(-exit_value, 0.).sum()
            new_a = np.maximum(claim, 0.).sum()
            new_p = np.maximum(-claim, 0.).sum()
            delist_gain = new_a-new_p-exit_long+exit_short
            ordinary_gain = np.where(np.isfinite(r), old*r, held*split*mark-old).sum()
            _need(abs(combined.sum()-ordinary_gain-delist_gain) < 1e-6, "stock bridge")
            new_events = np.count_nonzero(exit_qty)
            pending += new_events
            loans += np.count_nonzero(exit_qty < 0)
            new_shares = np.maximum(-exit_qty, 0.)
            unit = np.where(mark[event] > 0, mark[event], previous[event]/split[event])
            new_basis = new_shares*unit
            unknown = np.isnan(er[event])
            unknown_events += np.count_nonzero(exit_qty[unknown])
            unknown_a += np.maximum(exit_value[unknown], 0.).sum()
            unknown_p += np.maximum(-exit_value[unknown], 0.).sum()
            unknown_basis += new_basis[unknown].sum()
            basis += new_basis.sum()
            retired_shares += new_shares.sum()
            annual += (new_basis*rates[event]).sum()
            receivable += new_a
            payable += new_p
            held = shares[0]
            execution = k == start+1
            eligible = valid[k] & (tag == TR) & ~event & seen
            if execution:
                held, cash, market, future, trade = _fill(
                    held, mark, eligible, cash, market, future, basis, payable, fee,
                    order, split, previous)
            else:
                trade = _no_trade()
            value = held*mark
            long, short = np.maximum(value, 0.).sum(), np.maximum(-value, 0.).sum()
            stale = ~np.isfinite(px)
            pb = _funding(cash, long, short, basis, future)
            h, q = _limits(cash, value, future, basis, payable)
            nav = cash+long-short+market+receivable-payable
            fees = trade["trade_fee"]+trade["hedge_fee"]+trade["market_fee"]
            pnl = ordinary_gain+delist_gain+market_gain+hedge_gain+carry-fees
            error = nav-before-pnl
            _need(nav > 0 and abs(error) <= 1e-6 and not held[event].any()
                  and abs(q-(cash+.85*long-1.15*(short+basis)-.10*abs(future))) < 1e-6,
                  (mode, version, date, error))
            yield dict(mode=mode, bps=bps, version=version, date=date,
                       month=date.strftime("%Y-%m"), formation_date=t, execution=int(execution),
                       nav_open=before, nav=nav, pnl=pnl, ret=nav/before-1, error=error,
                       cash_open=cash0, cash=cash, long=long, short=short, market=market,
                       future=future, rf=rf, market_return=mr, hedge_return=fr,
                       stock_gain=ordinary_gain, delist_gain=delist_gain, market_gain=market_gain,
                       hedge_gain=hedge_gain, interest=interest, distribution=distribution,
                       financing=financing, borrow=borrow, post_delist_borrow=post, roll=roll,
                       **trade, new_receivable=new_a, new_payable=new_p,
                       new_retired_basis=new_basis.sum(), new_retired_shares=new_shares.sum(),
                       new_events=new_events, exit_long=exit_long, exit_short=exit_short,
                       receivable=receivable, payable=payable, retired_basis=basis,
                       retired_shares=retired_shares, pending_events=pending, retired_loans=loans,
                       retired_annual_fee=annual,
                       unknown_events=unknown_events, unknown_receivable=unknown_a,
                       unknown_payable=unknown_p, unknown_retired_basis=unknown_basis,
                       stale_long=np.maximum(value[stale], 0.).sum(),
                       stale_short=np.maximum(-value[stale], 0.).sum(),
                       stale_count=np.count_nonzero(held[stale]),
                       missing_return_value=abs(value[~np.isfinite(r)]).sum(),
                       nontradable_value=abs(value[~eligible]).sum(),
                       ba_value=abs(value[tag == BA]).sum(), missing_factor_value=abs(value[~seen]).sum(),
                       **pb, H=h, Q=q, loan_open=loan, shortfall_open=shortage,
                       short_large=shorts[0], short_mid=shorts[1], short_small=shorts[2],
                       retired_basis_open=basis0, retired_annual_fee_open=annual0,
                       market_open=m0, future_open=f0)


def run(out: Path, d, dates, panel, budgets, tier, ordinary, terminal, events, valid):
    """Write the four account histories. No strategy fitting or calendar extension."""
    calendar, ids = d.close.axes
    m, n = len(dates), len(ids)
    _need((m, n) == (130, 10663) and panel.shape == (m, 5, n+1)
          and budgets.shape == (m, 5) and tier.shape == (m, n), "input axes")
    _need(calendar.is_unique and calendar.is_monotonic_increasing and ids.is_unique
          and dates.to_period("M").equals(pd.period_range("2015-01", periods=m, freq="M"))
          and dates.isin(d.rebal).all() and dates[0] == pd.Timestamp("2015-01-30")
          and dates[-1] == pd.Timestamp("2025-10-31"), "formation dates")
    _need(np.isfinite(panel).all() and (budgets >= 0).all() and (budgets[:, 2] == 0).all()
          and np.allclose(budgets.sum(1), 1., rtol=0, atol=1e-10)
          and np.isin(tier, (0, 1, 2)).all(), "targets, budgets or tiers")
    span = calendar.slice_indexer(dates[0], pd.Timestamp("2025-11-28"))
    days = calendar[span]
    starts = days.get_indexer(dates)
    _need(len(days) == 2725 and starts.min() == 0 and days[-1] == pd.Timestamp("2025-11-28")
          and (days[starts+1].to_period("M") == dates.to_period("M")+1).all(),
          "incomplete execution calendar")
    ff = d.ff.loc[days[1:], ["rf", "mkt", "mktrf"]].to_numpy(float)
    _need(ff.shape == (2724, 3) and np.isfinite(ff).all()
          and np.allclose(ff[:, 0]+ff[:, 2], ff[:, 1], rtol=0, atol=1e-10), "FF clock")
    targets = np.einsum("ij,ijk->ik", budgets, panel, dtype=float)
    tier = tier.astype(np.intp, copy=False)
    inputs = ordinary, terminal, events, valid
    _need(all(x.shape == d.close.shape for x in inputs) and
          ordinary.dtype.kind == terminal.dtype.kind == "f" and
          events.dtype.kind == valid.dtype.kind == "b", "daily tape axes/dtypes")
    tape = tuple(x[span] for x in inputs)
    for r, er, event, ok in zip(*tape, strict=True):
        _need(not np.isinf(r).any() and not np.isinf(er).any()
              and not (r < -1).any() and not (er < -1).any()
              and not (np.isfinite(er) & ~event).any() and not (ok & event).any(),
              "daily returns or event eligibility")
    quotes = _quotes(days, ids)
    rows = []
    for mode, bps in (("fixed", 10), ("stress", 20)):
        for version in ("V0", "V10"):
            rows.extend(_account(days, starts, targets, tier, ff, quotes, tape, mode, bps, version))
    frame = pd.DataFrame(rows)
    _need(len(frame) == 4*2724 and not frame.duplicated(["mode", "version", "date"]).any()
          and np.isfinite(frame.select_dtypes(include="number").to_numpy()).all(), "daily output")
    frame.to_csv(out/"daily.csv", index=False, date_format="%Y-%m-%d")
    return frame


def test():
    """Synthetic only. No market files, disk writes or main entry point."""
    days = pd.to_datetime(["2015-01-30", "2015-02-02", "2015-02-27",
                           "2015-03-02", "2015-03-03", "2015-03-04"])
    starts = [0, 2]
    targets = np.array([[.1, -.1, -.05, .02, .03, .05], [0.]*6])
    tier = np.array([[0, 1, 2, 0, 0]]*2)
    ff = np.zeros((5, 3))
    ff[1] = [0., .01, .01]
    price = np.full((6, 5), 10.)
    factor = np.ones_like(price)
    factor[0, 0] = 2.
    price[1:3, 0] = [6., 5.]
    price[2:, 1] = np.nan
    price[3:, :3] = np.nan
    flag = np.where(np.isfinite(price), TR, OTHER)
    flag[1, 3] = BA
    r = np.zeros_like(price)
    r[~np.isfinite(price)] = np.nan
    r[2, 1] = .10
    er = np.full_like(price, np.nan)
    event = np.zeros(price.shape, bool)
    event[3, 1:3] = True
    event[4, 0] = True
    er[3, 2], er[4, 0] = -1., -.25
    valid = (flag == TR) & ~event
    valid[1, 4] = False
    quotes, tape = (price, factor, flag), (r, er, event, valid)

    def simulate(version="V0", bps=10):
        return pd.DataFrame(_account(days, starts, targets, tier, ff, quotes, tape,
                                     "fixed" if bps == 10 else "stress", bps, version))

    def check(actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)

    a = simulate()
    check([a.long[0], a.short[0], a.unfilled[0], a.nav[0]], [120000, 150000, 50000, 999680])
    check([a.stock_gain[1], a.distribution[1], a.stale_short[1], a.hedge_gain[1]],
          [-10000, 20000, 110000, 500])
    check([a.stale_long[2], a.unfilled[2], a.traded[2], a.unknown_payable[2],
           a.retired_basis[2], a.retired_loans[2], a.delist_gain[2]],
          [100000, 100000, 0, 110000, 160000, 2, 50000])
    check([a.receivable[4], a.payable[4], a.pending_events[4], a.unknown_events[4],
           a.post_delist_borrow[4], a.delist_gain[3], a.retired_shares[4]],
          [75000, 110000, 3, 1, (110000*.015+50000*.035)/252, -25000, 15000])
    check(a.nav_open.iloc[1:], a.nav.iloc[:-1])
    check(a.nav, INITIAL+a.pnl.cumsum())
    check(a.free_cash+a.restricted, a.cash+a.loan)
    check(a.H-a.Q, a.retired_basis-a.payable)
    b = simulate("V10", 20)
    check([b.market[0], b.market_fee[0], b.market_gain[1], b.trade_fee[0], b.hedge_fee[0]],
          [100000, 10, 1000, 486, 90])
    check(b.market[2], .1*b.nav[1])
    # Removing later decisions, quotes and events cannot change the first month.
    prefix = list(_account(days[:3], [0], targets[:1], tier[:1], ff[:2],
                           tuple(x[:3] for x in quotes), tuple(x[:3] for x in tape),
                           "fixed", 10, "V0"))
    pd.testing.assert_frame_equal(pd.DataFrame(prefix), a.iloc[:2], check_exact=True)
    # Binding Q from a retired loan, plus a reversal whose close consumes all resources.
    pos, _, _, _, info = _fill(np.zeros(1), np.ones(1), np.ones(1, bool),
                               120., 0., 0., 100., 0., .001,
                               (np.array([100.]), 0., 0., 0., np.zeros(1,bool)), np.ones(1), np.ones(1))
    check([pos[0], info["blocked_stock"], _hedge(100., -100., .05, .001)],
          [5/.151, 100-5/.151, 0.])
    for px in [5.,np.nan]:
        order = _order(100.,0.,np.array([1.,0.]),np.array([px]),np.array([False]),np.array([np.nan]))
        end,_,_,_,info = _fill(np.zeros(1),np.array([5.]),np.array([np.isfinite(px)]),
            500.,0.,0.,0.,0.,.001,order,np.array([2.]),np.array([10.]))
        check([end[0],info["requested"],info["unfilled"],info["traded"]],[0.,100.,100.,0.])
