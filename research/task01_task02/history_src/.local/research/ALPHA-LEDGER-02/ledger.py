"""Fixed-clock PB share and cash ledger for V10-LEDGER02."""
import numpy as np

STOCK_FEE = .001
MARKET_FEE = .0001
HEDGE_FEE = .001


def stock_mark(hold, previous, split, quote, total, event, exit_return):
    """The H6 return/mark bridge, with delisting transferred to a locked claim."""
    before = hold.sum(axis=0) * previous
    shares = hold * split
    use_quote = np.isfinite(quote) & (quote > 0)
    usable_ret = np.isfinite(total)
    mark = np.where(use_quote, quote, previous / split)
    price_value = shares.sum(axis=0) * mark
    pnl = np.where(usable_ret, before * np.nan_to_num(total), price_value - before)
    distributions = before + pnl - price_value
    # If the mark is unavailable, a reported return updates valuation only.
    update = ~use_quote & usable_ret & (mark > 0) & (total >= -1)
    mark[update] *= 1 + total[update]
    distributions[update] = 0
    price_value = shares.sum(axis=0) * mark
    claim = np.where(event, price_value * (1 + np.nan_to_num(exit_return)), 0.)
    shares[:, event] = 0
    return shares, mark, distributions, claim, pnl + claim - np.where(event, price_value, 0.)


def net_orders(goals, shares):
    demand = goals - shares
    pos = np.maximum(demand, 0)
    neg = np.maximum(-demand, 0)
    longs, shorts = pos.sum(axis=0), neg.sum(axis=0)
    crossed = np.minimum(longs, shorts)
    pos_scale = np.divide(crossed, longs, out=np.zeros_like(crossed), where=longs>0)
    neg_scale = np.divide(crossed, shorts, out=np.zeros_like(crossed), where=shorts>0)
    internal = pos*pos_scale - neg*neg_scale
    return demand, internal, demand-internal


def margin(stock_values, futures):
    return .15 * np.abs(stock_values).sum() + .10 * abs(futures)


def execute(shares, external, mark, eligible, equity, futures):
    """Execute position reductions first, then uniformly ration risk-increasing orders."""
    qty = external.sum(axis=0)
    held = shares.sum(axis=0)
    allowed = np.where(eligible, qty, 0.)
    reduce = np.where(allowed*held<0, np.copysign(np.minimum(abs(held), abs(allowed)), allowed), 0.)
    grow = allowed - reduce
    reduced_stock = (held+reduce)*mark
    reduced_fee = STOCK_FEE * abs(reduce*mark).sum()
    need = margin(reduced_stock, futures)
    increment = (.15+STOCK_FEE)*abs(grow*mark).sum()
    scale = np.clip((equity-reduced_fee-need)/increment, 0., 1.) if increment else 0.
    fill = reduce + scale*grow
    ratio = np.divide(fill, qty, out=np.zeros_like(fill), where=np.abs(qty)>1e-12)
    return external*ratio, np.abs(fill*mark)*STOCK_FEE


def pb(cash, stock_value, futures, rate, rf):
    l = np.maximum(stock_value, 0).sum()
    shorts = np.maximum(-stock_value, 0)
    s = shorts.sum()
    need = max(0., s + .15*s + .10*abs(futures) - cash)
    loan = min(.85*l, need)
    shortage = need-loan
    # The four disjoint PB interest pools sum to cash plus the modeled loan.
    free = cash + loan - 1.15*s - .10*abs(futures)
    interest = (free+s+.15*s+.10*abs(futures))*rf
    fin = loan*(rf+.005/252) + shortage*.005/252
    borrow = .98 * np.dot(shorts, rate)/252
    penalty = .0004 * s/252
    return loan, free, s, shortage, interest, fin, borrow, penalty
