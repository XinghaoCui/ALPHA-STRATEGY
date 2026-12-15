"""Prospective limits, in USD. C is net cash including restricted balances."""
import math
import numpy as np
from ledger import margin, MARKET_FEE, HEDGE_FEE, STOCK_FEE


def limits(cash, stock, future, basis, payable):
    h = cash + stock.sum() - payable - .15*basis - margin(stock, future)
    return h, h - basis + payable


def transfer(request, h, q, due):
    if request <= 0:
        return request
    return min(request, max(0., min(h, q-due))/(1+MARKET_FEE))


def hedge(old, target, resources):
    # Resources exclude all non-futures commitments and include old IM once.
    cost = lambda x: .10*abs(x) + HEDGE_FEE*abs(x-old)
    if cost(target) <= resources:
        return target
    if old*target > 0:
        if abs(target) <= abs(old):  # pure reduction even with inherited deficit
            return target
        cap = (resources + HEDGE_FEE*abs(old))/(.10+HEDGE_FEE)
        if cap <= abs(old):
            return old
    else:
        # Close leg is always risk reducing. Never reopen on a deficit.
        cap = (resources - HEDGE_FEE*abs(old))/(.10+HEDGE_FEE)
        if cap <= 0:
            return 0.
    f = math.copysign(min(abs(target), cap), target)
    for _ in range(4):
        if cost(f) <= resources:
            return f
        f = math.nextafter(f, 0.)
    return old if old*target > 0 else 0.


def execute(shares, external, mark, eligible, cash, future, basis, payable, due, trace):
    held = shares.sum(axis=0)
    qty = external.sum(axis=0)
    allowed = np.where(eligible, qty, 0.)
    red = np.where(allowed*held<0, np.copysign(np.minimum(abs(held), abs(allowed)), allowed), 0.)
    grow = allowed-red
    cut = abs(red*mark).sum()
    left = cash - red@mark - STOCK_FEE*cut
    h, q = limits(left, (held+red)*mark, future, basis, payable)
    inc = abs(grow*mark).sum()
    right = (.15+STOCK_FEE)*inc
    cap = min(h, q-due)
    scale = min(1., max(0., cap/right)) if right else 0.
    if 0 < scale < 1:
        scale = math.nextafter(scale, 0.)
    fill = red + scale*grow
    ratio = np.divide(fill, qty, out=np.zeros_like(fill), where=abs(qty)>1e-12)
    trace.update(reduction=cut, growth=inc, H_left=h, Q_left=q, due=due, left=cap, right=right,
                 scale=scale, tight='H' if h<q-due else 'Q_due' if due else 'Q',
                 blocked_stock=inc*(1-scale), H_project=h-scale*right, Q_project=q-scale*right,
                 inherited_deficit=min(0., cap))
    return external*ratio, abs(fill*mark)*STOCK_FEE


def tools(cash, stock, f0, basis, payable, due, request, target, trace):
    h,q = limits(cash, stock, f0, basis, payable)
    m = transfer(request,h,q,due)
    mf = abs(m)*MARKET_FEE
    h1,q1 = h-m-mf,q-m-mf
    total = min(h1,q1-due)+.1*abs(f0)
    f = hedge(f0,target,total)
    fee = abs(f-f0)*HEDGE_FEE
    delta = .1*(abs(f)-abs(f0))+fee
    trace.update(H_entry=h,Q_entry=q,market_request=request,market_fill=m,market_fee=mf,
                 H_market=h1,Q_market=q1,marked_future=f0,future_request=target,
                 total_for_future=total,future_fill=f,hedge_fee=fee,
                 H_hedge=h1-delta,Q_hedge=q1-delta,market_block=abs(m-request),
                 hedge_block=abs(f-target))
    return m,mf,f,fee
