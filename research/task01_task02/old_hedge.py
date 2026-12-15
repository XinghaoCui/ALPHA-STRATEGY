from ledger import np,HEDGE_FEE
def old(margin_equity,cash,market_transfer,market_fee,mark_val,future,rb_future):
    available_hedge=max(0., (margin_equity-market_transfer-market_fee-.15*abs(mark_val).sum())/(.1+HEDGE_FEE))
    max_hedge=max(abs(future),available_hedge)
    fut_goal=np.clip(rb_future,-max_hedge,max_hedge)
    hedge_fee=HEDGE_FEE*abs(fut_goal-future)
    future=fut_goal;cash-=hedge_fee
    return future,cash,hedge_fee
