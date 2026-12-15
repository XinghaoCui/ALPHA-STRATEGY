"""Materialize the Phase 2 account code from the frozen engine."""
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"ALPHA-LEDGER-02/run_ledger02.py"


def build():
    old=SOURCE.read_text(encoding="utf-8")
    block=old[old.index("def account("):old.index("\ndef main():")]

    def change(a,b):
        nonlocal block
        assert block.count(a)==1,a
        block=block.replace(a,b)

    change("fixed, w5, out):","fixed, w5, out, limit=None):")
    change('budget_values=w5[BUDGET] if path=="L2" else original_budget','budget_values=w5[BUDGET]')
    change("cash=INITIAL; claim_balance=np.zeros(n); unknown=np.zeros(n)","cash=INITIAL; events=Settlement(path,dates)")
    change('key="old" if path=="L0" or (path=="L1F" and leg=="K9") else "new"','key="new"')
    change('for m,(t,target_month) in enumerate(instructions.groupby("date")):',
           'for m,(t,target_month) in enumerate(instructions.groupby("date")):\n            if limit is not None and m>=limit: break')
    change("+claim_balance.sum()","+events.net")
    change("loan,free,proceeds,shortage,interest,fin,borrow,penalty=pb(cash,old_stock,future,current_rate,rf)",
           """loan,free,proceeds,shortage,_,fin,borrow,penalty=pb(events.pb_cash(cash),old_stock,future,current_rate,rf)
                interest=(cash+loan)*rf
                if events.full_tier:
                    borrow=borrow/.98
                    penalty=0.
                post_borrow=events.post_borrow()
                open_loan_basis=events.loan_basis
                full_tier_borrow=(np.dot(np.maximum(-old_stock,0),current_rate)+events.loan_rate_basis)/252""")
    change("cash+=interest-fin-borrow-penalty-roll+hedgain","cash+=interest-fin-borrow-penalty-post_borrow-roll+hedgain")
    change("""                claim_balance+=claim
                unknown+=np.where(event&~np.isfinite(er),np.abs(claim),0)""",
           """                events.recognize(day,names,market.session_metadata,event,claim,carry.sum(axis=0),
                                 sp,marks,last_marks,current_rate)
                settlement=events.pay(day)
                cash+=settlement
                loan_margin=.15*events.loan_basis""")
    change("+min(claim_balance.sum(),0.)","+events.collateral_claim()-loan_margin")
    change("net_claim=claim_balance.sum()","net_claim=events.net")
    change("-borrow-penalty-roll+hedgain+mktgain","-borrow-penalty-post_borrow-roll+hedgain+mktgain")
    change("daily_pb=pb(cash,val,future,current_rate,0.)","daily_pb=pb(events.pb_cash(cash),val,future,current_rate,0.)")
    change("distribution=dist.sum(),claims_created=claim.sum(),claim_cash_received=0.,\n                                 claims=net_claim,gross_claims=abs(claim_balance).sum(),unknown_claims=unknown.sum(),",
           """distribution=dist.sum(),claims_created=claim.sum(),claim_cash_received=settlement,
                                 claims=net_claim,gross_claims=events.claim_pos-events.claim_neg,unknown_claims=events.unknown,
                                 positive_claims=events.claim_pos,negative_claims=events.claim_neg,
                                 collateral_equity=equity-market_value-(events.claim_pos if events.strict else max(events.net,0)),
                                 buying_power=equity-market_value-(events.claim_pos if events.strict else max(events.net,0))-margin(val,future)-loan_margin,
                                 post_delist_borrow=post_borrow,retired_short_collateral=events.loan_basis,
                                 retired_short_collateral_open=open_loan_basis,full_tier_borrow=full_tier_borrow,
                                 cumulative_cash_in=events.cash_in,cumulative_cash_out=events.cash_out,""")
    change("proceeds=daily_pb[2],shortfall=daily_pb[3],required_margin=margin(val,future),",
           "proceeds=daily_pb[2],shortfall=daily_pb[3],required_margin=margin(val,future)+loan_margin,")
    change("assert df.date.equals(pd.Series(calendar.index)) and df.month.nunique()==130",
           """assert df.date.equals(pd.Series(calendar.index[:len(df)]))
    assert df.month.nunique()==(limit or 130)
    pd.DataFrame(events.events).to_parquet(out/f"{path}_{mode}_EVENTS.parquet",index=False)""")
    header='''"""Phase 2 derivative of the frozen LEDGER02 stock/PB account."""
from events import Settlement
from run_ledger02 import (np, pd, BASE, LEGS, BUDGET, INITIAL, TOL, csv, Writer,
                          stock_mark, net_orders, pb, margin, execute, MARKET_FEE, HEDGE_FEE)


'''
    (HERE/"phase2_account.py").write_text(header+block,encoding="utf-8")


if __name__=="__main__":
    build()
