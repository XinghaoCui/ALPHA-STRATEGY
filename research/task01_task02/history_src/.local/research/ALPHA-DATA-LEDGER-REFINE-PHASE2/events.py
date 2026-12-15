"""CIZ dated events and independent economic claims/stock-loan obligations."""
import numpy as np
import pandas as pd

BAD_REASONS = set("UNAV MVOT MTMK SHLD LP INSC INSF CORQ DERE BKPY OFFRE DELQ FARG".split())
POLICY = dict(R1=(False,False),R2=(True,False),R3=(True,True),
              B=(True,True),C=(True,True),D=(True,True))


def payment_kind(code):
    code = str(code)
    if code=="CASH":
        return "cash"
    if code in {"STK","USTK"}:
        return "stock"
    if code in {"CST","CSHN","CNC","SNC","USNC","COP","CUS","SOP"}:
        return "mixed"
    if code in {"OP","NCOP"}:
        return "other_property"
    return "unknown_or_price"


def is_loss_proxy(action,reason,payment,status):
    return (action,payment,status)==("GDR","PRCF","VCL") and reason in BAD_REASONS


def apply_flag(ret, flag):
    """CIZ Y carries delisting return, N carries ordinary return."""
    return np.where(flag==1,ret,np.nan),np.where(flag==2,ret,np.nan)


class Settlement:
    def __init__(self, path, days):
        self.strict, self.active = POLICY.get(path,(True,True))
        self.full_tier=path not in POLICY
        self.days=days
        self.events=[]
        self.receipts={}
        self.claim_pos=self.claim_neg=self.unknown=0.
        self.loan_basis=self.loan_rate_basis=0.
        self.cash_in=self.cash_out=0.

    @property
    def net(self):
        return self.claim_pos+self.claim_neg

    def collateral_claim(self):
        return self.claim_neg if self.strict else min(self.net,0.)

    def pay(self, day):
        """Move a signed claim into cash exactly once at simulated close."""
        payment=0.
        for event in self.receipts.pop(day,[]):
            claim=event["claim"]
            self.claim_pos-=max(claim,0.)
            self.claim_neg-=min(claim,0.)
            self.cash_in+=max(claim,0.)
            self.cash_out+=max(-claim,0.)
            event["settled_date"]=self.days[day]
            payment+=claim
        return payment

    def recognize(self, day, ids, metadata, event, claim, before_qty, split, mark, previous, rate):
        for j in np.flatnonzero(event & (np.abs(before_qty)>1e-12)):
            action,reason,pay,status,source,er=metadata[j]
            value=float(claim[j])
            self.claim_pos+=max(value,0.)
            self.claim_neg+=min(value,0.)
            known=np.isfinite(er) and source not in {"same_day_reference_imputation"}
            self.unknown+=abs(value) if not np.isfinite(er) else 0.
            kind=payment_kind(pay)
            # Book value and estimated loan collateral are independent. Use last
            # pre-event mark where event-day price is unavailable or already zero.
            unit_mark=max(0.,mark[j] if mark[j]>0 else previous[j]/split[j])
            short_qty=max(-before_qty[j]*split[j],0.)
            basis=short_qty*unit_mark
            row=dict(date=self.days[day],permno=int(ids[j]),action=action,reason=reason,payment=pay,status=status,
                 payment_kind=kind,valuation_source=source,delret=er,claim=value,
                 signed_exit_shares=before_qty[j]*split[j],loan_shares=short_qty,
                 loan_unit_mark=unit_mark,loan_basis=basis,annual_tier=rate[j],
                 settled_date=pd.NaT,cash_proxy_date=pd.NaT,
                 release_date=pd.NaT,release_policy="unresolved_through_sample" if short_qty else "none")
            if self.active and short_qty:
                self.loan_basis+=basis
                self.loan_rate_basis+=basis*rate[j]
            # Settlement is conditional on a cash-only final classification and
            # observed economic value. It never closes a securities loan.
            if self.active and known and kind=="cash" and status=="FPAY" and value:
                date=self.days[day]+pd.offsets.BDay(5)
                due=self.days.searchsorted(date)
                row["cash_proxy_date"]=date
                self.receipts.setdefault(due,[]).append(row)
            self.events.append(row)

    def pb_cash(self,cash):
        return cash-1.15*self.loan_basis

    def post_borrow(self):
        return (self.loan_rate_basis if self.full_tier else
                .98*self.loan_rate_basis+.0004*self.loan_basis)/252
