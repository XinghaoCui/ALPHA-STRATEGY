"""CIZ event evidence, close-of-day cash transfers and conditional stock-loan release."""
import hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from events import Settlement, payment_kind

SOURCE=Path(__import__("os").environ["ALPHA_DELIST"])
SOURCE_SHA="13f862a0a0db0e35759288695381d7587a6bdfd5ae2b06d2a49457abd47e51bf"
PER_SHARE_TOL=.01
DATES=("delistingdt","delamtdt","deldlydt","delnextdt")
PAYOUT_FIELDS=("delamtdt","deldivamt","delpermno","delpermco","delnextdt","delnextprc",
               "delnextprcflg","deldtprc","deldtprcflg","deldistype","deldlydt","delret")


def vendor_events(days, frozen=None):
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==SOURCE_SHA
    data=pd.read_csv(SOURCE,parse_dates=list(DATES),float_precision="round_trip")
    assert data.shape==(14618,22) and not data.duplicated(["permno","delistingdt"]).any()
    data["source_date"]=data.delistingdt
    ix=days.searchsorted(data.delistingdt)
    data=data.loc[ix<len(days)].copy()
    data["date"]=days[ix[ix<len(days)]]
    assert not data.duplicated(["permno","date"]).any()
    if frozen is not None:
        matched=frozen.merge(data,on=["permno","date"],validate="1:1",
                             suffixes=("","_ciz"),how="inner")
        assert len(matched)==len(frozen)==1695
        for old,new in [("action","delactiontype"),("reason","delreasontype"),
                        ("payment","delpaymenttype"),("status","delstatustype")]:
            assert matched[old].eq(matched[new]).all(),(old,new)
    return {(r.date,int(r.permno)):r._asdict() for r in data.itertuples(index=False)}


def cash_evidence(metadata, row):
    """Pay the recognized claim only when source and ledger valuations agree."""
    if metadata is None:
        return "source_key_missing",None,np.nan,np.nan
    a=metadata
    amount=a["deldivamt"]
    value=a["deldtprc"]*(1+a["delret"])
    unit=row["claim"]/row["signed_exit_shares"]
    if row["payment"]!="CASH" or row["status"]!="FPAY" or row["reason"]=="BKPY":
        return "noncash_incomplete_or_bankruptcy",None,value,unit
    if (a["delpaymenttype"],a["delstatustype"],a["delactiontype"],a["delreasontype"])!=(
            row["payment"],row["status"],row["action"],row["reason"]):
        return "ciz_classification_conflict",None,value,unit
    if not (pd.notna(a["delamtdt"]) and pd.notna(a["deldlydt"])):
        return "amount_or_record_date_missing",None,value,unit
    if (a["delnextprcflg"]!="DA" or a["deldistype"] not in {"D1","D2"}
            or not np.isfinite([amount,value,unit,row["delret"]]).all()
            or not (min(amount,value,unit,a["deldtprc"])>0)
            or row["valuation_source"] not in {"raw_stkdelists","same_day_ciz_delisting_row"}
            or not np.isclose(row["delret"],a["delret"],rtol=0,atol=1e-6)):
        return "incomplete_cash_valuation",None,value,unit
    if abs(amount-value)>PER_SHARE_TOL or abs(amount-unit)>PER_SHARE_TOL:
        return "per_share_value_conflict",None,value,unit
    date=max(row["date"],a["source_date"],a["delamtdt"],a["deldlydt"])
    return "ciz_cash_final_consistent",date,value,unit


class FinalSettlement(Settlement):
    def __init__(self,path,days,vendor):
        super().__init__(path,days)
        assert path=="FINAL" and self.full_tier and self.strict
        self.vendor=vendor
        self.releases=defaultdict(list)
        self.released_basis=0.

    def recognize(self,day,ids,metadata,event,claim,before_qty,split,mark,previous,rate):
        for j in np.flatnonzero(event & (np.abs(before_qty)>1e-12)):
            action,reason,pay,status,source,er=metadata[j]
            value=float(claim[j])
            signed=before_qty[j]*split[j]
            unit_mark=max(0.,mark[j] if mark[j]>0 else previous[j]/split[j])
            short_qty=max(-signed,0.)
            basis=short_qty*unit_mark
            self.claim_pos+=max(value,0.)
            self.claim_neg+=min(value,0.)
            self.unknown+=abs(value) if not np.isfinite(er) else 0.
            self.loan_basis+=basis
            self.loan_rate_basis+=basis*rate[j]
            date=self.days[day]
            row=dict(date=date,permno=int(ids[j]),action=action,reason=reason,payment=pay,status=status,
                payment_kind=payment_kind(pay),valuation_source=source,delret=er,claim=value,
                signed_exit_shares=signed,loan_shares=short_qty,loan_unit_mark=unit_mark,
                loan_basis=basis,annual_tier=rate[j],settled_date=pd.NaT,cash_proxy_date=pd.NaT,
                release_date=pd.NaT,release_due_date=pd.NaT,
                release_policy="unresolved_through_sample" if short_qty else "none")
            packet=self.vendor.get((date,int(ids[j])))
            row.update({f"ciz_{f}":packet[f] if packet is not None else (pd.NaT if f in DATES else None)
                        for f in PAYOUT_FIELDS})
            verdict,eligible,vendor_value,book_unit=cash_evidence(packet,row)
            row.update(cash_evidence=verdict,ciz_derived_value_per_share=vendor_value,booked_value_per_share=book_unit,
                       model_cash_information_date=pd.NaT if eligible is None else eligible)
            if eligible is not None:
                due=self.days.searchsorted(eligible)
                row["cash_proxy_date"]=eligible
                self.receipts.setdefault(due,[]).append(row)
            self.events.append(row)

    def pay_and_release_at_close(self,day):
        """New cash and released collateral become available after the close's orders."""
        for row in self.receipts.get(day,[]):
            if row["loan_shares"]>0:
                due=self.days[day]+pd.offsets.BDay(5)
                release=self.days.searchsorted(due)
                row["release_due_date"]=due
                row["release_policy"]="conditional_cash_plus_five_weekdays"
                self.releases[release].append(row)
        cash=self.pay(day)
        self.released_basis=0.
        for row in self.releases.pop(day,[]):
            assert pd.notna(row["settled_date"]) and pd.isna(row["release_date"])
            basis=row["loan_basis"]
            self.loan_basis-=basis
            self.loan_rate_basis-=basis*row["annual_tier"]
            self.released_basis+=basis
            row["release_date"]=self.days[day]
        return cash
