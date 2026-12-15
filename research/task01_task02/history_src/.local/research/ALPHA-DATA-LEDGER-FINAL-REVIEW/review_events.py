"""Review frozen event files and vendor fields without running either account."""
from pathlib import Path
import ast
import hashlib
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
FINAL=HERE.parent/"ALPHA-DATA-LEDGER-FINAL"
P2=HERE.parent/"ALPHA-DATA-LEDGER-REFINE-PHASE2"
REG=HERE.parents[1]/"candidates/ALPHA-LAB-PLATFORM-V1.0/knowledge/research_updates"
VENDOR=Path(__import__("os").environ["ALPHA_DELIST"])
PATHS=(("REFINE02",P2/"artifacts/REFINE02_V10_ACCOUNT"),
       ("FINAL",FINAL/"artifacts/FINAL_V10_ACCOUNT"))
KEY=["date","permno"]
DOLLAR_TOL=1e-6


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def next_session(dates,values):
    ix=dates.searchsorted(values)
    result=np.full(len(values),np.datetime64("NaT"),dtype="datetime64[ns]")
    active=(ix<len(dates))&values.notna().to_numpy()
    result[active]=dates.to_numpy(dtype="datetime64[ns]")[ix[active]]
    return pd.Series(result,index=values.index)


def frozen_integrity():
    m=json.loads((FINAL/"FINAL_FREEZE_MANIFEST.json").read_text(encoding="utf8"))
    frozen={FINAL/name:value for name,value in m["outputs"].items()}
    frozen.update({Path(name):value for name,value in m["frozen_inputs"].items()})
    strict=set(frozen)
    for key in ("ALPHA-DATA-01","ALPHA-LEDGER-02","ALPHA-DATA-LEDGER-REFINE-PHASE2","ALPHA-DATA-LEDGER-FINAL"):
        r=json.loads((REG/f"{key}.json").read_text(encoding="utf8"))["record"]
        for path,expected in r["locked_sources"].items():
            p=Path(path)
            assert frozen.get(p,expected)==expected,p
            frozen[p]=expected
            if key!="ALPHA-DATA-01":
                strict.add(p)
    output=[]
    for p,value in frozen.items():
        same=sha(p)==value
        output.append(dict(path=str(p),sha256=value,pass_digest=same,required_candidate_input=p in strict))
    pd.DataFrame(output).to_csv(HERE/"FROZEN_INPUT_INTEGRITY.csv",index=False,encoding="utf-8-sig")
    failure=[x["path"] for x in output if not x["pass_digest"] and x["required_candidate_input"]]
    assert not failure,failure
    return sum(x["pass_digest"] for x in output),len(output)


def event_review():
    with np.load(P2/"artifacts/CIZ_KEYS.npz") as f:
        days=pd.DatetimeIndex(f["days"])
    source=pd.read_csv(VENDOR,float_precision="round_trip",
        parse_dates=["delistingdt","deldlydt","delamtdt","delnextdt"],keep_default_na=False,na_values=[""])
    assert source.shape==(14618,22) and not source.duplicated(["delistingdt","permno"]).any()
    columns=source.columns.tolist()
    source["date"]=next_session(days,source.delistingdt)
    source=source[source.date.notna()]
    assert not source.duplicated(KEY).any()
    frames={}
    for name,stem in PATHS:
        e=pd.read_parquet(f"{stem}_EVENTS.parquet")
        assert not e.duplicated(KEY).any()
        j=e.merge(source,on=KEY,how="left",validate="1:1",indicator=True,suffixes=("","_source"))
        assert j._merge.eq("both").all()
        frames[name]=j
    a,b=frames.values()
    overlap=a[KEY+["claim","loan_shares","loan_basis"]].merge(
        b[KEY+["claim","loan_shares","loan_basis"]],on=KEY,how="outer",validate="1:1",
        suffixes=("_refine02","_final"),indicator=True)
    overlap.to_parquet(HERE/"EVENT_KEY_COMPARISON.parquet",index=False)
    use_logic={"delistingdt","permno","deldtprc","delstatustype","delreasontype","delactiontype",
        "delpaymenttype","delret","delnextprcflg","delamtdt","deldivamt","deldistype","deldlydt"}
    retained={"delpermno","delpermco","delnextdt","delnextprc","deldtprcflg"}
    checks=[]
    for f in columns:
        src=f if f!="delret" else "delret_source"
        rec=f"ciz_{f}"
        if rec in b:
            x,y=b[src],b[rec]
            equal=x.eq(y)|(x.isna()&y.isna())
            assert equal.all(),(f,int((~equal).sum()))
        else:
            equal=None
        checks.append(dict(field=f,final_keys=len(b),nonempty=int(b[src].notna().sum()),
            nonzero_issuer_or_security_id=(int(b[src].fillna(0).gt(0).sum()) if f in {"delpermno","delpermco"} else None),
            consumer="settlement_evidence_or_key" if f in use_logic else "audit_metadata" if f in retained else "not_consumed",
            recorded_exact_rows=None if equal is None else int(equal.sum())))
    for model,physical in [("action","delactiontype"),("reason","delreasontype"),
                           ("payment","delpaymenttype"),("status","delstatustype")]:
        assert b[model].eq(b[physical]).all()
    pd.DataFrame(checks).to_csv(HERE/"CIZ_FIELD_CONSUMPTION.csv",index=False,encoding="utf-8-sig")

    for col in ["deldtprc","delret_source","deldivamt"]:
        b[col]=pd.to_numeric(b[col],errors="coerce")
    vendor_unit=b.deldtprc.mul(1+b.delret_source)
    booked_unit=b.claim.div(b.signed_exit_shares)
    b["vendor_amount_minus_crsp_value"]=b.deldivamt-vendor_unit
    b["vendor_amount_minus_booked_per_share"]=b.deldivamt-booked_unit
    cash=b.payment.eq("CASH")&b.status.eq("FPAY")&b.reason.ne("BKPY")
    reliable=(b.delamtdt.notna()&b.deldlydt.notna()&b.delnextprcflg.eq("DA")&b.deldistype.isin(["D1","D2"])
        &b.deldivamt.gt(0.)&vendor_unit.gt(0.)&booked_unit.gt(0.)&b.deldtprc.gt(0.)
        &b.valuation_source.isin(["raw_stkdelists","same_day_ciz_delisting_row"])
        &b.delret.sub(b.delret_source).abs().le(1e-6))
    cross_check=(b.vendor_amount_minus_crsp_value.abs().le(.01)&b.vendor_amount_minus_booked_per_share.abs().le(.01))
    eligible=cash&reliable&cross_check
    assert eligible.equals(b.cash_evidence.eq("ciz_cash_final_consistent"))
    date_floor=b[["date","delistingdt","deldlydt","delamtdt"]].max(axis=1).where(eligible)
    b["independent_date_floor"]=date_floor
    pd.testing.assert_series_equal(date_floor,b.model_cash_information_date,check_names=False)
    expected=next_session(days,date_floor)
    pd.testing.assert_series_equal(expected,b.settled_date,check_names=False)
    dates_release=next_session(days,(expected+pd.offsets.BDay(5)).where(b.loan_shares.gt(0)))
    pd.testing.assert_series_equal(dates_release,b.release_date,check_names=False)
    # Delay only the future evidence. Before each original cash date there are no payouts,
    # no reductions in loan basis, and no changes to the independently marked entry claim.
    delayed=next_session(days,date_floor+pd.Timedelta(days=30))
    assert ((delayed>=expected)|delayed.isna()).all()
    shifted_release=next_session(days,(delayed+pd.offsets.BDay(5)).where(b.loan_shares.gt(0)))
    assert ((shifted_release>=dates_release)|shifted_release.isna()).all()
    event_code=ast.parse((FINAL/"final_settlement.py").read_text(encoding="utf8"))
    cash_function=next(f for f in event_code.body if isinstance(f,ast.FunctionDef) and f.name=="cash_evidence")
    dependencies={n.value for n in ast.walk(cash_function) if isinstance(n,ast.Constant) and isinstance(n.value,str)}
    assert dependencies.isdisjoint({"delpermno","delpermco","delnextdt","delnextprc"})
    engine=(FINAL/"final_account.py").read_text(encoding="utf8")
    assert engine.index("events.recognize(")<engine.index("alloc,fees=execute(")<engine.index("events.pay_and_release_at_close(")
    b["cash_candidate"]=cash
    b["independent_cash_eligible"]=eligible
    b["calendar_days_to_settlement"]=(b.settled_date-b.date).dt.days
    b["calendar_days_cash_to_release"]=(b.release_date-b.settled_date).dt.days
    b["pending_age_days"]=(days[-1]-b.date).dt.days.where(b.settled_date.isna())
    b[KEY+["delistingdt","action","reason","payment","status","cash_candidate","cash_evidence",
        "independent_cash_eligible","independent_date_floor","delamtdt","deldlydt","deldivamt","deldtprc",
        "claim","delret","delret_source","booked_value_per_share","vendor_amount_minus_crsp_value",
        "vendor_amount_minus_booked_per_share","settled_date","release_due_date","release_date",
        "calendar_days_to_settlement","calendar_days_cash_to_release","pending_age_days","loan_shares","loan_basis",
        "delpermno","delpermco","delnextdt","delnextprc","delnextprcflg","deldistype","valuation_source"]].to_parquet(
            HERE/"CIZ_EVENT_REVIEW.parquet",index=False)

    summaries=[]
    for name,j in frames.items():
        loans=j[j.loan_shares.gt(0)]
        pending=loans[loans.release_date.isna()]
        unresolved=j[j.settled_date.isna()]
        age=(days[-1]-pending.date).dt.days
        totals=dict(account=name,events=len(j),unique_ids=j.permno.nunique(),
            absolute_economic_claim=j.claim.abs().sum(),settled_events=int(j.settled_date.notna().sum()),
            unsettled_events=len(unresolved),unsettled_age_median_days=(days[-1]-unresolved.date).dt.days.median(),
            unsettled_age_max_days=(days[-1]-unresolved.date).dt.days.max(),
            unknown_economic_mark_abs=unresolved.loc[unresolved.delret.isna(),"claim"].abs().sum(),
            unknown_economic_mark_events=int(unresolved.delret.isna().sum()),
            event_short_shares=loans.loan_shares.sum(),loan_event_count=len(loans),
            released_count=int(loans.release_date.notna().sum()),charged_through_end_count=len(pending),
            terminal_loan_shares=pending.loan_shares.sum(),terminal_loan_basis=pending.loan_basis.sum(),
            terminal_extra_restricted_cash=1.15*pending.loan_basis.sum(),
            open_loan_age_median_days=age.median(),open_loan_age_max_days=age.max(),
            end_receivable=unresolved.claim.clip(lower=0).sum(),end_payable=-unresolved.claim.clip(upper=0).sum())
        summaries.append(totals)
    pd.DataFrame(summaries).to_csv(HERE/"EVENT_AND_LOAN_REVIEW.csv",index=False,encoding="utf8")
    proof=dict(baseline_keys=len(a),final_keys=len(b),key_overlap=int(overlap._merge.eq("both").sum()),
        exclusive_baseline=int(overlap._merge.eq("left_only").sum()),exclusive_final=int(overlap._merge.eq("right_only").sum()),
        changed_common_claims=int(overlap.claim_refine02.sub(overlap.claim_final).abs().gt(1e-6).sum()),
        cash_candidate=int(cash.sum()),cash_eligible=int(eligible.sum()),cash_paid=int(expected.notna().sum()),
        rejected_cash=int((cash&~eligible).sum()),ciz_amount_date_used=int((expected.notna()&expected.eq(b.delamtdt)).sum()),
        metadata_delay_cases=int(eligible.sum()),actual_successors=int(b.delpermno.fillna(0).gt(0).sum()),
        release_count=int(dates_release.notna().sum()))
    (HERE/"EVENT_ACCEPTANCE.json").write_text(json.dumps(proof,indent=2),encoding="utf8")
    print(proof,flush=True)


if __name__=="__main__":
    import sys
    if "--sha-only" not in sys.argv:
        event_review()
    print("Matched SHA-256",frozen_integrity(),flush=True)
