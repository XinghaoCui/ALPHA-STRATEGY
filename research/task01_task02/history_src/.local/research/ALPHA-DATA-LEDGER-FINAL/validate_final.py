"""Focused acceptance checks for cash evidence and the actual truncated account."""
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from run_final import OUT,FINAL,load_inputs,pd,np
from final_settlement import FinalSettlement


def unit_checks():
    days=pd.bdate_range("2025-01-30",periods=15)
    key=(days[0],7)
    clean={"delamtdt":days[2],"deldlydt":days[3],"source_date":days[0],"deldivamt":100.,
           "delpermno":0,"delpermco":0,"delnextdt":pd.NaT,"delnextprc":np.nan,"delnextprcflg":"DA",
           "deldtprc":100.,"deldtprcflg":"TR","deldistype":"D1","delret":0.,
           "delactiontype":"MER","delreasontype":"UNAV","delpaymenttype":"CASH","delstatustype":"FPAY"}

    def recognize(amount):
        state=FinalSettlement("FINAL",days,{key:{**clean,"deldivamt":amount}})
        state.recognize(0,np.array([7]),{0:("MER","UNAV","CASH","FPAY","raw_stkdelists",0.)},
                        np.array([True]),np.array([-100.]),np.array([-1.]),np.array([1.]),
                        np.array([100.]),np.array([100.]),np.array([.015]))
        return state

    state=recognize(100.)
    no_match=recognize(23.)
    for p in range(3):
        assert state.net==-100. and state.loan_basis==100.
        assert not state.pay_and_release_at_close(p) and not no_match.pay_and_release_at_close(p)
    assert state.pay_and_release_at_close(3)==-100.
    assert state.net==0. and state.loan_basis==100.
    opening_loan_fee=state.post_borrow()
    for p in range(4,8):
        assert not state.pay_and_release_at_close(p) and state.post_borrow()==opening_loan_fee
    assert not state.pay_and_release_at_close(8)
    assert state.net==0. and state.loan_basis==0. and state.post_borrow()==0.
    assert state.events[0]["release_date"]==days[8]
    assert not state.pay_and_release_at_close(8) and state.net==0.
    assert no_match.events[0]["cash_evidence"]=="per_share_value_conflict"
    for p in range(3,len(days)):
        assert not no_match.pay_and_release_at_close(p) and no_match.loan_basis==100.


def actual_prefix():
    from final_account import account
    market,instr,fixed,w,vendor=load_inputs()
    long_run=pd.read_parquet(OUT/f"{FINAL}_DAILY.parquet")
    month=long_run.month.iloc[0]
    cutoff=long_run[long_run.month.eq(month)].date.iloc[-1]
    i=market.days.get_loc(cutoff)
    earlier=copy(market)
    earlier.days=market.days[:i+1]
    earlier.raw_ret=market.raw_ret[:i+1-market.row0]
    earlier.raw_flag=market.raw_flag[:i+1-market.row0]
    earlier.events={k:v for k,v in market.events.items() if k<=i}
    truncated={k:v for k,v in vendor.items() if k[0]<=cutoff}
    original_inputs=instr[instr.date.eq(fixed.index[0])]
    with TemporaryDirectory(prefix="alpha_final_prefix_") as name:
        target=Path(name)
        account("FINAL","V10_ACCOUNT",earlier,original_inputs,fixed.iloc[:1],w.iloc[:1],target,truncated,limit=1)
        for kind in ["DAILY","ORDERS","INVENTORY","EVENTS"]:
            a=pd.read_parquet(target/f"{FINAL}_{kind}.parquet").reset_index(drop=True)
            b=pd.read_parquet(OUT/f"{FINAL}_{kind}.parquet",filters=[("date","<=",cutoff)]).reset_index(drop=True)
            if kind=="EVENTS":
                # Due dates are recorded even when beyond the truncated sample.
                for col in ["settled_date","release_date"]:
                    a[col]=pd.to_datetime(a[col])
                    b[col]=pd.to_datetime(b[col]).where(pd.to_datetime(b[col]).le(cutoff))
                b["release_due_date"]=pd.to_datetime(b.release_due_date).where(b.settled_date.notna())
                b.loc[b.settled_date.isna()&b.loan_shares.gt(0),"release_policy"]="unresolved_through_sample"
            exact=b.select_dtypes(exclude="floating").columns
            floating=b.select_dtypes(include="floating").columns
            pd.testing.assert_frame_equal(a[exact],b[exact],check_exact=True,check_dtype=False)
            pd.testing.assert_frame_equal(a[floating],b[floating],check_exact=False,check_dtype=False,rtol=0,atol=1e-8)
    return int(long_run.month.eq(month).sum())


if __name__=="__main__":
    unit_checks()
    sessions=actual_prefix()
    results=pd.DataFrame([dict(check="cash information floor, no cash P&L, post-close release, conflict remains open",
                              status="PASS"),dict(check="actual FINAL truncated daily, inventory, orders and events",
                              status="PASS",sessions=sessions)])
    results.to_csv(OUT/"FINAL_REGRESSION.csv",index=False,encoding="utf-8-sig")
