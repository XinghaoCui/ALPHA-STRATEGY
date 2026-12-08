"""Canonical characteristic formulas on cutoff-filtered, dated inputs.

The caller supplies known accounting vintages, effective security links and
validated monthly paths. Missing source components propagate.
"""
import numpy as np
import pandas as pd

CANONICAL=("LME","BEME","r12_2","ST_Rev","LT_Rev","IdioVol","Lturnover","OP","Investment","AC")

def compound_window(monthly, end, count):
    window=monthly.reindex(pd.period_range(end=end,periods=count,freq="M"))
    return float((1+window).prod()-1) if np.isfinite(window).all() else np.nan

def market_characteristics(history, formation, dollar_me, previous_price,
                           daily_factors, daily_excess, monthly_volume, shares,
                           minimum_idio_days=15):
    """The IdioVol month window/minimum are explicit provisional conventions."""
    formation=pd.Period(formation,freq="M")
    if not history.index.is_unique:
        raise ValueError("Duplicate characteristic history months")
    if len(history) and max(history.index)>formation:
        raise ValueError("Post-formation return in characteristics")
    if not daily_factors.index.equals(daily_excess.index):
        raise ValueError("Daily factor and return mismatch")
    if len(daily_excess) and not (daily_excess.index.to_period("M")==formation).all():
        raise ValueError("IdioVol input outside formation month")
    sample=daily_factors[["mktrf","smb","hml"]].assign(excess=daily_excess)
    sample=sample.loc[np.isfinite(sample).all(axis=1)]
    idio=np.nan
    if len(sample)>=minimum_idio_days:
        matrix=np.column_stack((np.ones(len(sample)),sample.iloc[:,:3]))
        y=sample.excess.to_numpy()
        coef,_,rank,_=np.linalg.lstsq(matrix,y,rcond=None)
        if rank==matrix.shape[1]:
            idio=np.std(y-matrix@coef,ddof=1)
    momentum=(compound_window(history,formation-1,11) if previous_price>0 and dollar_me>0 else np.nan)
    return dict(LME=dollar_me if dollar_me>0 else np.nan,r12_2=momentum,
                ST_Rev=history.get(formation,np.nan),LT_Rev=compound_window(history,formation-12,48),
                IdioVol=idio,Lturnover=monthly_volume/shares if shares>0 else np.nan)

def accounting_characteristics(current, previous, december_me, formation):
    """Use fiscal-end as-of cutoff plus annual six-month availability."""
    formation=pd.Timestamp(formation)
    fiscal_year=formation.year-1 if formation.month>=6 else formation.year-2
    annual_reports=[(current,fiscal_year)]
    if previous is not None:
        annual_reports.append((previous,fiscal_year-1))
    for report, year in annual_reports:
        date=pd.Timestamp(report["datadate"])
        if date.year!=year or date+pd.DateOffset(months=6)>formation or any(
                pd.notna(report.get(label)) and pd.Timestamp(report[label])>formation
                for label in ("pdate","fdate")):
            raise ValueError("Unqualified annual report")
    def first(record,keys,default=np.nan):
        return next((float(record[label]) for label in keys if pd.notna(record.get(label))),default)
    preferred=first(current,("pstkrv","pstkl","pstk"),0)
    equity=first(current,("seq",))
    if not np.isfinite(equity):
        equity=first(current,("ceq",))+preferred
    if not np.isfinite(equity):
        equity=float(current["at"]-current["lt"])
    book=equity+first(current,("txditc",),0)-preferred
    def working_capital(report):
        return report["act"]-report["che"]-report["lct"]-report["dlc"]-report["txp"]
    current_shares=current["csho"]*current["ajex"]
    prior_shares=previous["csho"]*previous["ajex"] if previous is not None else np.nan
    accrual=np.nan
    if current_shares>0 and prior_shares>0 and book>0:
        accrual=(working_capital(current)/current_shares-
                 working_capital(previous)/prior_shares)/(book/current_shares)
    return dict(BEME=book/december_me if book>0 and december_me>0 else np.nan,
          OP=(current["revt"]-current["cogs"]-current["xint"]-current["xsga"])/book if book>0 else np.nan,
          Investment=current["at"]/previous["at"]-1 if previous is not None and previous["at"]>0 else np.nan,AC=accrual)

def check():
    formation=pd.Period("2014-06")
    returns=pd.Series(.01,index=pd.period_range(end=formation,periods=60,freq="M"))
    rng=np.random.default_rng(2)
    dates=pd.bdate_range("2014-06-01","2014-06-30")
    factors=pd.DataFrame(rng.normal(size=(len(dates),3)),index=dates,columns=["mktrf","smb","hml"])
    market=market_characteristics(returns,formation,100,5,factors,factors.mktrf*.2,1000,100)
    np.testing.assert_allclose([market["r12_2"],market["LT_Rev"]],[1.01**11-1,1.01**48-1])
    assert market["IdioVol"]<1e-10
    a=dict(datadate="2013-12-31",at=100,lt=50,seq=50,pstk=5,revt=80,cogs=35,xint=5,
           xsga=10,csho=20,ajex=1,act=35,che=8,lct=9,dlc=3,txp=1)
    b=dict(a,datadate="2012-12-31",at=80,act=30)
    accounting=accounting_characteristics(a,b,100,"2014-06-30")
    np.testing.assert_allclose(list(accounting.values()),[.45,30/45,.25,5/45])
    assert set(market)|set(accounting)==set(CANONICAL)
    gapped=returns.drop(formation-3)
    assert np.isnan(market_characteristics(gapped,formation,100,5,factors,factors.mktrf,1000,100)["r12_2"])
    try:
        accounting_characteristics(dict(a,pdate="2014-07-01"),b,100,"2014-06-30")
    except ValueError:
        pass
    else:
        raise AssertionError("Late annual information was used")
    print("PASS: L10 formulas, windows, missing observations and reporting cutoff synthetic checks")

if __name__=="__main__":
    check()

