"""Post-lock diagnostics. Use only registered paths, never rank or select here."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac
from ff6_fiveleg_exposure import ff6_monthly, regress_ff6
from design import TEST, require


def attribution(rows,out):
    ff=ff6_monthly()
    records=[]
    selected=rows.loc[rows["mode"].isin(["fixed","core"]) & rows.month.isin(TEST)]
    for (mode,s),x in selected.groupby(["mode","spec"],sort=False):
        x=x.sort_values("month")
        require(list(x.month)==list(TEST),"attribution calendar")
        dat=pd.PeriodIndex(x.month,freq="M").to_timestamp(how="end")
        mkt=(x.mkt-x.rf).to_numpy(float)
        for portfolio in (["v0"] if mode=="core" else ["v0","v10"]):
            y=pd.Series((x[portfolio]-x.rf).to_numpy(float),index=dat)
            model=sm.OLS(y.to_numpy(),sm.add_constant(mkt)).fit()
            se=np.sqrt(cov_hac(model,nlags=5,use_correction=False)[0,0])
            ffrow=regress_ff6(y,ff,lags=(5,),expected_n=130)[0]
            for name,alpha,err,beta,umd,r2 in [
                ("market",model.params[0],se,model.params[1],np.nan,model.rsquared),
                ("FF6",ffrow["alpha_monthly"],ffrow["alpha_se"],ffrow["beta_mktrf"],
                 ffrow["beta_umd"],ffrow["r2"])]:
                records.append(dict(mode=mode,spec=s,portfolio=portfolio.upper(),model=name,
                    lag=5,alpha_ann=12*alpha,lo=12*(alpha-1.96*err),hi=12*(alpha+1.96*err),
                    market_beta=beta,umd=umd,r2=r2))
    pd.DataFrame(records).to_csv(out/"attribution.csv",index=False)


def overlap(scores,unit,base,dates,variant):
    """Compare executed long and short membership, separately; no futures."""
    data=[]
    for t in dates:
        a=base[t].target.drop("index_future")
        b=unit[t].target.drop("index_future")
        valid=scores.loc[t].dropna()
        item=dict(formation_date=t,variant=variant,n_eligible=len(valid))
        for sign,label in ((1,"long"),(-1,"short")):
            ref=a.index[sign*a>0]
            alt=b.index[sign*b>0]
            require(len(ref)>0 and len(alt)>0,"empty side")
            item[label+"_retained"]=len(ref.intersection(alt))/len(ref)
            item[label+"_count"]=len(alt)
        data.append(item)
    return data
