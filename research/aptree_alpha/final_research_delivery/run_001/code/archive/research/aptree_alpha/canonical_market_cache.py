"""Reusable year-sharded market inputs for Canonical L10, read-only daily source."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from canonical_real_validation import ROOT
from phase46b_keys import resources

CACHE=Path("cache/aptree_alpha/canonical_l10_market_v1")

def aggregate_month(daily,ff):
    """Vectorized sufficient statistics for complete returns and FF3 residual SD."""
    dates=pd.DatetimeIndex(ff.date)
    if daily.duplicated(["permno","date"]).any() or not daily.date.isin(dates).all():
        raise ValueError("Invalid month inputs")
    keys,inv=np.unique(daily.permno.to_numpy(),return_inverse=True)
    returns=daily.tot_ret.to_numpy()
    valid=np.isfinite(returns)&(returns>=-1)&daily.delret.isna().to_numpy()
    n=len(keys)
    def sums(mask,weights):
        return np.bincount(inv[mask],weights=np.asarray(weights)[mask],minlength=n)
    good=np.bincount(inv[valid],minlength=n)
    safe=valid&(returns>-1)
    gross=np.expm1(sums(safe,np.log1p(np.where(safe,returns,0))))
    gross[np.bincount(inv[valid&(returns==-1)],minlength=n)>0]=-1
    gross[good!=len(dates)]=np.nan
    ff=ff.set_index("date").reindex(daily.date)
    factors=np.column_stack([np.ones(len(daily)),ff[["mktrf","smb","hml"]]])
    excess=returns-ff.rf.to_numpy()
    valid=valid&np.isfinite(factors).all(1)&np.isfinite(excess)
    counts=np.bincount(inv[valid],minlength=n)
    xx=np.empty((n,4,4))
    xy=np.column_stack([sums(valid,factors[:,i]*excess) for i in range(4)])
    for i in range(4):
        for j in range(i,4):
            xx[:,i,j]=sums(valid,factors[:,i]*factors[:,j])
            xx[:,j,i]=xx[:,i,j]
    usable=(counts>=15)&(np.linalg.matrix_rank(xx)==4)
    residual=np.full(n,np.nan)
    if usable.any():
        beta=np.linalg.solve(xx[usable],xy[usable,:,None]).squeeze(-1)
        err=sums(valid,excess**2)[usable]-np.einsum("ij,ij->i",xy[usable],beta)
        residual[usable]=np.sqrt(np.maximum(err,0)/(counts[usable]-1))
    vol=(daily.turnover*daily.shrout*1000).to_numpy()
    v=sums(np.isfinite(vol),vol)
    v[(good!=len(dates))|(np.bincount(inv[np.isfinite(vol)],minlength=n)!=good)]=np.nan
    endpoints=daily.loc[daily.date.eq(dates[-1]),["permno","mktcap","prc","shrout"]]
    return pd.DataFrame(dict(permno=keys,strict_return=gross,qualifying_days=good,
                    idio_vol=residual,corrected_volume=v)).merge(endpoints,on="permno",how="left",validate="one_to_one")

def run(years):
    dataset=ds.dataset(ROOT/"CRSP/crsp_clean_daily.parquet")
    ff=pd.read_parquet(ROOT/"CRSP/ff_factors_daily.parquet",columns=["date","rf","mktrf","smb","hml"])
    CACHE.mkdir(parents=True,exist_ok=True)
    for year in years:
        start=time.perf_counter()
        output=CACHE/f"{year}.parquet"
        if output.exists():
            print(year,"checkpoint",flush=True)
            continue
        first=pd.Timestamp(f"{year}-01-01")
        last=pd.Timestamp(f"{year}-12-31")
        year_ff=ff.loc[ff.date.between(first,last)].copy()
        year_ff["month"]=year_ff.date.dt.to_period("M")
        data=dataset.to_table(columns=["permno","date","tot_ret","delret","turnover","shrout","prc","mktcap"],
                   filter=(ds.field("date")>=first)&(ds.field("date")<=last),use_threads=False).to_pandas()
        data["month"]=data.date.dt.to_period("M")
        frames=[]
        for m,month in data.groupby("month"):
            market=aggregate_month(month,year_ff.loc[year_ff.month.eq(m)].drop(columns="month"))
            market.insert(0,"month",str(m))
            frames.append(market)
        result=pd.concat(frames,ignore_index=True)
        if result.duplicated(["permno","month"]).any() or result.month.nunique()!=12:
            raise ValueError("Unexpected output key/calendar")
        stage=output.with_suffix(".tmp")
        result.to_parquet(stage,index=False)
        stage.replace(output)
        print(year,len(result),time.perf_counter()-start,resources()[1],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--years",nargs="+",type=int,required=True)
    run(parser.parse_args().years)
