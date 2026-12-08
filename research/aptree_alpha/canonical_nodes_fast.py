"""Compiled traversal to avoid repeating Python overhead for 35,205 labels."""
import argparse
import time

import numpy as np
import pandas as pd
from numba import njit

from canonical_nodes import UNIQUE, LOOKUP, ROOT, CACHE, PANEL

PARENT=np.array([-1]+[LOOKUP[p[:-1]] for p in UNIQUE[1:]])
AXIS=np.array([0]+[p[-1][0] for p in UNIQUE[1:]])
SIDE=np.array([False]+[p[-1][1] for p in UNIQUE[1:]])
DEPTH=np.array([len(p) for p in UNIQUE])
# Each pair of sibling nodes is adjacent, other than the market root.
assert all(UNIQUE[j][:-1]==UNIQUE[j+1][:-1] and AXIS[j]==AXIS[j+1]
           for j in range(1,len(UNIQUE),2))

@njit
def score(x,cap,ret,rf,parent,axis,depth):
    n=len(depth)
    membership=[np.arange(len(cap),dtype=np.int32)]
    result=np.full((n,8),np.nan)
    for j in range(n):
        if j%2==1:
            cohort=membership[parent[j]]
            take=np.empty(len(cohort),dtype=np.int32)
            vals=np.empty(len(cohort))
            filled=0
            for index in cohort:
                v=x[index,axis[j]]
                if np.isfinite(v):
                    vals[filled]=v
                    take[filled]=index
                    filled+=1
            if filled==0:
                membership.append(take[:0])
                membership.append(take[:0])
            else:
                cutoff=np.median(vals[:filled])
                low=np.empty(filled,dtype=np.int32)
                high=np.empty(filled,dtype=np.int32)
                l=0
                h=0
                for k in range(filled):
                    if vals[k]<=cutoff:
                        low[l]=take[k]
                        l+=1
                    else:
                        high[h]=take[k]
                        h+=1
                membership.append(low[:l])
                membership.append(high[:h])
        current=membership[j]
        result[j,0]=len(current)
        if len(current)==0:
            continue
        valid_weight=0.
        missing_weight=0.
        numerator=0.
        for i in current:
            if np.isfinite(ret[i]):
                valid_weight+=cap[i]
                numerator+=cap[i]*ret[i]
            else:
                missing_weight+=cap[i]
        weight=valid_weight+missing_weight
        missing=missing_weight/weight
        contrib=numerator/weight
        scale=np.sqrt(2.**depth[j])
        result[j,1]=missing
        if missing_weight==0:
            result[j,2]=(contrib-rf)/scale
        if valid_weight>0:
            result[j,3]=(numerator/valid_weight-rf)/scale
        result[j,4]=(contrib-missing-rf)/scale
        result[j,5]=(contrib-.3*missing-rf)/scale
        result[j,6]=(contrib-rf)/scale
        result[j,7]=(contrib+missing-rf)/scale
    return result

def run(end):
    from canonical_features import CANONICAL
    started=time.perf_counter()
    ff=pd.read_parquet(ROOT/"CRSP/ff_factors_daily.parquet",columns=["date","rf"])
    rf=(1+ff.rf).groupby(ff.date.dt.to_period("M")).prod()-1
    CACHE.mkdir(parents=True,exist_ok=True)
    for period in pd.period_range("1985-01",end,freq="M"):
        output=CACHE/f"{period}.npz"
        if output.exists() and period!=pd.Period("1985-01"):
            continue
        frame=pd.read_parquet(PANEL/f"{period}.parquet")
        if not frame.holding.eq(str(period)).all() or frame.permno.duplicated().any():
            raise ValueError("Unqualified formation shard")
        result=score(frame.loc[:,list(CANONICAL)].to_numpy(),frame.LME.to_numpy(),
                     frame.holding_return.to_numpy(),rf.loc[period],PARENT,AXIS,DEPTH)
        if output.exists():
            with np.load(output,allow_pickle=False) as baseline:
                np.testing.assert_allclose(result,baseline["matrix"],atol=5e-13,rtol=0,equal_nan=True)
            print("Independent January 1985 parity PASS",flush=True)
        else:
            tmp=output.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream,month=str(period),matrix=result)
            tmp.replace(output)
        if period.month in (6,12):
            print(period,time.perf_counter()-started,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--end",default="2014-12")
    a=p.parse_args()
    if pd.Period(a.end)>pd.Period("2014-12"):
        raise ValueError("Pre-test engine")
    run(a.end)
