"""Canonical node cache: exact semantic reuse across 36 subspaces."""
import argparse
from itertools import combinations
from pathlib import Path
import time

import numpy as np
import pandas as pd

from canonical_real_validation import CANONICAL, SUBSPACES, ROOT, paths, node_values
from canonical_panel_cache import PANEL

CACHE=Path("cache/aptree_alpha/canonical_l10_nodes_v1")
LOCAL=paths()
SCHEMAS=[tuple(CANONICAL.index(c) for c in ("LME",*pair)) for pair in SUBSPACES]
GROUPS=[tuple(tuple((triplet[axis],side) for axis,side in path) for path in LOCAL)
        for triplet in SCHEMAS]
UNIQUE=sorted(set().union(*GROUPS),key=lambda p:(len(p),p))
LOOKUP={path:j for j,path in enumerate(UNIQUE)}
GROUP_INDEX=np.array([[LOOKUP[path] for path in group] for group in GROUPS])
assert GROUP_INDEX.shape==(36,1507)

def nodes(frame,rf):
    """Preserve semantic identities; empirically identical holdings are not dropped."""
    x=frame.loc[:,list(CANONICAL)].to_numpy()
    cap=frame.LME.to_numpy()
    ret=frame.holding_return.to_numpy()
    usable=np.isfinite(ret)
    missing=~usable
    known=cap*np.where(usable,ret,0)
    # Contiguous integer cohorts are reused across every exact path prefix.
    # Execute as a deterministic traversal and keep only the current month's rows.
    splits={}
    membership={():np.arange(len(frame),dtype=np.int32)}
    result=np.empty((len(UNIQUE),8),dtype=float)
    for j,path in enumerate(UNIQUE):
        if path:
            parent=path[:-1]
            axis,high=path[-1]
            key=(parent,axis)
            if key not in splits:
                candidates=membership[parent]
                values=x[candidates,axis]
                valid=np.isfinite(values)
                candidates=candidates[valid]
                values=values[valid]
                cutoff=np.median(values) if len(values) else np.nan
                low=values<=cutoff
                splits[key]=candidates[low],candidates[~low]
            membership[path]=splits[key][int(high)]
        subset=membership[path]
        if not len(subset):
            result[j]=[0,*([np.nan]*7)]
            continue
        cap_total=cap[subset].sum()
        m=cap[subset[missing[subset]]].sum()/cap_total
        contribution=known[subset].sum()/cap_total
        b=contribution/(1-m) if m<1 else np.nan
        a=contribution if not missing[subset].any() else np.nan
        variants=np.array([a,b,contribution-m,contribution-.3*m,contribution,contribution+m])
        result[j]=[len(subset),m,*((variants-rf)/np.sqrt(2.**len(path)))]
    return result

def month_code(period,rf):
    CACHE.mkdir(parents=True,exist_ok=True)
    output=CACHE/f"{period}.npz"
    start=time.perf_counter()
    frame=pd.read_parquet(PANEL/f"{period}.parquet")
    if not frame.holding.eq(str(period)).all() or frame.permno.duplicated().any():
        raise ValueError("Unqualified input formation shard")
    matrix=nodes(frame,rf)
    stage=output.with_suffix(".tmp")
    with stage.open("wb") as handle:
        np.savez_compressed(handle,month=str(period),matrix=matrix)
    stage.replace(output)
    return time.perf_counter()-start,len(frame)

def run(start,end):
    ff=pd.read_parquet(ROOT/"CRSP/ff_factors_daily.parquet",columns=["date","rf"])
    rf=(1+ff.rf).groupby(ff.date.dt.to_period("M")).prod()-1
    for period in pd.period_range(start,end,freq="M"):
        if (CACHE/f"{period}.npz").exists():
            continue
        elapsed,n=month_code(period,rf.loc[period])
        print(period,n,"unique semantic paths",len(UNIQUE),"seconds",round(elapsed,4),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",default="1985-01")
    p.add_argument("--end",default="2014-12")
    a=p.parse_args()
    if pd.Period(a.end)>pd.Period("2014-12"):
        raise ValueError("This pre-test stage cannot process test data")
    run(a.start,a.end)
