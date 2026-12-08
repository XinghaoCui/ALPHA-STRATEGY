"""Checkpointed one-triplet study, deliberately stops before any P03 or test use."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from daily_production_pilot import ROOT, EVENTS, holding_returns, node_values, paths, pruning
from phase45 import formation_panel
from phase46b_keys import resources

OUT=Path("results/aptree_alpha_20261204/phase_04_09_priority/run_001")
CACHE=Path("cache/aptree_alpha/phase_04_09_priority/run_001")
CONFIG=json.loads((OUT/"CANDIDATE_STUDY_CONFIG.json").read_text(encoding="utf-8-sig"))
LABELS=paths()
SPECS=CONFIG["missing_specs"]

def date_stamp():
    stamp=hashlib.sha256()
    for path in [Path(__file__),OUT/"CANDIDATE_STUDY_CONFIG.json",
                 *[Path(__file__).with_name(x) for x in ("daily_production_pilot.py","phase45.py","pilot.py")]]:
        stamp.update(path.read_bytes())
    for path in [EVENTS,*[ROOT/p for p in ("CRSP/crsp_clean_daily.parquet","CRSP/ff_factors_daily.parquet",
                 "Compustat/raw/crsp_secinfo.parquet","Compustat/link.parquet","Compustat/clean/comp_funda.parquet")]]:
        stat=path.stat()
        stamp.update(repr((str(path),stat.st_size,stat.st_mtime_ns)).encode())
    return stamp.hexdigest()

def build_month(pf,ff,events,period):
    end=period.end_time.normalize()
    formation=ff.loc[ff.date.lt(period.start_time),"date"].max()
    ff_scope=ff[ff.date.between(period.start_time,period.end_time)]
    cal=pd.DatetimeIndex(ff_scope.date)
    rf=float(np.prod(1+ff_scope.rf)-1)
    panel,x,info=formation_panel(ROOT,formation,end)
    ret,reasons=holding_returns(pf,panel.index,cal,info["groups"],events,end)
    cap=panel.LME.to_numpy(float)
    ret=ret.to_numpy(float)
    size=len(panel)
    if size<20:
        raise ValueError("Insufficient formation universe")
    masks={():np.ones(size,dtype=bool)}
    prepared={}
    rows=[]
    for path in LABELS:
        if path:
            parent=path[:-1]
            axis,high=path[-1]
            key=(parent,axis)
            if key not in prepared:
                eligible=masks[parent]&np.isfinite(x[:,axis])
                threshold=np.median(x[eligible,axis]) if eligible.any() else np.nan
                prepared[key]=(eligible&(x[:,axis]<=threshold),eligible&(x[:,axis]>threshold))
            masks[path]=prepared[key][int(high)]
        mask=masks[path]
        missing,*returns=node_values(mask,cap,ret)
        scaled=[(value-rf)/np.sqrt(2**len(path)) for value in returns]
        rows.append([int(mask.sum()),missing,*scaled])
    return np.array(rows),dict(month=str(period),eligible=size,OP=int(np.isfinite(x[:,1]).sum()),
        investment=int(np.isfinite(x[:,2]).sum()),unresolved=int((~np.isfinite(ret)).sum()),
        universe_missing_weight=float(cap[~np.isfinite(ret)].sum()/cap.sum()),rf=rf)

def estimate(matrices):
    gates=CONFIG["provisional_candidate_gates"]
    counts=matrices[:,:,0]
    missing=matrices[:,:,1]
    allocated=(counts.min(0)>=gates["monthly_min_members"]) & np.isfinite(missing).all(0) & (
            missing.max(0)<=gates["max_unresolved_weight"])
    names=np.asarray(list(map(str,LABELS)))
    coverage=pd.DataFrame(dict(path=names,depth=[len(x) for x in LABELS],
        minimum_size=counts.min(0),max_missing_weight=np.max(missing,axis=0),
        strict_complete_months=np.isfinite(matrices[:,:,2]).sum(0),screen=allocated))
    coverage.to_csv(OUT/"CANDIDATE_COVERAGE.csv",index=False)
    comparison=[]
    weights=[]
    live=np.flatnonzero(allocated)
    summary=dict(labels=len(names),screened=int(allocated.sum()),
                 strict_complete=int(np.isfinite(matrices[:,:,2]).all(0).sum()))
    if len(live)<10:
        summary["stop"]="fewer than 10 candidates clear provisional coverage screen"
        return summary
    baseline=None
    baseline_w=None
    for j,spec in enumerate(SPECS):
        indices=live[np.isfinite(matrices[:,live,2+j]).all(0)]
        if len(indices)<10:
            comparison.append(dict(spec=spec,status="insufficient_complete_candidates",n_candidates=len(indices)))
            continue
        values=matrices[:,indices,2+j]
        try:
            selected,diag=pruning(values[:240],values[240:],CONFIG["target_nodes"])
        except (ValueError,RuntimeError) as exc:
            comparison.append(dict(spec=spec,status="fit_failed",n_candidates=len(indices),reason=str(exc)))
            continue
        vector=np.zeros(len(names))
        vector[indices]=selected
        cov=np.cov(values[:240],rowvar=False)
        if spec=="B":
            baseline=values
            baseline_w=vector
        if baseline is not None and np.array_equal(indices,live):
            delta=dict(max_abs_mean_delta=float(np.max(abs(values[:240].mean(0)-baseline[:240].mean(0)))),
                       max_abs_covariance_delta=float(np.max(abs(cov-np.cov(baseline[:240],rowvar=False)))),
                       active_overlap=int(((vector!=0)&(baseline_w!=0)).sum()),
                       weight_l2_delta=float(np.linalg.norm(vector-baseline_w)),
                       fixed_B_validation_factor_delta_annual=float(
                           12*np.mean((values[240:]-baseline[240:])@baseline_w[live])))
        else:
            delta={}
        comparison.append(dict(spec=spec,status="fit",n_candidates=len(indices),
                                covariance_rank=int(np.linalg.matrix_rank(cov)),**diag,**delta))
        weights.extend(dict(spec=spec,path=names[i],weight=vector[i]) for i in indices if vector[i])
    pd.DataFrame(comparison).to_csv(OUT/"SDF_STABILITY.csv",index=False)
    pd.DataFrame(weights).to_csv(OUT/"DIAGNOSTIC_WEIGHTS.csv",index=False)
    return summary

def main():
    started=time.perf_counter()
    cp=CACHE/date_stamp()
    cp.mkdir(parents=True,exist_ok=True)
    available,_=resources()
    ff=pd.read_parquet(ROOT/"CRSP/ff_factors_daily.parquet",columns=["date","rf"])
    events=pd.read_parquet(EVENTS,columns=["permno","delistingdt","delret"])
    events["delistingdt"]=pd.to_datetime(events.delistingdt)
    pf=pq.ParquetFile(ROOT/"CRSP/crsp_clean_daily.parquet")
    matrices=[]
    stats=[]
    for period in pd.period_range("1985-01","2014-12",freq="M"):
        file=cp/f"{period}.npz"
        if file.exists():
            with np.load(file,allow_pickle=False) as saved:
                matrix=saved["matrix"]
                row=json.loads(str(saved["metadata"]))
        else:
            matrix,row=build_month(pf,ff,events,period)
            temporary=file.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream,matrix=matrix,metadata=json.dumps(row))
            temporary.replace(file)
        if row["month"]!=str(period) or matrix.shape!=(1507,8):
            raise ValueError("Checkpoint schema mismatch")
        matrices.append(matrix)
        stats.append(row)
        if period.month in (6,12):
            print(period,len(stats),flush=True)
    pd.DataFrame(stats).to_csv(OUT/"MONTHLY_COVERAGE.csv",index=False)
    matrix=np.asarray(matrices)
    np.savez_compressed(OUT/"TRAIN_VALIDATION_NODE_MATRICES.npz",values=matrix,
                        paths=np.asarray(list(map(str,LABELS))),months=np.asarray([r["month"] for r in stats]),
                        columns=np.asarray(["formation_count","missing_weight",*SPECS]))
    summary=estimate(matrix)
    summary.update(months=len(stats),elapsed_seconds=time.perf_counter()-started,
                   available_bytes=available,peak_bytes=resources()[1],checkpoint=str(cp))
    (OUT/"STUDY_SUMMARY.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)

if __name__=="__main__":
    main()
