"""Run the frozen joint characteristic-alpha inference with new unrestricted fits."""
import argparse
from pathlib import Path
import os
import json
import sys
from reproduce import SOURCE,D,PANEL,sha,emit,env

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence-root",type=Path,required=True)
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--method",choices=["iid","block"],required=True)
    p.add_argument("--panels",nargs="+",choices=["A","B"],default=["A","B"])
    p.add_argument("--dimensions",type=int,nargs="+",choices=[5,6],default=[5,6])
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--rebuilt-features",type=Path)
    p.add_argument("--rebuilt-labels",type=Path)
    a=p.parse_args()
    env()
    a.output=a.output.resolve()
    assert not a.output.is_relative_to(a.data_root.resolve())
    assert not a.output.is_relative_to(a.evidence_root.resolve()) or a.output.is_relative_to(D.parent)
    a.output.mkdir(parents=True,exist_ok=True)
    os.environ["IPCA_EVIDENCE_ROOT"]=str(a.evidence_root.resolve())
    os.environ["IPCA_DATA_ROOT"]=str(a.data_root.resolve())
    os.environ["NUMBA_CACHE_DIR"]=str(a.output/"numba")
    sys.path.insert(0,str(SOURCE))
    import numpy as np
    import pandas as pd
    from joblib import Parallel, parallel_config
    from threadpoolctl import threadpool_limits
    from l18_core import NAMES
    import run_phase41_kps as iid
    import run_phase42_block as block
    hashes={Path(r["relative_path"]).as_posix():r["sha256"] for r in json.loads(
        (D/"09_Project_Manifest/BASELINE_INPUT_HASH_MANIFEST.json").read_text(encoding="utf8"))["files"]}
    signature=dict(method=a.method,panels=a.panels,dimensions=a.dimensions,
                   source={n:sha(SOURCE/n) for n in ("run_phase41_kps.py","run_phase42_block.py","l18_core.py")},inputs={})
    data={}
    assert bool(a.rebuilt_features)==bool(a.rebuilt_labels)
    for variant in a.panels:
        rel=PANEL/f"M1_candidate_{variant}.parquet"
        panel=a.evidence_root/rel
        assert sha(panel)==hashes[rel.as_posix()]
        signature["inputs"][rel.as_posix()]=sha(panel)
        key=["formation_date","permno"]
        if a.rebuilt_features:
            check=json.loads((a.rebuilt_labels/"receipt.json").read_text(encoding="utf8"))
            assert check["matches_original_A"] and check["keys"]==784100
            frames=[]
            for year in range(2001,2026):
                xp=a.rebuilt_features/f"{year}.parquet"
                yp=a.rebuilt_labels/f"{year}.parquet"
                stamp=json.loads((a.rebuilt_features/f"{year}.json").read_text(encoding="utf8"))
                signature["inputs"][f"features/{year}"]=sha(xp)
                signature["inputs"][f"legacy_labels/{year}"]=sha(yp)
                assert stamp["sha256"]==sha(xp) and stamp["status"]=="PASS"
                x=pd.read_parquet(xp,columns=key+NAMES)
                y=pd.read_parquet(yp,columns=key+["stock_return","rf",f"label_available_{variant}"])
                y=y.rename(columns={f"label_available_{variant}":"label_available"})
                y["excess_return"]=(y.stock_return-y.rf).where(y.label_available)
                frames.append(x.merge(y[key+["label_available","excess_return"]],on=key,validate="one_to_one"))
            raw=pd.concat(frames,ignore_index=True)
        else:
            raw=pd.read_parquet(panel,columns=key+["excess_return","label_available",*NAMES])
        raw=raw[raw.label_available].sort_values(["formation_date","permno"])
        groups=[]
        for _,d in raw.groupby("formation_date",sort=True):
            z=d[NAMES].to_numpy(float)
            y=d.excess_return.to_numpy(float)
            groups.append((z.T@y/len(y),z.T@z/len(y),len(y)))
        qs,ws,ns=zip(*groups)
        q,w,n=np.stack(qs,axis=1),np.stack(ws,axis=2),np.array(ns,dtype=float)
        for k in a.dimensions:
            path=a.models/f"reestimated_legacy_{variant}_K{k}_unrestricted.npz"
            if a.rebuilt_features:
                from estimate_panel_ipca import estimate
                from threadpoolctl import threadpool_limits
                with threadpool_limits(limits=1):
                    fits,st,_=estimate(raw,k,["restricted","unrestricted"],[0,101,202],1e-8,2000)
                    for side,fit in fits.items():
                        np.savez_compressed(a.output/f"reestimated_clean_{variant}_K{k}_{side}.npz",**fit)
                pd.DataFrame(st).to_csv(a.output/f"starts_clean_{variant}_K{k}.csv",index=False)
                path=a.output/f"reestimated_clean_{variant}_K{k}_unrestricted.npz"
            signature["inputs"][path.name]=sha(path)
            with np.load(path,allow_pickle=False) as f:
                g,F,observed=f["G"],f["F"],float(f["W_alpha"])
            null=np.einsum("ijt,jt->it",w,g[:,:k]@F)
            residual=q-np.einsum("ijt,jt->it",w,g[:,:k]@F+g[:,k,None])
            data[variant,k]=(observed,(w,n,g,null,residual,residual*n))
    m=a.output/"checkpoint_contract.json"
    if m.exists():
        assert json.loads(m.read_text(encoding="utf8"))==signature
    else:
        emit(m,signature)
    rows=[]
    with threadpool_limits(limits=1),parallel_config(backend="loky",n_jobs=a.workers,inner_max_num_threads=1,
                                                     temp_folder=str(a.output/"worker_tmp")):
        with Parallel() as pool:
            for (v,k),(observed,inputs) in data.items():
                for L in (6,12,24) if a.method=="block" else (0,):
                    if a.method=="block":
                        allrows=block.stage_run(a.output,pool,v,k,L,"formal",inputs)
                    else:
                        allrows=iid.stage_run(a.output,pool,v,k,"formal",inputs)
                    good=[r["W_alpha"] for r in allrows if r["valid"]]
                    assert len(good)==1000
                    count=int(np.sum(np.asarray(good)>=observed))
                    rows.append(dict(panel=v,K=k,L=L,method=a.method,draws=len(good),observed_W_alpha=observed,
                                     p_plus_one=(1+count)/1001,exceedances=count,failed_attempts=len(allrows)-len(good)))
                    pd.DataFrame(rows).to_csv(a.output/"independent_characteristic_inference.csv",index=False)
    emit(a.output/"receipt.json",dict(reestimated_slots=sum(x["draws"] for x in rows),method=a.method,groups=rows))
if __name__=="__main__":
    main()

