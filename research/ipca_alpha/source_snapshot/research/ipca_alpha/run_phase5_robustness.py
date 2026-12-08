"""Independent K5 missing-data sensitivity. Read frozen data, write only Phase 5."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from l18_core import NAMES, coefficients, diagnostics, fit, sse
from run_phase41_kps import PROJECT, BASE, PH3, sha, load, save
from run_phase42_block import fit_block, verify

PH41=BASE/'phase4_1_kps_20261208'
PH42=BASE/'phase4_2_block_20261208'
M0=BASE/'l18_alpha_test'
DATA5=BASE/'phase2_5_missing_data'
LINEAGE=DATA5/'final_completion_20261204/06_panels/robustness_panel_lineage_manifest.json'
KEY=['formation_date','permno']
LABEL=['label_available','raw_stock_return','matched_rf_return','excess_return','execution_date','realization_date']
K=5
SEEDS=(0,101,202)
MASTER=20261208
MODES=('iid','block12')
CODE=PROJECT/'research/ipca_alpha'


def name_list(name):
    return [n for n in NAMES if name!='M4' or n!='accr_bs']


def npz(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def get_frame(path,names):
    f=pd.read_parquet(path,columns=KEY+LABEL+names).set_index(KEY,verify_integrity=True).sort_index()
    assert f.index.get_level_values('formation_date').nunique()==292
    assert np.isfinite(f[names].to_numpy(float)).all() and f.constant.eq(1).all()
    assert f.label_available.equals(f.excess_return.notna())
    assert f.raw_stock_return.notna().equals(f.label_available)
    return f


def prepare(out):
    prior=load(PH42/'phase42_config.json')
    manifest=load(LINEAGE)
    paths={r['model']:dict(path=r['path'],sha256=r['sha256'],rows=r['stock_months'],
           labeled=r['labeled_rows'],instruments=r['instruments']) for r in manifest['panels']}
    a=load(PH3/'conditional_research_release.json')['panels']['A']
    assert paths['M1']['sha256']==a['sha256']
    paths['M1']['path']=a['path']
    m0=load(BASE/'phase3a_inference_validation/M0_frozen_inventory.json')
    protected=dict(prior['protected_files'])
    protected.update({str(PH42/r['path']):r['sha256'] for r in load(PH42/'reproducibility_manifest.json')['outputs']})
    protected.update({str(PH42/'reproducibility_manifest.json'):sha(PH42/'reproducibility_manifest.json')})
    protected.update({str(M0/n):x['sha256'] for n,x in m0.items()})
    protected.update({r['path']:r['sha256'] for r in paths.values()})
    protected.update({str(p):sha(p) for p in [LINEAGE,CODE/'missing_data/PHASE2_5_SPEC.md',
                     CODE/'missing_data/PHASE2_5_FINAL_EXECUTION_SPEC_v1.0.md',CODE/'RESEARCH_ISOLATION_PROTOCOL.md']})
    verify(protected)
    assert prior['historical_gate_D']=='FAIL' and prior['conditional_research_release']
    out.mkdir(exist_ok=True)
    frames={name:get_frame(r['path'],name_list(name)) for name,r in paths.items()}
    ref=frames['M1']
    mismatches=[]
    audit=[]
    aliases={}
    for name,f in frames.items():
        info=paths[name]
        assert len(f)==info['rows'] and f.label_available.sum()==info['labeled'] and len(name_list(name))==info['instruments']
        overlap=ref.index.intersection(f.index)
        ref_labels=ref.loc[overlap,LABEL];alt_labels=f.loc[overlap,LABEL]
        diff=(ref_labels.ne(alt_labels)&~(ref_labels.isna()&alt_labels.isna())).any(axis=1)
        if diff.any():
            mismatches.append(ref_labels.loc[diff].add_prefix('M1_').join(alt_labels.loc[diff].add_prefix('alt_')).assign(model=name))
        joint=ref_labels.label_available&alt_labels.label_available
        audit.append(dict(panel=name,formation_rows=len(f),labeled_rows=int(f.label_available.sum()),months=292,
                          instruments=info['instruments'],features=info['instruments']-1,common_formation=len(overlap),
                          common_labeled=int(joint.sum()),label_mismatch=int(diff.sum()),path=info['path'],sha256=info['sha256'],
                          shared_labeled_sample=ref.index[ref.label_available].equals(f.index[f.label_available])))
    pd.DataFrame(audit).to_csv(out/'panel_comparison.csv',index=False)
    if mismatches:
        pd.concat(mismatches).to_parquet(out/'unexpected_label_mismatches.parquet')
        raise RuntimeError('Frozen-panel label discrepancy; never automatically overwrite labels')
    for name in ('M2','M4'):
        assert ref.index.equals(frames[name].index)
    pd.testing.assert_frame_equal(ref[name_list('M4')],frames['M4'][name_list('M4')],check_exact=True)
    cols=[n for n in NAMES if n!='rd_at']
    pd.testing.assert_frame_equal(ref.loc[frames['M5'].index,cols],frames['M5'][cols],check_exact=True)
    for pref in ('M3_A','M3_B','M5'):
        fixed=pref+'_fixed_M1' if pref.startswith('M3') else pref
        alt=frames[fixed]
        if pref.startswith('M3'):
            assert frames[pref+'_restandardized'].index.equals(alt.index)
            pd.testing.assert_frame_equal(ref.loc[alt.index,NAMES],alt[NAMES],check_exact=True)
        keys=alt.index[alt.label_available].intersection(ref.index[ref.label_available])
        control=ref.loc[keys].copy()
        target=out/f'M1_common_{pref}.parquet'
        if target.exists():pd.testing.assert_frame_equal(pd.read_parquet(target).set_index(KEY),control,check_exact=True)
        else:control.reset_index().to_parquet(target,index=False)
        name=f'M1_common_{pref}'
        paths[name]=dict(path=str(target),sha256=sha(target),rows=len(control),labeled=len(control),instruments=19)
        if pref.startswith('M3'):
            pd.testing.assert_frame_equal(control,alt[alt.label_available],check_exact=True)
            aliases[name]=fixed
        else:
            frames[name]=control
    return frames,paths,aliases,protected,prior['production']


def moments(f,names):
    obs=f[f.label_available]
    x,y=obs[names].to_numpy(float),obs.excess_return.to_numpy(float)
    dates,t=np.unique(obs.index.get_level_values('formation_date').to_numpy(),return_inverse=True)
    n=np.bincount(t).astype(float)
    ends=np.r_[0,np.cumsum(n,dtype=int)]
    z=[x[l:h] for l,h in zip(ends[:-1],ends[1:])]
    q=np.array([v.T@y[l:h]/len(v) for v,l,h in zip(z,ends[:-1],ends[1:])]).T
    w=np.stack([v.T@v/len(v) for v in z],axis=2)
    assert all(np.linalg.matrix_rank(w[:,:,i])==len(names) for i in range(len(n)))
    return dict(Q=q,W=w,N=n,dates=dates,yy=y@y),x,y,t


def valid_fit(r):
    d=diagnostics(r)
    ok=r['converged'] and d['factor_ordered'] and d['factor_means_positive'] and max(
        d[c] for c in ['beta_orth_error','alpha_orth_error','factor_offdiag','ident_fitted_error'])<=1e-7
    return bool(ok),d


def estimate(out,name,f,names):
    m,x,y,t=moments(f,names)
    q,w,n=m['Q'],m['W'],m['N']
    folder=out/'fits'/name
    reuse={'M0':M0,'M1':PH3/'A-K5'}.get(name)
    if reuse:
        # Keep hashed stored moments as inference inputs. Independently
        # recomputed BLAS sums can differ by floating-point rounding.
        old=npz(reuse/'moments.npz')
        for key in ['N','dates']:
            np.testing.assert_array_equal(old[key],m[key])
        for key in ['Q','W','yy']:
            np.testing.assert_allclose(old[key],m[key],rtol=1e-12,atol=1e-12)
        save(out/f'{name}_moment_reuse_check.json',{key:float(np.max(abs(old[key]-m[key]))) for key in ['Q','W','yy']})
        m=old
        q,w,n=m['Q'],m['W'],m['N']
        if name=='M0':
            cfg=load(M0/'model_specification.json')
            assert cfg['observed_starts']==list(SEEDS) and cfg['tol']==1e-8 and cfg['max_iter']==2000 and cfg['alpha_regularization']==0
        else:
            cfg=load(PH3/'conditional_research_release.json')
            assert cfg['seeds']==list(SEEDS) and cfg['tol']==1e-8 and cfg['max_iter']==2000 and cfg['alpha_penalty']==0
        folder=reuse
    elif not (folder/'complete.json').exists():
        folder.mkdir(parents=True,exist_ok=True)
        fits={}
        starts=[]
        for mode in ('restricted','unrestricted'):
            u=mode=='unrestricted'
            candidates=[]
            for seed in SEEDS:
                init=np.column_stack([fits['restricted']['G'],np.zeros(q.shape[0])]) if u and seed==0 else None
                r=fit(q,w,n,K,u,seed=seed,initial=init,tol=1e-8,max_iter=2000)
                objective=sse(q,w,n,coefficients(r),m['yy'])
                accepted,d=valid_fit(r)
                starts.append(dict(panel=name,model=mode,seed=seed,SSE=objective,accepted=accepted,
                                   iterations=r['iterations'],gap=r['gap'],seconds=r['seconds'],**d))
                if accepted and np.isfinite(objective):candidates.append((objective,seed,r))
            if not candidates:
                pd.DataFrame(starts).to_csv(folder/'convergence.csv',index=False)
                raise RuntimeError(f'{name}/{mode}: no valid observed fit')
            loss,seed,r=min(candidates,key=lambda v:v[0])
            fits[mode]=r
            np.savez_compressed(folder/f'fit_K5_{mode}.npz',**r,SSE=loss,selected_seed=seed,
                                W_alpha=float(r['G'][:,K]@r['G'][:,K]) if u else 0.)
        np.savez_compressed(folder/'moments.npz',**m)
        pd.DataFrame(starts).to_csv(folder/'convergence.csv',index=False)
        save(folder/'complete.json',{'panel':name,'starts':len(starts),'instruments':names})
    fits={}
    results=[]
    for mode in ('restricted','unrestricted'):
        r=npz(folder/f'fit_K5_{mode}.npz')
        c=coefficients(r)
        fitted=np.einsum('ij,ij->i',x,c.T[t])
        direct=float(np.square(y-fitted).sum())
        np.testing.assert_allclose(direct,sse(q,w,n,c,m['yy']),atol=1e-8,rtol=1e-10)
        np.testing.assert_allclose(direct,r['SSE'],atol=1e-8,rtol=1e-10)
        d=diagnostics(r|dict(ident_error=float(r.get('ident_error',0))))
        assert max(d['beta_orth_error'],d['alpha_orth_error'],d['factor_offdiag'])<1e-7 and d['factor_ordered'] and d['factor_means_positive']
        assert float(r['gap'])<=2e-8
        fits[mode]=r
        results.append(dict(panel=name,model=mode,n=len(y),instruments=len(names),SSE=direct,R2=1-direct/m['yy'],
                            moments_path=str(folder/'moments.npz'),fit_path=str(folder/f'fit_K5_{mode}.npz'),reused=bool(reuse),
                            iterations=int(r['iterations']),gap=float(r['gap']),**d))
    assert results[1]['SSE']<=results[0]['SSE']+1e-8
    g,F=fits['unrestricted']['G'],fits['unrestricted']['F']
    beta=np.einsum('ijt,jt->it',w,g[:,:K]@F)
    E=(q-np.einsum('ijt,jt->it',w,g[:,:K]@F+g[:,K,None]))*n
    return results,(w,n,g,beta,E),float(g[:,K]@g[:,K])


def source_draw(stream,method,stage,index,attempt,T):
    key=[MASTER,5101,stream,MODES.index(method),int(stage=='formal'),index,attempt]
    rng=np.random.default_rng(np.random.SeedSequence(key))
    if method=='iid':
        source=rng.integers(T,size=T)
        factor=rng.standard_t(5,T)*np.sqrt(3/5)
    else:
        source=((rng.integers(T,size=(T+11)//12)[:,None]+np.arange(12))%T).ravel()[:T]
        factor=np.ones(T)
    sign=hashlib.sha256(source.tobytes()+factor.tobytes()).hexdigest()
    return key,source,factor,sign


def run_draw(name,stream,method,stage,i,attempt,data):
    w,n,g,null,E=data
    key,s,xi,sign=source_draw(stream,method,stage,i,attempt,len(n))
    if method=='block12':
        assert (np.diff(s)%len(n)==1)[np.arange(1,len(n))%12!=0].all()
        residual=(E-E.mean(axis=1,keepdims=True))[:,s]
    else:
        residual=E[:,s]*xi
    q=null+residual/n
    scale_error=float(np.max(abs((q-null)*n-residual)))
    assert np.isfinite(q).all() and scale_error<1e-9
    row=dict(panel=name,stream=stream,method=method,stage=stage,draw=i,attempt=attempt,seed_entropy=key,
             draw_sha256=sign,scale_error=scale_error,starts=[])
    results=[]
    for start,initial in [('observed_unrestricted',g),('svd',None)]:
        state=dict(start=start,accepted=False,selected=False)
        started=time.perf_counter()
        try:
            r=fit_block(q,w,n,K,initial)
            ok,d=valid_fit(r)
            loss=sse(q,w,n,coefficients(r))
            value=float(r['G'][:,K]@r['G'][:,K])
            state.update(SSE_objective=loss,W_alpha=value,gap=r['gap'],iterations=r['iterations'],**d)
            if not ok or not np.isfinite([loss,value]).all():raise ValueError('Convergence/identification gate')
            state['accepted']=True
            results.append((loss,len(row['starts']),value))
        except Exception as exc:
            state['error']=repr(exc)
        for key,value in state.items():
            if isinstance(value,(float,np.floating)) and not np.isfinite(value):state[key]=None
        row['starts'].append(state|dict(seconds=time.perf_counter()-started))
    row['valid']=len(results)==2
    if row['valid']:
        loss,j,value=min(results)
        row.update(W_alpha=value,objective=loss)
        row['starts'][j]['selected']=True
    return row


def run_stage(out,pool,name,stream,method,stage,data):
    target=50 if stage=='pilot' else 1000
    folder=out/'checkpoints'/name/method/stage
    folder.mkdir(parents=True,exist_ok=True)
    all_rows=[]
    for lo in range(0,target,50):
        path=folder/f'{lo:04}.json'
        batch=load(path) if path.exists() else []
        for attempt in range(3):
            done={r['draw'] for r in batch if r['valid'] or r['attempt']==attempt}
            pending=sorted(set(range(lo,min(lo+50,target)))-done)
            if pending:
                batch.extend(pool(delayed(run_draw)(name,stream,method,stage,i,attempt,data) for i in pending))
                save(path,batch)
        all_rows.extend(batch)
        valid=sum(r['valid'] for r in all_rows)
        failures=len(all_rows)-valid
        if valid!=min(lo+50,target) or (len(all_rows)>=20 and failures/len(all_rows)>.1):
            raise RuntimeError(f'{name}/{method}/{stage}: retry gate; checkpoints retained')
        if valid%250==0 or stage=='pilot':print(name,method,stage,valid,'/',target,'failed',failures,flush=True)
    return all_rows


def main(out,workers):
    assert Path.cwd().resolve()==PROJECT and Path(sys.prefix).resolve()==PROJECT/'.venv_ipca'
    assert sys.dont_write_bytecode and out.parent==BASE and out.name.startswith('phase5_')
    frames,paths,aliases,protected,production=prepare(out)
    config=dict(research='Independent KPS-IPCA Characteristic-Dependent Alpha Test',phase='5',gate_D='FAIL',
                conditional_research_release=True,K=K,primary='M1',panels=paths,aliases=aliases,
                production_hashes=production,protected_files=protected,seeds=list(SEEDS),tol=1e-8,max_iter=2000,
                rng_master=MASTER,rng_namespace=5101,methods=list(MODES),formal_B=1000,pilot_B=50,
                retry='Two converged identified starts; 3 attempts per slot; batch stop >10% after >=20 attempts.',
                streams={name:i for i,name in enumerate(frames)},runner_sha256=sha(__file__),
                write_scope=[str(out),str(CODE/'run_phase5_robustness.py'),str(CODE/'report_phase5_robustness.py')],
                reuse=dict(M0_fit=str(M0),M1_fit=str(PH3/'A-K5'),M1_iid=str(PH41),M1_block12=str(PH42),
                           M0_iid='Rerun because frozen M0 per-start acceptance diagnostics are not equivalent to the stricter Phase 4 gates'))
    cp=out/'phase5_config.json'
    if cp.exists():assert load(cp)==config,'Refuse changes during resume'
    else:save(cp,config)
    results=[];streams={};observed={}
    for name,f in frames.items():
        fit_rows,streams[name],observed[name]=estimate(out,name,f,name_list(name))
        results.extend(fit_rows)
        print('FIT',name,'observed W',observed[name],flush=True)
    pd.DataFrame(results).to_csv(out/'model_fit_summary.csv',index=False)
    save(out/'observed_statistics.json',observed)
    del frames
    with parallel_config(backend='loky',n_jobs=workers,inner_max_num_threads=1,temp_folder=str(out/'worker_tmp')):
        with Parallel() as pool:
            checks={}
            for name,data in streams.items():
                if name=='M1':continue
                for method in MODES:
                    stream=config['streams'][name]
                    rows=run_stage(out,pool,name,stream,method,'pilot',data)
                    first=next(r for r in rows if r['valid'])
                    replay=pool([delayed(run_draw)(name,stream,method,'pilot',first['draw'],first['attempt'],data)])[0]
                    assert replay['draw_sha256']==first['draw_sha256'] and replay['valid'] and abs(replay['W_alpha']-first['W_alpha'])<1e-12
                    checks[f'{name}/{method}']=dict(valid=50,failed=len(rows)-50,replay=abs(replay['W_alpha']-first['W_alpha']),
                        scale_error=max(r['scale_error'] for r in rows))
            save(out/'pilot_validation.json',checks)
            for name,data in streams.items():
                if name=='M1':continue
                for method in MODES:
                    run_stage(out,pool,name,config['streams'][name],method,'formal',data)
    verify(protected)
    save(out/'formal_complete.json',dict(new_draws=2*1000*(len(streams)-1),reused_draws=2000,
                                         gate_D='FAIL',production=production,protected_count=len(protected)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=16)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.output.resolve(),args.workers)
