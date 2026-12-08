"""Phase 4.1: independent-month KPS inference on immutable Phase 3 fits."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import ipca
import numpy as np
from joblib import Parallel, delayed, parallel_config

from l18_core import fit, coefficients, diagnostics, sse
from config import ROOT

PROJECT = Path(r'C:\Users\Han\Projects\ALPHA-STRATEGY').resolve()
BASE = PROJECT/'results/independent_ipca_alpha'
PH3 = BASE/'phase3_replication_20261204'
SPECS = [(p,k) for p in 'AB' for k in (5,6)]
MASTER = 20261208


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def save(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def snapshot(panel,k):
    d=PH3/f'{panel}-K{k}'
    with np.load(d/'moments.npz',allow_pickle=False) as m:
        q,w,n,dates=(m[name] for name in ['Q','W','N','dates'])
    with np.load(d/f'fit_K{k}_unrestricted.npz',allow_pickle=False) as f:
        g,F,observed=f['G'],f['F'],float(f['W_alpha'])
    assert g.shape==(19,k+1) and F.shape==(k,292) and len(n)==292 and (n>0).all()
    assert n.sum()==(783228 if panel=='A' else 782971)
    assert np.isfinite(g).all() and np.isfinite(F).all() and np.isfinite(q).all() and np.isfinite(w).all()
    beta=np.einsum('ijt,jt->it',w,g[:,:k]@F)
    residual=q-np.einsum('ijt,jt->it',w,g[:,:k]@F+g[:,k,None])
    e=residual*n
    with np.load(d/'managed_residuals.npz',allow_pickle=False) as r:
        np.testing.assert_array_equal(dates,r['dates'])
        np.testing.assert_array_equal(n,r['N'])
        np.testing.assert_allclose(residual,r['D'],atol=1e-14,rtol=1e-12)
        np.testing.assert_allclose(e,r['N_times_D'],atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(observed,g[:,k]@g[:,k],atol=1e-15,rtol=1e-12)
    values=(w,n,g,beta,residual,e)
    for a in values:a.setflags(write=False)
    return observed,values


def run_draw(panel,k,stage,index,attempt,inputs):
    w,n,g,null,d,e=inputs
    key=[MASTER,4101,ord(panel),k,int(stage=='formal'),index,attempt]
    rng=np.random.default_rng(np.random.SeedSequence(key))
    src=rng.integers(len(n),size=len(n))
    xi=rng.standard_t(5,len(n))*np.sqrt(3/5)
    qb=null+xi*e[:,src]/n
    err=float(np.max(abs(qb-(null+d[:,src]*(n[src]/n)*xi))))
    reverse=float(np.max(abs((qb-null)*n-xi*e[:,src])))
    if err>1e-12 or reverse>1e-9 or not np.isfinite(qb).all():
        raise RuntimeError('Bootstrap scale check failed')
    signature=hashlib.sha256(src.tobytes()+xi.tobytes()).hexdigest()
    summary=dict(panel=panel,K=k,stage=stage,draw=index,attempt=attempt,seed_entropy=key,draw_sha256=signature,
                 xi_sum=float(xi.sum()),xi_sum2=float(xi@xi),xi_count=len(xi),
                 generation_error=err,reverse_scale_error=reverse,starts=[])
    candidates=[]
    for start,initial in [('observed_unrestricted',g.copy()),('svd',None)]:
        log=dict(start=start,accepted=False)
        started=time.perf_counter()
        try:
            value=fit(qb,w,n,k,True,initial=initial,seed=0,tol=1e-8,max_iter=2000)
            ident=diagnostics(value)
            objective=sse(qb,w,n,coefficients(value))
            a=value['G'][:,k]
            statistic=float(a@a)
            log.update(iterations=int(value['iterations']),gap=float(value['gap']),objective=objective,W_alpha=statistic,**ident)
            if not value['converged']:
                raise ValueError('ALS fixed-point gate')
            if not (np.isfinite([objective,statistic]).all() and
                    max(ident[c] for c in ('alpha_orth_error','beta_orth_error','factor_offdiag','ident_fitted_error'))<=1e-7 and
                    ident['factor_ordered'] and ident['factor_means_positive']):
                raise ValueError('Identification gate')
            log['accepted']=True
            candidates.append((objective,len(summary['starts']),statistic))
        except Exception as exc:
            log['error']=repr(exc)
        for name,value in log.items():
            if isinstance(value,(float,np.floating)) and not np.isfinite(value):log[name]=None
        log.update(seconds=time.perf_counter()-started,selected=False)
        summary['starts'].append(log)
    # Inherit the historical two-valid-start gate and three fresh deterministic attempts.
    summary['valid']=len(candidates)==2
    if summary['valid']:
        objective,idx,statistic=min(candidates)
        summary.update(W_alpha=statistic,objective=objective,objective_spread=abs(candidates[0][0]-candidates[1][0]))
        summary['starts'][idx]['selected']=True
    return summary


def stage_run(out,pool,panel,k,stage,inputs):
    target=50 if stage=='pilot' else 1000
    folder=out/'checkpoints'/stage/f'{panel}-K{k}'
    folder.mkdir(parents=True,exist_ok=True)
    results=[]
    for lo in range(0,target,24):
        path=folder/f'{lo:04}.json'
        batch=load(path) if path.exists() else []
        for attempt in range(3):
            done={r['draw'] for r in batch if r['valid']}
            tried={r['draw'] for r in batch if r['attempt']==attempt}
            pending=[i for i in range(lo,min(target,lo+24)) if i not in done|tried]
            if pending:
                batch+=pool(delayed(run_draw)(panel,k,stage,i,attempt,inputs) for i in pending)
                save(path,batch)
        results.extend(batch)
        valid=sum(r['valid'] for r in results)
        if valid!=min(target,lo+24) or (len(results)>=20 and (len(results)-valid)/len(results)>.10):
            raise RuntimeError(f'{stage} {panel}-K{k}: retry or failure-rate gate failed; checkpoints retained')
        print(f'{stage} {panel}-K{k}: {valid}/{target}, failed attempts {len(results)-valid}',flush=True)
    return results


def main(out,workers):
    assert Path.cwd().resolve()==ROOT.resolve()==PROJECT
    assert Path(sys.prefix).resolve()==PROJECT/'.venv_ipca'
    assert out.parent==BASE and out.name.startswith('phase4_1_kps_')
    original=load(PH3/'reproducibility_manifest.json')
    for r in original['files']:assert sha(PH3/r['path'])==r['sha256'],r
    for p,h in original['inputs'].items():assert sha(p)==h,p
    for p in original['panels'].values():assert sha(p['path'])==p['sha256']
    release=load(PH3/'conditional_research_release.json')
    gate=next(Path(p) for p in release['fingerprints'] if p.endswith('final_quality_gate_summary.json'))
    assert load(gate)['Gate_D']=='FAIL' and release['conditional_research_release']
    streams={(p,k):snapshot(p,k) for p,k in SPECS}
    out.mkdir(exist_ok=True)
    config=dict(phase='4.1',date='2026-12-08',gate_original='FAIL',gate_path=str(gate),gate_sha256=sha(gate),
        conditional_research_release=True,authorization='Phase 4.1 KPS Alpha Inference',output=str(out),
        master_seed=MASTER,namespace=4101,seed_order=['master','namespace','panel_ASCII','K','formal_indicator','draw','attempt'],
        max_attempts=3,attempts_replacement='Fresh independent draw on failed two-start gate; all failures retained',
        failure_stop_fraction=.10,minimum_attempts_for_stop=20,tol=1e-8,max_iter=2000,
        two_starts=['observed_unrestricted','svd'],objective_selection='Minimum ALS objective among the two accepted starts',
        pilot_per_spec=50,formal_per_spec=1000,empirical_ties='strict greater as in paper; adjusted uses greater or equal',
        dgp='W_t B_U F_U,t + t5*sqrt(3/5) * (N_s D_s)/N_t; D_s from unrestricted, no centering',
        phase3_manifest=sha(PH3/'reproducibility_manifest.json'),observed={f'{p}-K{k}':streams[p,k][0] for p,k in SPECS},
        source_sha256={str(p):sha(p) for p in [Path(__file__),PROJECT/'research/ipca_alpha/l18_core.py',Path(ipca.__file__).with_name('ipca.py')]})
    config_path=out/'phase41_config.json'
    if config_path.exists():assert load(config_path)==config,'Refuse resume with different protocol or inputs'
    else:save(config_path,config)
    with parallel_config(backend='loky',n_jobs=workers,inner_max_num_threads=1):
        with Parallel() as pool:
            pilot={}
            for p,k in SPECS:
                results=stage_run(out,pool,p,k,'pilot',streams[p,k][1])
                first=next(r for r in results if r['valid'])
                replay=pool([delayed(run_draw)(p,k,'pilot',first['draw'],first['attempt'],streams[p,k][1])])[0]
                assert replay['draw_sha256']==first['draw_sha256'] and abs(replay['W_alpha']-first['W_alpha'])<1e-12
                xi_n=sum(r['xi_count'] for r in results)
                mu=sum(r['xi_sum'] for r in results)/xi_n
                variance=sum(r['xi_sum2'] for r in results)/xi_n-mu**2
                assert abs(mu)<.06 and abs(variance-1)<.2
                pilot[f'{p}-K{k}']=dict(passed=True,valid=50,attempts=len(results),xi_mean=mu,xi_variance=variance,
                    replay_absolute_difference=abs(replay['W_alpha']-first['W_alpha']),max_scale_error=max(r['reverse_scale_error'] for r in results))
            save(out/'pilot_validation.json',pilot)
            print('ALL PILOTS PASSED. Formal run starts now.',flush=True)
            for p,k in SPECS:stage_run(out,pool,p,k,'formal',streams[p,k][1])
    assert sha(gate)==config['gate_sha256'] and load(gate)['Gate_D']=='FAIL'
    for r in original['files']:assert sha(PH3/r['path'])==r['sha256'],r
    save(out/'formal_complete.json',dict(specifications=4,valid_formal_draws=4000,pilot_separate=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=12)
    a=p.parse_args()
    main(a.output.resolve(),a.workers)
