"""Pure centered circular blocks for independent L18. No production writes."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
from threadpoolctl import threadpool_limits

from l18_core import AuditedIPCA, coefficients, diagnostics, fit, gamma_solve, identify, sse
from run_phase41_kps import PROJECT, BASE, PH3, SPECS, sha, load, save, snapshot

PH41=BASE/'phase4_1_kps_20261208'
CODE=PROJECT/'research/ipca_alpha'
LENGTHS=(6,12,24)
MASTER=20261208
NAMESPACE=4201


class BatchFactors(AuditedIPCA):
    """Same fully weighted ALS with independent monthly factor solves batched."""

    def _ALS_fit_portfolio(self,g,q,w,n,PSF=None,**kwargs):
        k=self.n_factors
        assert PSF.shape==(1,q.shape[1]) and np.all(PSF==1)
        b=g[:,:k]
        wb=self.w_by_month@b
        den=b.T@wb
        rhs=(q.T-(self.w_by_month@g[:,k,None]).squeeze(-1))@b
        F=np.linalg.solve(den,rhs[...,None]).squeeze(-1).T
        new,F,error=identify(gamma_solve(F,q,w,n,PSF),F,k)
        self.steps+=1
        self.ident_error=max(self.ident_error,error)
        return new,F


def fit_block(q,w,n,k,initial):
    model=BatchFactors(n_factors=k,intercept=True,alpha=0.,n_jobs=1,max_iter=2000,iter_tol=1e-8)
    model.w_by_month=np.ascontiguousarray(w.transpose(2,0,1))
    model.n_factors_eff=k+1
    model.PSFcase=True
    model.metad={'T':q.shape[1]}
    model.steps=0
    model.ident_error=0.
    init=np.linalg.svd(q,full_matrices=False)[0][:,:k+1] if initial is None else initial.copy()
    psf=np.ones((1,q.shape[1]))
    g,F=model._fit_ipca(Q=q,W=w,val_obs=n,PSF=psf,Gamma=init,quiet=True)
    check,_=model._ALS_fit_portfolio(g,q,w,n,PSF=psf)
    gap=float(np.max(np.abs(check-g)))
    return dict(G=g,F=F,iterations=model.steps-1,gap=gap,converged=bool(gap<=2e-8),ident_error=model.ident_error)


def schedule(p,k,L,stage,i,attempt,T):
    key=[MASTER,NAMESPACE,ord(p),k,L,int(stage=='formal'),i,attempt]
    rng=np.random.default_rng(np.random.SeedSequence(key))
    starts=rng.integers(0,T,size=(T+L-1)//L)
    source=((starts[:,None]+np.arange(L))%T).ravel()[:T]
    return key,starts,source


def generate(p,k,L,stage,i,attempt,data):
    w,n,g,null,_,e=data
    key,offsets,source=schedule(p,k,L,stage,i,attempt,len(n))
    centered=e-e.mean(axis=1,keepdims=True)
    perturbation=centered[:,source]
    q=null+perturbation/n
    error=float(np.max(abs((q-null)*n-perturbation)))
    if not np.isfinite(q).all() or error>1e-9:
        raise RuntimeError('Block residual scaling failed')
    return q,key,offsets,source,error


def draw(p,k,L,stage,i,attempt,data):
    w,n,g,*_=data
    q,key,offsets,source,error=generate(p,k,L,stage,i,attempt,data)
    row=dict(panel=p,K=k,L=L,stage=stage,draw=i,attempt=attempt,seed_entropy=key,
        source_block_starts=offsets.tolist(),source_sha256=hashlib.sha256(source.tobytes()).hexdigest(),
        max_scale_error=error,starts=[])
    candidates=[]
    for name,init in [('observed_unrestricted',g),('svd',None)]:
        log=dict(start=name,accepted=False,selected=False)
        then=time.perf_counter()
        try:
            result=fit_block(q,w,n,k,init)
            ident=diagnostics(result)
            objective=sse(q,w,n,coefficients(result))
            alpha=result['G'][:,k]
            statistic=float(alpha@alpha)
            log.update(objective=objective,W_alpha=statistic,gap=result['gap'],iterations=result['iterations'],**ident)
            if not result['converged']:raise ValueError('ALS fixed-point gate')
            if not (np.isfinite([statistic,objective]).all() and ident['factor_ordered'] and ident['factor_means_positive']
                    and max(ident[c] for c in ['beta_orth_error','alpha_orth_error','factor_offdiag','ident_fitted_error'])<=1e-7):
                raise ValueError('Identification gate')
            log['accepted']=True
            candidates.append((objective,len(row['starts']),statistic))
        except Exception as exc:
            log['error']=repr(exc)
        for name,value in log.items():
            if isinstance(value,(float,np.floating)) and not np.isfinite(value):log[name]=None
        row['starts'].append(log|dict(seconds=time.perf_counter()-then))
    row['valid']=len(candidates)==2
    if row['valid']:
        objective,selected,statistic=min(candidates)
        row.update(W_alpha=statistic,objective=objective,objective_spread=abs(candidates[0][0]-candidates[1][0]))
        row['starts'][selected]['selected']=True
    return row


def stage_run(out,pool,p,k,L,stage,data):
    target=50 if stage=='pilot' else 1000
    folder=out/'checkpoints'/stage/f'{p}-K{k}-L{L}'
    folder.mkdir(parents=True,exist_ok=True)
    records=[]
    for lo in range(0,target,50):
        path=folder/f'{lo:04}.json'
        batch=load(path) if path.exists() else []
        ids=set(range(lo,min(lo+50,target)))
        for attempt in range(3):
            done={r['draw'] for r in batch if r['valid'] or r['attempt']==attempt}
            pending=sorted(ids-done)
            if pending:
                batch.extend(pool(delayed(draw)(p,k,L,stage,i,attempt,data) for i in pending))
                save(path,batch)
        records.extend(batch)
        valid=sum(r['valid'] for r in records)
        failures=len(records)-valid
        if valid!=min(target,lo+50) or (len(records)>=20 and failures/len(records)>.1):
            raise RuntimeError(f'{stage} {p}-K{k}-L{L}: numerical gate failed, checkpoints preserved')
        if stage=='pilot' or valid%250==0:
            print(stage,p,k,L,valid,'/',target,'failures',failures,flush=True)
    return records


def fingerprints():
    m0=BASE/'phase2_5_missing_data/source_reconciliation_20261204/reproducibility_manifest.json'
    production=load(m0)['production_hashes_verified']
    files={str(PROJECT/p):h for p,h in production.items()}
    for root in [PH3,PH41]:
        manifest=root/'reproducibility_manifest.json'
        files[str(manifest)]=sha(manifest)
        files.update({str(root/r['path']):r['sha256'] for r in load(manifest)['files']})
    files.update({p['path']:p['sha256'] for p in load(PH3/'reproducibility_manifest.json')['panels'].values()})
    config=load(PH41/'phase41_config.json')
    files[config['gate_path']]=config['gate_sha256']
    files.update(config['source_sha256'])
    assert load(Path(config['gate_path']))['Gate_D']=='FAIL'
    return files,production


def verify(files):
    for p,h in files.items():
        if sha(p)!=h:
            raise RuntimeError(f'Protected input SHA256 mismatch: {p}')


def main(out,workers):
    assert Path.cwd().resolve()==PROJECT and Path(sys.prefix).resolve()==PROJECT/'.venv_ipca'
    assert sys.dont_write_bytecode, 'Use python -B and set PYTHONDONTWRITEBYTECODE for child workers'
    assert out.parent==BASE and out.name.startswith('phase4_2_block_')
    files,production=fingerprints()
    verify(files)
    data={(p,k):snapshot(p,k) for p,k in SPECS}
    out.mkdir(exist_ok=True)
    config=dict(phase='4.2',research='Independent KPS-IPCA Characteristic-Dependent Alpha Test',
        historical_gate_D='FAIL',conditional_research_release=True,primary='A-K5',reference_block_length=12,
        lengths=list(LENGTHS),panel_K_specs=[list(s) for s in SPECS],tol=1e-8,max_iter=2000,pilot=50,B=1000,
        master=MASTER,namespace=NAMESPACE,method='pure centered circular MBB in E=N D; no multipliers',
        retry='Two accepted starts; up to three deterministic fresh attempts; stop at >10% failures (at batch end, >=20 attempts)',
        production=production,protected_files=files,output=str(out),script_sha256=sha(__file__),
        observed={f'{p}-K{k}':data[p,k][0] for p,k in SPECS},
        writable_scope=[str(out),str(Path(__file__)),str(CODE/'RESEARCH_ISOLATION_PROTOCOL.md')],
        shared_import_audit='Shared runtime and existing IPCA ALS routines inspected. No strategy loader or trading modules invoked. Python bytecode disabled; adapter local, no monkeypatch.')
    path=out/'phase42_config.json'
    if path.exists():assert load(path)==config
    else:save(path,config)
    parity={}
    for p,k in SPECS:
        stream=data[p,k][1]
        for L in LENGTHS:
            q,_,offsets,source,error=generate(p,k,L,'pilot',0,0,stream)
            assert (np.diff(source)%292==1)[np.arange(1,292)%L!=0].all()
            assert len(offsets)==(292+L-1)//L
            w,n,g,*_=stream
            old=fit(q,w,n,k,True,initial=g.copy())
            new=fit_block(q,w,n,k,g)
            a,b=old['G'][:,k],new['G'][:,k]
            delta=float(abs(a@a-b@b))
            coefficient_error=float(np.max(abs(coefficients(old)-coefficients(new))))
            assert old['converged']==new['converged'] and delta<1e-10 and coefficient_error<1e-6
            parity[f'{p}-K{k}-L{L}']=dict(delta_W_alpha=delta,coefficient_error=coefficient_error,scale_error=error)
    save(out/'solver_parity.json',parity)
    with parallel_config(backend='loky',n_jobs=workers,inner_max_num_threads=1,temp_folder=str(out/'worker_tmp')):
        with Parallel() as pool:
            pilot={}
            for p,k in SPECS:
                for L in LENGTHS:
                    r=stage_run(out,pool,p,k,L,'pilot',data[p,k][1])
                    a=next(z for z in r if z['valid'])
                    b=pool([delayed(draw)(p,k,L,'pilot',a['draw'],a['attempt'],data[p,k][1])])[0]
                    assert b['valid'] and b['source_sha256']==a['source_sha256'] and abs(b['W_alpha']-a['W_alpha'])<1e-12
                    pilot[f'{p}-K{k}-L{L}']=dict(valid=50,attempts=len(r),replay_W_alpha=abs(b['W_alpha']-a['W_alpha']))
            save(out/'pilot_validation.json',pilot)
            print('All 12 pilots passed. Starting formal block inference.',flush=True)
            for p,k in SPECS:
                for L in LENGTHS:stage_run(out,pool,p,k,L,'formal',data[p,k][1])
    verify(files)
    save(out/'formal_complete.json',dict(specifications=12,draws=12000,production_hashes_verified=production,
        protected_files_checked=len(files),gate_D='FAIL'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.output.resolve(),args.workers)
