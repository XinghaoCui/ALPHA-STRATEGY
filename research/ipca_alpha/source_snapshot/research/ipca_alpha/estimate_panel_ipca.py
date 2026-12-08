"""Independent L18 estimator. Safe default: validate panel without fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from l18_core import NAMES, OUT as FROZEN, fit, coefficients, sse, diagnostics


def preflight(path, digest, k):
    with path.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != digest.lower():
            raise ValueError('Panel SHA256 mismatch')
    columns = ['formation_date', 'permno', 'label_available', 'excess_return', *NAMES]
    data = pd.read_parquet(path, columns=columns)
    if data.duplicated(['formation_date', 'permno']).any() or data[columns[:3]].isna().any().any():
        raise ValueError('Invalid panel keys or label availability')
    labeled = data.loc[data.label_available].sort_values(['formation_date','permno'])
    if not np.isfinite(labeled[['excess_return', *NAMES]].to_numpy(float)).all() or not labeled.constant.eq(1).all():
        raise ValueError('Invalid instruments or labeled returns')
    if not 0 < k < len(NAMES) or labeled.formation_date.nunique() <= k:
        raise ValueError('Incompatible factor count')
    return data, labeled


def estimate(labeled, k, models, seeds, tol, max_iter):
    dates, time_index = np.unique(labeled.formation_date.to_numpy(), return_inverse=True)
    x = labeled[NAMES].to_numpy(float)
    y = labeled.excess_return.to_numpy(float)
    counts = np.bincount(time_index).astype(float)
    q = np.empty((len(NAMES),len(dates)))
    w = np.empty((len(NAMES),len(NAMES),len(dates)))
    for t, indices in enumerate(np.split(np.arange(len(y)),np.cumsum(counts.astype(int))[:-1])):
        z = x[indices]
        q[:,t] = z.T @ y[indices] / counts[t]
        w[:,:,t] = z.T @ z / counts[t]
    yy = float(y @ y)
    fits, starts = {}, []
    for model in models:
        unrestricted = model == 'unrestricted'
        candidates = []
        for seed in seeds:
            init = None
            if unrestricted and seed == 0 and 'restricted' in fits:
                init = np.column_stack((fits['restricted']['G'], np.zeros(len(NAMES))))
            result = fit(q,w,counts,k,unrestricted,seed=seed,initial=init,tol=tol,max_iter=max_iter)
            loss = sse(q,w,counts,coefficients(result),yy)
            ident = diagnostics(result)
            valid = result['converged'] and np.isfinite(loss) and max(
                ident['beta_orth_error'], ident['alpha_orth_error'], ident['factor_offdiag'],
                ident['ident_fitted_error']) <= 1e-7 and ident['factor_means_positive'] and ident['factor_ordered']
            starts.append(dict(model=model,seed=seed,SSE=loss,accepted=bool(valid),
                               **{n:result[n] for n in ['converged','iterations','gap','seconds']},**ident))
            if valid:
                candidates.append((loss,result))
        if not candidates:
            raise RuntimeError(f'No converged identified {model} start')
        loss, result = min(candidates,key=lambda item:item[0])
        selected = coefficients(result).T[time_index]
        direct = float(np.square(y-np.einsum('ij,ij->i',x,selected)).sum())
        if not np.isclose(direct,loss,atol=1e-8,rtol=1e-10):
            raise RuntimeError(f'{model} moment and stock-level objectives disagree')
        result.update(SSE=direct, R2=1-direct/yy, W_alpha=float(result['G'][:,-1]@result['G'][:,-1]) if unrestricted else 0.)
        fits[model] = result
    if len(fits)==2 and fits['unrestricted']['SSE']>fits['restricted']['SSE']+1e-8:
        raise RuntimeError('Unrestricted objective exceeds restricted objective')
    return fits,starts,dict(Q=q,W=w,N=counts,yy=yy,dates=dates)


def synthetic():
    rng=np.random.default_rng(20261204)
    x=rng.normal(size=(24,60,len(NAMES)))
    x[:,:,0]=1.
    beta=np.linalg.qr(rng.normal(size=(len(NAMES),3)))[0]
    y=np.einsum('tnl,lk,kt->tn',x,beta[:,:2],rng.normal(size=(2,24))) + x@beta[:,2]*0.45
    data=pd.DataFrame(x.reshape(-1,len(NAMES)),columns=NAMES)
    data['excess_return']=y.ravel()
    data['formation_date']=np.repeat(pd.date_range('2001-01-31',periods=24,freq='ME'),60)
    fits, _, _ = estimate(data,2,['restricted','unrestricted'],[0,101],1e-8,2000)
    assert fits['unrestricted']['SSE']<1e-10 and fits['restricted']['SSE']>1
    assert np.isclose(fits['unrestricted']['W_alpha'],0.45**2,atol=1e-7)
    return {'status':'PASS','true_W_alpha':0.45**2,'recovered_W_alpha':fits['unrestricted']['W_alpha'],
            'restricted_SSE':fits['restricted']['SSE'],'unrestricted_SSE':fits['unrestricted']['SSE']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel',type=Path)
    p.add_argument('--panel-sha256')
    p.add_argument('--K',type=int,default=5)
    p.add_argument('--output-root',type=Path)
    p.add_argument('--model',choices=['restricted','unrestricted','both'],default='both')
    p.add_argument('--identification',choices=['audited-l18'],default='audited-l18')
    p.add_argument('--seeds',type=int,nargs='+',default=[0,101,202])
    p.add_argument('--tol',type=float,default=1e-8)
    p.add_argument('--max-iter',type=int,default=2000)
    p.add_argument('--synthetic',action='store_true')
    p.add_argument('--execute',action='store_true')
    p.add_argument('--acceptance',type=Path,help='Approved phase config for this exact panel')
    a=p.parse_args()
    if a.synthetic:
        if a.execute or a.panel:
            p.error('Synthetic validation uses only generated data')
        print(json.dumps(synthetic()))
        return
    if not a.panel or not a.panel_sha256:
        p.error('--panel and --panel-sha256 are required')
    data,labeled=preflight(a.panel,a.panel_sha256,a.K)
    print(json.dumps(dict(rows=len(data),labeled=len(labeled),months=labeled.formation_date.nunique(),K=a.K,execute=a.execute)))
    if not a.execute:
        return
    if not a.acceptance or not a.output_root or not 0<a.tol<1 or a.max_iter<1:
        p.error('Execution requires acceptance config, new output directory, and valid convergence parameters')
    conf=json.loads(a.acceptance.read_text(encoding='utf-8'))
    gate=json.loads(Path(conf['gate_D_status_file']).read_text(encoding='utf-8'))
    if not (conf.get('execute') is True and conf.get('explicit_user_execution_approval') is True and gate.get('Gate_D')=='PASS'
            and gate.get('phase3_ready') is True and conf['current_panel']['sha256']==a.panel_sha256.lower()
            and Path(conf['current_panel']['path']).resolve()==a.panel.resolve()
            and a.K in conf.get('approved_K',[])):
        p.error('Execution requires passed Gate D and explicit approval for this panel and K')
    dest=a.output_root.resolve()
    if dest.exists() or dest.is_relative_to(FROZEN.resolve()):
        p.error('Choose a new output directory outside frozen results')
    models=['restricted','unrestricted'] if a.model=='both' else [a.model]
    fits,starts,moments=estimate(labeled,a.K,models,a.seeds,a.tol,a.max_iter)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage=Path(temp)/'result';stage.mkdir()
        np.savez_compressed(stage/'moments.npz',**moments)
        pd.DataFrame(starts).to_csv(stage/'convergence.csv',index=False)
        for name,result in fits.items():
            np.savez_compressed(stage/f'fit_K{a.K}_{name}.npz',**result)
        (stage/'run_config.json').write_text(json.dumps(vars(a),default=str,indent=2),encoding='utf-8')
        stage.rename(dest)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
