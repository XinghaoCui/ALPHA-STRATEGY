"""Read completed Phase 3 fits, verify them, and calculate descriptive diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from l18_core import NAMES, coefficients, diagnostics, sse
from run_independent_replication import PROJECT, RESULTS, HISTORICAL

sys.stdout.reconfigure(encoding='utf-8')
PROBS = [0,.01,.05,.10,.25,.50,.75,.90,.95,.99,1]
QUANTILES = ['min','p01','p05','p10','p25','median','p75','p90','p95','p99','max']


def units(values):
    return {f'{k}_{unit}':float(v)*factor for k,v in values.items()
            for unit,factor in [('decimal',1),('pct',100),('bps',10000)]}


def stats(a, weights=None):
    if weights is None:
        cuts = np.quantile(a,PROBS)
    else:
        order=np.argsort(a)
        w=weights[order]
        cuts=np.interp(PROBS,(np.cumsum(w)-w/2)/w.sum(),a[order])
    mean=np.average(a,weights=weights)
    out=dict(mean=mean,sd=np.sqrt(np.average((a-mean)**2,weights=weights)),
             mean_abs=np.average(abs(a),weights=weights),rms=np.sqrt(np.average(a*a,weights=weights)),
             positive_mass=np.average(np.maximum(a,0),weights=weights),negative_mass=np.average(np.minimum(a,0),weights=weights))
    return out|dict(zip(QUANTILES,cuts))


def read_npz(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def deciles(a, month):
    grouped=pd.Series(a).groupby(month)
    rank=grouped.rank(method='first').to_numpy()
    return np.minimum(9,np.floor(10*(rank-1)/np.bincount(month)[month])).astype(int)+1


def fitted(x, ti, c):
    return np.einsum('ij,ij->i',x,c.T[ti])


def acf_records(v, scope, identity):
    v=np.asarray(v,float)
    z=v-v.mean()
    denominator=z@z
    cumulative=0.
    for lag in range(1,25):
        acf=float(z[:-lag]@z[lag:]/denominator) if denominator>0 else np.nan
        cumulative+=acf**2/(len(z)-lag)
        yield dict(**identity,series=scope,lag=lag,acf=acf,ljung_box_Q=len(z)*(len(z)+2)*cumulative,
                   mean=v.mean(),sd=v.std(),n=len(z))


def main(out):
    assert Path.cwd().resolve()==PROJECT and out.parent==RESULTS
    complete=json.loads((out/'independent_fits_complete.json').read_text())
    assert complete==dict(specifications=4,models=8,starts=24,historical_parameters_read=False)
    release=json.loads((out/'conditional_research_release.json').read_text(encoding='utf-8'))
    panels={name:pd.read_parquet(info['path'],columns=['formation_date','permno','excess_return','label_available',*NAMES])
            .sort_values(['formation_date','permno']).reset_index(drop=True) for name,info in release['panels'].items()}
    tables={}
    def add(name,row):tables.setdefault(name,[]).append(row)
    fits_by_spec={}
    alphas={}
    ab=panels['B'].label_available.to_numpy()
    full_x=panels['A'][NAMES].to_numpy(float)
    common_x=full_x[ab]
    common_y=panels['B'].loc[ab,'excess_return'].to_numpy(float)
    common_yy=common_y@common_y
    dates,full_t=np.unique(panels['A'].formation_date.to_numpy(),return_inverse=True)
    tolerances=release['historical_comparison_tolerances']
    historical_available=HISTORICAL.is_dir()
    rounded={('A',5):(.24214776,.24253705,2.49056263e-5),('A',6):(.24597401,.24635028,1.93592330e-5),
             ('B',5):(.24246463,.24285138,2.49229212e-5),('B',6):(.24628075,.24665577,1.93570046e-5)}

    def compare(label,new,old,atol,identity):
        a,b=np.asarray(new),np.asarray(old)
        assert a.shape==b.shape
        add('cross_workspace_replication_check',dict(**identity,measure=label,
            max_abs_difference=float(np.max(abs(a-b))),atol=atol,rtol=tolerances['rtol'],
            passes=bool(np.allclose(a,b,rtol=tolerances['rtol'],atol=atol)),
            reference='historical_full_precision' if historical_available else 'reported_rounded'))

    for panel,data in panels.items():
        mask=data.label_available.to_numpy()
        x=full_x[mask];y=data.loc[mask,'excess_return'].to_numpy(float);ti=full_t[mask]
        boundaries=np.r_[0,np.cumsum(np.bincount(ti))]
        counts=np.diff(boundaries)
        q_check=np.empty((19,292));w_check=np.empty((19,19,292))
        for t,(lo,hi) in enumerate(zip(boundaries[:-1],boundaries[1:])):
            z=x[lo:hi]
            q_check[:,t]=np.einsum('ij,i->j',z,y[lo:hi])/len(z)
            w_check[:,:,t]=np.einsum('ij,ik->jk',z,z)/len(z)
        for k in [5,6]:
            spec=dict(panel=panel,K=k)
            tag=f'{panel}-K{k}'
            dest=out/tag
            m=read_npz(dest/'moments.npz')
            q,w,n,yy=(m[c] for c in ['Q','W','N','yy'])
            np.testing.assert_array_equal(n,counts)
            np.testing.assert_array_equal(dates,m['dates'])
            for a,b in [(q,q_check),(w,w_check),(yy,y@y)]:
                np.testing.assert_allclose(a,b,atol=1e-11,rtol=1e-11)
            for t,date in enumerate(dates):
                add('moment_diagnostics',dict(**spec,date=date,N=n[t],rank=np.linalg.matrix_rank(w[:,:,t]),
                        condition=np.linalg.cond(w[:,:,t]),Q_check_max=abs(q[:,t]-q_check[:,t]).max(),
                        W_check_max=abs(w[:,:,t]-w_check[:,:,t]).max()))
            if historical_available:
                oldm=read_npz(HISTORICAL/tag/'moments.npz')
                np.testing.assert_array_equal(oldm['dates'],dates)
                for c in ['Q','W','N','yy']:
                    compare(c,m[c],oldm[c],tolerances['atol_moment'],spec|dict(model='both'))
            starts=pd.read_csv(dest/'convergence.csv')
            assert len(starts)==6 and set(starts.seed)=={0,101,202}
            summaries={}
            for mode in ['restricted','unrestricted']:
                ident=spec|dict(model=mode)
                filename=f'fit_K{k}_{mode}.npz'
                fit=read_npz(dest/filename)
                g,f=fit['G'],fit['F']
                intercept=mode=='unrestricted'
                assert f.shape==(k,292) and g.shape==(19,k+int(intercept))
                constraint=diagnostics(fit)
                assert fit['converged'] and fit['gap']<=2e-8
                assert max(constraint[c] for c in ['beta_orth_error','alpha_orth_error','factor_offdiag','ident_fitted_error'])<=1e-7
                assert constraint['factor_ordered'] and constraint['factor_means_positive']
                add('identification_diagnostics',ident|constraint)
                c=coefficients(fit)
                prediction=fitted(x,ti,c)
                exact=float(np.square(y-prediction).sum())
                np.testing.assert_allclose(exact,fit['SSE'],rtol=1e-10,atol=1e-8)
                moment=sse(q,w,n,c,float(yy))
                np.testing.assert_allclose(exact,moment,rtol=1e-10,atol=1e-8)
                alpha=g[:,k] if intercept else np.zeros(19)
                pred_coef=g[:,:k]@f.mean(axis=1)+alpha
                pred_sse=float(np.square(y-x@pred_coef).sum())
                common_sse=float(np.square(common_y-fitted(common_x,full_t[ab],c)).sum())
                row=ident|dict(n=len(x),months=292,total_R2=1-exact/yy,predictive_R2_in_sample=1-pred_sse/yy,
                    individual_SSE=exact,moment_SSE=moment,common_SSE=common_sse,common_R2=1-common_sse/common_yy,
                    W_alpha=float(alpha@alpha),gap=float(fit['gap']),iterations=int(fit['iterations']))
                add('model_fit_summary',row);summaries[mode]=row
                fits_by_spec[panel,k,mode]=(g,f,row)
                trial=starts[starts.model.eq(mode)].copy()
                minimum=trial.loc[trial.accepted,'SSE'].min()
                np.testing.assert_allclose(minimum,exact,rtol=1e-10,atol=1e-8)
                winner=trial.loc[trial.accepted,'SSE'].idxmin()
                for ix,s in trial.iterrows():
                    add('convergence_diagnostics',spec|s.to_dict()|dict(selected=ix==winner,delta_SSE_vs_selected=s.SSE-minimum))
                cov=np.cov(f,bias=True); corr=np.corrcoef(f)
                for j in range(k):
                    for t,date in enumerate(dates):
                        add('factor_estimates',ident|dict(factor=j+1,kind='latent',date=date,**units({'return':f[j,t]})))
                    for l in range(k):
                        add('factor_covariance_correlation',ident|dict(factor_i=j+1,factor_j=l+1,mean_i=f[j].mean(),covariance_decimal_squared=cov[j,l],correlation=corr[j,l]))
                if intercept:
                    for date in dates:
                        add('factor_estimates',ident|dict(factor=k+1,kind='fixed_alpha_multiplier',date=date,fixed_value=1))
                if historical_available:
                    old=read_npz(HISTORICAL/tag/filename)
                    old_c=coefficients(old)
                    for key,atol in [('SSE','atol_SSE'),('R2','atol_R2'),('W_alpha','atol_R2')]:
                        compare(key,fit[key],old[key],tolerances[atol],ident)
                    compare('fitted_stock_returns',prediction,fitted(x,ti,old_c),tolerances['atol_return'],ident)
                    compare('fitted_managed_returns',np.einsum('ijt,jt->it',w,c),np.einsum('ijt,jt->it',w,old_c),tolerances['atol_return'],ident)
                    angle=subspace_angles(g[:,:k],old['G'][:,:k]).max()
                    compare('beta_space_max_angle_rad',angle,0,1e-6,ident)
                    if intercept:
                        compare('fitted_stock_alpha',x@alpha,x@old['G'][:,k],tolerances['atol_return'],ident)
                else:
                    ref=rounded[panel,k]
                    compare('R2',fit['R2'],ref[int(intercept)],5e-9,ident)
                    if intercept:compare('W_alpha',fit['W_alpha'],ref[2],5e-13,ident)
                if not intercept:
                    continue
                a_all=full_x@alpha
                alphas[panel,k]=a_all
                for j,name in enumerate(NAMES):
                    add('gamma_alpha_coefficients',spec|dict(instrument=name,is_constant=j==0,sign=np.sign(alpha[j]),
                        squared_contribution=alpha[j]**2,share_squared_norm=alpha[j]**2/(alpha@alpha),
                        **units({'coefficient':alpha[j],'absolute_coefficient':abs(alpha[j])})))
                for sample,sx,st,sa in [('estimation',x,ti,a_all[mask]),('formation',full_x,full_t,a_all)]:
                    base=spec|dict(sample=sample)
                    for weighting, weights in [('stock_month',None),('equal_month',1/np.bincount(st)[st])]:
                        ss=stats(sa,weights)
                        xmom=np.average((sx@alpha)*sa,weights=weights)
                        # Explicit quadratic form, accumulating 19x19 monthly blocks.
                        cut=np.r_[0,np.cumsum(np.bincount(st))]
                        xx=np.array([sx[l:h].T@sx[l:h]/(h-l) for l,h in zip(cut[:-1],cut[1:])])
                        ezz=np.average(xx,axis=0,weights=np.diff(cut) if weights is None else None)
                        rms2=float(alpha@ezz@alpha)
                        np.testing.assert_allclose([rms2,xmom],ss['rms']**2,rtol=1e-11,atol=1e-17)
                        add('alpha_economic_magnitude',base|dict(weighting=weighting,n=len(sa),W_alpha=alpha@alpha,
                            rms_squared_quadratic=rms2,positive_fraction=np.average(sa>0,weights=weights),
                            **units(ss|dict(coefficient_norm=np.linalg.norm(alpha),nonconstant_norm=np.linalg.norm(alpha[1:]),constant=alpha[0]))))
                    contribution=sx*alpha
                    cov_c=np.cov(contribution,rowvar=False,bias=True)
                    np.testing.assert_allclose(cov_c.sum(),sa.var(),atol=1e-16,rtol=1e-10)
                    add('alpha_covariance_decomposition',base|dict(marginal_variance_sum=np.trace(cov_c),
                        off_diagonal_covariance_sum=cov_c.sum()-np.trace(cov_c),total_variance=sa.var()))
                    groups=deciles(sa,st)
                    for t,(lo,hi) in enumerate(zip(cut[:-1],cut[1:])):
                        month=base|dict(date=dates[t],n=hi-lo)
                        add('monthly_alpha_distribution',month|units(stats(sa[lo:hi])))
                        for j,name in enumerate(NAMES):
                            col=contribution[lo:hi,j]
                            add('monthly_characteristic_contribution',month|dict(instrument=name)|
                                units(dict(mean=col.mean(),rms=np.sqrt(np.mean(col**2)))))
                        for d in range(1,11):
                            member=groups[lo:hi]==d
                            means=sx[lo:hi][member].mean(axis=0)
                            add('alpha_decile_diagnostics',month|dict(decile=d,n=int(member.sum()))|
                                units(dict(alpha_mean=sa[lo:hi][member].mean()))|dict(zip(NAMES,means)))
                    for j,name in enumerate(NAMES):
                        add('characteristic_alpha_contribution',base|dict(instrument=name,variance=cov_c[j,j],
                            covariance_with_total=cov_c[j].sum(),signed_variance_share=cov_c[j].sum()/cov_c.sum())|
                            units(stats(contribution[:,j])))
                d=q-np.einsum('ijt,jt->it',w,c)
                raw=d*n
                u,s,_=np.linalg.svd(d-d.mean(axis=1,keepdims=True),full_matrices=False)
                np.savez_compressed(dest/'managed_residuals.npz',D=d,N_times_D=raw,dates=dates,N=n,
                                    principal_directions=u,singular_values=s,instruments=np.array(NAMES))
                for matrix,kind in [(d,'D'),(raw,'N_times_D')]:
                    for j,name in enumerate(NAMES):
                        tables.setdefault('residual_dependence_diagnostics',[]).extend(acf_records(matrix[j],f'{kind}:{name}',spec))
                    norm=np.linalg.norm(matrix,axis=0)
                    tables['residual_dependence_diagnostics'].extend(acf_records(norm,f'{kind}:norm',spec))
                    for t,date in enumerate(dates):
                        add('residual_monthly_volatility',spec|dict(kind=kind,date=date,L2_norm=norm[t],cross_instrument_rms=norm[t]/np.sqrt(19)))
                for j in range(3):
                    projected=u[:,j]@d
                    for series,label in [(projected,'residual_PC'),(projected**2,'residual_PC_squared')]:
                        tables['residual_dependence_diagnostics'].extend(acf_records(series,f'{label}{j+1}',spec))
                for j in range(k):
                    tables['residual_dependence_diagnostics'].extend(acf_records(f[j],f'factor{j+1}',spec))
            a,b=(summaries[p] for p in ['restricted','unrestricted'])
            add('incremental_fit',spec|dict(SSE_R_minus_U=a['individual_SSE']-b['individual_SSE'],
                R2_U_minus_R=b['total_R2']-a['total_R2'],common_R2_U_minus_R=b['common_R2']-a['common_R2']))

    def alpha_comparison(left,right,table):
        a,b=alphas[left][ab],alphas[right][ab]
        ati=full_t[ab]
        rank_a,rank_b=rankdata(a),rankdata(b)
        ga,fa,_=fits_by_spec[*left,'unrestricted']
        gb,fb,_=fits_by_spec[*right,'unrestricted']
        da,db=deciles(a,ati),deciles(b,ati)
        result=dict(left=f'{left[0]}-K{left[1]}',right=f'{right[0]}-K{right[1]}',common_n=len(a),
            pearson=np.corrcoef(a,b)[0,1],spearman=np.corrcoef(rank_a,rank_b)[0,1],
            same_decile=np.mean(da==db),top_decile_retained=np.mean(db[da==10]==10),
            bottom_decile_retained=np.mean(db[da==1]==1),
            beta_max_principal_angle_deg=np.degrees(subspace_angles(ga[:,:left[1]],gb[:,:right[1]])).max(),
            factor_max_principal_angle_deg=np.degrees(subspace_angles(fa.T,fb.T)).max(),
            **units(dict(alpha_difference_rms=np.sqrt(np.mean((a-b)**2)))))
        for model in ['restricted','unrestricted']:
            for side,tag in [('left',left),('right',right)]:
                for v in ['common_R2','common_SSE']:
                    result[f'{side}_{model}_{v}']=fits_by_spec[*tag,model][2][v]
        if left[1]==right[1]:
            delta=gb[:,-1]-ga[:,-1]
            result|=units(dict(gamma_alpha_l2_diff=np.linalg.norm(delta)))
            for j,name in enumerate(NAMES):
                add('A_B_gamma_alpha_differences',dict(K=left[1],instrument=name,**units(dict(B_minus_A=delta[j]))))
        add(table,result)
    for k in [5,6]:alpha_comparison(('A',k),('B',k),'A_B_alpha_comparison')
    for p in ['A','B']:alpha_comparison((p,5),(p,6),'K5_K6_comparison')
    assert len(tables['convergence_diagnostics'])==24
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    print('Finished diagnostics',len(tables),'tables',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    with threadpool_limits(limits=1):
        main(parser.parse_args().output.resolve())
