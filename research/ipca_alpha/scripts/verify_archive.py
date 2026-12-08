import argparse
from pathlib import Path
import ast,hashlib,json,sys
import numpy as np
import pandas as pd
from scipy.stats import norm

A=Path(__file__).resolve().parents[1]
R=A.parents[2]
I=R/'results/independent_ipca_alpha'
P=R/'results/portfolio_alpha_phase7_2_20261208/run_003'
S=R/'results/portfolio_alpha_phase7_3_20261208/run_002'
D=I/'phase7_4_to_7_6_20261208/run_001'
B=D/'phase7_4'
L=D/'phase7_5'
W=D/'phase7_6'
checks=[]

def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def check(item,passed,detail='',severity='FAIL'):
    state='PASS' if passed else severity
    checks.append(dict(status=state,check=item,detail=str(detail)))
    print(f'{state} {item} {detail}',flush=True)

def equal(item,actual,expected,atol=1e-10):
    actual,expected=np.asarray(actual),np.asarray(expected)
    if actual.shape!=expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        check(item,False,f'unexpected shape or nonfinite: {actual.shape}, {expected.shape}')
        return
    err=float(np.abs(actual-expected).max(initial=0))
    check(item,err<=atol,f'max absolute difference {err:.3g}, tolerance {atol:g}')

def csv(p):
    return pd.read_csv(p,float_precision='round_trip')

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def hash_checks(all_hashes):
    reg=load(A/'05_frozen_hash_registry.json')
    needed={**load(D/'frozen_inputs.json')}
    for home,file in ((P,'reproducibility_manifest.json'),(D,'reproducibility_manifest.json')):
        outputs=load(home/file)['outputs']
        if isinstance(outputs,dict):
            needed.update({str(home/k):v for k,v in outputs.items() if isinstance(v,str)})
        else:
            needed.update({str(home/x['path']):x['sha256'] for x in outputs})
    if all_hashes:
        for k,v in reg['files'].items():
            p=Path(k)
            if 'sha256' in v and reg['files'][k]['sha256']!=needed.get(k,v['sha256']):
                check(f'historical hash conflicts with baseline {k}',False)
            if 'sha256' in v:
                needed.setdefault(k,v['sha256'])
            else:
                check(f'baseline unreadable {k}',False,v)
    missing=[]; changed=[]
    for k,digest in needed.items():
        try:
            if sha(Path(k))!=digest: changed.append(k)
        except OSError:
            missing.append(k)
    check('frozen input and output existence',not missing,missing or f'{len(needed)} files')
    check('frozen input and output SHA256',not changed,changed or f'{len(needed)} hashes')
    snaps=load(A/'source_manifest.json')
    bad=[x['path'] for x in snaps if x['baseline']!=x['sha256'] or sha(A/'source_snapshot'/x['path'])!=x['sha256']]
    check('source snapshots',not bad,bad or f'{len(snaps)} copies')
    invalid=[]
    for x in snaps:
        try: ast.parse((A/'source_snapshot'/x['path']).read_text(encoding='utf-8-sig'))
        except SyntaxError: invalid.append(x['path'])
    check('source syntax',not invalid,invalid or len(snaps))

def ols_hac(y,f,lag):
    X=np.column_stack((np.ones(len(y)),f))
    q,r=np.linalg.qr(X)
    inverse=np.linalg.solve(r,q.T)
    beta=inverse@y
    u=y-X@beta
    # Direct observation-pair Bartlett kernel, then project through QR inverse.
    index=np.arange(len(y))
    kernel=np.maximum(1-np.abs(index[:,None]-index)/(lag+1),0)
    jac=inverse*u
    variance=jac@kernel@jac.T
    se=np.sqrt(variance.diagonal())
    t=beta/se
    z=norm.ppf(.975)
    return dict(estimate=beta,se=se,t=t,p=2*norm.sf(abs(t)),ci_low=beta-z*se,ci_high=beta+z*se,r2=1-u@u/((y-y.mean())@(y-y.mean()))),variance

def numerical():
    spec=load(P/'ipca_model_specification.json')
    names=spec['instruments']
    check('frozen model parameters',len(names)==19 and names[0]=='constant' and spec['restricted'] and spec['training_stock_months']==442272 and spec['seeds']==[0,101,202] and spec['regularization']==0 and spec['max_iter']==2000 and spec['tol']==1e-8)
    panel=Path(load(P/'input_manifest.json')['panel_a'])
    cols=['formation_date','permno',*names,'label_available']
    pa=pd.read_parquet(panel,columns=cols)
    pb=pd.read_parquet(panel.with_name('M1_candidate_B.parquet'),columns=cols)
    check('A and B sizes and distinct keys',len(pa)==len(pb)==784100 and pa.label_available.sum()==783228 and pb.label_available.sum()==782971 and not pa.duplicated(cols[:2]).any() and not pb.duplicated(cols[:2]).any())
    check('identical A and B instruments',pa.drop(columns='label_available').equals(pb.drop(columns='label_available')) and (pa.label_available & ~pb.label_available).sum()==257)
    label=pd.read_parquet(P/'natural_month_label_audit.parquet').dropna(subset=['natural_excess'])
    joined=label.merge(pa[cols[:-1]],on=cols[:2],validate='one_to_one')
    joined['month']=joined.return_month_end.dt.strftime('%Y-%m')
    tr=joined[joined.month<='2015-01']
    ev=joined[joined.month>'2015-01']
    check('training window and stock-month count',len(tr)==442272 and tr.month.nunique()==162 and (tr.month.min(),tr.month.max())==('2001-08','2015-01'))
    months=list(pd.period_range('2015-02','2025-11',freq='M').astype(str))
    check('evaluation months and previous formation',sorted(ev.month.unique())==months and ((ev.formation_date.dt.to_period('M')+1)==ev.return_month_end.dt.to_period('M')).all())
    rec=csv(P/'monthly_reconciliation.csv').set_index('month')
    y=rec.loc[months].excess_total.to_numpy()
    equal('P03 net capital less RF once',rec.total_net-rec.rf,rec.excess_total,1e-12)
    equal('P03 independent historical monthly ledger gaps',rec[['net_capital_difference','trading_difference']],np.zeros((131,2)),1e-12)
    ff=Path(load(A/'05_frozen_hash_registry.json')['data_root'])/'CRSP/ff_factors_daily.parquet'
    rf=pd.read_parquet(ff,columns=['date','rf'])
    rf['month']=pd.to_datetime(rf.date).dt.strftime('%Y-%m')
    compound=(1+rf.set_index('month').rf).groupby(level=0).prod()-1
    equal('daily RF compound',compound.loc[rec.index],rec.rf,1e-12)
    bridge=csv(S/'phase73_accounting_bridge.csv')
    categories=['cash_interest','proceeds_interest','short_margin_interest','futures_margin_interest','financing_cost','borrow_fee','unborrowable_cost','futures_basis_roll_cost','subtract_RF_B_once']
    equal('P03 B minus C capital bridge',bridge.excess_total-bridge.trading_pnl_ratio,bridge[categories].sum(axis=1),1e-12)
    equal('C stocks and hedge less order costs',bridge.stock_pnl+bridge.hedge_pnl-bridge.transaction_cost,bridge.trading_pnl_ratio,1e-12)
    fac=csv(P/'ipca_factor_returns.csv')
    report=csv(P/'portfolio_alpha_B.csv')
    historical_cov=csv(S/'phase73_hac_covariance.csv')
    for k in (5,6):
        with np.load(P/f'natural_month_K{k}_restricted_training_fit.npz',allow_pickle=False) as fit:
            g=fit['G']; check(f'K{k} Gamma and F dimensions',g.shape==(19,k) and fit['F'].shape==(k,162) and bool(fit['converged']) and float(fit['gap'])<=2e-8)
        equal(f'K{k} Gamma orthogonality',g.T@g,np.eye(k),1e-12)
        rebuilt=np.stack([np.linalg.lstsq(frame[names].to_numpy()@g,frame.natural_excess.to_numpy(),rcond=None)[0] for _,frame in ev.groupby('month',sort=True)])
        frozen=fac[fac.K==k].pivot(index='month',columns='factor',values='return_decimal').loc[months].to_numpy()
        equal(f'K{k} realized factors from stock-level SVD least squares',rebuilt,frozen)
        for lag in (4,6,12):
            calc,cov=ols_hac(y,rebuilt,lag)
            rows=report[(report.K==k)&(report.lag==lag)].set_index('term').loc[['alpha',*[f'F{i}' for i in range(1,k+1)]]]
            ref_cov=historical_cov.query("kind=='B_net_capital' and K==@k and lag==@lag").pivot(index='left',columns='right',values='covariance')
            equal(f'K{k} HAC{lag} full covariance',cov,ref_cov.loc[rows.index,rows.index].to_numpy(),1e-12)
            for key,val in calc.items():
                equal(f'K{k} HAC{lag} {key}',val,rows[key].iloc[0] if key=='r2' else rows[key].to_numpy())
            equal(f'K{k} HAC{lag} annualized alpha',12*calc['estimate'][0],rows.annualized_alpha.iloc[0])
            if k==5 and lag==4:
                alpha=calc['estimate'][0]
                base_se=calc['se'][0]
    rep=pd.read_parquet(B/'bootstrap_replications.parquet')
    pval=csv(B/'bootstrap_pvalues.csv')
    ci=csv(B/'bootstrap_confidence_intervals.csv')
    for length in (6,12,24):
        s=rep[rep.L==length].sort_values('draw')
        check(f'L{length} Bootstrap population',len(s)==2000 and s.draw.tolist()==list(range(2000)) and s.accepted.all())
        t=(s.alpha-alpha)/s.se
        pcts=np.quantile(s.alpha,[.025,.975])
        bounds={'percentile':pcts,'basic':2*alpha-pcts[::-1],'bootstrap_t':alpha-base_se*np.quantile(t,[.975,.025])}
        for method,metric,threshold in [('centered_two_sided',abs(s.alpha-alpha),abs(alpha)),('studentized_two_sided',abs(t),abs(alpha/base_se))]:
            saved=pval[(pval.L==length)&(pval.method==method)].iloc[0]
            count=int((metric>=threshold).sum())
            equal(f'L{length} {method} count and corrected p',[count,(count+1)/2001],[saved.exceed_count,saved.corrected_p])
        for method,limits in bounds.items():
            selected=ci[(ci.L==length)&(ci.method.str.lower().str.replace('-','_')==method)]
            check(f'L{length} {method} interval exists',len(selected)==1,','.join(ci.method.unique()))
            if len(selected)==1: equal(f'L{length} {method} interval',limits,selected[['lo','hi']].iloc[0].to_numpy())
    ledger=pd.read_parquet(L/'five_leg_monthly_contribution_ledger.parquet')
    if 'month' in ledger.columns: ledger=ledger.set_index('month')
    components=['core','small','wq40Q','neissQ','ipca','shared']
    equal('five legs plus Shared monthly',ledger[components].sum(axis=1),ledger.nm_b,1e-12)
    replicates=pd.read_parquet(L/'leg_bootstrap_replications.parquet')
    equal('L12 leg alpha sum each draw',replicates[components].sum(axis=1),replicates.portfolio_alpha,1e-12)
    leg=csv(L/'leg_alpha_attribution.csv').query('lag==4').set_index('component')
    equal('five leg OLS intercepts add to portfolio alpha',leg.loc[components,'alpha'].sum(),alpha,1e-12)
    interval=csv(L/'leg_bootstrap_inference.csv').set_index('component').loc['ipca']
    equal('IPCA leg percentile interval',np.quantile(replicates.ipca,[.025,.975]),interval[['percentile_lo','percentile_hi']].astype(float).to_numpy())
    pairs=csv(L/'paired_alpha_difference.csv').query('lag==4').iloc[0]
    strict=csv(S/'phase73_sample_eligibility_sensitivity.csv').query("K==5 and lag==4 and term=='alpha'").iloc[0]
    sub=csv(W/'subperiod_alpha.csv').query('lag==4').set_index('period')
    trim=csv(W/'partial_holdout_sensitivity.csv').query('lag==4 and target==target').sort_values('target')
    main=report.query("K==5 and lag==4 and term=='alpha'").iloc[0]
    alt=report.query("K==6 and lag==4 and term=='alpha'").iloc[0]
    headline=[('K5 bp',main.estimate*1e4,29.76,.005),('K5 annual percent',main.annualized_alpha*100,3.572,.0005),('K5 p',main.p,.00022608,5e-9),('K5 t',main.t,3.688,.0005),('K5 R2',main.r2,.394,.0005),('K6 bp',alt.estimate*1e4,27.07,.005),('K6 annual percent',alt.annualized_alpha*100,3.249,.0005),('K6 p',alt.p,.00012276,5e-9),('strict path bp',strict.estimate*1e4,29.93,.005),('strict path p',strict.p,.00023877,5e-9),('IPCA contribution bp',leg.loc['ipca','alpha_bp'],11.59,.005),('paired difference bp',pairs.alpha_bp,-10.34,.005),('paired p',pairs.p,.16435,5e-6),('three subperiod bp',sub.loc[['P1','P2','P3'],'alpha_bp'],[27.72,31.46,36.37],.005),('partial deletion bp',trim.alpha_bp,[27.54,26.29,24.29],.005)]
    for item,actual,expected,tol in headline: equal(item,actual,expected,tol)
    check('L12 three positive interval lower bounds',len(ci[ci.L==12])==3 and (ci.loc[ci.L==12,'lo']>0).all())

def main():
    parser=argparse.ArgumentParser(description='Read-only verification of frozen research evidence.')
    parser.add_argument('--full-hashes',action='store_true')
    parser.add_argument('--numeric-only',action='store_true',help='Skip hashes for diagnostics only')
    parser.add_argument('--json',type=Path)
    args=parser.parse_args()
    if args.json and not args.json.resolve().is_relative_to(A): parser.error('Log must stay inside archive')
    for section,fn in [('Hash and isolation',lambda:hash_checks(args.full_hashes)),('Numerical',numerical)]:
        if section=='Hash and isolation' and args.numeric_only: continue
        try:
            fn()
        except Exception as ex:
            check(section,False,repr(ex))
    check('Historical Gate D and full holdings exclusion',False,'Historical Gate D FAIL remains; full holdings exclusion blocked',severity='WARNING')
    if args.json: args.json.write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf8')
    return int(any(x['status']=='FAIL' for x in checks))
if __name__=='__main__':
    sys.exit(main())

