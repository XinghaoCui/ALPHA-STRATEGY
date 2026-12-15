"""Independent post-run verification. No portfolio engine or pricing imports."""
from pathlib import Path
import sys,csv,json,itertools,math,statistics
import numpy as np
R=Path(__file__).resolve().parent
def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def write(out,rows):
    with out.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def audit(out):
    out.mkdir()
    ff=list(read(R/'d02/monthly_factors.csv'))
    periods=[r[''] for r in ff]
    assert len(set(periods))==130
    X=np.array([[1.]+[float(r[k]) for k in 'mktrf smb hml rmw cma umd'.split()] for r in ff])
    rf=np.array([float(r['rf']) for r in ff])
    dates=np.array([r['formation_date'] for r in read(R/'baseline/monthly_turnover.csv')])
    inv=np.linalg.inv(X.T@X)
    # Build an independent full Bartlett kernel for each lag.
    distance=np.abs(np.subtract.outer(np.arange(130),np.arange(130)))
    kernels={k:np.maximum(1-distance/(k+1),0.) for k in (3,4,5)}
    checks=[];rows=[];main=[];season=[];cross=[];tops=[];groups={};ref={};durations={}
    for folder in ['g01','g02']:
        d=R/folder
        info=json.loads((d/'complete.json').read_text())
        lookup={r['run']:r for r in read(d/'summary.csv')}
        assert len(lookup)==info['paths']
        durations[folder]=info['seconds']
        seen=set()
        for key,block in itertools.groupby(read(d/'monthly.csv'),lambda r:r['run']):
            assert key not in seen
            seen.add(key)
            s=lookup[key];ls=list(block)
            assert [i['month'] for i in ls]==periods
            def col(k):return np.array([float(i[k]) for i in ls])
            pnl=sum(col(k) for k in 'stock_gain hedge_gain market_gain interest'.split())-sum(col(k) for k in 'borrow roll financing spread impact market_cost hedge_cost'.split())
            r=pnl/col('start')
            drift=np.max(np.abs(np.r_[float(s['aum']),col('ending')[:-1]]+col('flow')-col('start'))/col('start'))
            ret_error=np.max(abs(r-col('net')))
            assert drift<1e-10 and ret_error<1e-10
            assert np.max(abs(col('requested')-col('unfilled')-col('filled'))/col('start'))<1e-10
            assert (col('filled')>=0).all() and (col('unfilled')>-1e-5).all()
            y=r-rf
            beta=np.linalg.lstsq(X,y,rcond=None)[0]
            resid=y-X@beta
            scores=X*resid[:,None]
            nav=np.r_[1.,np.exp(np.cumsum(np.log1p(r)))]
            dd=nav/np.maximum.accumulate(nav)-1
            v=dict(sharpe=math.sqrt(12)*statistics.mean(y)/statistics.stdev(y),alpha=12*beta[0],mdd=min(dd),cagr=nav[-1]**(12/130)-1,
                   fill=col('filled').sum()/col('requested').sum(),minimum=min(col('filled')/col('requested')))
            for k,H in kernels.items():
                cov=inv@(scores.T@H@scores)@inv
                v['t'+str(k)]=beta[0]/math.sqrt(cov[0,0])
            assert np.isfinite(list(v.values())).all() and np.isfinite([float(s[k]) for k in v]).all()
            err=max(abs(val-float(s[k])) for k,val in v.items())
            assert err<1e-8 and np.max(abs(nav[1:]-col('nav')))<1e-8,(folder,key,err)
            assert float(s['max_error'])<1e-9
            eligible=(v['fill']>=.99 and v['minimum']>=.95 and v['sharpe']>=1 and v['alpha']>0 and not col('violations').sum() and not col('unpriced').sum())
            assert bool(eligible)==(s['pass_all']=='True')
            checks.append(dict(batch=folder,run=key,net_error=ret_error,metric_error=err,flow_error=drift))
            if s['spec']=='frictionless':
                id0=(s['portfolio'],s['capital'])
                if folder=='g02':
                    np.testing.assert_allclose(ref[id0],r,rtol=0,atol=1e-13)
                    continue
                ref[id0]=r
            annual_vol=np.std(r,ddof=1)*np.sqrt(12)
            extra=dict(batch=folder,vol=annual_vol,annual_excess=12*y.mean(),geometric_excess=v['cagr']-(np.prod(1+rf)**(12/130)-1),
                       hit=np.mean(y>0),sortino=math.sqrt(12)*y.mean()/np.sqrt(np.mean(np.minimum(y,0.)**2)),
                       calmar=v['cagr']/abs(v['mdd']),tail05=y[y<=np.quantile(y,.05)].mean(),
                       annual_fee=12*np.mean(col('fee')/col('start')),monthly_median=np.median(r),
                       low95=v['alpha']-1.96*float(s['se5']),high95=v['alpha']+1.96*float(s['se5']))
            rows.append({**extra,**s})
            if s['spec']=='main':
                g=tuple(s[k] for k in ['portfolio','capital','days','share','cap'])
                groups.setdefault(g,[]).append(s)
                if s['share']==s['cap']=='0.1' and s['aum']=='100000000.0':
                    for dt,row in zip(dates,ls):
                        main.append(dict(batch=folder,portfolio=s['portfolio'],capital=s['capital'],days=s['days'],formation=dt,**row))
        assert seen==set(lookup)
        for path,dest in [('quarters.csv',season),('top10.csv',tops)]:
            for row in read(d/path):
                s=lookup[row['run']]
                if s['spec']=='main':dest.append(dict(batch=folder,**{k:s[k] for k in 'portfolio capital days share cap aum'.split()},**row))
        for row in read(d/'crossings.csv'):
            s=lookup[row['before']]
            cross.append(dict(batch=folder,**{k:s[k] for k in 'portfolio capital days share cap'.split()},**row))
    assert len(groups)==108
    decisions=[]
    for g,l in groups.items():
        l.sort(key=lambda x:float(x['aum']))
        assert set([1e6,3e6,1e7,3e7,5e7,1e8,3e8,1e9,25080557017.243694]).issubset(float(x['aum']) for x in l)
        ok=[s for s in l if s['pass_all']=='True']
        cand=ok[-1]['aum'] if ok else ''
        fail=next((s for s in l if not ok or float(s['aum'])>float(cand)),None)
        decisions.append(dict(zip('portfolio capital days share cap'.split(),g),tested=len(l),candidate=cand,
            nearest_failure=fail['aum'] if fail else '',reason=fail['fail'] if fail else '',best_fill=max(float(s['fill']) for s in l),
            best_minimum=max(float(s['minimum']) for s in l),min_alpha=min(float(s['alpha']) for s in l),min_t5=min(float(s['t5']) for s in l)))
    for name,table in [('audit',checks),('summary',rows),('one_hundred_million',main),('quarter',season),('thresholds',cross),('decisions',decisions),('private_top10',tops)]:
        write(out/(name+'.csv'),table)
    report=dict(paths=len(checks),unique=len(rows),monthly=len(checks)*130,main=sum(len(v) for v in groups.values()),curves=len(groups),durations=durations,
                largest_net_error=max(s['net_error'] for s in checks),largest_metric_error=max(s['metric_error'] for s in checks),
                daily_max_error=max(float(s['max_error']) for s in rows),pass_curves=sum(bool(s['candidate']) for s in decisions))
    print(report)
    (out/'verification.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':audit(R/sys.argv[1])
