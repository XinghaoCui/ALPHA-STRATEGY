from pathlib import Path
import numpy as np,pandas as pd,json,sys
import pyarrow.parquet as pq
R=Path(__file__).resolve().parent;G=R/'g01';D=R/'d02'
dst=R/sys.argv[1];dst.mkdir()
p=np.load(D/'params.npy','r');k=np.load(D/'keys.npz')
n=p.shape[1]
info=pd.read_csv(G/'summary.csv').set_index('run')
months=pd.read_csv(G/'monthly.csv',usecols=['month','run','filled','turnover','spread','impact','requested','unfilled','delist_cash','net','start','ending'])
quotes=np.load(D/'quotes.npy','r')
checks=[];why=[];turn=[]
expected=info.query("spec=='main' and aum==1e8 and share==.1 and cap==.1 and (capital=='growth' or days==1)").index
assert len(expected)==8 and set(expected)=={int(f.stem.split('_')[1]) for f in G.glob('events_*.parquet')}
for f in sorted(G.glob('events_*.parquet')):
    rid=int(f.stem.split('_')[1]);scenario=info.loc[rid]
    day=pd.read_csv(G/f'daily_{rid}.csv',index_col=0,parse_dates=True)
    ref=months.loc[months.run.eq(rid)].reset_index(drop=True)
    assert np.array_equal(day.index.values,k['days'])
    identity=day.equity-day.cash-day.market-day['long']+day.short
    assert identity.abs().max()<1e-4
    seen=np.zeros(len(day)*n,bool)
    rec=np.zeros((130,6));dollars=np.zeros(7);num=0
    for batch in pq.ParquetFile(f).iter_batches(batch_size=16000,use_threads=False):
        g=batch.to_pandas()
        m=g.m.values.astype(int);t=g.t.values.astype(int);i=g.i.values.astype(int)
        num+=len(g);key=t*n+i
        assert len(np.unique(key))==len(key) and not seen[key].any()
        seen[key]=True
        assert (g.execution>g.decision).all() and (k['months'][t]==m).all()
        assert np.array_equal(k['days'][t],g.execution.values) and np.array_equal(k['sec'][i],g.permno.values)
        age=t-np.searchsorted(k['months'],m)
        assert (age>=0).all()
        z=g.reason.eq(6).values
        np.add.at(rec[:,5],m[z],g.settlement.values[z])
        zz=z&(age==0)
        prior=p[m[zz],i[zz],0].copy()
        for ix in np.flatnonzero(~(prior>0)):
            dt=t[zz][ix];stk=i[zz][ix]
            path=quotes[:dt,stk]
            last=np.flatnonzero(np.abs(path[:,0])>0)[-1]
            prior[ix]=abs(path[last,0])/np.prod(path[last+1:,1],dtype=float)
        np.add.at(rec[:,0],m[zz],np.abs(g.goal-g.before).values[zz]*prior/quotes[t[zz],i[zz],1])
        a=g.loc[~z];u=m[~z];v=i[~z]
        assert (age[~z]<scenario.days).all()
        val=(a['fill']*a.price).abs().to_numpy()
        assert np.all(val<=a.cap.values+1e-6)
        assert ((a.goal-a.before)*a['fill']>=-1e-12).all()
        assert (a.goal-a.before-a['fill']-a.residual).abs().max()<1e-7
        ok=val>0
        assert not a.reason.values[ok].any()
        hs=p[u,v,5];sigma=p[u,v,7];adv=p[u,v,6]
        np.testing.assert_allclose(val[ok],np.minimum(np.abs(a.goal-a.before).values[ok]*a.price.values[ok],np.minimum(.01*adv[ok],.10*a.volume.values[ok])),rtol=1e-10,atol=1e-7)
        np.testing.assert_allclose(a.spread.values[ok],val[ok]*hs[ok],rtol=1e-10)
        np.testing.assert_allclose(a.impact.values[ok],val[ok]*.5*sigma[ok]*np.sqrt(val[ok]/adv[ok]),rtol=1e-10)
        first=(age[~z]==0)
        demand=np.abs(a.goal-a.before).values*a.base.values
        np.add.at(dollars,a.reason.values.astype(int),demand*first)
        for col,values in enumerate([first*demand,np.abs(a['fill'].values)*a.base.values,val,a.spread.values,a.impact.values]):
            np.add.at(rec[:,col],u,values)
    for j,col in enumerate(['requested','filled','turnover','spread','impact','delist_cash']):
        delta=np.abs(rec[:,j]-ref[col].values)
        assert delta.max()<1e-4,(col,delta.max())
        checks.append(dict(run=rid,field=col,max_dollar_diff=delta.max(),events=num,identity=identity.abs().max()))
    for j,amt in enumerate(dollars[:6]):why.append(dict(run=rid,reason=j,first_attempt_usd=amt))
    turn.append(dict(run=rid,mean_error=np.mean(day.error),minimum_equity=day.equity.min(),max_margin=day.margin.max()))
pd.DataFrame(checks).to_csv(dst/'checks.csv',index=False)
pd.DataFrame(why).to_csv(dst/'blockers.csv',index=False)
pd.DataFrame(turn).to_csv(dst/'equity.csv',index=False)
print(pd.DataFrame(checks).groupby('field').max())
print('independent event validation',len(turn))
