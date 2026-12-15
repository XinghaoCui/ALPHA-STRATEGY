from books import *
def pack(dst):
    dst.mkdir()
    d=data(); targets=get('signals');targets['ibes']=get('ib_raw')
    weights=layer('outer_weights').loc[dates].rename(columns={'small':'ibes'})
    risk=layer('core_risk').loc[dates]
    tickers=set()
    for leg,x in targets.items():
        if leg=='small':continue
        for t,s in x.items():
            if t>=pd.Timestamp('2014-12-31'):tickers.update(s.index)
    ii=ids.get_indexer(sorted(tickers));assert min(ii)>=0
    sec=ids[ii];N=len(sec)
    grid=days[(days>dates[0])&(days<'2025-12')]
    fi=pd.read_parquet(F).set_index('date').loc[grid]
    f6=pd.read_parquet(FF).set_index('date').loc[grid]
    assert np.isfinite(f6['mktrf smb hml rmw cma umd'.split()]).all().all() and np.isfinite(fi[['rf','mkt','mktrf']]).all().all()
    ffm=(1+f6['mktrf smb hml rmw cma umd'.split()]).groupby(grid.to_period('M')).prod()-1
    v=base.monthly(P)
    totals=(1+fi[['mkt','rf']]).groupby(grid.to_period('M')).prod()-1
    base.same(totals.values,v[['mkt','rf']].values)
    ffm.assign(rf=totals.rf,mkt=totals.mkt).to_csv(dst/'monthly_factors.csv')
    fi[['rf','mkt','mktrf']].to_csv(dst/'calendar.csv')
    print(N,len(grid))
    # Close mark, shares per prior share, total return, dollar volume, exit flag.
    q=np.lib.format.open_memmap(dst/'quotes.npy',mode='w+',dtype='f4',shape=(len(grid),N,5))
    pr=arr('prc');cf=arr('cfacshr');vol=arr('vol');tr=arr('tot_ret');de=arr('delret')
    i0=days.get_loc(dates[0]);last=cf[i0,ii].copy()
    for j,i in enumerate(range(i0+1,i0+1+len(grid))):
        a=cf[i,ii]; ok=(a>0)&(last>0)
        q[j,:,0]=pr[i,ii]
        q[j,:,1]=np.where(ok,last/a,1.)
        last=np.where(a>0,a,last)
        q[j,:,2]=tr[i,ii]
        q[j,:,3]=np.abs(pr[i,ii])*vol[i,ii]
        q[j,:,4]=np.isfinite(de[i,ii])
    print('delret counts',np.sum(q[:,:,4]),'nonzero',np.sum(np.abs(de[i0+1:i0+1+len(grid),:][:,ii])>0))
    f0=me[me.get_loc(dates[0])-1]
    def weights_of(name,t):return targets[name][t].reindex(sec,fill_value=0.).values
    opening_prices=np.abs(pr[i0,ii]).astype(float)
    def init_q(name):
        j=days.get_loc(f0)
        w=weights_of(name,f0)
        print(name,'initial unavailable',np.sum((w!=0)&~((np.abs(pr[j,ii])>0)&(cf[j,ii]>0)&(cf[i0,ii]>0))))
        lastcf=cf[i0,ii].copy()
        retired=np.isfinite(de[j:i0+1,ii]).any(0)
        for k in np.flatnonzero((w!=0)&~retired&~(lastcf>0)):
            valid=np.flatnonzero((cf[j:i0+1,ii[k]]>0)&(np.abs(pr[j:i0+1,ii[k]])>0))
            h=j+valid[-1];lastcf[k]=cf[h,ii[k]];opening_prices[k]=abs(pr[h,ii[k]])
            print('stale initial mark',name,days[h])
        return np.where((w!=0)&~retired,w/np.abs(pr[j,ii])*cf[j,ii]/lastcf,0.)
    params=np.zeros((len(dates),N,10))
    missed=[]
    for m,t in enumerate(dates):
        i=days.get_loc(t); x=params[m]; p=np.abs(pr[i,ii]).astype(float)
        w=weights.loc[t]
        x[:,0]=p
        x[:,1]=weights_of('core',t)*risk.leverage.loc[t]*w.core+weights_of('ipca',t)*w.ipca+weights_of('ibes',t)*w.ibes
        if t.month%3==0:
            for k,name in enumerate(['wq40Q','wq_pit']):
                x[:,2+k]=weights_of(name,t)*w.wq40Q+weights_of('neissQ',t)*w.neissQ
        elif m==0:
            for k,name in enumerate(['wq40Q','wq_pit']):
                x[:,2+k]=init_q(name)*w.wq40Q+init_q('neissQ')*w.neissQ
            x[:,0]=opening_prices
        u=d.univ.loc[t]; cap=d.mcap.loc[t]
        q1,q2=cap[u].astype(float).quantile([1/3,2/3])
        r=d.rank.loc[t].values[ii]
        x[:,4]=np.select([cap.values[ii]>=q2,cap.values[ii]>=q1],[.005,.015],.035)
        x[:,5]=np.maximum(.005/p,np.select([r<=500,r<=1000,r<=2000,r<=3000],[2,4,8,15],20)/1e4)
        dv=(np.abs(pr[i-19:i+1,ii])*vol[i-19:i+1,ii]).astype(float)
        dv[~(dv>=0)]=np.nan
        x[:,6]=np.where(np.isfinite(dv).sum(0)>=10,np.nanmedian(dv,axis=0),np.nan)
        a=tr[i-62:i+1,ii].astype(float)
        x[:,7]=np.where(np.isfinite(a).sum(0)>=40,np.nanstd(a,axis=0,ddof=1),np.nan)
        x[:,8]=float(t.month%3==0)
        # Missing target price is never permission to erase a position.
        for name in ['core','ipca','ibes']+(['wq_pit','wq40Q','neissQ'] if t.month%3==0 else []):
            mask=weights_of(name,t)!=0
            missed.append([t,name,mask.sum(),(mask&~(p>0)).sum(),(mask&~(arr('adjclose')[i+1,ii]>0)).sum()])
    pd.DataFrame(missed,columns=['date','leg','targets','missing_decision','legacy_masked']).to_csv(dst/'target_audit.csv',index=False)
    assert np.isfinite(params[:,:,1:4]).all()
    np.save(dst/'params.npy',params)
    np.savez(dst/'keys.npz',sec=sec.to_numpy(),days=grid.to_numpy(),months=grid.to_period('M').factorize()[0],hedge=(-weights.core*risk.leverage*risk.beta).values,ff=fi[['rf','mkt','mktrf']].values)
    (dst/'ready').touch()
if __name__=='__main__':
    np.seterr(all='ignore')
    pack(R/sys.argv[1])
