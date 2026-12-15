from books import *
import research_ibes_small_replacement_h8 as h
from holdings_ledger import combined_net
import ff6_fiveleg_exposure as ff
import exp_combo_methods as e
from baseline import same
p01=h.p01;c1=h.c1;p03=h.p03
def weights():
    l=layer('leg_returns')[p01.LEGS].dropna()
    w=e.rolling_alloc(l,'iv',warmup=60,reest=6,vol_win=36).loc[dates]
    same(w,layer('outer_weights').loc[dates,p01.LEGS])
    return h.fixed_allocations(w)
def reconcile(folder):
    v=base.monthly(P);ag=base.aggregate(P);d=data()
    raw=frame('prc');vol=frame('vol')
    book={k:get(k) for k in p01.LEGS+['ibes']}
    variants=weights()
    out={};diag=[]
    for n,file in [('replace_small_ibes6','ibes6'),('remove_small_cash','four_leg'),('base5','base5')]:
        w=variants[n]
        ref=pd.read_csv(A/f'adoption_monthly_{file}.csv',parse_dates=['formation_date']).set_index('formation_date')
        assert ref.index.equals(dates)
        det,orders=sc.capture(combined_net,book,w)
        exp,chk=p03.exposure_from_books(book,w,cost=.001,return_details=True)
        mix=c1.measured_short_mix(book,w,d.mcap,d.univ,dates=dates)
        exp=c1.attach_measured_mix(exp,mix)
        led,checks=p03.build_ledger(exp,p01.rf_monthly(p01.load_rf_daily(F)),c1.load_cap_configs()['PB'])
        assert not checks['n_margin_violations'] and led.index.equals(dates)
        for name in ['net','cost','turnover']:same(det[name],chk[name])
        delta=led.rename(columns={'total_net':'net'}).assign(trade_cost=det.cost,turnover=det.turnover)
        fields='net ls_net rf long_notional short_notional trade_cost turnover cash_interest financing_cost borrow_fee'.split()
        diff=delta[fields]-ref[fields]
        if file=='ibes6':
            b=pd.read_csv(A/'orth_monthly_base_new.csv',parse_dates=['formation_date']).set_index('formation_date')
            assert b.index.equals(dates)
            for k in 'proceeds_interest short_margin_interest futures_margin_interest unborrowable_cost futures_basis_roll_cost futures_notional'.split():diff[k]=led[k]-b[k]
            fut=pd.Series({t:abs(o.get(('next_close','index_future'),0)) for t,o in orders.items()})
            diff['future_abs']=fut-ag.fut_abs_v0
            diff['stock_abs']=2*det.turnover-fut-ag.stock_abs_v0
            mix.to_csv(folder/'borrow_mix.csv')
        print(n,diff.abs().max(),flush=True)
        diff.to_csv(folder/(file+'_delta.csv'))
        out[file]=orders
        diag.append(diff.to_numpy())
    same(np.concatenate([x.ravel() for x in diag]),0.)
    save('streams',out)
    return out,book,d,variants
def static(folder,out,book,d,variants):
    raw=frame('prc');vol=frame('vol')
    full=np.lib.format.open_memmap(folder/'dv.npy',mode='w+',dtype='f4',shape=raw.shape)
    for j in range(0,len(days),50):
        sl=slice(j,j+50)
        full[sl]=raw.values[sl].__abs__()*vol.values[sl]
    d.dollarvol=pd.DataFrame(full,index=days,columns=ids,copy=False)
    sc.rebuild=lambda root,v:(out['ibes6'],d)
    sc.get_price_marks=lambda d,dates:raw
    ff.ff6_monthly=lambda:ff_original(FF)
    sc.run(P,folder/'static')
    print('static complete')
    w=variants['replace_small_ibes6'];w5=variants['base5']
    single={name:sc.capture(combined_net,book,weight[[name]])[1] for name,weight in [('small',w5),('ibes',w)]}
    prev={};parts=[];orders=[]
    oldmat=original_adv(folder)
    for t in dates:
        i=days.get_loc(t)
        dv=d.dollarvol.iloc[i-19:i+1]
        old=oldmat.loc[t]
        cur={}
        for name,ww in [('oldC',w),('small',w5[['small']]),('ibes',w[['ibes']])]:
            cur[name]=pd.concat([book[k][t].target*wt for k,wt in ww.loc[t].items() if wt]).groupby(level=0,sort=False).sum()
            u=cur[name].subtract(prev.get(name,pd.Series(dtype=float)),fill_value=0).reindex(cur[name].index).abs()
            u=u[u>1e-9]
            parts.append(pd.DataFrame(dict(t=t,leg=name,trade=u,adv=old.reindex(u.index))))
        prev=cur
        for name,oo in {**out,**single}.items():
            s=oo[t];s=s[s.index.get_level_values(1)!='index_future']
            z=s.rename('signed').reset_index()
            z['variant']=name;z['date']=t
            z['adv_old']=z.permno.map(old)
            orders.append(z)
    a=pd.concat(parts,ignore_index=True);a=a[a.adv>0].copy()
    a['p']=a.trade/a.adv*1e8;a['imp']=a.trade*np.sqrt(a.p)*.002
    print(a.groupby('leg').p.agg(['mean',lambda v:v.quantile(.95)]))
    a.to_parquet(folder/'legacy_parts.parquet')
    z=pd.concat(orders,ignore_index=True)
    z.to_parquet(folder/'orders.parquet')
    z['p']=z.signed.abs()/z.adv_old.where(z.adv_old>0)*1e8
    z['trade']=z.signed.abs()
    r=[]
    for source,f in [('legacy',a.rename(columns={'leg':'variant'})),('net',z)]:
        for name,g in f.groupby('variant'):
            r.append(dict(source=source,name=name,n=len(g),missing=g.p.isna().sum(),mean=g.p.mean(),p95=g.p.quantile(.95),p99=g.p.quantile(.99),maximum=g.p.max(),sum_turn=g.trade.sum()))
    pd.DataFrame(r).to_csv(folder/'comparison.csv',index=False)
    alpha=pd.read_csv(A/'adoption_ff6.csv').query("variant=='ibes6' and lag==5").alpha_annual_arith.iloc[0]
    imp=a.query("leg=='oldC'").groupby('t').imp.sum().mean()*12
    print('old C',imp,(alpha/imp)**2*1e8)
def original_adv(folder):
    x=np.lib.format.open_memmap(folder/'old_dv.npy',mode='w+',dtype='f4',shape=(len(dates)*20,len(ids)))
    x[:]=np.nan
    pick=days[np.concatenate([np.arange(days.get_loc(t)-19,days.get_loc(t)+1) for t in dates])]
    etf=[]
    for b in pq.ParquetFile(C).iter_batches(columns=['date','permno','vol','prc','ticker','tot_ret'],batch_size=80000,use_threads=False):
        z=b.to_pandas()
        etf.append(z[z.ticker.isin(['SPY','VTI','IVV','VOO']) & (z.date>='2015-01')])
        g=z.assign(dv=z.vol.astype('f4')*z.prc.astype('f4').abs()).groupby(['date','permno'],sort=False).dv.sum().reset_index()
        j=ids.get_indexer(g.permno)
        for shift in [0,10]:
            ix=np.arange(len(pick)).reshape(-1,20)[:,shift:shift+10].ravel()
            i=pick[ix].get_indexer(g.date)
            ok=(i>=0)&(j>=0)
            x[ix[i[ok]],j[ok]]=g.dv.values[ok]
    pd.concat(etf).to_parquet(folder/'etf.parquet')
    a=pd.DataFrame(index=dates,columns=ids,dtype=float)
    for j in range(len(dates)):
        g=pd.DataFrame(x[j*20:(j+1)*20],dtype=float)
        a.iloc[j]=g.median().where(g.count()>=10).values
    a.to_pickle(folder/'oldadv.pkl')
    return a
ff_original=ff.ff6_monthly
if __name__=='__main__':
    pd.options.mode.copy_on_write=True
    folder=R/sys.argv[1];folder.mkdir()
    if len(sys.argv)==2:inputs=reconcile(folder)
    else:inputs=(get('streams'),{k:get(k) for k in p01.LEGS+['ibes']},data(),weights())
    static(folder,*inputs)
