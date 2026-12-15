from cache import *
from types import SimpleNamespace
import gc,pickle
import holdings_ledger as hl
import baseline as base
import order_screen as sc
def arr(c):return np.load(B/(c+'.npy'),mmap_mode='r')
keys=np.load(B/'keys.npz')
days=pd.DatetimeIndex(keys['days']); ids=pd.Index(keys['ids'])
me=hl.freq_dates(days,'M')
dates=base.monthly(P).index
def frame(c):return pd.DataFrame(arr(c),index=days,columns=ids,copy=False)
def layer(n):
    t=pd.read_csv(L/f'window_layer_{n}.csv',parse_dates=['formation_date'],float_precision='round_trip')
    return t[t.spec_id.eq('inner36_outer36_reest6') if n=='outer_weights' else t.inner_window.eq(36)].set_index('formation_date')
def save(name,obj):
    with (B/(name+'.pkl')).open('xb') as f:pickle.dump(obj,f,protocol=5)
def get(name):
    with (B/(name+'.pkl')).open('rb') as f:return pickle.load(f)
def data():
    assert (B/'cache.done').exists()
    cl=frame('adjclose');mc=frame('mvel1')
    p=frame('prc').loc[me].abs()
    rank=mc.loc[me].where((p>=5)&cl.loc[me].notna()).rank(axis=1,ascending=False,method='first')
    return SimpleNamespace(close=cl,mcap=mc,ret=frame('tot_ret'),rebal=me,univ=rank<=3000,rank=rank)
def sliced(d,start):
    return SimpleNamespace(**{k:getattr(d,k).loc[start:] for k in ('close','mcap','ret','univ')},rebal=me[me>=start])
def signals():
    import alpha_ops as ops
    from fiveleg_variant_utils import decile_target
    from portfolio_multifactor import zscore_frame
    from portfolio_multifactor_strategy import build_intra_mom
    from factors import raw_momentum
    d=data()
    active=d.univ.any().values
    ts=me[(me>='2014-12')&(me<='2025-10-31')]
    d.rebal=ts;d.univ=d.univ.loc[ts]
    def z(v):return zscore_frame(v,d.univ)
    op=frame('adjopen')
    sw=layer('signal_weights').loc[ts]
    comp=z(raw_momentum(d)).mul(sw.m,axis=0)+z(build_intra_mom(d,op,d.close)).fillna(0).mul(sw.i,axis=0)
    high=arr('adjhigh');c=arr('adjclose');shr=arr('shrout');cf=arr('cfacshr')
    raw=arr('high');vol=arr('vol')
    h52=pd.DataFrame(np.nan,index=ts,columns=ids)
    out={leg:{} for leg in ['core','neissQ','wq40Q','wq_pit','small','ipca']}
    history=[];start=me.get_loc(ts[0])-12
    for j in range(start,me.get_loc(ts[-1])+1):
        t=me[j];a=days.get_loc(me[j-1]);b=days.get_loc(t)
        win=op.values[a+1:b+1]/c[a:b]-1.
        history.append(np.where(np.isfinite(win).any(axis=0),np.nanprod(1.+win,axis=0)-1.,np.nan))
    history=np.array(history,dtype=float)
    check=[]
    for j,t in enumerate(ts):
        i=days.get_loc(t);u=d.univ.loc[t];ix=np.where(u)[0]
        s=history[j:j+12];mom=np.nanprod(1+s,axis=0)-1
        mom[np.isfinite(s).sum(axis=0)<8]=np.nan
        out['small'][t]=decile_target(-mom,u&(d.rank.loc[t]>1000),ids)
        h=c[i,ix]/np.nanmax(high[i-251:i+1,ix],axis=0)
        h52.iloc[j,ix]=np.where(np.isfinite(h),h,np.nan)
    for t in me[(me.month%3==0)&(me<=ts[-1])]:
        i=days.get_loc(t);u=d.rank.loc[t]<=3000
        now=shr[i]*cf[i];lag=shr[max(0,i-251)]*cf[max(0,i-251)]
        out['neissQ'][t]=decile_target(-np.log(now/lag),u&(now>0)&(lag>0),ids) if i>=251 else pd.Series(dtype=float)
        def wq(mask):
            def ranks(x):return np.array([ops.cs_rank(v[mask]) for v in x[i-9:i+1]],float)
            x=-ops.ts_corr(ranks(raw),ranks(vol),min_obs=8)
            return decile_target(pd.Series(x,index=ids[mask]).reindex(ids),u,ids)
        full=out['wq40Q'][t]=wq(active)
        if t<ts[0]:continue
        pit=out['wq_pit'][t]=wq((d.rank.loc[:t]<=3000).any().values)
        check.append(dict(t=t,old_only=len(full.index.difference(pit.index)),changed_weights=(full.subtract(pit,fill_value=0)!=0).sum()))
    pd.DataFrame(check).to_csv(B/'wq.csv',index=False)
    comp+=z(h52).fillna(0).mul(sw.h,axis=0)
    for t in ts:out['core'][t]=decile_target(comp.loc[t],d.univ.loc[t],ids)
    for t,g in pd.read_csv(K,parse_dates=['date']).groupby('date'):
        if t in ts:out['ipca'][t]=g.set_index('permno',verify_integrity=True).target_weight.astype(float)
    save('signals',out)
def old():
    d=data(); targets=get('signals')
    for name,target in targets.items():
        if name=='wq_pit':continue
        print(name,flush=True)
        o=name=='small'
        px=frame('adjopen') if o else d.close
        book=hl.target_book(d,lambda t,i:target[t],sorted(target),.001,px,'next_open' if o else 'next_close')
        if name=='core':
            k=layer('core_risk')
            book=hl.scaled_core(book,k.leverage,k.beta,k.market_full,k.market_carry)
        save(name,{t:book[t] for t in dates})
def ib():
    assert (B/'ibes.done').exists()
    import research_ibes_small_replacement_h8 as h
    d=sliced(data(),'2010')
    h.build_ibes_monthly=lambda dates:pd.concat([pd.read_parquet(p) for p in sorted(B.glob('ib*.parquet'))],ignore_index=True)
    raw=[]
    def intercept(d,func,*args,**kw):
        raw.append({t:func(t,days.get_loc(t)) for t in dates})
        return hl.target_book(d,func,*args,**kw)
    h.target_book=intercept
    obj,counts=h.signal_books(d)
    save('ibes',{t:obj['ibes6'][t] for t in dates})
    save('ib_raw',raw[1]);counts.to_csv(B/'ib_counts.csv',index=False)
if __name__=='__main__':
    pd.options.mode.copy_on_write=True
    np.seterr(all='ignore')
    globals()[sys.argv[1]]()
