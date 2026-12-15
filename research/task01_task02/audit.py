"""Independent readback. No imports from trading, settlement or risk routines."""
import hashlib,json,os
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from inputs import F,S,P2,D01,BASE,CACHE,DAILY,SOURCE,FINAL,BUDGET,LEGS,D,DATA
K=['date','permno']
PLUS=['interest','stock_gain','market_gain','hedge_gain']
MINUS=['trade_fee','market_fee','hedge_fee','roll','financing','borrow','borrow_penalty','post_delist_borrow']
csv=lambda p,**kw:pd.read_csv(p,float_precision='round_trip',**kw)
read=lambda root,k:pd.read_parquet(root/(FINAL+'_'+k+'.parquet'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,df):
    df.to_csv(folder/(name+'.csv'),index=False)
def chk(k,a,b,tol=1e-6):
    a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float))
    assert np.isfinite(a).all() and np.isfinite(b).all(),k
    e=abs(a-b).ravel()
    i=int(e.argmax()) if len(e) else 0
    if not len(e):return
    if k not in checks or e[i]>checks[k]['max_error']:
        checks[k]=dict(test=k,max_error=e[i],actual=a.ravel()[i],independent=b.ravel()[i],tol=tol,
                       segment=segment,offset=i,status='PASS' if e[i]<=tol else 'FAIL')
    if e[i]>tol:raise AssertionError(checks[k])
def future_day(index,dates):
    a=index.searchsorted(dates)
    return pd.Series(index.append(pd.DatetimeIndex([pd.NaT])).take(a),index=dates.index)
def events(root,days,nav):
    e=read(root,'EVENTS')
    a=csv(SOURCE,parse_dates=['delistingdt','delamtdt','deldlydt','delnextdt'])
    assert len(a)==14618 and not a.duplicated(['permno','delistingdt']).any()
    # Project from the full market calendar before cutting the sample.
    cal=pd.DatetimeIndex(np.load(CACHE/'keys.npz')['days'])
    a['date']=future_day(cal,a.delistingdt)
    a=a[a.date.isin(days)]
    assert not a.duplicated(K).any()
    z=e.merge(a,on=K,how='left',validate='1:1',suffixes=('','_raw'))
    for x,y in zip(['action','payment','reason','status'],['delactiontype','delpaymenttype','delreasontype','delstatustype']):
        assert z[x].eq(z[y]).all(),x
    for col in [k for k in z if 'ciz_'+k in z and k!='delret']:
        assert (z[col].eq(z['ciz_'+col])|(z[col].isna()&z['ciz_'+col].isna())).all(),col
    z['candidate']=(z.payment=='CASH')&(z.status=='FPAY')&(z.reason!='BKPY')
    unit=z.claim/z.signed_exit_shares
    ref=z.deldtprc*(1+z.delret_raw)
    good=(z.candidate & z.delamtdt.notna() & z.deldlydt.notna() & (z.delnextprcflg=='DA') &
          z.deldistype.isin(['D1','D2']) & (z.deldivamt>0)&(z.deldtprc>0)&(unit>0)&(ref>0)&
          ((ref-z.deldivamt).abs()<=.01)&((unit-z.deldivamt).abs()<=.01)&
          ((z.delret-z.delret_raw).abs()<=1e-6)&z.valuation_source.isin(['raw_stkdelists','same_day_ciz_delisting_row']))
    assert good.equals(z.cash_evidence=='ciz_cash_final_consistent')
    info=z[['date','delistingdt','delamtdt','deldlydt']].max(axis=1).where(good)
    paid=future_day(days,info)
    release=future_day(days,(paid+pd.offsets.BDay(5)).where(z.loan_shares>0))
    for x,y in [(info,z.model_cash_information_date),(paid,z.settled_date),(release,z.release_date)]:
        assert (x.eq(y)|(x.isna()&y.isna())).all()
    short=z.signed_exit_shares.mul(-1).clip(lower=0)
    chk('loan.shares',z.loan_shares,short,1e-8)
    chk('loan.basis',z.loan_basis,short*z.loan_unit_mark)
    z['A']=z.claim.clip(lower=0);z['P']=(-z.claim).clip(lower=0)
    z['B']=z.loan_basis;z['annual']=z.B*z.annual_tier
    z['pending']=paid.isna()
    z['unreleased']=(short>0)&release.isna()
    z['paid_open']=z.unreleased&~z.pending
    z['age']=(days[-1]-z.date).dt.days
    z['age_band']=pd.cut(z.age,[-1,30,90,365,1095,10000],labels=['0-30','31-90','91-365','366-1095','1096+'])
    z['successor']=z.delpermno.fillna(0)>0
    z['abs_usd']=abs(z.claim)
    z['paid_usd']=z.abs_usd.where(~z.pending,0.)
    z['open_usd']=z.abs_usd-z.paid_usd
    z['open_basis']=z.B.where(z.unreleased,0.)
    z['open_A']=z.A.where(z.pending,0.);z['open_P']=z.P.where(z.pending,0.)
    z['category']=np.select([z.reason.eq('BKPY'),z.action.eq('GLI')],['bankruptcy','liquidation'],default=z.payment_kind)
    z['year']=z.date.dt.year
    z['state']=np.select([z.paid_open,~z.pending,z.delret.isna()],['paid_frozen','settled','unvalued'],default='pending')
    z['case_id']=['E%05d'%i for i in range(len(z))]
    sens=[]
    for label,dt in [('0',paid),('5B',release),('30',paid+pd.Timedelta(days=30)),('90',paid+pd.Timedelta(days=90)),('never',paid.where(paid.isna()))]:
        n=np.minimum(len(days)-1,days.searchsorted(dt))-days.searchsorted(z.date)
        fee=z.annual*n/252
        if label=='5B':z['fees']=fee
        sens.append(dict(policy=label,borrow=fee.sum(),loans=(short>0).sum(),released=((short>0)&(dt<=days[-1])).sum()))
    save('sensitivity',pd.DataFrame(sens))
    z['nav_share']=z.open_usd/nav
    z['loan']=short>0
    z['unknown']=z.delret.isna()
    z['settled']=paid.notna();z['released']=release.notna()
    z['disputed']=z.candidate&z.pending
    z['disputed_usd']=z.abs_usd.where(z.disputed,0)
    z['candidate_usd']=z.abs_usd.where(z.candidate,0)
    z['unknown_usd']=z.abs_usd.where(z.unknown,0)
    z['released_basis']=z.B.where(z.released,0)
    z['rows']=1
    z['scope']='all'
    for group in ['scope','category','state','year','cash_evidence','valuation_source','payment_kind','age_band']:
        part=z[z.pending|z.unreleased] if group=='age_band' else z
        g=part.groupby(group,observed=True)[['rows','candidate','candidate_usd','settled','disputed','disputed_usd','pending','unknown','unknown_usd','loan','released','unreleased','paid_open','successor','A','P','abs_usd','paid_usd','open_usd','open_A','open_P','B','released_basis','open_basis','fees','nav_share']].sum()
        save('event_'+group,g.reset_index())
    top=z.nlargest(20,'open_usd').copy()
    top['fraction']=top.open_usd/z.open_usd.sum()
    save('top20',top[['case_id','state','category','cash_evidence','open_A','open_P','open_usd','age','fraction']])
    z.to_parquet(private/'events.parquet')
    v=pd.DataFrame(index=days)
    for col in ['A','P','B','annual']:
        end=release if col in ['B','annual'] else paid
        start=z[col].groupby(z.date).sum().reindex(days,fill_value=0.)
        stop=z[col].groupby(end).sum().reindex(days,fill_value=0.)
        v[col+'_add']=start;v[col+'_remove']=stop
        v[col]=(start-stop).cumsum()
        v[col+'0']=v[col].shift(fill_value=0.)
    chk('loan.until_release',v.annual0.sum()/252,z.fees.sum())
    return z,v
def inventory(root,z,days):
    global segment
    path=root/(FINAL+'_INVENTORY.parquet')
    p=pq.ParquetFile(path)
    raw=np.load(P2/'CIZ_RET.npy',mmap_mode='r')
    flag=np.load(P2/'CIZ_FLAG.npy',mmap_mode='r')
    keys=np.load(P2/'CIZ_KEYS.npz')
    ids=pd.Index(keys['ids']);cal=pd.DatetimeIndex(keys['days'])
    other=np.load(CACHE/'keys.npz')
    names=pd.Index(other['ids']);clock=pd.DatetimeIndex(other['days'])
    price,volume,cap,adj=[np.load(CACHE/(k+'.npy'),mmap_mode='r') for k in ['prc','vol','mvel1','adjclose']]
    flags=np.load(DAILY/'flags.npy',mmap_mode='r')
    stack=[];event=[];opening=[];special=[];prior=None
    for i in range(p.num_row_groups):
        a=p.read_row_group(i).to_pandas()
        segment=str(a.date.min().date())
        assert not a.duplicated(K).any()
        ix=cal.get_indexer(a.date);j=ids.get_indexer(a.permno)
        m=clock.get_indexer(a.date);n=names.get_indexer(a.permno)
        assert min(ix.min(),j.min(),m.min(),n.min())>=0
        rr=np.where(flag[ix,j]==1,raw[ix,j],np.nan)
        assert np.array_equal(rr,a.ret.to_numpy(),equal_nan=True)
        assert np.array_equal(flags[m,n],a.flag)
        prior_value=a.prev_shares*a.prior_mark
        sh=a.prev_shares*a.split
        end_sh=sh.where(~a.event,0)+a.net_fill
        chk('share.conservation',a.end_shares,end_sh,1e-8)
        chk('share.legs',a.end_shares,a[[k+'_shares' for k in BUDGET]].sum(axis=1),1e-8)
        px=price[m,n].astype(float)
        trad=(px>0)&(a.flag==1)&(volume[m,n]>0)&(~a.event)&(flag[ix,j]!=2)
        chk('blocked',a.net_fill[~trad],0,1e-9)
        stale=(~np.isfinite(px))|(px==0)|(flag[ix,j]==2)
        old=a.prior_mark/a.split
        mark=np.where(stale,old*np.where(np.isfinite(rr)&(rr>=-1),1+rr,1),abs(px))
        chk('mark',a.mark,mark,1e-7)
        val=end_sh*mark
        close=sh*mark
        ordinary=(prior_value*rr).fillna(close-prior_value)
        dist=prior_value+ordinary-close
        chk('distribution',a.distribution,dist,1e-7)
        exit_value=close.where(a.event,0.)
        retired=a.event&(a.prev_shares.abs()>1e-12)
        record=a.loc[retired].merge(z[K+['delret','signed_exit_shares','loan_unit_mark','annual_tier','claim']],on=K,validate='1:1',suffixes=('','_book'))
        assert len(record)==retired.sum()
        chk('claim.shares',record.signed_exit_shares,record.prev_shares*record.split,1e-8)
        chk('claim.value',record.claim_book,record.mark*record.signed_exit_shares*(1+record.delret.fillna(0.)))
        chk('claim.basis',record.loan_unit_mark,np.where(record.mark>0,record.mark,record.prior_mark/record.split))
        chk('claim.rate',record.annual_tier,record.borrow_rate,1e-10)
        event.append(record)
        pnl=ordinary+a.claim-exit_value
        chk('stock.pnl',a.stock_pnl,pnl)
        chk('fee.security',a.fee,abs(a.net_fill*mark)*.001,1e-8)
        for t,g in a.groupby('date',sort=True):
            cur=g.set_index('permno')
            if prior is not None:
                diff=cur.prev_shares.sub(prior,fill_value=0)
                chk('holding.continuity',diff,0,1e-8)
            prior=cur.end_shares
        for month,g in a.groupby(a.date.dt.to_period('M')):
            form=clock.searchsorted(month.start_time)-1
            c=cap[form].astype(float)
            ok=(abs(price[form])>=5)&np.isfinite(adj[form])&np.isfinite(c)&(c>0)
            low,high=np.quantile(np.sort(c[ok])[-3000:],[1/3,2/3])
            sub=c[names.get_indexer(g.permno)]
            chk('borrow.tier',g.borrow_rate,np.where(sub>=high,.005,np.where(sub>=low,.015,.035)),1e-10)
        if i==0:opening.append(a[a.date==days[0]])
        special.append(a[(a.split!=1)|(a.permno==21740)|a.missing_quote].head(500))
        x=pd.DataFrame(dict(L=val.clip(lower=0),S=(-val).clip(lower=0),L0=prior_value.clip(lower=0),
             S0=(-prior_value).clip(lower=0),ordinary=ordinary,price_pnl=close-prior_value,
             distributions=dist,exit_pnl=a.claim-exit_value,claim=a.claim,stock_gain=pnl,
             borrow=(-prior_value).clip(lower=0)*a.borrow_rate/252,signed=a.net_fill*mark,
             trade_fee=abs(a.net_fill*mark)*.001,untradeable=val.where(~trad,0.).clip(lower=0),
             rows=1,splits=a.split.ne(1).astype(int),missing=a.missing_quote.astype(int)))
        stack.append(x.groupby(a.date).sum())
    u=pd.concat(stack).groupby(level=0).sum()
    assert u.index.equals(days)
    e=pd.concat(event)
    assert len(e)==len(z)
    e.to_parquet(private/'exits.parquet')
    pd.concat(opening).to_parquet(private/'opening.parquet')
    pd.concat(special).to_parquet(private/'special.parquet')
    return u



def orders(root,d,u,tag):
    o=read(root,'ORDERS')
    assert not o.duplicated(K).any() and o.date.nunique()==130
    px=o.close_mark
    gross=abs(o.net_requested*o.ref_price)+o.missing_target_dollars
    executed=abs(o.net_filled*o.ref_price)
    o['demand']=gross;o['miss']=gross-executed
    o['external']=abs(o.net_filled*px)
    o['parents']=gross.gt(1e-8).astype(int)
    save('reasons',o.groupby('reason')[['parents','demand','miss','external','fee']].sum().reset_index())
    def daily(x):return x.groupby(o.date).sum().reindex(d.index,fill_value=0.)
    chk('fee.order',o.fee,.001*abs(o.net_filled*px),1e-8)
    chk('trade.orders',daily(o.net_filled*px),u.signed,1e-7)
    chk('gross',daily(gross),d.requested)
    chk('miss',daily(gross-executed),d.unfilled)
    chk('trade.notional',daily(o.external),d.traded)
    w=csv(P2/'OWN_RISK_W5.csv',index_col=0,parse_dates=True)
    base=csv(D01/'V10_FROZEN_BUDGET.csv',index_col=0,parse_dates=True)
    ins=pd.read_parquet(S/'S2_instructions.parquet' if tag.startswith('S2') else P2/'REFINE02_V10_TARGET_INSTRUCTIONS.parquet')
    equity=d.groupby('formation').before.first()
    assert w.index.equals(base.index) and equity.index.equals(w.index)
    for leg,label in zip(LEGS,BUDGET):
        tr=o[label+'_target_shares'];held=o[label+'_drifted_shares']
        chk(label+'.request',o[label+'_requested'],tr-held,1e-10)
        ref=ins[ins.leg==leg].set_index(['date','permno']).new
        raw=ref.reindex(pd.MultiIndex.from_arrays([o.formation,o.permno])).fillna(0).to_numpy()
        target=raw*o.formation.map(equity*w[label]/base[label])/o.ref_price.where(o.ref_price>0)
        if label in ['wq40Q','neissQ']:
            carry=o.formation.dt.month.mod(3).ne(0)|o.formation.eq(w.index[0])
            target=target.mask(carry,held*o.formation.map(w[label].div(w[label].shift()).fillna(1)))
        good=target.notna()
        chk(label+'.budget',tr[good],target[good],1e-8)
    sums=lambda k:o[[c+'_'+k for c in BUDGET]].sum(axis=1)
    chk('internal',sums('internal'),0,1e-9)
    chk('filled',sums('filled'),o.net_filled,1e-9)
    chk('requested',sums('requested'),o.net_requested,1e-9)
    held=sums('drifted_shares')
    reduce=np.where(held*o.net_filled<0,np.minimum(abs(held),abs(o.net_filled)),0)
    u['sell_long']=daily(np.minimum(held.clip(lower=0),(-o.net_filled).clip(lower=0))*px)
    u['buy_long']=daily((o.net_filled-(-held).clip(lower=0)).clip(lower=0)*px)
    u['cut']=daily(reduce*px)
    u['growth']=daily(o.external)-u.cut
    u['due_date']=pd.NaT
    u['unsettled']=0.
    for dt,x in u.sell_long[u.sell_long>0].items():
        lag=3 if dt<pd.Timestamp('2017-09-05') else 2 if dt<pd.Timestamp('2024-05-28') else 1
        due=d.index[d.index.get_loc(dt)+lag]
        u.loc[dt,'due_date']=due
        u.loc[(u.index>=dt)&(u.index<due),'unsettled']+=x
    return int(o.parents.sum())

def capital(root,d,u,v,tag):
    t=d.index
    cal=csv(BASE/'d02/calendar.csv',index_col=0,parse_dates=True).loc[t]
    rf=cal.rf
    chk('RF',d.rf,rf,0)
    f=d.future;f0=f.shift(fill_value=0.)
    chk('futures.open',f0,d.future_open)
    # Solve net cash recursively from independent flows and disjoint balances.
    x=u.join(v)
    x['rf']=rf
    x['F0']=f0;x['F']=f
    x['market_flow']=d.market_transfer
    x['hedge_gain']=f0*cal.mktrf
    x['mtm']=f0+x.hedge_gain
    x['hedge_fee']=abs(f-x.mtm)*.001
    x['market_fee']=abs(d.market_transfer)*.0001
    x['roll']=.002*f0.abs()/252
    x['post_delist_borrow']=v.annual0/252
    x['borrow_penalty']=0.
    x['settled']=v.A_remove-v.P_remove
    x['restricted0']=u.S0+v.B0
    x['stock_margin0']=x.restricted0*.15
    x['future_margin0']=.1*abs(f0)
    x['frozen0']=v.B0
    x['extra0']=.15*v.B0
    x['pool_need']=x.restricted0+x.stock_margin0+x.future_margin0
    c=1e6-u.L0.iloc[0]+u.S0.iloc[0];m=0.;recon=[]
    for row,mr in zip(x.itertuples(),cal.mkt):
        loan=min(.85*row.L0,max(0.,row.pool_need-c))
        free=c+loan-row.pool_need
        inter=(free+row.pool_need)*row.rf
        fin=loan*row.rf+(.005/252)*(loan+max(0.,-free))
        mg=m*mr
        recon.append((c,loan,free,inter,fin,m,mg))
        c+=inter-fin-row.borrow-row.post_delist_borrow-row.roll+row.hedge_gain+row.distributions-row.signed-row.trade_fee-row.market_flow-row.market_fee-row.hedge_fee+row.settled
        m+=mg+row.market_flow
    x=x.join(pd.DataFrame(recon,index=t,columns=['C0','loan0','free0','interest','financing','M0','market_gain']))
    x['M']=x.M0+x.market_gain+x.market_flow
    x['C']=x.C0+x.interest-x.financing-x.borrow-x.post_delist_borrow-x.roll+x.hedge_gain+x.distributions-x.signed-x.trade_fee-x.market_flow-x.market_fee-x.hedge_fee+x.settled
    for k in ['free0','restricted0','stock_margin0','future_margin0']:
        x[k+'_interest']=x[k]*rf
    x['rebate_net']=x.restricted0_interest-x.borrow-x.post_delist_borrow
    chk('four.pools',x.interest,x.filter(regex='_interest$').sum(axis=1))
    x['NAV']=x.C+x.L-x.S+x.M+x.A-x.P
    x['before']=x.C0+x.L0-x.S0+x.M0+x.A0-x.P0
    x['pnl']=x[PLUS].sum(axis=1)-x[MINUS].sum(axis=1)
    x['return']=x.pnl/x.before
    x['eligible']=x.NAV-x.M-x.A
    x['requirement']=.15*(x.L+x.S+x.B)+.1*abs(f)
    x['H']=x.eligible-x.requirement
    x['loan_value']=.85*x.L
    x['restricted']=1.15*(x.S+x.B)+.1*abs(f)
    x['Q']=x.C+x.loan_value-x.restricted
    x['loan']=np.minimum(x.loan_value,(x.restricted-x.C).clip(lower=0))
    x['shortfall']=(-x.Q).clip(lower=0)
    x['gross_cash']=x.C+x.loan
    x['free']=x.gross_cash-x.restricted
    x['unused']=x.loan_value-x.loan
    x['H_pre']=x.H-x.A_remove-.15*x.B_remove
    x['Q_pre']=x.Q-x.settled-1.15*x.B_remove
    x['free_pre']=x.C-x.settled-x.restricted-1.15*x.B_remove
    x['pre_eligible']=x.eligible-x.A_remove
    x['H_open']=x.before-x.M0-x.A0-.15*(x.L0+x.S0+x.B0)-.10*abs(f0)
    x['Q_open']=x.H_open-x.B0+x.P0
    x['H_left']=x.H_pre+.151*x.growth
    x['Q_left']=x.Q_pre+.151*x.growth
    x['right']=.151*x.growth
    x['H_hedge']=x.H_left-.149*x.cut
    x['Q_hedge']=x.Q_left-.149*x.cut
    for k in ['H','Q']:
        x[k+'_market']=x[k+'_hedge']+x.hedge_fee+.1*(abs(f)-abs(x.mtm))
        x[k+'_entry']=x[k+'_market']+x.market_flow+x.market_fee
    x['Q_due']=x.Q_pre-x.P_remove
    x['Q_stale']=x.Q_pre-.85*x.untradeable
    x['Q_delay']=x.Q_pre-x.unsettled
    x['free_delay']=x.free_pre-x.unsettled
    x['Q_joint']=x.Q_stale-x.unsettled
    x['Q_delay_order_only']=x.Q_pre-x.sell_long
    x['net_trade']=x.signed
    x['utilization']=x.requirement/x.eligible
    x['gross_exposure']=(x.L+x.S)/x.NAV
    for k in ['requested','traded','unfilled','internal_cross']:x[k]=d[k]
    ords=d.requested>1e-10
    assert ords.sum()==130
    assert x.loc[ords,['Q_due','H_pre']].min().min()>=-1e-6
    for k in PLUS+MINUS+['loan','shortfall','before']:
        chk(k,d[k],x[k],1e-9 if k in ['market_fee','hedge_fee'] else 1e-6)
    for actual,ref in dict(cash='C',cash_open='C0',net_asset='NAV',long='L',short='S',market='M',positive_claims='A',retired_short_collateral='B',required_margin='requirement',buying_power='H',free_cash='free',collateral_equity='eligible',claim_cash_received='settled',distribution='distributions',claims_created='claim',released_borrow_basis='B_remove').items():
        chk(actual,d[actual],x[ref])
    chk('A-P',d.claims,v.A-v.P)
    chk('P',d.negative_claims,-v.P)
    chk('NAV.bridge',x.NAV,x.before+x.pnl)
    chk('daily.return',x['return'],d.net_asset/d.before-1,1e-10)
    chk('H-Q',x.H-x.Q,x.B-x.P)
    chk('gross.balance',x.gross_cash+x.L+x.M+x.A-x.P-x.S-x.loan,x.NAV)
    chk('settlement.neutral',x.C-x.settled+x.A+x.A_remove-x.P-x.P_remove,x.C+x.A-x.P)
    chk('claim.add',x.claim,x.A_add-x.P_add,1e-7)
    chk('cash.movement',d.cash.diff().iloc[1:],(x.C-x.C0).iloc[1:])
    if tag.endswith('-R'):
        log=csv(root/'admission.csv',index_col=0,parse_dates=True)
        assert log.index.equals(t[ords])
        for key,field in dict(H_fill='H_pre',Q_fill='Q_pre',H_project='H_pre',Q_project='Q_pre',H_close='H',Q_close='Q',due='P_remove',Q_after_debit='Q_due',reduction='cut',growth='growth',right='right',**{k+'_'+s:k+'_'+s for k in ['H','Q'] for s in ['entry','market','hedge','left']}).items():
            chk('basket.'+key,log[key],x.loc[ords,field])
        chk('basket.left',log.left,np.minimum(log.H_left,log.Q_left-log.due))
        assert log[['market_block','hedge_block','blocked_stock']].max().max()<1e-6
        save('admission',log.reset_index())
    hit=(x.A_remove+x.P_remove)>1e-10;rel=x.B_remove>1e-10
    stats=[]
    for name,b in [('all',t==t),('order',ords),('pay',hit),('release',rel),('both',hit&rel),('order_pay',ords&hit),('order_release',ords&rel),('order_both',ords&hit&rel),('order_either',ords&(hit|rel))]:
        for col in ['H_pre','Q_pre','H','Q','Q_due','free_pre','free_delay','Q_stale','Q_delay','Q_joint','H_entry','Q_entry','requirement']:
            y=x.loc[b,col]
            stats.append(dict(scope=name,field=col,n=len(y),minimum=y.min(),min_date=y.idxmin(),p05=y.quantile(.05),median=y.median(),p95=y.quantile(.95),peak=y.max(),peak_date=y.idxmax(),negative=int((y<-1e-6).sum())))
    save('quantiles',pd.DataFrame(stats))
    rep=set([t[0],x.loc[ords,'H_pre'].idxmin(),x.loc[ords,'Q_pre'].idxmin(),x.requirement.idxmax(),x.signed.idxmax(),x.loc[hit&rel].index[0],pd.Timestamp('2021-01-04'),*t[x.shortfall>1e-6]])
    save('windows',x.loc[sorted({t[i] for dt in rep for i in range(max(0,t.get_loc(dt)-1),min(len(t),t.get_loc(dt)+2))})].reset_index())
    save('balance',x[['C','gross_cash','L','M','A','S','P','loan','NAV']].reset_index())
    save('funding',x.reset_index())
    save('baskets',x[ords].reset_index())
    save('rollforward',v.assign(cash_in=v.A_remove,cash_out=v.P_remove,fee=x.post_delist_borrow,revaluation=0).reset_index())
    ann=[]
    for year,y in [('all',x),*x.groupby(t.year)]:
        fields=PLUS+MINUS+['A_add','P_add','A_remove','P_remove','B_add','B_remove','price_pnl','distributions','exit_pnl','pnl','rebate_net','requested','traded','unfilled']+list(x.filter(regex='_interest$'))
        ann.append(dict(year=year,days=len(y),opening=y.before.iloc[0],closing=y.NAV.iloc[-1],loan_days=(y.loan0>1e-6).sum(),peak_loan=y.loan0.max(),**y[fields].sum().to_dict(),**{k+'_mean':y[k].mean() for k in ['restricted0','free0','stock_margin0','future_margin0','gross_exposure','H','Q','B','A','P','utilization']}))
    save('yearly',pd.DataFrame(ann))
    return x


def cases(z,t):
    a=pd.read_parquet(private/'exits.parquet').set_index(K)
    records=[]
    for label,mask in [('cash_long',z.settled&(z.claim>0)),('paid_short',z.paid_open),
                       ('stock_or_mixed',z.successor),('zero',z.candidate&(z.deldivamt==0)),
                       ('total_loss',z.permno==21740),('unknown',z.unknown),('released',z.released)]:
        row=z.loc[mask].iloc[0]
        g=a.loc[row.date,row.permno]
        before=g.prev_shares*g.prior_mark
        marked=row.signed_exit_shares*g.mark
        start=t.get_loc(row.date)
        end=t.get_loc(row.release_date if row.released else row.settled_date if row.settled and not row.unreleased else t[-1])
        for idx in sorted(set([start-1,start,end,*([t.get_loc(row.settled_date)] if row.settled else [])])):
            date=t[idx];event=idx==start
            records.append(dict(case=label,case_id=row.case_id,step=idx-start,phase='prior' if idx<start else 'event' if event else 'close',
                 prior_usd=before,mark_usd=marked,distribution=g.distribution if event else 0.,
                 price_pnl=marked-before if event else 0.,delist_pnl=row.claim-marked if event else 0.,
                 claim_created=row.claim if event else 0.,cash=row.claim if date==row.settled_date else 0.,
                 pending=row.claim if idx>=start and (row.pending or date<row.settled_date) else 0.,
                 loan_basis=row.B if idx>=start and date!=row.release_date else 0.,tier=row.annual_tier,
                 cumulative_fee=max(idx-start,0)*row.annual/252,successor=row.successor,
                 amount_day=(row.delamtdt-row.date).days,record_day=(row.deldlydt-row.date).days,
                 model_day=(row.model_cash_information_date-row.date).days,rule=row.cash_evidence))
    save('cases',pd.DataFrame(records))

def opening(root,tag):
    records=[]
    for case,base in [('1m',root),('100m',root.parent/'static')] if tag.endswith('-R') else [('1m',root)]:
        d=read(base,'DAILY').iloc[0]
        inv=pd.read_parquet(base/(FINAL+'_INVENTORY.parquet'),filters=[('date','=',d.date)])
        a=inv.prev_shares*inv.prior_mark;b=inv.end_shares*inv.mark;c=inv.net_fill*inv.mark
        inv.to_parquet(private/('opening_'+case+'.parquet'))
        chk('open.'+case,d.cash_open+a.sum(),1e6 if case=='1m' else 1e8)
        records.append(dict(scenario=case,initial=d.before,cash=d.cash_open,initial_long=a.clip(lower=0).sum(),
            initial_short=(-a).clip(lower=0).sum(),initial_net=a.sum(),buy=c.clip(lower=0).sum(),sell=(-c).clip(lower=0).sum(),
            close_long=b.clip(lower=0).sum(),close_short=(-b).clip(lower=0).sum(),fill_gross=abs(c).sum(),trade_fee=d.trade_fee,
            market=d.market,future=d.future,tool_fees=d.market_fee+d.hedge_fee,close_cash=d.cash,
            free=d.free_cash,minimum=d.required_margin,loan=d.loan,shortfall=d.shortfall))
    save('opening',pd.DataFrame(records))

def regression(name,y,fac):
    X=np.column_stack([np.ones(len(y)),fac.iloc[:,:6]])
    assert list(fac.columns[:6])==['mktrf','smb','hml','rmw','cma','umd']
    y=np.array(y);pinv=np.linalg.pinv(X);b=pinv@y
    scores=pinv*(y-X@b)
    kernel=np.maximum(0.,1-abs(np.subtract.outer(np.arange(len(y)),np.arange(len(y))))/6)
    se=np.diag(scores@kernel@scores.T).clip(0)**.5
    return [dict(series=name,term=k,n=len(y),coefficient=v,nw5=err,t=v/err if err>1e-14 else None,
                 annual_alpha=12*v if not i else None,annual_se=12*err if not i else None)
            for i,(k,v,err) in enumerate(zip(['intercept',*fac.columns[:6]],b,se))]

def compare(a,b,tag):
    # All columns tested exactly in the control comparison, irrespective of compression.
    results=[]
    for k in ['INVENTORY','ORDERS','EVENTS','DAILY']:
        fn=FINAL+'_'+k+'.parquet'
        p,q=[pq.ParquetFile(x/fn) for x in (a,b)]
        assert p.metadata.num_rows==q.metadata.num_rows and p.num_row_groups==q.num_row_groups
        for i in range(p.num_row_groups):
            left=p.read_row_group(i).to_pandas();right=q.read_row_group(i).to_pandas()
            if not left.equals(right):
                left.compare(right).head(20).to_csv(private/('first_'+k+'.csv'))
                raise AssertionError((tag,k,i,'engine.account'))
        results.append(dict(account=tag,level=k,rows=p.metadata.num_rows,columns=len(p.schema.names),changed=0,max_abs=0,first='none',old_hash=sha(a/fn),new_hash=sha(b/fn)))
    return results
def run(out):
    global checks,private,folder,segment
    roots={'FINAL':F,'S2':S/'S2_account','FINAL-R':out/'FINAL-R/full','S2-R':out/'S2-R/full'}
    fac=csv(BASE/'d02/monthly_factors.csv',index_col=0)
    series={};reg=[];stats=[];bridge={};diff=[]
    for tag,root in roots.items():
        checks={};segment='events'
        folder=out/'tables'/tag;private=out/'private'/tag
        for path in [folder,private]:path.mkdir(parents=True,exist_ok=True)
        print('INDEPENDENT',tag,flush=True)
        if tag.endswith('-R'):
            for part in ['full','prefix','static']:
                sub=root.parent/part;receipt=json.loads((sub/'receipt.json').read_bytes())
                assert all(sha(sub/p)==h for p,h in receipt['files'].items())
                assert all(sha(Path(__file__).parent/p)==h for p,h in receipt['code'].items())
            diff+=compare(roots[tag[:-2]],root,tag)
        d=read(root,'DAILY').set_index('date')
        assert len(d)==2724 and d.month.nunique()==130
        z,v=events(root,d.index,d.net_asset.iloc[-1])
        u=inventory(root,z,d.index)
        segment='orders'
        parents=orders(root,d,u,tag)
        segment='daily'
        x=capital(root,d,u,v,tag)
        cases(z,d.index)
        opening(root,tag)
        day=x[['before','NAV','return','pnl','traded','requested','unfilled','gross_exposure','utilization']+PLUS+MINUS].copy()
        day['drawdown']=day.NAV/day.NAV.cummax().clip(lower=1e6)-1
        save('daily',day.reset_index())
        m=day.groupby(d.month)[PLUS+MINUS+['pnl','traded','requested','unfilled']].sum()
        m['NAV']=day.groupby(d.month).NAV.last()
        m['return']=m.NAV/m.NAV.shift(fill_value=1e6)-1
        m['coverage']=1-m.unfilled/m.requested
        m['dd']=m.NAV/m.NAV.cummax().clip(lower=1e6)-1
        assert m.index.equals(fac.index)
        chk('monthly.RF',(1+x.rf).groupby(d.month).prod()-1,fac.rf,1e-12)
        chk('monthly.return',(1+x['return']).groupby(d.month).prod()-1,m['return'],1e-10)
        save('monthly',m.reset_index())
        series[tag]=m['return'];ex=m['return']-fac.rf
        if tag.endswith('-R'):
            assert series[tag].equals(series[tag[:-2]])
            diff.append(dict(account=tag,level='monthly',rows=len(m),changed=0,max_abs=0,first='none'))
        rr=regression(tag,ex,fac);reg+=rr
        bridge[tag]=d[PLUS+MINUS].sum()
        saved=csv(S/'ACCOUNT_COMPARISON.csv').iloc[int(tag.startswith('S2'))]
        chk('anchor',d.net_asset.iloc[-1],saved.end_nav)
        chk('NW5.alpha',rr[0]['annual_alpha'],saved.ff6_alpha_annual,1e-10)
        chk('NW5.t',rr[0]['t'],saved.ff6_nw5_t,1e-8)
        stats.append(dict(account=tag,days=len(d),months=len(m),inventory_rows=int(x.rows.sum()),parents=parents,
            NAV=d.net_asset.iloc[-1],CAGR=(d.net_asset.iloc[-1]/1e6)**(12/130)-1,
            excess_sharpe=ex.mean()/ex.std()*np.sqrt(12),annual_vol=m['return'].std()*np.sqrt(12),
            coverage=1-d.unfilled.sum()/d.requested.sum(),worst_coverage=m.coverage.min(),worst_coverage_month=m.coverage.idxmin(),
            daily_dd=day.drawdown.min(),monthly_dd=m.dd.min(),worst_month=m['return'].idxmin(),worst_return=m['return'].min(),
            alpha=rr[0]['annual_alpha'],nw5_t=rr[0]['t'],peak_shortfall=x.shortfall.max(),blocked=d.blocked_tools.sum()))
        save('tests',pd.DataFrame(checks.values()))
        print(stats[-1],flush=True)
    folder=out/'tables'
    bridge['REFINE02']=pd.read_parquet(P2/'REFINE02_V10_ACCOUNT_DAILY.parquet')[PLUS+MINUS].sum()
    attribution=[];pairs={};checks={};segment='full'
    for old,new in [('REFINE02','FINAL'),('FINAL','S2'),('FINAL-R','S2-R'),('FINAL','FINAL-R'),('S2','S2-R')]:
        name=new+' minus '+old
        if old in series:
            pairs[name]=series[new]-series[old]
            rr=regression(name,pairs[name],fac);reg+=rr
            if old in ['FINAL-R','FINAL'] and new.startswith('S2'):
                ref=json.loads((S/'PAIRED_NW5.json').read_bytes())
                for key,col in [('annual_alpha','annual_alpha'),('annual_se','annual_se'),('t','nw5_t')]:
                    chk(name+'.'+key,rr[0][key],ref[col],1e-8 if key=='t' else 1e-10)
        comp=(bridge[new]-bridge[old]).copy()
        comp[MINUS]*=-1
        omitted=['market_fee','hedge_fee','roll','hedge_gain','borrow_penalty','financing']
        if old=='REFINE02':omitted+=['stock_gain','market_gain']
        ends={x['account']:x['NAV'] for x in stats}|{'REFINE02':pd.read_parquet(P2/'REFINE02_V10_ACCOUNT_DAILY.parquet').net_asset.iloc[-1]}
        chk('attribution.'+name,ends[new]-ends[old],comp.sum())
        for k,val in comp.items():
            attribution.append(dict(pair=name,component=k,base=bridge[old][k],result=bridge[new][k],contribution=val,omitted=k in omitted,
                              omitted_sum=comp[omitted].sum(),net_change=comp.sum()))
    save('summary',pd.DataFrame(stats));save('diff',pd.DataFrame(diff))
    save('regressions',pd.DataFrame(reg));save('attribution',pd.DataFrame(attribution))
    save('pairs',pd.DataFrame(pairs).rename_axis('month').reset_index())
    save('pair_tests',pd.DataFrame(checks.values()))
    print('VERIFY_OK',flush=True)

