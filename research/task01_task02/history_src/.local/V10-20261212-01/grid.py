from replay import *
import sys,time,itertools,json
start=time.time()
dst=R/sys.argv[1];dst.mkdir()
data,keys=load();fac=pd.read_csv(D/'monthly_factors.csv',index_col=0)
grid=[1e6,3e6,1e7,3e7,5e7,1e8,3e8,1e9,25080557017.243694]
sec=keys['sec'];dates=keys['days'];mo=keys['months']
rows=[];tops=[];paths=[];groups=[];cross=[]
def run(A,mix,reset,window,share,cap,spec):
    cfg=dict(A=A,mix=mix,reset=reset,window=window,share=share,cap=cap)
    cfg.update(dict(main={},highY={'Y':1},wide={'spread':2},scarce={'borrow':2},recall={'penalty':2},
                    originalWQ={'pit':0},free={'style':1},flat={'style':2},unlimited={'share':-1},
                    frictionless={'share':-1,'style':1},market0={'mbp':0},market5={'mbp':5})[spec])
    meta=dict(run=len(rows),portfolio='V10' if mix else 'V0',capital='reset' if reset else 'growth',days=window,share=share,cap=cap,spec=spec,aum=A)
    rid=meta['run']
    details=(A==1e8 and share==cap==.1 and spec=='main' and (not reset or window==1))
    o,st,b,log,daily=call(data,config(**cfg),1800000 if details else 0)
    if details:
        daily.index=dates;daily.to_csv(dst/f'daily_{rid}.csv')
        log['permno']=sec[log.i.values.astype(int)]
        log['execution']=dates[log.t.values.astype(int)]
        log['decision']=pd.to_datetime(pd.read_csv(R/'baseline/monthly_turnover.csv').formation_date).values[log.m.values.astype(int)]
        log['clock']='next_close'
        log['side']=np.sign(log.goal-log.before)
        log['rate']=(log.spread+log.impact)/(log['fill'].abs()*log.price).replace(0,np.nan)
        ix=log.reason.eq(6)
        log.loc[ix,'marked_value']=log.loc[ix,'adv'];log.loc[ix,'settlement']=log.loc[ix,'base']
        log.loc[ix,['adv','base']]=np.nan
        log.to_parquet(dst/f'events_{rid}.parquet',index=False,row_group_size=30000)
    o['net']=o.ending/o.start-1
    o['nav']=(1+o.net).cumprod()
    o['dd']=o.nav/o.nav.cummax().clip(lower=1)-1
    o['completion']=o.filled/o.requested
    o['delay']=o.delay_amount/o.filled
    o['month']=fac.index
    o['run']=rid
    o['quarter']=(pd.PeriodIndex(fac.index,freq='M').month-1)%3==0
    o['fee']=o.spread+o.impact+o.hedge_cost+o.market_cost
    o['rf']=fac.rf.values
    o['delta']=o.net-ref if spec!='frictionless' else 0.
    o['te12']=o.delta.rolling(12).std()*np.sqrt(12)
    assert o.error.max()<1e-9 and len(o)==130 and (o.requested>0).all()
    np.testing.assert_allclose(o.ending,o.start+o.stock_gain+o.hedge_gain+o.market_gain+o.interest-o.financing-o.borrow-o.roll-o.fee,rtol=1e-9)
    if rid%20==0:print(rid,round(time.time()-start,1),meta,flush=True)
    o.to_csv(dst/'monthly.csv',index=False,mode='a',header=not rid)
    for k,g in o.groupby('quarter'):
        groups.append(dict(run=rid,quarter=k,n=len(g),requested=g.requested.sum(),turnover=g.turnover.sum(),fee=g.fee.sum(),unfilled=g.unfilled.sum(),completion=g.filled.sum()/g.requested.sum()))
    for i in np.argsort(-b[:,1])[:10]:
        tops.append(dict(run=rid,permno=sec[i],requested=b[i,0],unfilled=b[i,1],traded=b[i,2]))
    tot=o.requested.sum()
    row=dict(**meta,**metrics(o.net.values,fac),fill=o.filled.sum()/tot,minimum=o.completion.min(),worst_fill=o.month[o.completion.idxmin()],worst_return=o.month[o.net.idxmin()],worst_net=o.net.min(),
        p95=st[0],p99=st[1],maximum=st[2],priced=st[3],orders=o.orders.sum(),flag=o.flagged.sum()/tot,excess=o.excess.sum()/tot,blocked=o.blocked.sum()/tot,
        traded=o.turnover.sum(),unfilled=o.unfilled.sum(),delay=o.delay_amount.sum()/o.filled.sum(),missed=o.missed.sum(),te=o.delta.std()*np.sqrt(12),violations=o.violations.sum(),unpriced=o.unpriced.sum(),max_error=o.error.max(),max_margin=o.margin.max())
    row['fail']='|'.join(k for k,v in {'overall':row['fill']<.99,'month':row['minimum']<.95,'sharpe':row['sharpe']<1,'alpha':row['alpha']<=0,'margin':row['violations']>0,'pricing':row['unpriced']>0}.items() if v)
    row['pass_all']=not row['fail']
    rows.append(row)
    pd.DataFrame([row]).to_csv(dst/'summary.csv',mode='a',header=not rid,index=False)
    return o.net.values,row
def margins(r):
    return dict(fill=r['fill']-.99,minimum=r['minimum']-.95,sharpe=r['sharpe']-1,alpha=r['alpha'],t5=r['t5']-2,t4=r['t4']-2,t3=r['t3']-2,half=r['sharpe']-zero/2)
def curve(mix,reset,w,s,c,refine):
    def one(A):return run(A,mix,reset,w,s,c,'main')[1]
    runs=[one(A) for A in grid]
    def opposite(a,b):
        x,y=margins(a),margins(b)
        return [k for k in x if (x[k]>=0)!=(y[k]>=0)]
    for iteration in range(refine):
        add=[one(np.sqrt(a['aum']*b['aum'])) for a,b in zip(runs,runs[1:]) if opposite(a,b)]
        runs=sorted(runs+add,key=lambda x:x['aum'])
    for a,b in zip(runs,runs[1:]):
        for k in opposite(a,b):cross.append(dict(before=a['run'],after=b['run'],metric=k,lo=a['aum'],hi=b['aum'],direction='up' if margins(b)[k]>=0 else 'down'))
    pd.DataFrame(cross,columns=['before','after','metric','lo','hi','direction']).to_csv(dst/'crossings.csv',index=False)
    pd.DataFrame(tops).to_csv(dst/'bottlenecks.csv',index=False)
    pd.DataFrame(groups).to_csv(dst/'season.csv',index=False)
for mix,reset in itertools.product([.1,0.],[0,1]):
    ref,benchmark=run(1e6,mix,reset,1,.1,.1,'frictionless')
    zero=benchmark['sharpe']
    if len(sys.argv)>2 and sys.argv[2]=='extended':
        for w,s,c in itertools.product([3,5],[.05,.1,.2],[.05,.1,.2]):
            if s==c==.1:continue
            curve(mix,reset,w,s,c,1)
        continue
    for window in [1,3,5]:
        curve(mix,reset,window,.1,.1,3 if window==1 else 1)
    for spec in ['free','flat','unlimited','originalWQ','highY','wide','scarce','recall']+(['market0','market5'] if mix else []):
        for A in (grid if spec not in ['free','flat'] else [1e8]):run(A,mix,reset,1,.1,.1,spec)
    for share,cap in itertools.product([.05,.1,.2],repeat=2):
        if share==cap==.1:continue
        curve(mix,reset,1,share,cap,1)
pd.DataFrame(tops).to_csv(dst/'top10.csv',index=False)
pd.DataFrame(groups).to_csv(dst/'quarters.csv',index=False)
(dst/'complete.json').write_text(json.dumps(dict(paths=len(rows),seconds=time.time()-start)))
print('complete',len(rows),time.time()-start)
