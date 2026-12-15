"""IBES6 / V10 order-level screen, NOT a fill simulator.
python -B order_screen.py MAIN_ROOT NEW_OUTPUT_DIRECTORY
Requires the main project's local data and Python environment. Local use only.
No original code is modified. Order capture deliberately returns the old charge.
"""
from pathlib import Path
import sys
import gc
import numpy as np
import pandas as pd
from baseline import AUM, BASE, check, same, monthly, aggregate, stats

FUT='index_future'
CLOSE='next_close'

def same_dates(x,y):
    return np.array_equal(x.to_numpy(dtype='datetime64[ns]'),y.to_numpy(dtype='datetime64[ns]'))

def capture(combined_net,books,weights):
    """Record the exact legacy order stream, including exits and futures."""
    orders={}
    def record(t,s):
        check(t not in orders and s.index.is_unique and np.isfinite(s.to_numpy()).all(),'duplicate or invalid callback')
        orders[t]=s.copy()
        return float(s.abs().sum())*.001
    check(weights.index.is_unique and weights.index.is_monotonic_increasing and
          np.isfinite(weights.to_numpy()).all(),'missing weights or invalid dates')
    for t,w in weights.iterrows():
        for name in w[w!=0].index:
            m=books[name][t]
            check(m.internal_turnover==0 and m.internal_cost==0,'Unobserved internal orders')
            check(m.execution_clock is not None and m.target.index.is_unique and m.end_value.index.is_unique
                  and np.isfinite(m.target.to_numpy()).all() and np.isfinite(m.end_value.to_numpy()).all(),
                  'Invalid book or execution clock')
    det=combined_net(books,weights,order_cost=record,details=True)
    check(same_dates(pd.DatetimeIndex(list(orders)),weights.index),'missing callback')
    same(det.cost.to_numpy(),[o.abs().sum()*.001 for o in orders.values()])
    same(det.cost,.002*det.turnover)
    return det,orders

def get_price_marks(d,dates):
    """Raw price, including midpoint flag. Only two dates per month are retained."""
    from data_loader import iter_crsp
    days=d.close.index
    sel=days.get_indexer(dates)
    check((sel>=0).all() and (sel+1<len(days)).all(),'calendar mismatch')
    selected=days[sel].union(days[sel+1])
    chunks=[]
    for z in iter_crsp(columns=['permno','date','prc','exchcd'],float32=True):
        m=z.date.isin(selected)&z.exchcd.isin([1,2,3])
        chunks.append(z.loc[m,['date','permno','prc']].copy())
    return pd.concat(chunks).pivot(index='date',columns='permno',values='prc').sort_index()

def attributes(d,t,ids,raw):
    """Known through decision close. next_mark is ex-post failure detection only."""
    days=d.close.index
    i=days.get_loc(t)
    check(i>=62 and i+1<len(days),'missing history or next day')
    dv=d.dollarvol.iloc[i-19:i+1].reindex(columns=ids).astype(float)
    dv=dv.where(dv.ge(0)&np.isfinite(dv)) # includes explicit zero-volume days
    vol=d.ret.iloc[i-62:i+1].reindex(columns=ids).astype(float)
    vol=vol.where(np.isfinite(vol))
    cap=d.mcap.loc[t].astype(float)
    price=raw.loc[t].abs().reindex(cap.index).astype(float)
    eligible=(price>=5)&d.close.loc[t].notna()&cap.notna()
    rank=cap.where(eligible).rank(ascending=False,method='first').reindex(ids).fillna(9999)
    p=price.reindex(ids)
    half_bp=np.select([rank<=500,rank<=1000,rank<=2000,rank<=3000],[2.,4.,8.,15.],20.)
    a=pd.DataFrame(index=ids)
    a['adv']=dv.median().where(dv.count()>=10)
    a['sig']=vol.std(ddof=1).where(vol.count()>=40)
    a['hs']=np.maximum(half_bp/1e4,.005/p.where(p>0))
    nxt=days[i+1]
    a['next_mark']=(raw.loc[nxt].reindex(ids)>0)&(d.dollarvol.loc[nxt].reindex(ids)>0)
    a['execution_date']=nxt
    return a

def make_orders(t,orders,d,raw):
    check(set(orders.index.get_level_values(0))<={CLOSE},'unexpected active execution clock')
    s=orders.droplevel(0)
    check(s.index.is_unique,'duplicate instrument')
    f=float(s.get(FUT,0.))
    stocks=s.drop(FUT,errors='ignore')
    a=attributes(d,t,stocks.index,raw)
    a['signed']=stocks
    a['permno']=a.index
    a['formation_date']=t
    a['clock']=CLOSE
    return a.reset_index(drop=True),f

def screen(a,fut,A,close_share=.1,limit=.1):
    """Fully requested notional in dollars, relative costs per active dollar.
    Limit is a share of the assumed close basket; it never reduces charged quantity.
    Unpriced exposures get an explicit stress proxy, never a capacity pass.
    """
    check(np.isfinite([A,close_share,limit,fut]).all() and A>0 and 0<close_share<=1 and 0<limit<=1,
          'invalid AUM or cap')
    w=a.signed.abs().to_numpy(float)
    check(np.isfinite(w).all() and (w>0).all() and w.sum()>0,'invalid stock order')
    ad=a.adv.to_numpy(float)
    sg=a.sig.to_numpy(float)
    hs=a.hs.to_numpy(float)
    good=np.isfinite(ad)&(ad>0)
    sgok=np.isfinite(sg)&(sg>0)
    hsok=np.isfinite(hs)&(hs>0)
    check(good.any() and sgok.any() and hsok.any(),'no positive liquidity or risk data')
    known=good&sgok&hsok
    tradable=good&a.next_mark.fillna(False).to_numpy(bool)
    size=w*A
    p=np.divide(size,ad,out=np.full(len(w),np.nan),where=good)
    excess=np.maximum(size-np.where(tradable,ad*close_share*limit,0.),0.)
    # A stress proxy for price sensitivity only. This is never used to infer fills.
    ad_s=np.where(good,ad,np.quantile(ad[good],.05))
    sg_s=np.where(sgok,sg,np.quantile(sg[sgok],.95))
    hs_s=np.where(hsok,hs,np.maximum(.002,np.quantile(hs[hsok],.95)))
    root_part=np.sqrt(size/ad_s)
    baseline=.001*(abs(fut)+w.sum())
    spread=w@hs_s
    impact=(w*sg_s)@root_part
    return dict(stock_usd=size.sum(),future_usd=abs(fut)*A,
                missing_adv_usd=size[~good].sum(),stress_price_usd=size[~known].sum(),
                invalid_mark_usd=size[~a.next_mark.fillna(False).to_numpy(bool)].sum(),
                day_over10_usd=size[good&(p>.10)].sum(),
                close_flag_usd=size[(~tradable)|(p>close_share*limit)].sum(),
                close_shortfall_usd=excess.sum(),day_p95=np.nanquantile(p,.95),day_max=np.nanmax(p),
                close_max=np.nanmax(p)/close_share,flat10=baseline,
                bridge20=baseline+.002*(w@root_part),
                sqrt05=spread+.5*impact+.0001*abs(fut),
                sqrt10=spread+impact+.0001*abs(fut))

def price(v,fees,mix,market_bp):
    """Re-price fixed legacy orders, not positions. PB items remain frozen."""
    check(mix in (0.,.1) and market_bp>=0 and np.isfinite(market_bp),'invalid overlay')
    gross=v.net.to_numpy()+v.trade_cost.to_numpy()
    active=gross-np.asarray(fees)
    out=[];m_trades=[];prev=0.
    for r,market in zip(active,v.mkt,strict=True):
        trade=abs(mix-prev)
        net=(1-mix)*r+mix*market-trade*market_bp/1e4
        check(np.isfinite(net) and net>-1,'exhausted')
        out.append(net);m_trades.append(trade)
        prev=mix*(1+market)/(1+net)
    return np.array(out),np.array(m_trades)

def rebuild(root,v):
    for rel in ['','results/fiveleg_improvement_20261201','results/market_outperformance_20261127',
                'results/sharpe_offensive_20261202','results/core_window_20261203',BASE]:
        sys.path.insert(0,str(root/rel))
    import exp_combo_methods as e
    from holdings_ledger import combined_net
    from factors import prepare
    import research_ibes_small_replacement_h8 as h
    import c1_capital_efficient as c1
    import p03_capital_ledger as p03
    import p01_baseline as p01
    legs,_,old=e.build_legs(books=True)
    books={k:old[k] for k in p01.LEGS}
    l5=legs[list(p01.LEGS)].loc[p01.LEG_START:].dropna()
    w=e.rolling_alloc(l5,'iv',warmup=p01.WARMUP,reest=p01.REEST,vol_win=36).loc['2015-01':'2025-10']
    W=h.fixed_allocations(w)['replace_small_ibes6']
    check(same_dates(W.index,v.index) and W.small.eq(0).all(),'weights do not match H8 calendar')
    del old,legs
    gc.collect()
    d=prepare(start='2010-01-01',end='2025-12-31',top_univ=3000)
    books['ibes']=h.signal_books(d)[0]['ibes6']
    exp,ref=p03.exposure_from_books(books,W,cost=.001,return_details=True)
    mix=c1.measured_short_mix(books,W,d.mcap,d.univ,dates=W.index)
    exp=c1.attach_measured_mix(exp,mix)
    led,chk=p03.build_ledger(exp,p01.rf_monthly(p01.load_rf_daily()),c1.load_cap_configs()['PB'])
    check(not chk['n_margin_violations'] and same_dates(led.index,v.index),'invalid capital ledger')
    det,orders=capture(combined_net,books,W)
    for k in ['net','cost','turnover']: same(det[k],ref[k])
    for k1,k2 in [('net','ls_net'),('cost','trade_cost'),('turnover','turnover')]: same(det[k1],v[k2])
    for k1,k2 in [('total_net','net'),('ls_net','ls_net'),('rf','rf'),('borrow_fee','borrow_fee'),
                  ('long_notional','long_notional'),('short_notional','short_notional')]:same(led[k1],v[k2])
    return orders,d

def run(root,out):
    root=Path(root).resolve()
    out=Path(out).resolve()
    check(not out.is_relative_to(root),'Use a new private directory outside the repository')
    v=monthly(root)
    ag=aggregate(root)
    out.mkdir(parents=True,exist_ok=False)
    orders,d=rebuild(root,v)
    ag.index=pd.DatetimeIndex(list(orders))
    raw=get_price_marks(d,v.index)
    rows=[]
    for t,o in orders.items():
        a,f=make_orders(t,o,d,raw)
        same(a.signed.abs().sum(),ag.loc[t,'stock_abs_v0'])
        same(abs(f),ag.loc[t,'fut_abs_v0'])
        for label,mix in [('V0',0.),('V10',.1)]:
            for A in AUM:
                for share in (.05,.1,.2):
                    r=screen(a,f,A*(1-mix),share,.10)
                    same(r['flat10'],v.loc[t,'trade_cost'])
                    rows.append(dict(formation_date=t,realized_month=v.loc[t,'realized_month'][:7],portfolio=label,
                                     aum=A,close_fraction=share,cap=.1,**r))
    tab=pd.DataFrame(rows)
    tab.to_csv(out/'static_screen_monthly.csv',index=False)
    from ff6_fiveleg_exposure import ff6_monthly,regress_ff6
    ff=ff6_monthly()
    summary=[];perf=[];paths=[]
    for (label,A,share),block in tab.groupby(['portfolio','aum','close_fraction']):
        b=block.set_index('formation_date').sort_index()
        check(same_dates(b.index,v.index),'lost formation months')
        total=b.stock_usd.sum()
        summary.append(dict(portfolio=label,aum=A,assumed_close_fraction=share,cap=.1,
            flag_share=b.close_flag_usd.sum()/total,shortfall_share=b.close_shortfall_usd.sum()/total,
            worst_month_shortfall=(b.close_shortfall_usd/b.stock_usd).max(),months_with_shortfall=int((b.close_shortfall_usd>0).sum()),
            invalid_mark_share=b.invalid_mark_usd.sum()/total,missing_adv_share=b.missing_adv_usd.sum()/total,
            stress_price_share=b.stress_price_usd.sum()/total,day_over10_share=b.day_over10_usd.sum()/total,
            worst_day_part=b.day_max.max(),worst_close_part=b.close_max.max()))
        # Cost curves use daily ADV and are independent of the close-share scenarios.
        if share!=.1: continue
        mix=.1 if label=='V10' else 0.
        for spec in ['flat10','bridge20','sqrt05','sqrt10']:
            for market_bp in ([0.,1.,5.] if mix else [0.]):
                ret,mtr=price(v,b[spec],mix,market_bp)
                if spec=='flat10' and market_bp==0: same(ret,v.v10 if mix else v.net)
                info=dict(portfolio=label,aum=A,price_spec=spec,market_bp=market_bp)
                idx=(v.index.to_period('M')+1).to_timestamp(how='end')
                y=pd.Series(ret-v.rf.to_numpy(),index=idx)
                diag=stats(ret,v.rf)
                for rr in regress_ff6(y,ff,lags=(3,4,5),expected_n=len(y)):
                    diag['alpha_ann']=rr['alpha_annual_arith']
                    diag['t_nw'+str(rr['lag'])]=rr['alpha_t']
                if spec=='flat10' and market_bp==0:
                    z=pd.read_csv(root/BASE/'blend_ff6.csv')
                    ref=z.loc[z.w_mkt.eq(mix)&z.lag.eq(5)].iloc[0]
                    same(diag['alpha_ann'],ref.alpha_annual_arith,1e-7)
                    same(diag['t_nw5'],ref.alpha_t,1e-5)
                perf.append(dict(**info,**diag,annual_trading_fee=12*((1-mix)*b[spec].mean()+market_bp*mtr.mean()/1e4),
                                 price_proxy_required=bool((b.stress_price_usd>0).any()),unconstrained=True))
                paths.append(pd.DataFrame(dict(**info,realized_month=b.realized_month.values,net=ret,
                                               active_cost_on_total=(1-mix)*b[spec].values,market_trade=mtr,
                                               market_cost=market_bp*mtr/1e4)))
    pd.DataFrame(summary).to_csv(out/'static_limits_NOT_fills.csv',index=False)
    pd.DataFrame(perf).to_csv(out/'full_fill_cost_sensitivity_NOT_capacity.csv',index=False)
    pd.concat(paths).to_csv(out/'full_fill_monthly.csv',index=False)
    (out/'SCREEN_COMPLETE.txt').write_text('Static order audit only. No constrained or realised capacity estimated.\n',encoding='utf-8')

if __name__=='__main__':
    if len(sys.argv)!=3: raise SystemExit(__doc__)
    run(*sys.argv[1:])
