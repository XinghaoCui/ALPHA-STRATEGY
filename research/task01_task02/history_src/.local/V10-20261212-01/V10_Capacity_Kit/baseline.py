"""Read aggregate files only. python -B baseline.py MAIN_ROOT NEW_OUTPUT_DIR"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

BASE = 'results/ibes6_baseline_20261209'
AUM = [1e6, 3e6, 1e7, 3e7, 5e7, 1e8, 3e8, 1e9]

def check(cond, message):
    if not cond:
        raise ValueError(message)

def same(a,b,tol=1e-10):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0,equal_nan=False)

def stats(r,rf):
    r,rf = np.asarray(r,float),np.asarray(rf,float)
    check(np.isfinite([r,rf]).all() and (r>-1).all() and (r-rf).std(ddof=1)>0,'Invalid returns')
    nav=np.r_[1.,(1+r).cumprod()]
    return dict(sharpe=np.sqrt(12)*(r-rf).mean()/(r-rf).std(ddof=1),
                cagr=nav[-1]**(12/len(r))-1, mdd=(nav/np.maximum.accumulate(nav)-1).min())

def monthly(root):
    d=Path(root)/BASE
    g=pd.read_csv(d/'adoption_monthly_ibes6.csv',parse_dates=['formation_date']).set_index('formation_date')
    check(g.index.is_unique and g.variant.eq('replace_small_ibes6').all(),'H8 version')
    r=pd.period_range('2015-02','2025-11',freq='M')
    check((g.index.to_period('M')+1).equals(r) and pd.PeriodIndex(g.realized_month.str[:7],freq='M').equals(r),'dates')
    check(np.isfinite(g[['rf','mkt','trade_cost','turnover','net','ls_net']]).all().all(),'nonfinite')
    same(.002*g.turnover,g.trade_cost)
    g['v10']=.9*g.net+.1*g.mkt
    for w,col in [(0.,'net'),(.1,'v10')]:
        ref=pd.read_csv(d/'blend_summary.csv').set_index('w_mkt').loc[w]
        for key,val in stats(g[col],g.rf).items():
            same(val,ref[key])
    return g

def aggregate(root):
    g=monthly(root)
    directory=Path(root)/'results/window_layer_20261204'
    def get(name,condition):
        data=pd.read_csv(directory/f'window_layer_{name}.csv',parse_dates=['formation_date'])
        return data.query(condition).set_index('formation_date').loc[g.index]
    w=get('outer_weights',"spec_id=='inner36_outer36_reest6'")
    k=get('core_risk','inner_window==36')
    led=pd.read_csv(Path(root)/BASE/'orth_monthly_base_new.csv',parse_dates=['formation_date']).set_index('formation_date').loc[g.index]
    same(led.total_net,g.net)
    same(led.ls_net,g.ls_net)
    fut=-w.core*k.leverage*k.beta
    same(fut.abs(),led.futures_notional)
    prev=(fut*(1+k.market_full)/(1+g.ls_net)).shift(fill_value=0.)
    out=pd.DataFrame(index=g.index)
    out['realized_month']=g.realized_month.str[:7]
    out['quarter_end_signal']=g.index.month%3==0
    out['all_abs_v0']=2*g.turnover
    out['fut_abs_v0']=(fut-prev).abs()
    out['stock_abs_v0']=out.all_abs_v0-out.fut_abs_v0
    same(out.stock_abs_v0.iloc[0],g.long_notional.iloc[0]+g.short_notional.iloc[0])
    check((out.stock_abs_v0>=0).all(),'negative stock notional')
    out['v10_active_stock_proxy']=.9*out.stock_abs_v0
    out['v10_active_fut_proxy']=.9*out.fut_abs_v0
    out['v10_market_only_proxy']=(.10-(.10*(1+g.mkt)/(1+g.v10)).shift(fill_value=0.)).abs()
    out['v10_active_trade_fee']=.9*g.trade_cost
    return out

def main(root,out):
    g=monthly(root)
    act=aggregate(root)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    act.to_csv(out/'monthly_turnover.csv')
    q=act.quarter_end_signal
    groups=[]
    for label,mask in [('all',q|~q),('quarter_end',q),('other',~q)]:
        a=act[mask]
        groups.append(dict(group=label,n=len(a),turnover_oneway_v0=a.all_abs_v0.mean()/2,
                     all_trade_share=a.all_abs_v0.sum()/act.all_abs_v0.sum(),
                     stock_trade_share=a.stock_abs_v0.sum()/act.stock_abs_v0.sum(),
                     mean_stock_abs_v0=a.stock_abs_v0.mean(),mean_fut_abs_v0=a.fut_abs_v0.mean(),
                     mean_active_stock_proxy_v10=a.v10_active_stock_proxy.mean(),
                     p95_active_stock_proxy_v10=a.v10_active_stock_proxy.quantile(.95),
                     max_active_stock_proxy_v10=a.v10_active_stock_proxy.max()))
    summary=pd.DataFrame(groups)
    summary.to_csv(out/'quarter_summary.csv',index=False)
    print(summary.to_string(index=False))
    # Illustrative sensitivity. Re-price every dollar of the active ledger at a
    # flat total fee. Frozen quantities and PB charges. No market vehicle fee.
    rows=[]
    for bp in [0,10,15,20,25,30,40,50,60]:
        v=g.net+g.trade_cost-act.all_abs_v0*bp/1e4
        for name,r in [('V0',v),('V10',.9*v+.1*g.mkt)]:
            rows.append(dict(portfolio=name,flat_bp=bp,**stats(r,g.rf)))
    pd.DataFrame(rows).to_csv(out/'flat_fee_sensitivity.csv',index=False)
    # All rows below are screens on old incomplete targets, NOT capacity.
    s=pd.read_csv(Path(root)/BASE/'capacity_summary.csv').iloc[0]
    ratio=s['part_p95_A1e+08']/1e8
    check(ratio>0,'invalid p95')
    same(s['part_p95_A3e+10'],s.c20_AUMstar_ff6*ratio)
    rows=[]
    for A in AUM+[s.c20_AUMstar_ff6]:
        rows.append(dict(aum_usd=A,old_v0_p95_day=ratio*A,old_v10_active_proxy_p95_day=.9*ratio*A))
    pd.DataFrame(rows).to_csv(out/'old_screen_NOT_capacity.csv',index=False)
    print('V10 mean annual active fee (bp)',act.v10_active_trade_fee.mean()*12e4)
    print('V10 market-order proxy, initial and subsequent mean',act.v10_market_only_proxy.iloc[0],act.v10_market_only_proxy.iloc[1:].mean())
    print('V10 peak stock order proxy',act.v10_active_stock_proxy.idxmax(),act.v10_active_stock_proxy.max())

if __name__=='__main__':
    if len(sys.argv)!=3: raise SystemExit(__doc__)
    main(*sys.argv[1:])
