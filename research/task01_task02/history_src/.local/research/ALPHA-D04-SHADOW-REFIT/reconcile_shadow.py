from account import *
from compare_final import account_metrics,phase2_analyze
from reconcile_final import capital_readback
from alpha_lab.inference import fixed_alpha
def reconcile():
 assert ready('account')
 if ready('reconciliation'):return
 d,e,pools=capital_readback(out,FINAL)
 assert len(d)==2724 and d.month.nunique()==130
 assert not e.duplicated(['date','permno']).any() and e.ciz_deldlydt.notna().all()
 paid=e.settled_date.notna();released=e.release_date.notna()
 assert e.loc[paid,'cash_evidence'].eq('ciz_cash_final_consistent').all()
 assert e.loc[paid,'settled_date'].ge(e.loc[paid,'model_cash_information_date']).all()
 assert e.loc[released,'loan_shares'].gt(0.).all()
 assert e.loc[released,'release_date'].ge(e.loc[released,'settled_date']+pd.offsets.BDay(5)).all()
 save(pools.reset_index(),out/'DAILY_CAPITAL_RECON.parquet')
 orders=data(out,'ORDERS')
 stats=phase2_analyze.order_stats('FINAL',orders,d.reset_index())
 save(stats,out/'ORDER_STATS.parquet')
 phase2_analyze.OUT=out
 rec=phase2_analyze.reconcile('FINAL',d.reset_index(),e,orders)
 b,mb=account_metrics(d,e,'S2',stats);b.update(rec)
 orig=data(Z,'DAILY').set_index('date')
 assert orig.index.equals(d.index)
 a,ma=account_metrics(orig,data(Z,'EVENTS'),'V10-REFINE02-FINAL',pd.read_parquet(Z/'FINAL_ORDER_ATTRIBUTION.parquet'))
 table=csv(F/'FINAL_ACCOUNT_COMPARISON.csv')
 f=table[table.path.eq('V10-REFINE02-FINAL')].iloc[0].to_dict()
 for k,v in a.items():
  if isinstance(v,(int,float,np.number)):assert abs(v-f[k])<1e-10,(k,v,f[k])
 baseline=csv(Z/'FINAL_MONTHLY.csv')
 baseline=baseline[baseline.account=='V10-REFINE02-FINAL'].set_index('month')
 assert ma.index.equals(mb.index) and ma.index.equals(baseline.index)
 for col in ma.select_dtypes('number'):np.testing.assert_allclose(ma[col],baseline[col],rtol=0,atol=1e-10)
 pairs=pd.DataFrame([f,b]);nums=pairs.select_dtypes('number')
 gap=(nums.iloc[1]-nums.iloc[0]).to_dict()
 pd.DataFrame([f,b,dict(path='S2_minus_FINAL',**gap)]).to_csv('ACCOUNT_COMPARISON.csv',index=False,na_rep='NA')
 cols=ma.select_dtypes('number').columns;diff=mb[cols]-ma[cols]
 pd.concat([ma[cols].add_prefix('FINAL_'),mb[cols].add_prefix('S2_'),diff.add_prefix('delta_')],axis=1).to_csv('ACCOUNT_MONTHLY.csv')
 fac=csv(V/'d02/monthly_factors.csv',index_col=0)
 assert fac.index.equals(diff.index)
 dd=fixed_alpha(diff['return'],fac[['mktrf','smb','hml','rmw','cma','umd']],lags=5)
 inference=dict(annual_alpha=12*dd.alpha,annual_se=12*dd.standard_error,nw5_t=dd.t_stat,n=dd.rows,positive_months=int(diff['return'].gt(0).sum()),min_month=diff['return'].idxmin(),max_month=diff['return'].idxmax(),min_delta=diff['return'].min(),max_delta=diff['return'].max())
 assert abs(gap['ff6_alpha_annual']-12*dd.alpha)<1e-12
 dump('PAIRED_NW5.json',inference)
 save((d.select_dtypes('number')-orig.select_dtypes('number')).reset_index(),'DAILY_DIFF.parquet')
 ord0=data(Z,'ORDERS')
 key=['date','permno']
 fields=['net_requested','net_filled','fee','ipca_target_shares','ipca_requested','ipca_filled','ipca_drifted_shares','reason','ref_price','close_mark']
 q=ord0[key+fields].merge(orders[key+fields],how='outer',on=key,suffixes=('_FINAL','_S2'),validate='1:1',indicator=True)
 for k in fields:
  if k!='reason':q['delta_'+k]=q[k+'_S2'].fillna(0)-q[k+'_FINAL'].fillna(0)
 save(q,'ORDER_DIFF.parquet')
 summary=dict(rec,parents_only_FINAL=int(q._merge.eq('left_only').sum()),parents_only_S2=int(q._merge.eq('right_only').sum()),common=int(q._merge.eq('both').sum()),net_fill_changed=int(q.delta_net_filled.abs().gt(TOL).sum()),ipca_share_targets_changed=int(q.delta_ipca_target_shares.abs().gt(TOL).sum()),reason_changed_common=int((q._merge.eq('both')&q.reason_FINAL.ne(q.reason_S2)).sum()),net_fill_abs_delta_usd=(q.delta_net_filled*q.close_mark_FINAL.fillna(q.close_mark_S2)).abs().sum(),max_pool_error=pools.filter(regex='_error$').abs().max().max(),money_tol=max(1e-6,d.before.min()*TOL),daily_nav_max_delta=(d.net_asset-orig.net_asset).abs().max())
 dump('RECON.json',summary)
 log('S2 reconciled',summary,inference)
 mark('reconciliation',['ACCOUNT_COMPARISON.csv','ACCOUNT_MONTHLY.csv','PAIRED_NW5.json','ORDER_DIFF.parquet','DAILY_DIFF.parquet','RECON.json',out/'DAILY_CAPITAL_RECON.parquet',path(out,'RECON'),out/'ORDER_STATS.parquet'])
if __name__=='__main__':reconcile()
