from t12 import OUT as R
import pandas as pd
T=R/'tables'
for account in ['FINAL','S2','FINAL-R','S2-R']:
 root=T/account
 t=pd.read_csv(root/'funding.csv',parse_dates=['date'],float_precision='round_trip').set_index('date')
 dates=t.index;trades=t[t.requested>1e-10];v=trades.loc[trades.H_pre.idxmin()]
 firm=pd.read_parquet(R/'private'/account/'events.parquet')
 firm['age_days']=(dates[-1]-firm.date).dt.days
 agg=[]
 for mode in ['open_usd','open_basis','abs_usd']:
  largest=firm.nlargest(20,mode)
  agg.append(dict(scope=mode,top20=largest[mode].sum(),total=firm[mode].sum(),share=largest[mode].sum()/firm[mode].sum()))
 pd.DataFrame(agg).to_csv(root/'concentration.csv',index=False)
 balance=[]
 for year,g in t.groupby(t.index.year):
  for field in ['A','P','B']:
   start=g[field+'0'].iloc[0];adds=g[field+'_add'].sum();rem=g[field+'_remove'].sum();end=g[field].iloc[-1]
   assert abs(start+adds-rem-end)<1e-6
   balance.append(dict(year=year,field=field,opening=start,created=adds,revalue=0.,removed=rem,closing=end,ratio=end/g.NAV.iloc[-1]))
 pd.DataFrame(balance).to_csv(root/'yearly_roll.csv',index=False)
 # Validate a full recurrence in each window starting at the previous verified close.
 checks=[]
 for label,date in [('first',dates[0]),('minimum',v.name),('joint',t[(t.A_remove+t.P_remove>0)&(t.B_remove>0)].index[0]),('stress',pd.Timestamp('2021-01-04')),('max_buy',t.signed.idxmax()),('max_margin',t.requirement.idxmax())]:
  start=max(0,dates.get_loc(date)-1);end=19 if label=='first' else dates.get_loc(date)+2
  a=t.iloc[start-1].NAV if start else 1e6
  for day,g in t.iloc[start:end].iterrows():
   assert abs(a-g.before)<1e-6
   nav=a+g.pnl
   assert abs(nav-g.NAV)<1e-6
   checks.append(dict(test=label,day=day,open=a,pnl=g.pnl,computed=nav,readback=g.NAV,residual=nav-g.NAV,tolerance=1e-6))
   a=nav
 pd.DataFrame(checks).to_csv(root/'windows_check.csv',index=False)
 if account.endswith('-R'):
  assert not (trades.Q_due<0).any()
  print(account,agg[0],t.loc[t.free_delay<0].index.tolist())
print('summary ready')

