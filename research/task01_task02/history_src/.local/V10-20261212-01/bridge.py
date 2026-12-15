from cache import *
import baseline as bs
from replay import metrics,D
dst=R/sys.argv[1];dst.mkdir()
q=R/'l01'
v=bs.monthly(P)
fac=pd.read_csv(D/'monthly_factors.csv',index_col=0)
z=pd.read_parquet(q/'orders.parquet')
z=z[z.variant.eq('ibes6')].copy()
z['size']=z.signed.abs()
z['imp']=z['size']*.002*np.sqrt(z['size']/z.adv_old.where(z.adv_old>0)*1e8)
old=pd.read_parquet(q/'legacy_parts.parquet')
c=old[old.leg=='oldC'].groupby('t').imp.sum()
f=z.groupby('date').imp.sum()
assert f.index.equals(v.index) and c.index.equals(v.index)
orig=pd.read_csv(A/'capacity_summary.csv').iloc[0]
bs.same(c.mean()*12/1e4,orig.c20_imp0,1e-18)
a=pd.read_csv(A/'adoption_ff6.csv').query("variant=='ibes6' and lag==5").alpha_annual_arith.iloc[0]
np.testing.assert_allclose((a/(c.mean()*12))**2*1e8,orig.c20_AUMstar_ff6,rtol=1e-12)
tab=pd.read_csv(q/'static/static_screen_monthly.csv').query('close_fraction==0.1 and aum==1e8 and portfolio=="V0"')
assert pd.DatetimeIndex(tab.formation_date).equals(v.index)
imp=tab.sqrt10.values-tab.sqrt05.values;spread=tab.sqrt05.values-imp
curves=[];paths=[]
for label,u in [('V0',1.),('V10',.9)]:
    base=u*v.net.values+(1-u)*v.mkt.values
    for AUM in bs.AUM+[orig.c20_AUMstar_ff6]:
        scale=np.sqrt(AUM*u/1e8)
        fees={'1_old_C':np.full(len(v),c.mean()*scale),'2_net_average':np.full(len(v),f.mean()*scale),
              '3_net_monthly':f.values*scale,'4_spread_impact':spread+imp*scale-v.trade_cost.values,
              'fixed10':np.zeros(len(v)),'zero':-v.trade_cost.values,'Y1':spread+imp*2*scale-v.trade_cost.values}
        for key,fee in fees.items():
            net=base-fee*u
            curves.append(dict(portfolio=label,aum=AUM,step=key,annual_cost=u*12*(fee+v.trade_cost.values).mean(),**metrics(net,fac)))
            paths.append(pd.DataFrame(dict(portfolio=label,aum=AUM,step=key,month=fac.index,active_cost=u*(fee+v.trade_cost.values),net=net)))
pd.DataFrame(curves).to_csv(dst/'bridge.csv',index=False)
pd.concat(paths).to_csv(dst/'bridge_monthly.csv',index=False)
# Independent check on the historical C curve, comparing every historical AUM.
hist=pd.read_csv(A/'capacity_aum_sharpe.csv')
hist['recalc']=[metrics(v.net.values-c.mean()*r.c/20*np.sqrt(r.AUM/1e8),fac)['sharpe'] for r in hist.itertuples()]
hist['diff']=hist.recalc-hist.sharpe_after
hist.to_csv(dst/'original_C_check.csv',index=False)
bs.same(hist['diff'],0)
print(hist['diff'].abs().max())
tot=pd.read_csv(q/'comparison.csv')
tot['notional_per_100m']=tot.sum_turn*1e8
tot.to_csv(dst/'legs.csv',index=False)
o=pd.read_csv(R/'baseline/monthly_turnover.csv')
for file in (R/'baseline').glob('*.csv'):
    first=pd.read_csv(file)
    ref=pd.read_csv(R/'V10_Capacity_Kit/public_results'/file.name)
    pd.testing.assert_frame_equal(first,ref,check_exact=False,rtol=1e-11,atol=1e-11)
print('4 aggregate tables checked')
print(pd.DataFrame(curves).query('aum==1e8')[['portfolio','step','sharpe','alpha','t5']].to_string(index=False))
