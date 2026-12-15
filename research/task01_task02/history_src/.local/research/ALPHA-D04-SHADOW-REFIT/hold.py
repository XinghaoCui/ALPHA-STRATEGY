from account import *
import duckdb
def run():
 if ready('hold'):return
 assert ready('account')
 da=data(Z,'DAILY');db=data(out,'DAILY');assert db.date.equals(da.date)
 dc=da.groupby('month').date.last()
 c=duckdb.connect(config={'threads':2,'memory_limit':'1GB','temp_directory':str(B/'work')})
 c.register('closes',dc.rename('date').reset_index())
 def extract(folder):
  return c.execute("""select i.date, i.permno, ipca_shares, end_shares, mark from read_parquet(?) i inner join closes c on c.date=i.date""",[str(path(folder,'INVENTORY'))]).df()
 l=extract(Z);r=extract(out);c.close()
 q=l.merge(r,on=['date','permno'],how='outer',validate='1:1',suffixes=('_FINAL','_S2'),indicator=True)
 for stem,dd in [('FINAL',da),('S2',db)]:
  for typ in ['ipca','end']:
   q[typ+'_usd_'+stem]=q[typ+'_shares_'+stem].fillna(0)*q['mark_'+stem].fillna(0)
   q[typ+'_weight_'+stem]=q[typ+'_usd_'+stem]/q.date.map(dd.set_index('date').net_asset)
 assert q.date.nunique()==130
 save(q,'HOLDINGS_DETAIL.parquet')
 stages=[]
 for dt,g in q.groupby('date'):
  rec=dict(close=dt)
  for typ in ['ipca','end']:
   x,y=[g[typ+'_weight_'+stem].to_numpy() for stem in ['FINAL','S2']]
   rec.update({typ+'_'+k:v for k,v in dict(L1=np.abs(x-y).sum(),flips=(x*y<0).sum(),entered=((x==0)&(y!=0)).sum(),exited=((x!=0)&(y==0)).sum(),usd_abs=(g[typ+'_usd_FINAL']-g[typ+'_usd_S2']).abs().sum(),gross_FINAL=abs(x).sum(),gross_S2=abs(y).sum()).items()})
  stages.append(rec)
 pd.DataFrame(stages).to_csv('HOLDINGS_MONTHLY.csv',index=False)
 # Verify actual funding independently against each account order. No hypothetical pre-2015 capital.
 w=csv(P/'artifacts/OWN_RISK_W5.csv',index_col=0,parse_dates=True).ipca
 book=pd.read_parquet('S2_executable.parquet')
 for stem,folder,dd,wt in [('FINAL',Z,da,'S0'),('S2',out,db,'S2')]:
  nav=dd.groupby('formation').before.first()
  book[stem+'_budget']=book.formation.map(.9*nav*w)
  book[stem+'_funded']=book[wt]*book[stem+'_budget']
  orders=data(folder,'ORDERS',['formation','permno','ref_price','ipca_target_shares','ipca_filled','close_mark'])
  orders[stem+'_observed']=orders.ref_price*orders.ipca_target_shares
  book=book.merge(orders[['formation','permno',stem+'_observed']],on=['formation','permno'],how='left',validate='1:1')
  assert book[stem+'_observed'].notna().all()
  err=(book[stem+'_funded']-book[stem+'_observed']).abs().max()
  log('actual target readback',stem,len(book),err);assert err<1e-7
 book['abs_delta']=(book.FINAL_funded-book.S2_funded).abs()
 book['flip']=book.S0*book.S2<0
 book['flip_gross']=book.abs_delta*book.flip
 book.groupby('formation').agg(final_budget=('FINAL_budget','first'),shadow_budget=('S2_budget','first'),abs_delta_usd=('abs_delta','sum'),flips=('flip','sum'),flip_usd=('flip_gross','sum')).to_csv('ACTUAL_FUNDING.csv')
 save(book,'FUNDED_TARGETS.parquet')
 mark('hold',['ACTUAL_FUNDING.csv','FUNDED_TARGETS.parquet','HOLDINGS_MONTHLY.csv','HOLDINGS_DETAIL.parquet'])
if __name__=='__main__':run()
