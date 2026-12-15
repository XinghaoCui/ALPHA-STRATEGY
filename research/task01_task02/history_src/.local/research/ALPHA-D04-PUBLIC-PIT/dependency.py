from local import *
import pyarrow as pa,pyarrow.parquet as pq
from impact import x,a,ref,load,ids
dep=dict(bm='ceq seq pstk txditc',gp='sale cogs at',ag='at -at',accr='ni oancf at',lev='lt at',ep='ib',roe='ib -ceq',roa='ib -at',cfo_at='oancf at',ato='sale at',pm='ib sale',capx_at='capx at',issuance='csho ajex -csho -ajex',accr_bs='act che lct dlc txp dp -act -che -lct -dlc -txp -at',rd_at='xrd at')
def build():
 b=pd.read_parquet('reports.parquet').set_index('rid')
 y,r,z=load('6')
 u=x.join(y.drop(columns=['permno','row']))
 u['target']=ref.weight
 u['score']=ref.score_new
 u['main']=u.form&u.t.ge('2015')
 invs=pd.read_parquet(inv,columns=['date','permno','ipca_shares']).rename(columns={'date':'t'})
 u=u.merge(invs,on=ix,how='left',validate='1:1')
 u['ipca_budget']=u.t.map(pd.read_csv(risk,parse_dates=['date']).set_index('date').ipca)
 u['held_close']=u.ipca_shares.fillna(0).ne(0).where(u.main&u.t.isin(invs.t)).astype('boolean')
 u['median_support']=u.t.isin(z.t)
 u['model_row']=u.row.where(u.train|u.form).astype('Int64')
 u['run_id']='DATA01_F0'
 save(u,'row_map')
 groups=[]
 for k,mask in dict(training=x.train,formation=x.form,main=u.main,held=u.held_close.eq(True).fillna(False),full_panel=x.panel,pre_fill=u.median_support,train_outside=~x.panel&x.stage.eq('TRAIN')&u.median_support,formation_outside=~x.panel&x.stage.eq('FORM')).items():
  g=a.loc[sorted(ids(y,r,mask))].copy()
  g['missing_raw']=g.raw_rows.isna()
  g['known']=g.eligible
  g['missing_p']=g.pdate.isna();g['missing_f']=g.fdate.isna()
  cols=['missing_p','missing_f','missing_both','missing_raw','known','late','late6']
  for label,col in [('fiscal_end',g.datadate.dt.year),('filing',g.filing_year),('fyear',g.fyear),('total',pd.Series(1,index=g.index))]:
   for yr,grp in g.groupby(col,dropna=False):
    groups.append(dict(stage=k,group=label,year=yr,keys=len(grp),**grp[cols].sum().to_dict()))
  print(k,len(g),g[cols].sum().to_dict(),flush=True)
  if k in ['training','formation','main','held','pre_fill']:
   tmp=u[mask].copy()
   d=tmp.direct;l=tmp.lag_direct
   for c in ['missing_both','eligible','late','missing_raw']:
    tmp[c]=(d&tmp.rid.map(g[c]).eq(True))|(l&tmp.lag.map(g[c]).eq(True))
   tmp['all_known']=d&tmp.rid.map(g.eligible).eq(True)&(~l|tmp.lag.map(g.eligible).eq(True))
   tmp['abs']=tmp.target.abs()
   tmp['known_abs']=tmp['abs']*tmp.all_known
   tmp['any_abs']=tmp['abs']*tmp.eligible
   tmp.groupby('t').agg(rows=('row','size'),current=('direct','sum'),lag=('lag_direct','sum'),known_any=('eligible','sum'),known_all=('all_known','sum'),late_keys_rows=('late','sum'),both_missing=('missing_both','sum'),raw_absent=('missing_raw','sum'),gross=('abs',lambda s:s.sum(min_count=1)),known_gross=('known_abs',lambda s:s.sum(min_count=1)),any_gross=('any_abs',lambda s:s.sum(min_count=1))).to_csv(k+'_coverage.csv')
 pd.DataFrame(groups).to_csv('key_counts.csv',index=False)
 f=x.loc[x.train|x.form,ix+['row']].merge(pd.read_parquet('delta_6_F1.parquet').drop(columns=ix),on='row')
 f=f[f.late_now|f.late_lag].join(a[['gvkey','datadate','conm','avail','filing','ACC_NUM','CIK','period','tradeF1']],on='old')
 f.to_csv('early.csv',index=False)
 # Long financial projections include masked branches and missing report placeholders.
 writer=None
 for start in range(0,len(u),100000):
  t=u.iloc[start:start+100000];base=t[['row','t','permno','stage','run_id','model_row','panel','train','form','target','held_close','median_support']].copy()
  for role,col in [('current','rid'),('prior','lag')]:
   block=base.join(t[col].rename('report_id')).join(b[key+['fyear','avail','curcd','pdate','fdate']],on='report_id')
   block['basis']='V1_clean_format_unknown';block['role']=role
   m=b.reindex(t[col])[fields].reset_index(drop=True);m.index=t.index
   for feature,fl in dep.items():
    for item in fl.split():
     if item.startswith('-')!=(role=='prior'):continue
     field=item.lstrip('-');block['feature']=feature;block['field']=field
     block['value']=m[field];block['missing']=m[field].isna()
     block['branch_active']=m.ceq.isna() if feature=='bm' and field in ('seq','pstk') else True
     block['zero_rule']=block.missing&block.branch_active&block.report_id.ne(0)&(field in ('pstk','txditc','xrd'))
     block['raw_feature']=r.loc[t.index,feature].astype('float64')
     block['feature_valid']=block.raw_feature.notna()
     block['median_filled']=~block.feature_valid&t.panel
     table=pa.Table.from_pandas(block,preserve_index=False)
     if not writer:writer=pq.ParquetWriter('dependency.tmp',table.schema,compression='zstd',compression_level=2)
     writer.write_table(table)
 writer.close()
 Path('dependency.tmp').replace('D04_DEPENDENCY.parquet')
 assert pq.ParquetFile('D04_DEPENDENCY.parquet').metadata.num_rows==len(x)*sum(len(s.split()) for s in dep.values())
if __name__=='__main__':build()
