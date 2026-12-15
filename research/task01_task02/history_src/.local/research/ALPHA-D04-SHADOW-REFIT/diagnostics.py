from common import *
from refit import panel,names
def main():
 if ready('diagnostics'):return
 x=pd.read_parquet(O/'universe.parquet')
 cross=csv('CROSS_SECTION.csv').set_index(['path','date','feature'])
 rows=[]
 def raw(t):
  return pd.read_parquet(O/('raw6.parquet' if t=='S0R' else 'rawF1.parquet') if t in ('S0R','S1') else t+'/raw.parquet')
 def z(t):
  return pd.read_parquet(O/('z6.parquet' if t=='S0R' else 'zF1.parquet') if t in ('S0R','S1') else t+'/panel.parquet').set_index('row')
 for a,b in [('S0R','S1'),('S1','S2'),('S0R','S2'),('S2','S3')]:
  l,r=raw(a),raw(b)
  u,v=z(a),z(b)
  delta=(l-r).abs().gt(1e-12)|l.isna().ne(r.isna())
  sd=(u[names]-v[names]).abs().gt(1e-12)
  stats=(cross.loc[a]-cross.loc[b]).abs()
  assert stats[['candidate_n','standardization_n']].max().max()==0
  for g,mask in [('train',x.train),('validation',x.panel&x.t.ge('2007')&x.t.lt('2010')&x.realized.le('2010-01-29')),('formation',x.form),('main',x.form&x.t.ge('2015'))]:
   ix=x.index[mask];dates=x.t[mask].unique()
   s=stats[stats.index.get_level_values('date').isin(pd.DatetimeIndex(dates).strftime('%Y-%m-%d'))]
   assert len(s)==len(dates)*15
   q=delta.loc[ix].any(axis=1);p=sd.loc[ix].any(axis=1)
   rows.append(dict(base=a,path=b,stage=g,rows=len(ix),months=len(dates),direct_rows=q.sum(),direct_cells=delta.loc[ix].sum().sum(),raw_first=x.t.loc[ix][q].min(),z_rows=p.sum(),z_first=x.t.loc[ix][p].min(),z_cells=sd.loc[ix].sum().sum(),cross_only=(p&~q).sum(),month_features=len(s),median_changed=s['median'].gt(1e-12).sum(),low_changed=s.p01.gt(1e-12).sum(),high_changed=s.p99.gt(1e-12).sum()))
 pd.DataFrame(rows).to_csv('STAGE_CHECK.csv',index=False)
 mark('diagnostics',['STAGE_CHECK.csv'])
if __name__=='__main__':main()
