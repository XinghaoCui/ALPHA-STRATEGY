from local import *
from events import nextday
f=pd.read_parquet("D04_FACT_VINTAGES.parquet")
x=pd.read_parquet("universe.parquet")
b=pd.read_parquet("reports.parquet")
y=pd.read_parquet("sel6.parquet")
def decisions():
 rows=[]
 for (rid,fld),g in f.sort_values('filing').groupby(['rid','field']):
  q=g.iloc[0];a=g[g.event=='A'];c=g[g.event=='C']
  mask=(y.rid.eq(rid)|(y.lag.eq(rid)&(fld=='at')))
  for i in x.index[mask]:
   t=x.at[i,'t'];h=g[g.available.le(t)]
   state='unseen' if h.empty else h.iloc[-1].event
   B=h.iloc[-1].usd_m if len(h) else np.nan
   rows.append(dict(row=i,t=t,permno=x.at[i,'permno'],stage=x.at[i,'stage'],train=x.at[i,'train'],form=x.at[i,'form'],company=q.company,rid=rid,role='current' if y.at[i,'rid']==rid else 'prior',field=fld,group=q['sample'],pilot_row=q.pilot_row,A=a.iloc[0].usd_m if len(a) else np.nan,B=B,C=c.iloc[0].usd_m if len(c) else np.nan,D=q.D,delta=q.D-B,status=state,available=h.iloc[-1].available if len(h) else None,accession=h.iloc[-1].accession if len(h) else None,half_round=h.iloc[-1].half_ulp_m if len(h) else None))
 v=pd.DataFrame(rows)
 v['outside_print']=v.delta.abs().gt(v.half_round)&v.B.notna()
 assert (v.available.isna()|v.available.le(v.t)).all()
 v.to_csv('decision_versions.csv',index=False)
 print(v.groupby(['company','field']).agg(n=('t','size'),outside=('outside_print','sum'),void=('status',lambda g:g.eq('void').sum())).query('outside>0 or void>0'),flush=True)
 return v
def replace(v,n):
 # Masked invalid values enter original monthly median only after retaining evidence state.
 if n=='V':w=v[(v.group=='pilot')&v.pilot_row.isin([4,17,21,27,37])&v.outside_print]
 if n=='APPLE':w=v[v.group.eq('positive')&(v.outside_print|v.status.eq('void'))]
 if n=='ROUND':w=v[v.pilot_row.isin([2,26])&v.outside_print]
 def patch(x,y,m,l):
  for r in w.itertuples():
   tab=m if r.role=='current' else l
   tab.at[r.row,r.field]=np.float32(r.B)
 raw,z=compute(x,b,y,patch)
 save(raw,'raw'+n);save(z.rename_axis('row').reset_index(),'z'+n);save(y,'sel'+n)
if __name__=='__main__':
 v=decisions()
 for n in sys.argv[1:]:replace(v,n)
