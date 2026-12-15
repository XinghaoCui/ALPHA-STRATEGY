from local import *
def link():
 a=pd.read_parquet("links.parquet")
 b=pd.read_parquet('reports.parquet')
 i=a.rid.eq(2308)
 ident=pd.read_parquet('identity.parquet').query('rid==2308').iloc[0]
 nd=pd.read_parquet('annual_idx.parquet').query('ACC_NUM=="0001104659-05-058421"').iloc[0]
 assert ident.norm==nd.norm and ident.cusip_check and nd.CIK=='0000320193'
 for c in 'CIK ACC_NUM FORM_TYPE CoName filing period'.split():a.loc[i,c]=nd[c]
 for c in ['permno','securitynm','cusip_check']:a.loc[i,c]=ident[c]
 a.loc[i,'grade']='Apple_10K_52w_verified';a.loc[i,'eligible']=True
 a['eligible']=a.eligible.eq(True)
 a['filing_gate']=(a.filing+pd.Timedelta(days=1)).where(a.eligible)
 a['filing_year']=a.filing.where(a.eligible).dt.year.astype('Int64')
 a['late']=a.filing_gate.gt(b.avail).where(a.eligible).astype('boolean')
 a['late6']=a.filing_gate.gt(b.datadate+pd.DateOffset(months=6)+pd.Timedelta(days=1)).where(a.eligible).astype('boolean')
 a['proxy_only']=~i
 for j,n in enumerate([6,9,12],1):
  b['F'+str(j)]=pd.concat([b['gate'+str(n)],a.filing_gate],axis=1).max(axis=1)
  a['tradeF'+str(j)]=align(b['F'+str(j)])
 assert (b.F1>=b.avail).all() and (b.F2>=b.F1).all() and (b.F3>=b.F2).all()
 a=a.join(b[['fyear','avail','trade6','trade9','trade12','pdate','fdate','raw_rows','missing_both','F1','F2','F3','curcd']])
 a['pilot']=a.rid.isin(pd.read_csv('pilot.csv').rid)
 for n in ['6','9','12']:
  y=pd.read_parquet('sel'+n+'.parquet')
  a['selected_'+n]=a.rid.isin(set(y.rid)|set(y.lag))
 save(a,'D04_FILING_LINKS')
 return b
if __name__=='__main__':
 b=link()
 x=pd.read_parquet('base.parquet')
 for n in sys.argv[1:]:
  y=choose(x,b,n)
  raw,z=compute(x,b,y)
  save(y.reset_index(),'sel'+n);save(raw,'raw'+n);save(z.rename_axis('row').reset_index(),'z'+n)
  print(n,len(z),flush=True)
