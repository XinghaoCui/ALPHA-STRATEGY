from common import *
from approved import d04b_events as ev
names=np.load(U/'K9_FIT.npz')['names'].tolist();fund=names[3:]
use(O/'local.py',{'compute','fields','lag','ix'},globals())
use(S/'characteristics.py',{'standardize'},globals())
def build():
 if ready('inputs'):return
 facts=ev.load(O/'D04_FACT_VINTAGES.parquet');checks=ev.check(facts)
 assert checks==read('approved/precheck.json')
 dump('events.json',checks);events=ev.build(facts)
 x=pd.read_parquet(O/'universe.parquet');b=pd.read_parquet(O/'reports.parquet')
 y=pd.read_parquet(O/'selF1.parquet');assert y.row.equals(x.row) and y.permno.equals(x.permno)
 ref=pd.read_parquet(O/'D04_FILING_LINKS.parquet').set_index('rid')
 for col in ('rid','lag'):assert (y[col].eq(0)|y[col].map(ref.F1).le(x.t)).all()
 raw0=pd.read_parquet(O/'raw6.parquet');raw1=pd.read_parquet(O/'rawF1.parquet')
 z0=pd.read_parquet(O/'z6.parquet').set_index('row');z1=pd.read_parquet(O/'zF1.parquet').set_index('row')
 assert z0[ix+['ret']].equals(z1[ix+['ret']])
 def changed(a,b):return (a-b).abs().gt(1e-12)|a.isna().ne(b.isna())
 def counts(r,s,m):return changed(r.loc[m],s.loc[m]).any(axis=1).sum()
 assert counts(raw0,pd.read_parquet(O/'rawAPPLE.parquet'),x.train)==4 and changed(raw0[x.train],pd.read_parquet(O/'rawAPPLE.parquet')[x.train]).sum().sum()==32
 rv=pd.read_parquet(O/'rawV.parquet')
 assert counts(raw0,rv,x.train)==48 and counts(raw0,rv,x.form)==20
 del rv
 # Verify pre-float32 values directly against Clean; round only at the production input boundary.
 clean=pd.read_parquet(D/'_legacy/V1/Compustat/clean/comp_funda.parquet',columns=['gvkey','datadate','at','ni']).set_index(['gvkey','datadate'])
 ops=[];receipts=[]
 for (g,date,c),hist in events.items():
  amt=float(clean.loc[(g,pd.Timestamp(date)),c])
  rows=b[b.gvkey.eq(g)&b.datadate.eq(date)]
  assert len(rows)==1 and np.float32(amt)==rows.iloc[0][c]
  rid=rows.rid.iloc[0]
  for role in (['rid','lag'] if c=='at' else ['rid']):
   for j in y.index[y[role].eq(rid)]:
    for tag in ('S2','S3'):
     t=x.at[j,'t'];v,state=ev.apply(events,tag,g,date,c,t,amt)
     hist0=[s for s in hist if s[0]<=t.date()]
     if state!='unchanged':
      assert hist0 and np.isclose(v,hist0[-1][2],equal_nan=True,rtol=0,atol=1e-9)
     if state in ('void','updated'):ops.append((tag,j,role,c,v))
     receipts.append([tag,j,t,role,g,date,c,amt,v,state])
 pd.DataFrame(receipts,columns=['path','row','decision','role','gvkey','datadate','field','D','applied','status']).to_csv('OVERLAY.csv',index=False)
 result=[];thresholds=[]
 for tag,r,z in [('S0R',raw0,z0),('S1',raw1,z1),('S2',None,None),('S3',None,None)]:
  if tag in ('S2','S3'):
   def patch(x,y,m,l):
    for k,j,role,c,v in ops:
     if k==tag:(m if role=='rid' else l).at[j,c]=np.float32(v)
   r,z=compute(x,b,y,patch)
   Path(tag).mkdir(exist_ok=True)
   save(z.rename_axis('row').reset_index(),tag+'/panel.parquet');save(r,tag+'/raw.parquet')
   assert z[ix+['ret']].equals(z0[ix+['ret']])
  if tag=='S0R':prev='S0';pr=r;pz=z
  dg=changed(r,pr);dz=changed(z[names],pz[names])
  first=x.loc[dg.any(axis=1),'t'].min()
  if pd.notna(first):
   assert r[x.t<first].equals(pr[x.t<first]) and z[z.t<first].equals(pz[pz.t<first])
  med=r.groupby(x.t).median()
  # Full candidates supply the median; only complete rows set winsor cutoffs.
  filled=r.loc[z.index].fillna(med.reindex(z.t).set_axis(z.index))
  for dt,g in filled.groupby(z.t):
   for c in fund:
    lo,hi=np.nanpercentile(g[c].to_numpy(),[1,99])
    thresholds.append((tag,dt,c,med.at[dt,c],lo,hi,len(g),x.t.eq(dt).sum()))
  for label,mask in [('train',x.train),('form',x.form),('main',x.form&x.t.ge('2015')),('pretest_2007_09',x.panel&x.t.between('2007','2009-12-31')),('candidate',x.t.isin(z.t.unique())),('outside_train',~x.panel&x.t.isin(x.t[x.train]))]:
   ii=z.index[mask.loc[z.index]]
   rec=dict(path=tag,base=prev,stage=label,rows=mask.sum(),raw_rows=dg[mask].any(axis=1).sum(),cells=dg[mask].sum().sum(),to_fill=(r[mask].isna()&pr[mask].notna()).sum().sum(),z_rows=dz.loc[ii].any(axis=1).sum(),z_cells=dz.loc[ii].sum().sum(),exit_rows=0,entry_rows=0,first_change=first)
   if tag=='S1' and label=='train':assert [rec[k] for k in ['raw_rows','cells','to_fill','z_rows']]==[83,1204,1190,104397],rec
   if label in ['train','form']:log(rec)
   result.append(rec)
  if tag=='S1':assert z.loc[x.form].equals(z0.loc[x.form])
  prev=tag;pr=r;pz=z
 pd.DataFrame(result).to_csv('INPUT_DIFF.csv',index=False)
 pd.DataFrame(thresholds,columns=['path','date','feature','median','p01','p99','standardization_n','candidate_n']).to_csv('CROSS_SECTION.csv',index=False)
 mark('inputs',['INPUT_DIFF.csv','CROSS_SECTION.csv','OVERLAY.csv','events.json','S2/panel.parquet','S3/panel.parquet','S2/raw.parquet','S3/raw.parquet'])
if __name__=='__main__':build()
