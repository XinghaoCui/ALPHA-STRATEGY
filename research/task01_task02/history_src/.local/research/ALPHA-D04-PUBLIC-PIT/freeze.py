from local import *
x=pd.read_parquet('base.parquet')
y=pd.read_parquet('sel6.parquet')
b=pd.read_parquet('reports.parquet').set_index('rid')
z=pd.read_parquet('z6.parquet')
x['panel']=x.row.isin(z.row)
x['train']=x.stage.eq('TRAIN')&x.panel&x.ret.notna()
x['form']=x.stage.eq('FORM')&x.panel
r=pd.read_parquet('raw6.parquet')
x['direct']=r.notna().any(axis=1)
x['lag_direct']=r[['ag','roe','roa','issuance','accr_bs']].notna().any(axis=1)
def ids(mask):return (set(y.rid[mask&x.direct])|set(y.lag[mask&x.lag_direct]))-{0}
f=ids(x.train)
assert (x.train.sum(),len(f),b.loc[list(f)].missing_both.sum())==(183127,14702,14689)
print(len(f),b.loc[list(f)].missing_both.sum())
scope=ids(x.train|x.form)
q=b.loc[sorted(scope),key+['conm','fyear','curcd','cusip']].reset_index()
q['basis']='V1-clean|'+q.curcd.fillna('UNK')+'|format-unknown'
q['hash']=('D04-v1|'+q.gvkey+'|'+q.datadate.dt.strftime('%Y-%m-%d')+'|'+q.basis).map(lambda s:hashlib.sha256(s.encode()).hexdigest())
sel=[];used=set()
for lo,hi,n in [(1999,2006,24),(2007,2011,8),(2012,2025,8)]:
 g=q[q.datadate.dt.year.between(lo,hi)&~q.gvkey.isin(used)].sort_values('hash').drop_duplicates('gvkey').head(n)
 g['stratum']=str(lo)+'-'+str(hi)
 sel.append(g);used.update(g.gvkey)
o=pd.concat(sel)
s=o.to_csv(index=False,lineterminator='\n').encode()
p=Path('pilot.csv')
if p.exists():assert p.read_bytes()==s
else:p.write_bytes(s)
print(sha(p),len(scope));print(o[['gvkey','conm','datadate']].to_string(index=False))
print(b.loc[b.conm.str.startswith('APPLE ',na=False)&b.datadate.between('2005-09-01','2005-09-30'),key+['conm','ni','at','sale','oancf']])
save(x,'universe')
