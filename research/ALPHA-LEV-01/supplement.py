from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from simulate import *
read=lambda n:pd.read_csv(S/(n+'.csv'))
def save(x,n):pd.DataFrame(x).to_csv(S/(n+'.csv'),index=False,float_format='%.14g')
t=read('metrics').set_index('key');r=read('returns')
def analysis():
 days=inp('cal')[1:,6].astype(int);sel=[];rs=[]
 for k in t.index[2:]:
  if k.startswith('P5_A') or k.startswith('A') or k in ('ewma100','matched_ewma100','smooth100','budget','liquidity'):
   d,x,c,mix=load(k);g=t.loc[k]
   a=d[d.day==1];v=a.nav-.05*(a.long+a.market+a.future)-.15*a.short
   roomH=v-.95*a.market-a.recv-.35*(.95*a.long+1.15*a.short+a.locked)-.095*abs(a.future)
   room=np.minimum(roomH,roomH+a.due-a.locked-a.lag)
   n=int((room<0).sum())
   assert n==int((x[:,52]<0).sum())
   h=g.screen and g.exit5>=.99 and g.preGap==0 and g.breachUSD<.001 and n==0
   sel.append(dict(key=k,A=g.A,lev=g.lev,h=g.h,cagr=g.cagr,fill=g.fill,worst=g.minFill,normal=g.screen,exit5=g.exit5,capMonths=int((a.targetOver>.001).sum()),shockCalls=n,noRecallTest=h,recallMiss=g.recall,strict=g.strict))
   if k in [tag(100,j) for j in grid]+['P5_'+tag(50,1.25),'P5_'+tag(50,1),'ewma100','matched_ewma100','P5_'+tag(100,1.5)]:
    daysMax=np.minimum(d.H,d.Q)/d.nav
    i=daysMax.idxmin()
    for dd in [i,0,days.tolist().index(20201109)]:
     row=d.iloc[dd].to_dict();row.update(key=k,date=days[dd],reason='minRoom' if dd==i else 'open' if dd==0 else 'reversal')
     rs.append(row)
 save(sel,'gates');save(rs,'balance')
 u=[]
 for k in [tag(100,j) for j in grid]+['P5_'+tag(100,j) for j in grid]+['ewma100','matched_ewma100']:
  d=load(k)[0];v=d.nav/d.open-1
  for y in np.unique(days//10000):
   annual=v[days//10000==y]
   u.append(dict(key=k,year=y,net=(1+annual).prod()-1,vol=annual.std()*np.sqrt(252),worst=annual.min(),riskOff=(annual<-.01).sum()))
 save(u,'years')
 zz=[]
 for a,b in [(tag(100,1.5),tag(100,1)),('ewma100','matched_ewma100'),('P5_'+tag(50,1.25),'P5_'+tag(50,1))]:
  for h in [3,6,12]:
   rng=np.random.default_rng(1219)
   idx=((rng.integers(130,size=(4000,int(np.ceil(130/h)),1))+np.arange(h))%130).reshape(4000,-1)[:,:130]
   growth=lambda x:np.expm1(np.log1p(x).mean(-1)*12)
   dx=growth(r[a].values[idx])-growth(r[b].values[idx])
   low,high=np.quantile(dx,[.025,.975])
   zz.append(dict(key=a,base=b,h=h,low=low,high=high,mean=dx.mean()))
 save(zz,'block_length')
 d=read('sleeve_months')
 vv=d[['core','ibes','neiss','model']]
 cor=[]
 for k,sub in [('full',vv),('bottom20',vv[d.active<d.active.quantile(.2)]),('2020',vv[d.month.str.startswith('2020')])]:
  for i,j in itertools.combinations(vv.columns,2):cor.append(dict(sample=k,n=len(sub),a=i,b=j,corr=sub[i].corr(sub[j]),jointLoss=((sub[i]<0)&(sub[j]<0)).mean()))
 save(cor,'correlation')
 # Weekly lead/lag not assumed. Attribution placebo is independent of resimulated matched run.
 ret=(r[tag(100,1)]-r.rf).values;out=[]
 for kind in ['ewma100','rv100','smooth100','quarter100','cap15100']:
  d=load(kind)[0]
  L=d[d.day==1].leverage.values
  v=[12*np.mean((np.roll(L,i)-L.mean())*ret) for i in range(130)]
  out.append(dict(key=kind,mean=L.mean(),min=L.min(),max=L.max(),cap=(L==L.max()).sum(),turn=abs(np.diff(L)).mean(),timing=v[0],rank=(np.array(v)<=v[0]).mean(),q05=np.quantile(v,.05),q95=np.quantile(v,.95)))
 save(out,'placebo')
 if (B/'previous_dust').is_dir():
  diff=[]
  for path in P.glob('*.npz'):
   with np.load(path) as f,np.load(B/'previous_dust'/path.name) as old:
    dc=old['x'][:,1:3]-f['x'][:,1:3]
    assert np.array_equal(f['daily'],old['daily']) and np.array_equal(old['x'][:,3:],f['x'][:,3:]) and np.array_equal(old['x'][:,0],f['x'][:,0])
    diff.append(dict(key=path.stem,changed=(abs(dc).max(1)>.0001).sum()))
  save(diff,'recall_revision')
 print(pd.DataFrame(sel).query('noRecallTest==True').to_string(index=False));print(pd.DataFrame(out).to_string(index=False))
if __name__=='__main__':analysis()

