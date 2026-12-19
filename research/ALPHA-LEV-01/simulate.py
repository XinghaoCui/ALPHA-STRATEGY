import sys,ctypes as ct,time,datetime,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inputs import *
DAYS='open nav cash long short recv due locked market future loan lag H Q pre margin free stock mkt hedge move interest financing rebate roll borrow retired proxyFee futuresFee fees impact traded fill sell cover blocked participation timing beta newShort buy names delist missing exceptions residual fraction forced called receipt payment unlock demand orders targetOver unsized reserve settled released leverage funded scheduled day month'.split()
TAIL='shock initialRoom minRoom days sold5 sold10 costs finalReturn finalRoom restored pending stockGross'.split()
assert len(DAYS)==64
C=B/'cache';P=B/'paths';S=B/'results'
grid=[.75,1,1.25,1.5,2,2.5,3]
def tag(a,L,h=5):return f'A{a}_L{L:g}_H{h}'
def load(k):
 with np.load(P/(k+'.npz')) as f:
  return pd.DataFrame(f['daily'],columns=DAYS),f['x'],f['cfg'],f['mix']
def init():
 global arr,lib
 C.mkdir(exist_ok=True);P.mkdir(exist_ok=True);S.mkdir(exist_ok=True)
 checks()
 dll=C/('run'+sha(B/'account.c')[:12]+'.dll')
 if not dll.exists():
  env=dict(os.environ,ZIG_GLOBAL_CACHE_DIR=str(C/'global'),ZIG_LOCAL_CACHE_DIR=str(C/'local'),TEMP=str(C),TMP=str(C))
  subprocess.run([str(Z),'cc','-std=c11','-O3','-ffp-contract=off','-shared',str(B/'account.c'),'-o',str(dll)],cwd=C,env=env,check=True)
 lib=ct.CDLL(str(dll))
 arr=[inp(n) for n in 'day market target cal starts future events'.split()]
 assert [a.shape for a in arr]==[(2725,10663,5),(2725,10663,8),(130,10663,11),(2725,8),(131,),(130,),(2786,3)]
 assert all(a.flags.c_contiguous and a.dtype==np.float64 for a in arr)
 assert (np.diff(arr[4])>=15).all() and (arr[3][1:,3]>np.arange(1,2725)).all()
def dynamic(ret,kind):
 starts=inp('starts')[:-1].astype(int);res=[];old=1
 for i,k in enumerate(starts):
  if k<63 or kind=='quarter' and i%3:res.append(old);continue
  w=ret[k-63:k]
  sd=np.std(w,ddof=1)*np.sqrt(252)
  if kind in ['ewma','smooth','quarter','defense','cap15']:
   sd=np.sqrt(np.average(w*w,weights=.94**np.arange(62,-1,-1))*252)
  x=np.clip(.06/max(sd,.001),.75,1.5 if kind=='cap15' else 2.)
  if kind=='smooth':
   x=old if abs(old-x)<.15 else .5*(x+old)
  if kind=='defense':
   v=np.cumprod(1+ret[:k])
   if v[-1]/max(v.max(),1)<.95:x*=.6
  old=x;res.append(x)
 return np.array(res)
def run(k,L=1,a=100,h=5,mix=None,margin=.15,spread=.005,fee=.001,impact=1,borrow=1,vol=1,settle=0,rebate=0,locate=1,buffer=.05):
 cfg=np.array([a*1e6,h,margin,spread,fee,impact,borrow,vol,settle,rebate,locate,buffer],float)
 lev=np.array(np.broadcast_to(L,130),float,order='C')
 mix=np.array(np.broadcast_to(1 if mix is None else mix,(130,4)),float,order='C')
 stamp=sha(B/'account.c')+sha(B/'locks.json')
 p=P/(k+'.npz')
 if p.exists():
  with np.load(p) as old:
   assert str(old['stamp'])==stamp and all(np.array_equal(old[n],v) for n,v in zip(['cfg','lev','mix'],[cfg,lev,mix]))
  return load(k)[0]
 out=np.zeros((2724,64));x=np.zeros((130,63))
 t=time.time()
 ptr=lambda a:ct.c_void_p(a.ctypes.data)
 ret=lib.run((ct.c_void_p*7)(*[ptr(a) for a in arr]),*[ptr(v) for v in (cfg,lev,mix,out,x)])
 assert not ret,(k,ret)
 d=pd.DataFrame(out,columns=DAYS)
 assert np.isfinite(out).all() and np.isfinite(x).all() and abs(d.residual/d.open).max()<1e-10 and d.participation.max()<.10000001
 assert np.allclose(d.nav,d.cash+d.long-d.short+d.market+d.recv-d.due,rtol=1e-11)
 assert ((d.fill-d.demand).groupby(d.month).sum()<1e-4).all()
 with p.with_suffix('.part').open('wb') as f:np.savez_compressed(f,daily=out,x=x,cfg=cfg,lev=lev,mix=mix,stamp=stamp)
 p.with_suffix('.part').replace(p)
 print(k,round(time.time()-t,2),round(d.nav.iloc[-1]/cfg[0],5),round(d.fill.sum()/d.demand.sum(),4),int(d.forced.sum()),flush=True)
 return d
def anchor():
 results=[]
 for h in [5,1]:
  d=run('anchor'+str(h),h=h,fee=0,settle=-1,buffer=0)
  z=data('experiment').query('pool==0 and h==@h').reset_index(drop=True)
  g=d.groupby('month')
  for name,q in dict(end=g.nav.last(),impact=g.impact.sum(),borrow=g.borrow.sum(),demand=g.demand.sum(),miss=g.demand.sum()-g['fill'].sum(),charges=g[['fees','impact','proxyFee','futuresFee']].sum().sum(axis=1)).items():
   err=abs(z[name].values-q.values)
   results.append(dict(h=h,field=name,maxUSD=err.max(),first=err[0],n=(err>.01).sum()))
 print(pd.DataFrame(results),flush=True)
 pd.DataFrame(results).to_csv(S/'anchor.csv',index=False)
 assert max(t['maxUSD'] for t in results)<.01
if __name__=='__main__':
 print(os.getpid(),datetime.datetime.now().isoformat(),flush=True)
 init();anchor()

