import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from simulate import *
def batch():
 init();anchor()
 for a in [100,1,10,50,250,500]:
  for l in grid:run(tag(a,l),l,a)
 for a,l in [(25,2),(40,2.5),(20,2.5),(200,1.25),(5,2),(4,2.5),(8,1.25),(80,1.25),(125,2)]:
  run(tag(a,l),l,a)
 for a in [10,100,250]:
  for l in [1,1.5,2]:
   for h in [1,10]:run(tag(a,l,h),l,a,h)
 cases={'nofee':dict(fee=0),'linear':dict(impact=0),'wide':dict(spread=.04),'borrow3':dict(borrow=3),'slow':dict(settle=1),'thin':dict(vol=.25),'tight':dict(margin=.35),'restricted':dict(locate=.035),'hair':dict(rebate=.01),'double':dict(impact=2),'combined':dict(margin=.35,vol=.25,borrow=3,spread=.04,impact=2,settle=1),'nospread':dict(spread=0)}
 for l in grid[1:]:
  for name,kw in cases.items():run(name+f'_{l:g}',l,**kw)
 for a in [10,100]:
  d=load(tag(a,1))[0]
  for kind in ['rv','ewma','smooth','quarter','defense','cap15']:
   v=dynamic((d.nav/d.open-1).values,kind)
   run(kind+str(a),v,a);run('matched_'+kind+str(a),v.mean(),a)
   if kind=='ewma':run('lag12_'+kind+str(a),np.r_[np.ones(12),v[:-12]],a)
 for j,s in enumerate(['core','ibes','neiss','model']):
  for delta in [-.2,.2,-1]:
   w=np.ones(4);w[j]+=delta
   run(s+str(delta),1.5,mix=w)
 ref=data('attribution').pivot(index='month',columns='leg',values='excess')[['core','ibes','neiss','ipca']]
 wt=data('reference')[['core_weight','weight_ibes','weight_neissQ','weight_ipca']].values
 vol=(ref/wt).rolling(24).std().shift().values
 w=1/vol;w=w/np.nansum(w,axis=1,keepdims=True)
 ratio=np.clip(w/wt,.5,1.5);ratio[:24]=1;ratio/=np.sum(ratio*wt,axis=1,keepdims=True)
 run('budget',1.5,mix=ratio)
 t=inp('target')
 ratio=[]
 for z in t:
  w=np.abs(z[:,4:8]);u=(w*np.minimum(1,.01875*z[:,8,None]/np.maximum(1,w*1.5e8))).sum(0)/w.sum(0)
  ratio.append(u)
 ratio=np.array(ratio);ratio/=np.sum(ratio*wt,axis=1,keepdims=True)
 run('liquidity',1.5,mix=ratio)
 print('complete',len(list(P.glob('*.npz'))),datetime.datetime.now().isoformat(),flush=True)
if __name__=='__main__':
 print(os.getpid(),datetime.datetime.now().isoformat(),flush=True);batch()
