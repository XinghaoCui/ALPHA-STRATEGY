import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import simulate as s
from simulate import *
if __name__=='__main__':
 print(os.getpid(),datetime.datetime.now().isoformat(),flush=True)
 init()
 for a in [.1,1,2,5]:
  for l in [1,1.25,1.5,2]:
   for h in [5,10]:run(tag(a,l,h),l,a,h)
 for l in grid:
  run('gross_'+f'{l:g}',l,fee=0,impact=0,borrow=0,spread=0)
  run('credit_'+f'{l:g}',l,settle=-1)
  run('equal_'+f'{l:g}',l,h=3)
 file=A.parent/'pool/pool_100000000_187500000/weight.npy'
 assert sha(file)=='e9ccac088dbd837b4115701f05a7fc0d77ac1b63aba51ad9615ec032c53f4dce'
 w=np.load(file,allow_pickle=False)
 target=inp('target').copy()
 for side in [-1,1]:
  dev=np.maximum(0,side*w)-np.maximum(0,side*target[:,:,0]*.9)
  assert abs(dev.sum(1)).max()<1e-10 and abs((dev*target[:,:,1]).sum(1)).max()<1e-10
 assert (abs(w)-.01875*target[:,:,8]/2.5e8).max()<1e-11
 target[:,:,4]=w;target[:,:,5:8]=0;s.arr[2]=target
 d=run('P5_anchor',fee=0,settle=-1,buffer=0)
 err=np.max(abs(d.nav.values-data('daily').nav.values))
 print('P5 gap',err,flush=True);assert err<.01
 for a in [1,10,50,100,250]:
  for l in grid:
   run('P5_'+tag(a,l),l,a)
 print('complete',len(list(P.glob('*.npz'))),flush=True)

