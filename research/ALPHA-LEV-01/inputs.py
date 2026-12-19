from pathlib import Path
import json,hashlib,os,sys,subprocess
import numpy as np,pandas as pd
assert __debug__
B=Path(__file__).resolve().parent
R=Path(os.environ.get('LEV_RESEARCH',B.parent)).resolve()
T=R/'Task03'
A=T/'TASK03-M34-OC-20261217/input'
U=R/'ALPHA-FINAL-01/SYNTH01/Delivery'
K=R/'R1_ALL_8ea0bd0/repo/output/k6_repair_20261216'
Z=T/'Task03_M34_OC/tool/ziglang/zig.exe'
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inp(k):return np.load(A/(k+'.npy'),mmap_mode='r',allow_pickle=False)
def data(k):return pd.read_csv(U/'Data'/(k+'.csv'))
def checks():
 manifest={n:h for h,n in (s.split('  ',1) for s in (U/'SHA256SUMS').read_text('utf8').splitlines())}
 files={U/k:manifest[k] for k in ['Pricing/results/factors.csv','Pricing/results/headline.csv','Code/engine/inputs.json','Code/targets.py','Code/engine/execution.c']+['Data/'+n+'.csv' for n in 'accounts reference attribution share_pressure experiment daily execution target_clock source_map'.split()]}
 files.update({A/n:h for n,h in json.loads((U/'Code/engine/inputs.json').read_bytes()).items()})
 files[Z]='2e44af5bbf7a72ef8cbdae370284687c95d65a19affa469d2ad0364d905b8e84'
 files[K/'orders.npz']='34bb06d00cd5fa1b346250f0596a9f44e0d675115423a5437153113ed9367398'
 files[K/'axes.npz']='9c51b4dc2e0227bd8428990663685bb5cf5e89e09c4595abee9cd479599a9f47'
 for p,h in files.items():assert sha(p)==h,p
 out={p.relative_to(R).as_posix():h for p,h in files.items()}
 if (B/'locks.json').exists():assert out==json.loads((B/'locks.json').read_bytes())
 else:(B/'locks.json').write_text(json.dumps(out,indent=1),'utf8')
 return out
if __name__=='__main__':
 print('source locks',len(checks()))
 subprocess.run([sys.executable,'-I','-B','-X','utf8',str(U/'Code/targets.py'),str(R),str(B/'clock.csv')],check=True)
 for k in 'market day target cal events starts id future'.split():
  a=inp(k);print(k,a.shape,a.dtype,a.flags.c_contiguous)
 t=inp('target')
 print(np.isfinite(t).all((0,1)),np.unique(t[:,:,3])[:10],np.nanmin(t[:,:,3]),np.nanmax(t[:,:,3]))
 print(data('experiment').groupby(['pool','h']).end.last())
 print('sample',inp('day')[1,:3],inp('market')[1,:3])
 print('future sign',inp('future').min(),inp('future').max())
 print('sum',data('attribution').groupby('month').excess.sum().values[:3],(data('reference').v0-data('reference').rf).values[:3])
