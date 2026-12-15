"""Offline D04 verification and independent checkpointed reconstruction."""
from local import *
import subprocess,shutil
M=json.load(open('D04_MANIFEST.json',encoding='utf8'))
def verify():
 assert locks()['inputs']==M['inputs']
 s=M['sources']['security'];assert sha(s['path'])==s['sha256']
 for k,v in {**M['code'],**M['files']}.items():
  if sha(k)!=v:raise ValueError('hash mismatch: '+k)
 print('Verified',len(M['inputs'])+1,'inputs,',len(M['files']),'artifacts,',len(M['code']),'scripts.')
def build():
 verify()
 digest=sha('D04_MANIFEST.json')
 dest=H/'replays'/digest[:16]
 dest.mkdir(exist_ok=True,parents=True)
 for src in list(M['code'])+['nd.part','access.jsonl','pilot.csv','before.json','D04_REPORT_CN.md','SOURCES_CN.md','REPRODUCE_CN.md']+[p for p in M['files'] if p.startswith('cache/')]:
  dst=dest/src;dst.parent.mkdir(exist_ok=True,parents=True)
  if dst.exists():assert sha(dst)==sha(src)
  else:shutil.copyfile(src,dst)
 steps=['events','local prep 6','freeze','index','local 9','local 12','timing F1','timing F2','timing F3','impact 6_F1 F1_F2 F1_F3 6_9 6_12','dependency','facts','version V APPLE ROUND','impact 6_V 6_APPLE 6_ROUND','audit_d04','aggregate','detail','finalize']
 for j,step in enumerate(steps):
  script,*args=step.split()
  flag=dest/('step_%02d.done'%j)
  if flag.exists() and flag.read_text()==digest:continue
  subprocess.run([sys.executable,'-B','-X','utf8',script+'.py',*args],cwd=dest,check=True)
  flag.write_text(digest)
 pd.testing.assert_frame_equal(pd.read_csv('D04_IMPACT.csv'),pd.read_csv(dest/'D04_IMPACT.csv'),rtol=0,atol=1e-12)
 print('Reproduced',dest)
if __name__=='__main__':
 if sys.argv[1:]==['--build']:build()
 elif sys.argv[1:]==['--verify']:verify()
 else:raise SystemExit('specify --verify or --build')
