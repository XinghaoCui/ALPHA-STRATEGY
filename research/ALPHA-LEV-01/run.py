from pathlib import Path
import subprocess,sys,os,datetime
B=Path(__file__).resolve().parent
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
print('PID',os.getpid(),datetime.datetime.now(),flush=True)
for script in ['batch','extension','evaluate','audit','crosscheck']:
 print('start',script,datetime.datetime.now(),flush=True)
 subprocess.run([sys.executable,'-I','-B','-X','utf8',str(B/(script+'.py'))],check=True)
print('VERIFIED',datetime.datetime.now())

