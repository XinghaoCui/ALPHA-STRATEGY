"""Verify the local immutable evidence set. Reads only, no research imports."""
from pathlib import Path
import csv,hashlib,sys
root=Path(__file__).resolve().parent
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(full=False):
    assert {i.split('  ',1)[1] for i in (root/'SEAL.sha256').read_text().splitlines()}=={'OUTPUTS.csv','INPUTS.csv','REUSE.json','README_CN.md','BRIEF_CN.md','protocol.md'}
    for item in (root/'SEAL.sha256').read_text().splitlines():
        h,name=item.split('  ',1)
        if digest(root/name)!=h:raise RuntimeError(name)
    n=0;listed=set()
    with (root/'OUTPUTS.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            p=root/r['name']
            assert p.is_relative_to(root) and '..' not in p.parts and r['name'] not in listed
            listed.add(r['name'])
            if not p.is_file() or p.stat().st_size!=int(r['bytes']):raise RuntimeError(r['name'])
            if full or r['class']!='private':
                if digest(p)!=r['sha256']:raise RuntimeError(r['name'])
                n+=1
    assert n and listed=={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}-{'OUTPUTS.csv','SEAL.sha256'}
    with (root/'g01/summary.csv').open() as f:
        r=next(r for r in csv.DictReader(f) if r['run']=='6')
        assert abs(float(r['fill'])-.6412092885379364)<1e-10 and r['pass_all']=='False'
    print('PASS',n,'hashes; V10 100M completion',r['fill'],'eligible',r['pass_all'])
if __name__=='__main__':verify('--full' in sys.argv)
