"""Rebuild launcher. Never execute a legacy program in the source tree."""
import sys,os,csv,hashlib,json,shutil,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
SOURCE=HERE/'history_src'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(args):
    files=list(csv.DictReader((HERE/'CODE_MAP.csv').open(encoding='utf8')))
    for row in files:
        f=SOURCE/row['source']
        if digest(f)!=row['portable_sha']:raise ValueError(f)
        if f.suffix=='.py':compile(f.read_bytes(),str(f),'exec')
    print('verified archived code:',len(files))
    stages={row['id']:row for row in csv.DictReader((HERE/'REGISTRY.csv').open(encoding='utf8'))}
    if not args:
        for k,v in stages.items():print(k,v['parent'],v['level'],v['steps'])
        return
    if args==['prepare']:
        dest=Path(os.environ['ALPHA_SCRATCH']).resolve()
        if dest.exists():raise FileExistsError('use a fresh scratch directory')
        shutil.copytree(SOURCE,dest)
        (dest/'.t12-rebuild').write_text(digest(HERE/'CODE_MAP.csv'))
        return
    stage=stages[args[0]]
    if stage['level']=='reference':raise SystemExit(stage['limits'])
    if stage['id'] in ['FINAL-R','S2-R']:
        subprocess.run([sys.executable,'-B','-m','t12','replay'],cwd=HERE,check=True)
        return
    root=Path(os.environ['ALPHA_SCRATCH']).resolve()
    if (root/'.t12-rebuild').read_text()!=digest(HERE/'CODE_MAP.csv'):raise ValueError('different scratch source')
    cwd=(root/stage['source']).resolve()
    cwd.relative_to(root)
    if stage['id'] in ['DATA01','D04B'] and args[1:]!=['--allow-historical-fit']:
        raise SystemExit('optional original training disabled')
    for s in stage['steps'].split('|'):
        script,*opts=s.split()
        if not (cwd/script).is_file():raise FileNotFoundError(cwd/script)
        subprocess.run([sys.executable,'-B','-X','utf8',script,*opts],cwd=cwd,check=True)

