from pathlib import Path
import hashlib,json,subprocess,sys,os
root=Path.cwd()
assert root==Path(r"C:\Users\Han\Projects\ALPHA-STRATEGY")
archive=Path(sys.argv[1]).resolve()
data=Path(r"E:\Alpha lab data\Data\Data")
def files(base):
    return [p for p in base.rglob('*') if p.is_file() and not p.is_symlink() and archive not in p.parents]
if 'after' in sys.argv:
    old=json.loads((archive/'05_frozen_hash_registry.json').read_text(encoding='utf-8'))
    paths=[Path(k) for k in old['files']]
else:
    prefixes=('independent_ipca_alpha','ipca_l18_phase3','portfolio_ipca_alpha','portfolio_alpha_phase7','ipca_portfolio_evaluation')
    paths=files(root/'research')+files(root/'research_data'/'ipca_alpha')
    for p in (root/'results').iterdir():
        if p.is_dir() and p.name.startswith(prefixes+('fiveleg_improvement',)):
            paths+=files(p)
    paths+=list(root.glob('*.py'))+[root/x for x in ('AGENT.md','AGENTS.md','MARKET_OUTPERFORMANCE.md')]
    for name in ('CRSP','Compustat','Supplement_data_IPCA','L36_supplement','OpenAssetPricing'):
        paths+=files(data/name)
    paths+=list(data.glob('CRSP_Daily_Manual*'))
    paths=sorted(set(paths))
def fingerprint(p):
    try:
        with p.open('rb') as f:
            return dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(f,'sha256').hexdigest())
    except OSError as e:
        return dict(error=str(e))
g=subprocess.run(['git','status','--short','--branch'],capture_output=True,text=True)
reg=dict(root=str(root),data_root=str(data),git_status=g.stdout or g.stderr.strip(),git_returncode=g.returncode,files={str(p):fingerprint(p) for p in paths})
if 'after' not in sys.argv:
    (archive/'05_frozen_hash_registry.json').write_text(json.dumps(reg,ensure_ascii=False,indent=2),encoding='utf-8')
else:
    changes=[p for p,item in old['files'].items() if item!=reg['files'][p]]
    errors=[p for p,item in reg['files'].items() if 'error' in item]
    report=dict(status='FAIL' if changes or errors or old['git_status']!=reg['git_status'] else 'PASS',compared=len(paths),changed=changes,read_errors=errors,git_before=old['git_status'],git_after=reg['git_status'],after=reg['files'])
    (archive/'33_HASH_VALIDATION.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(len(paths),sum(x.get('bytes',0) for x in reg['files'].values()),flush=True)

