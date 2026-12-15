"""After all computations, package provenance without touching research sources."""
from pathlib import Path
import os,json,csv,subprocess,datetime,sys,platform,importlib.metadata as meta
from verify import root as R,digest
P=Path(os.environ['STRATEGY']);D=Path(os.environ['ALPHADATA']);V=D/'_legacy/V1'
W=R.parents[1]; A=P/'results/ibes6_baseline_20261209'
def dump(p,obj):
    with (R/p).open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,ensure_ascii=False)
def table(p,rows):
    with (R/p).open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def git(*args):
    return subprocess.check_output(['git','--no-optional-locks','-C',str(P),*args]).decode().strip()
def item(root,p,category):
    return dict(name=p.relative_to(root).as_posix(),**{'class':category},bytes=p.stat().st_size,sha256=digest(p),mtime_utc=datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone.utc).isoformat())
def sources():
    commit=git('rev-parse','HEAD');status=git('status','--porcelain')
    assert commit=='dc9a953264c4d8a040f68a83e64942ba6bca0066' and not status
    dump('source_state.json',dict(commit=commit,tree=git('rev-parse','HEAD^{tree}'),status=status,requested='0eca2216a209fb51b7858fb8d629dfd0e2d71478',changes_to_source=False,git_diff_bytes=len(git('diff','HEAD')),collected=datetime.datetime.now().astimezone().isoformat()))
    dump('runtime.json',dict(python=sys.version,platform=platform.platform(),libraries=sorted({d.metadata['Name']+'=='+d.version for d in meta.distributions() if d.metadata['Name']}),cli='-B',compiler='TDM-GCC 10.3.0 x64 -std=c++17 -O3 -shared -static',seed=None,threads=1,baseline_python='3.12.14 pandas 3.0.1, see runtime_baseline.json'))
    hist=json.loads((R/'sources.json').read_text())
    inputs=[]
    for p in [V/'CRSP/crsp_clean_daily.parquet',V/'CRSP/ff_factors_daily.parquet',D/'IBES/ibes_eps.parquet',D/'Raw/compustat/ff_fivefactors.parquet',V/'Compustat/link.parquet',*list((V/'Compustat/clean').glob('comp_fund?.parquet'))]:
        r=item(D,p,'database_identity' if p.name in ('link.parquet','comp_funda.parquet','comp_fundq.parquet') else 'database')
        assert r['sha256']==hist[p.name];inputs.append(r)
    for p in [W/'AGENTS.md',W/'ALPHA_Codex_Runbook_CN_v2.md',W/'MASTER_DATASET_POLICY_CN.md',W/'DATABASE_SCOPE_V3_CN.md',W/'WORKBENCH_HOME_CN.html',W/'Open-Workbench.ps1']:
        inputs.append(item(W,p,'workbench'))
    for name in ['V10_Capacity_Kit.zip','V10_Capacity_Codex_CN.md']:
        folder=Path(os.environ['USERPROFILE'])/'Downloads'
        inputs.append(item(folder,folder/name,'attachments'))
    code=set(P.glob('*.py'))
    for folder in ['fiveleg_improvement_20261201','sharpe_offensive_20261202','market_outperformance_20261127','core_window_20261203','ibes6_baseline_20261209']:
        code.update((P/'results'/folder).glob('*.py'))
    for p in sorted(code):inputs.append(item(P,p,'strategy_code_inventory'))
    res=[P/'results/ipca_full_ols_holdings_20100101.csv',P/'results/sharpe_offensive_20261202/ff6_config.json',P/'AGENTS.md',P/'AGENT.md']
    res+=list((P/'results/fiveleg_improvement_20261201').glob('p03_config*.json'))
    res+=list(A.glob('*.csv'))+[A/'adoption_manifest.json']
    res+=[P/'results/window_layer_20261204'/('window_layer_'+k+'.csv') for k in ['core_risk','leg_returns','signal_weights','outer_weights']]
    res+=[P/'results/new_data_alpha_20261208'/k for k in ['ibes_mechanism_monthly.csv','h7_target_counts.csv']]
    for p in res:inputs.append(item(P,p,'strategy_reference'))
    assert next(r['sha256'] for r in inputs if r['name'].endswith('ipca_full_ols_holdings_20100101.csv'))==hist['ipca_full_ols_holdings_20100101.csv']
    table('INPUTS.csv',inputs)
    print(commit,len(inputs))
def seal():
    for name in ['REUSE.json','README_CN.md','BRIEF_CN.md','protocol.md','INPUTS.csv','runtime_baseline.json','runtime.json']:
        assert (R/name).is_file(),name
    assert not (R/'OUTPUTS.csv').exists() and not (R/'SEAL.sha256').exists()
    private={'private','private2','d01','d02','mpl'}
    out=[]
    for p in sorted(R.rglob('*')):
        if not p.is_file():continue
        path=p.relative_to(R)
        kind='private' if path.parts[0] in private or p.name.startswith(('events_','private_','top10','bottlenecks')) or p.suffix in ['.npy','.parquet','.pkl','.npz'] else 'code' if p.suffix in ['.cpp','.py','.dll','.ps1'] else 'report' if p.suffix=='.md' else 'evidence'
        out.append(item(R,p,kind))
    table('OUTPUTS.csv',out)
    with (R/'SEAL.sha256').open('x',encoding='ascii') as f:
        for p in ['OUTPUTS.csv','INPUTS.csv','REUSE.json','README_CN.md','BRIEF_CN.md','protocol.md']:
            print(digest(R/p),p,sep='  ',file=f)
    print(len(out),sum(r['bytes'] for r in out))
if __name__=='__main__':
    if sys.argv[1]=='inputs':sources()
    elif sys.argv[1]=='seal':seal()
