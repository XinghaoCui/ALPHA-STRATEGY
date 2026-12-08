"""Authorized Phase 3 only, with all inputs and outputs bound to ALPHA-STRATEGY."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

import ipca
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from config import ROOT, PATHS
from estimate_panel_ipca import estimate, preflight, synthetic
from l18_core import NAMES, identify

PROJECT = Path(r'C:\Users\Han\Projects\ALPHA-STRATEGY').resolve()
RESULTS = PROJECT/'results/independent_ipca_alpha'
HISTORICAL = PROJECT/'results/ipca_l18_phase3_conditional_20261204/run_001'
HELPER = PROJECT/'research/ipca_l18_conditional'


def audit_inputs(panels):
    ff = pd.read_parquet(PATHS['ff'],columns=['date','rf']).set_index('date').sort_index()
    details = {}
    for variant, info in panels.items():
        df = pd.read_parquet(info['path'])
        assert df.formation_date.nunique() == 292 and df.columns.intersection(NAMES).size == 19
        assert np.isfinite(df[NAMES].to_numpy(float)).all() and df.constant.eq(1).all()
        assert (df.formation_date < df.execution_date).all() and (df.execution_date < df.realization_date).all()
        times = df[['formation_date','execution_date','realization_date','matched_rf_return']].drop_duplicates()
        assert len(times) == 292
        for row in times.itertuples():
            window = ff[(ff.index > row.execution_date)&(ff.index <= row.realization_date)]
            assert 15 <= len(window) <= 25 and window.index[-1] == row.realization_date
            assert np.isclose((1+window.rf).prod()-1,row.matched_rf_return,atol=1e-12,rtol=0)
        good = df.loc[df.label_available]
        np.testing.assert_allclose(good.raw_stock_return-good.matched_rf_return,good.excess_return,atol=1e-12,rtol=0)
        assert df.loc[~df.label_available,'excess_return'].isna().all()
        details[variant] = dict(formation=len(df),labeled=len(good),months=292,
                                rf_window='(execution, realization]',max_abs_excess_decimal=float(good.excess_return.abs().max()))
    return details


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if Path.cwd().resolve()!=PROJECT or ROOT.resolve()!=PROJECT:
        raise SystemExit('Wrong project')
    if Path(sys.prefix).resolve()!=PROJECT/'.venv_ipca' or not Path(ipca.__file__).resolve().is_relative_to(PROJECT/'.venv_ipca'):
        raise SystemExit('Wrong IPCA runtime')
    out=args.output.resolve()
    if out.parent!=RESULTS or not out.name.startswith('phase3_replication_'):
        raise SystemExit('Output must be a new replication directory under this project')
    sys.path.append(str(HELPER))
    # Reuse only the migrated read-only input verifier. Its historical result directory is unused here.
    from run_phase3 import verify, EVIDENCE, digest, write_json, AUTHORIZED
    panels, frozen=verify()
    for variant,item in panels.items():
        assert Path(item['path']).resolve()==EVIDENCE/f'M1_candidate_{variant}.parquet'
        assert item['sha256']==AUTHORIZED[variant]
    inputs=audit_inputs(panels)
    rng=np.random.default_rng(20261204)
    g,f=rng.normal(size=(19,6)),rng.normal(size=(5,292))
    new, factors, prediction_error=identify(g,f,5)
    np.testing.assert_allclose(new[:,:5]@factors+new[:,5,None],g[:,:5]@f+g[:,5,None],atol=1e-12,rtol=0)
    np.testing.assert_allclose(new[:,:5].T@new[:,5],0,atol=1e-12)
    synth=synthetic()
    gate=EVIDENCE/'final_quality_gate_summary.json'
    paths=[gate,EVIDENCE/'candidate_panel_manifest.json',EVIDENCE/'candidate_B_label_changes.csv',
           EVIDENCE/'phase3_execution_config.json',EVIDENCE/'reproducibility_manifest.json',PATHS['ff'],
           Path(__file__),Path(ipca.__file__).with_name('ipca.py'),
           *[PROJECT/'research/ipca_alpha'/p for p in ['config.py','l18_core.py','estimate_panel_ipca.py']],
           HELPER/'run_phase3.py',HELPER/'verify_results.py']
    fingerprints={str(p):digest(p) for p in paths}
    release=dict(gate_d_original_status='FAIL',conditional_research_release=True,research_only=True,
                 user_risk_acceptance=True,execute=True,explicit_user_execution_approval=True,
                 authorization='Independent Phase 3 Replication and Alpha Diagnostics, 2026-12-04',
                 primary_panel='A',sensitivity_panel='B',approved_K=[5,6],panels=panels,
                 unresolved_risks=['90507 cross-window delisting','257 label eligibility decisions',
                     '2724 terminal raw paths partially unaudited','RESTATED Compustat and historical adjustments/Link vintages'],
                 identification='audited-l18',seeds=[0,101,202],tol=1e-8,max_iter=2000,alpha_penalty=0,
                 fingerprints=fingerprints,inputs=inputs,frozen_columns_verified=frozen,
                 historical_comparison_tolerances=dict(rtol=1e-8,atol_moment=1e-12,atol_return=1e-9,atol_SSE=1e-7,atol_R2=1e-10),
                 runtime=dict(cwd=str(Path.cwd()),root=str(ROOT),python=sys.executable,ipca=str(ipca.__file__),
                     versions={n:importlib.metadata.version(n) for n in ['numpy','pandas','pyarrow','ipca','numba','scipy','statsmodels']}),
                 synthetic=synth,identification_preservation_error=prediction_error)
    out.mkdir(exist_ok=False)
    write_json(out/'conditional_research_release.json',release)
    print('Pre-fit PASS. Starting independent ALS.',flush=True)
    for variant,info in panels.items():
        for k in release['approved_K']:
            if json.loads(gate.read_text(encoding='utf-8'))['Gate_D']!='FAIL' or digest(gate)!=fingerprints[str(gate)]:
                raise RuntimeError('Historical Gate D changed')
            _,labeled=preflight(Path(info['path']),info['sha256'],k)
            tag=f'{variant}-K{k}'
            print('START',tag,flush=True)
            fits,starts,moments=estimate(labeled,k,['restricted','unrestricted'],release['seeds'],release['tol'],release['max_iter'])
            dest=out/tag
            dest.mkdir()
            np.savez_compressed(dest/'moments.npz',**moments)
            pd.DataFrame(starts).to_csv(dest/'convergence.csv',index=False)
            for kind,result in fits.items():
                np.savez_compressed(dest/f'fit_K{k}_{kind}.npz',**result)
            print('DONE',tag,flush=True)
    for path,stamp in fingerprints.items():
        assert digest(Path(path))==stamp,path
    write_json(out/'independent_fits_complete.json',{'specifications':4,'models':8,'starts':24,'historical_parameters_read':False})


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
