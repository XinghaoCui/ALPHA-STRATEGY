"""Verify deliverables and document return-duration evidence without fitting a real panel."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from integrate_final_inventory import ROOT, DATA, OUT, sha, save_json


def main():
    manifest=json.loads((OUT/'reproducibility_manifest.json').read_text(encoding='utf-8'))
    config=json.loads((OUT/'phase3_execution_config.json').read_text(encoding='utf-8'))
    panel=config['current_panel']
    events=pd.read_parquet(OUT/'delisting_full_reconciliation.parquet')
    terminal=pd.read_parquet(OUT/'embedded_terminal_reconciliation.parquet')
    bridge=pd.read_parquet(OUT/'all_m1_event_window_bridge.parquet')
    holdings=pd.read_parquet(OUT/'holding_return_final_reconciliation.parquet')
    daily=pd.read_parquet(OUT/'security_date_holding_coverage.parquet')
    assert len(bridge)==784100 and bridge.label_available.sum()==783228
    assert not bridge.duplicated(['permno','formation_date']).any()
    assert len(holdings)==3853 and not holdings.duplicated(['permno','formation_date']).any()
    assert holdings.loc[holdings.audit_group.eq('original_missing'),'assessment_final'].notna().all()
    assert not holdings.official_label_changed.any()
    assert sha(panel['path'])==panel['sha256'] and not config['execute']
    assert events.component_agrees.sum()==9177 and terminal.clean_composition_agrees.all()
    assert daily.groupby(['permno','formation_date','date']).size().max()==1
    required=['DATA_INVENTORY.md','data_registry.json','source_version_reconciliation.csv',
              'supplement_coverage_report.md','delisting_full_reconciliation.parquet',
              'holding_return_final_reconciliation.parquet','remediation_register.csv',
              'panel_version_manifest.json','final_quality_gate_summary.json','FINAL_DATA_ACCEPTANCE_REPORT.md',
              'L36_characteristic_feasibility.csv','L36_DATA_READINESS_REPORT.md','PHASE3_HANDOFF.md',
              'phase3_execution_config.json','reproducibility_manifest.json']
    assert all((OUT/name).is_file() for name in required)
    assert len(pd.read_csv(OUT/'L36_characteristic_feasibility.csv'))==36
    # Flag semantics are from CRSP's public RD table. Inferred spans are evidence only.
    days=pd.DatetimeIndex(pd.read_parquet(DATA/'CRSP/ff_factors_daily.parquet',columns=['date']).date).sort_values()
    rank=days.get_indexer(daily.date)
    single=daily.dlyretdurflg.isin(['D1','D2','D3','D4','DU'])
    multi=daily.dlyretdurflg.str.fullmatch(r'P[1-9]',na=False)
    delta=pd.to_numeric(daily.dlyretdurflg.str.extract(r'^P([1-9])$')[0]).fillna(0).to_numpy(int)+1
    active=(single|multi).to_numpy()&(rank>=delta)
    daily['inferred_span_start']=pd.NaT
    daily.loc[active,'inferred_span_start']=days[rank[active]-delta[active]].to_numpy()
    key=['permno','formation_date']
    e=holdings[key+['execution_date','realization_date','audit_group']]
    span=daily[multi&daily.dlyret.notna()].merge(e,on=key,validate='m:1')
    span['starts_before_entry']=span.inferred_span_start.lt(span.execution_date)
    span['ends_after_exit']=span.date.gt(span.realization_date)
    span['raw_prevdt_confirmed']=False
    span['intervening_market_sessions_with_clean_gap']=0
    span['intervening_market_sessions_with_finite_clean_return']=0
    available={k:g for k,g in daily.groupby(key)}
    for i,r in span.iterrows():
        q=available[(r.permno,r.formation_date)]
        between=q[q.market_session&q.date.gt(r.inferred_span_start)&q.date.lt(r.date)]
        span.loc[i,'intervening_market_sessions_with_clean_gap']=int((~between.clean_present).sum())
        span.loc[i,'intervening_market_sessions_with_finite_clean_return']=int(between.clean_return.notna().sum())
    span.to_csv(OUT/'return_duration_span_diagnostics.csv',index=False)
    runner=ROOT/'research/ipca_alpha/estimate_panel_ipca.py'
    def execute(args):
        done=subprocess.run([sys.executable,str(runner),*args],capture_output=True,text=True,check=True,cwd=ROOT)
        return json.loads(done.stdout)
    preflights=[execute(['--panel',panel['path'],'--panel-sha256',panel['sha256'],'--K',str(k)]) for k in [5,6]]
    synth=execute(['--synthetic'])
    missing=holdings[holdings.audit_group.eq('original_missing')].assessment_final.value_counts().to_dict()
    m1term=terminal[terminal.terminal_formation_date.notna()]
    save_json('integration_final_verification.json',dict(required_files=required,runner_preflight=preflights,synthetic=synth,
              original_missing_attribution=missing,delivered_market_span_flags=int(len(span)),
              multi_period_inside_holdings=int(span.inside_holding.sum()),
              multi_period_with_clean_gap=int(span.intervening_market_sessions_with_clean_gap.gt(0).sum()),
              multi_period_overlapping_clean_values=int(span.intervening_market_sessions_with_finite_clean_return.gt(0).sum()),
              embedded_M1_missing_any_delivered_proxy_event=int(m1term.delivered_event_matches.eq(0).sum()),
              embedded_M1_multiple_delivered_proxy_events=int(m1term.delivered_event_matches.gt(1).sum()),
              scope='No real fit. Duration-derived interval endpoints are inferred from public CRSP flags and FF calendar, pending actual DlyPrevDt.'))
    manifest['files']=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='reproducibility_manifest.json']
    verifier=Path(__file__)
    manifest['code']=[r for r in manifest['code'] if r['path']!=str(verifier)]+[dict(path=str(verifier),sha256=sha(verifier))]
    save_json('reproducibility_manifest.json',manifest)
    assert all(sha(ROOT/r['path'])==r['sha256'] for r in manifest['files'])
    print(f"Verified {len(manifest['files'])} files, 15 deliverables, K5/K6 preflight and synthetic identification.")


if __name__=='__main__':
    main()
