from local import *
import platform,pyarrow
from datetime import datetime
def finalize():
 m=pd.read_csv('D04_IMPACT.csv')
 m.loc[m.stage.eq('median_support'),'stage']='outside_panel_train_form_candidates'
 m.to_csv('D04_IMPACT.csv',index=False,na_rep='NA')
 x=pd.read_parquet('row_map.parquet');records=[]
 for stage,flag in [('train',x.train),('form',x.form)]:
  for k in ['6_F1','F1_F2','F1_F3','6_9','6_12','6_V','6_APPLE','6_ROUND']:
   y=pd.read_parquet('delta_'+k+'.parquet',columns=['changed','raw_changed','late_now','late_lag','t','exit_panel'])
   mask=(~x.panel)&x.t.isin(x.t[flag])
   records.append(dict(stage=stage,pair=k,rows=mask.sum(),selected_change=y.changed[mask].sum(),raw_change=y.raw_changed[mask].gt(0).sum(),before_gate=(y.late_now|y.late_lag)[mask].sum()))
 pd.DataFrame(records).to_csv('outside_median.csv',index=False)
 nd=json.load(open('nd_quality.json'))
 assert nd['sha256']==sha('nd.part')
 sec=[json.loads(v) for v in Path('access.jsonl').read_text().splitlines()]
 before=json.load(open('before.json'));assert before==locks()
 t=pd.read_csv('D04_TESTS.csv');assert t.result.eq('PASS').all()
 assert len(pd.read_csv('early.csv').query("relationship=='strictly_before'"))==80
 assert len(pd.read_csv('pilot_result.csv').query('paired'))==32
 assert (pd.read_parquet('D04_FACT_VINTAGES.parquet').groupby(['accession','field','rid']).size()<=1).all()
 codes={q.name:sha(q) for q in H.glob('*.py')}
 report=Path('D04_REPORT_CN.md')
 assert report.is_file()
 out={q.relative_to(H).as_posix():sha(q) for q in sorted(H.rglob('*')) if q.is_file() and q.name!='D04_MANIFEST.json' and 'replays' not in q.relative_to(H).parts and '__pycache__' not in q.parts and q.suffix!='.py'}
 meta=dict(run_id='ALPHA-D04-PUBLIC-PIT/v1',state='PARTIAL_PUBLIC_EVIDENCE_CONDITIONAL',timestamp=datetime.now().astimezone().isoformat(),spec_sha256='8d6d14270f88f5b51d12900015fb27b2cb1e2f69548843a02e9da5984a67f046',scope='DATA01 frozen inputs OLS18 K9; REFINE02 W5 and held inventory; no fit/ledger/optimizer/pointer changes',clock='NYSE decision close t; max(datadate+6/9/12 calendar months, valid pdate, fdate, eligible filing date) + one calendar day; align trading days once; 549 days; latest eligible fiscal period; prior consecutive and visible',protocol='D04-v1|GVKEY6|YYYY-MM-DD|V1-clean|USD_or_UNK|format-unknown; ascending SHA256 by fiscal-end stratum, skip repeated issuer; 24/8/8. Apple independent positive',sources=dict(nd=nd,sec_requests=len(sec),SEC_body_bytes=sum(r['bytes'] for r in sec),nd_body_bytes=196768524,SEC_contact_logged=False,sec_log='access.jsonl',nd_failures=['direct sandbox DNS error','direct timeout 12s','alternate timeout 18s'],ND_success='Drive connector exported raw CSV then resumed-capable local curl, HTTP 200; remote transfer counted once by source object',transfer_scope='HTTP response bodies at local workspace, excludes transport overhead, remote staging and web documentation',sec_rate='single worker, min 0.95s, stop 403, max two retries 429, cached by accession/url and SHA256',security=json.load(open('security.json'))),replay='& python -B -X utf8 replay.py --verify',rebuild='replay.py --build',runtime=dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,pyarrow=pyarrow.__version__),limits=dict(vendor='BLOCKED no historical ingestion or snapshot',full_fields='BLOCKED no validated complete historical statement mapping or event streams',all_keys='PARTIAL uncertain identity / period carried on frozen clock',training_parameter_effect='OUT_OF_SCOPE no re-estimation',later_ledger='FINAL discovered, not accepted here'),test_count=len(t),frozen_hashes_match=True,**before,code=codes,files=out)
 dump(meta,'D04_MANIFEST.json')
 print('sealed',len(out),len(codes))
if __name__=='__main__':finalize()
