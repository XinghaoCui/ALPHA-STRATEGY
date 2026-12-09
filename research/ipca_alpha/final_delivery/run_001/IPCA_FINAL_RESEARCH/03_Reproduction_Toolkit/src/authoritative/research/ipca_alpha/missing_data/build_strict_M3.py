from pathlib import Path
import sys,json,shutil,hashlib
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[3];sys.path.insert(0,str(R));sys.path.insert(0,str(R/'research/ipca_alpha'))
from data_adapter import bind
bind();from characteristics import standardize
O=R/'results/independent_ipca_alpha/phase2_5_missing_data';N='size mom rev bm gp ag accr lev ep roe roa cfo_at ato pm capx_at issuance accr_bs rd_at'.split();KEY=['formation_date','permno']
def main():
 protected={n:hashlib.sha256((O/f'{n}_panel.parquet').read_bytes()).hexdigest() for n in ['M1','M2','M4','M5']}
 src=pd.read_parquet(O/'pre_imputation_characteristics.parquet').rename(columns={'t':'formation_date'}).set_index(KEY);comp=pd.read_parquet(O/'accounting_component_disclosure.parquet').rename(columns={'t':'formation_date'}).set_index(KEY)
 base=pd.read_parquet(R/'results/independent_ipca_alpha/phase2/l18_panel.parquet').set_index(KEY)
 bpath=O/'M3_B_panel.parquet'
 if not bpath.exists():shutil.copy2(O/'M3_panel.parquet',bpath)
 B=pd.read_parquet(bpath).set_index(KEY);keys=B.index;cc=comp.reindex(keys)
 keep=~cc.BE_txditc_zero_assumed&~cc.BE_pstk_zero_assumed;Akeys=keys[keep]
 raw=src.reindex(Akeys)[N].reset_index().rename(columns={'formation_date':'t'});z=standardize(raw,N).rename(columns={'t':'formation_date'}).set_index(KEY)
 A=B.reindex(Akeys).copy()
 for n in N:A[n]=z[n]
 A['BM_txditc_assumed_zero']=False;A['BM_pstk_assumed_zero']=False;A['xrd_reported']=True
 B['BM_txditc_assumed_zero']=cc.BE_txditc_zero_assumed.to_numpy();B['BM_pstk_assumed_zero']=cc.BE_pstk_zero_assumed.to_numpy();B['xrd_reported']=True
 A.reset_index().to_parquet(O/'M3_panel.parquet',compression='zstd',index=False);B.reset_index().to_parquet(bpath,compression='zstd',index=False)
 assert np.isfinite(A[N]).all().all() and not A.index.duplicated().any()
 compare=pd.read_csv(O/'M0_M5_panel_comparison.csv');row=compare[compare.model=='M3'].iloc[0].to_dict();compare=compare[compare.model!='M3'].copy();new=[]
 for name,panel,path in [('M3-A',A,O/'M3_panel.parquet'),('M3-B',B,bpath)]:
  r=row.copy();r.update(model=name,path=str(path),rows=len(panel),labeled_rows=int(panel.label_available.sum()),months=panel.index.get_level_values(0).nunique(),common_M0_rows=len(panel),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),retention_vs_M0=len(panel)/len(base),retention_vs_universe=len(panel)/len(src),all_features_finite=True)
  prior=base.reindex(panel.index);delta=(panel[N]-prior[N]).abs();r['max_standardized_delta_vs_M0']=delta.to_numpy().max();r['changed_rows_vs_M0']=int(delta.gt(2e-5).any(axis=1).sum());new.append(r)
 compare=pd.concat([compare,pd.DataFrame(new)],ignore_index=True);compare.to_csv(O/'M0_M5_panel_comparison.csv',index=False)
 # Cross-key attribution in BOTH denominators; never add marginal exclusions.
 tables=[];exclusive=[];flagsout=[]
 for scope,idx in [('original_universe',src.index),('M0_feature_valid',base.index)]:
  ss=src.reindex(idx);cp=comp.reindex(idx);flags=pd.DataFrame({'raw_feature_invalid':ss[N].isna().any(axis=1),'XRD_zero_assumed':~ss.xrd_reported,'TXDITC_zero_assumed':cp.BE_txditc_zero_assumed,'PSTK_zero_assumed':cp.BE_pstk_zero_assumed},index=idx).astype(bool)
  patterns=flags.groupby(list(flags.columns),dropna=False).size().reset_index(name='rows');patterns.insert(0,'scope',scope);tables.extend(patterns.to_dict('records'))
  total=flags.sum(axis=1)
  for reason in flags:
   exclusive.append(dict(scope=scope,reason=reason,marginal_count=int(flags[reason].sum()),sole_reason_count=int((flags[reason]&(total==1)).sum()),denominator=len(idx)))
  exclusive.append(dict(scope=scope,reason='any_two_or_more_overlap',marginal_count=int((total>=2).sum()),sole_reason_count=0,denominator=len(idx)))
  assert int((total==0).sum())+int((total==1).sum())+int((total>=2).sum())==len(idx)
  if scope=='M0_feature_valid':flags.reset_index().to_parquet(O/'M3_key_level_exclusion_flags.parquet',compression='zstd',index=False)
 pd.DataFrame(tables).to_csv(O/'M3_exclusion_intersections.csv',index=False);pd.DataFrame(exclusive).to_csv(O/'M3_exclusion_marginal_and_sole.csv',index=False)
 stats=pd.read_csv(O/'variant_imputation_rates.csv');stats=stats[stats.model!='M3'];added=[]
 for name,panel in [('M3-A',A),('M3-B',B)]:
  for n in N:added.append(dict(model=name,characteristic=n,universe_rows=len(src),imputed_rows=0,imputation_rate=0.,industry_fallback_rows=0,retained_rows=len(panel),imputed_retained_rows=0,imputed_retained_rate=0.))
 pd.concat([stats,pd.DataFrame(added)],ignore_index=True).to_csv(O/'variant_imputation_rates.csv',index=False)
 for n,h in protected.items():assert hashlib.sha256((O/f'{n}_panel.parquet').read_bytes()).hexdigest()==h
 (O/'M3_strictness_manifest.json').write_text(json.dumps(dict(spec_version='1.1',M3_A_rows=len(A),M3_B_rows=len(B),M3_A_labels=int(A.label_available.sum()),M3_B_labels=int(B.label_available.sum()),incremental_TXDITC_exclusion=int((cc.BE_txditc_zero_assumed&~cc.BE_pstk_zero_assumed).sum()),incremental_PSTK_exclusion=int((cc.BE_pstk_zero_assumed&~cc.BE_txditc_zero_assumed).sum()),overlap_TXDITC_PSTK=int((cc.BE_pstk_zero_assumed&cc.BE_txditc_zero_assumed).sum()),BM_formula='CEQ.fillna(SEQ)+TXDITC.fillna(0)-PSTK.fillna(0); no PSTKRV/PSTKL priority in original L18',other_panel_hashes_unchanged=protected),indent=2),encoding='utf-8')
 print('M3-A',len(A),int(A.label_available.sum()),'M3-B',len(B),int(B.label_available.sum()),'OTHER PANELS UNCHANGED')
if __name__=='__main__':main()
