from pathlib import Path
import sys,json,hashlib
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[3];O=R/'results/independent_ipca_alpha/phase2_5_missing_data'
N='size mom rev bm gp ag accr lev ep roe roa cfo_at ato pm capx_at issuance accr_bs rd_at'.split();KEY=['formation_date','permno']
def main():
 base=pd.read_parquet(R/'results/independent_ipca_alpha/phase2/l18_panel.parquet').set_index(KEY);src=pd.read_parquet(O/'pre_imputation_characteristics.parquet');srcidx=src.rename(columns={'t':'formation_date'}).set_index(KEY)
 mask=src[['t','permno']].copy()
 for nm in N:mask[nm]=src[nm].isna()
 mask['rd_at_before_any_imputation']=src.rd_at.isna()|~src.xrd_reported;mask['rd_at_was_zero_filled']=src.rd_at.eq(0)&~src.xrd_reported
 mask.to_parquet(O/'pre_imputation_missingness_mask.parquet',compression='zstd',index=False)
 df=pd.read_csv(O/'M0_M5_panel_comparison.csv');findings=json.loads((O/'audit_findings.json').read_text());stats=pd.read_csv(O/'variant_imputation_rates.csv')
 stats['retained_rows']=0;stats['imputed_retained_rows']=0;stats['imputed_retained_rate']=0.
 records=[]
 for model in ['M0','M1','M2','M3','M4','M5']:
  if model=='M0':panel=base.copy()
  else:panel=pd.read_parquet(O/f'{model}_panel.parquet').set_index(KEY)
  names=[n for n in N if n in panel]
  if model=='M1' and findings['new_missing_cells']==0:
   assert panel.index.equals(base.index)
   for n in N:panel[n]=base[n]
  if model=='M4':
   m1=pd.read_parquet(O/'M1_panel.parquet').set_index(KEY);assert panel.index.equals(m1.index)
   for n in names:panel[n]=m1[n]
  if model=='M5':
   m1=pd.read_parquet(O/'M1_panel.parquet').set_index(KEY);assert panel.index.equals(m1.index)
   for n in names:
    if n!='rd_at':panel[n]=m1[n]
   panel['rd_at_source_missing']=(srcidx.rd_at.isna()|~srcidx.xrd_reported).reindex(panel.index).to_numpy();panel['xrd_reported']=srcidx.xrd_reported.reindex(panel.index).to_numpy();panel['xrd_reported_zero']=srcidx.xrd_reported_zero.reindex(panel.index).to_numpy()
  if model!='M0':panel.reset_index().to_parquet(O/f'{model}_panel.parquet',compression='zstd',index=False)
  common=base.reindex(panel.index);maxdiff=0.;changed=np.zeros(len(panel),bool)
  for n in names:
   delta=np.abs(panel[n]-common[n]);maxdiff=max(maxdiff,float(delta.max()));changed|=delta>2e-5
   imputed=int(panel[n+'_source_missing'].sum()) if n not in ['size','mom','rev'] else 0
   selected=(stats.model==model)&(stats.characteristic==n)
   if selected.any():stats.loc[selected,['retained_rows','imputed_retained_rows','imputed_retained_rate']]=[len(panel),imputed,imputed/len(panel)]
   else:records.append(dict(model=model,characteristic=n,universe_rows=len(src),imputed_rows=int(src[n].isna().sum()) if n not in ['size','mom','rev'] else 0,imputation_rate=float(src[n].isna().mean()) if n not in ['size','mom','rev'] else 0,industry_fallback_rows=0,retained_rows=len(panel),imputed_retained_rows=imputed,imputed_retained_rate=imputed/len(panel)))
  if model=='M3':assert all(not panel[n+'_source_missing'].any() for n in N)
  assert np.isfinite(panel[names]).all().all();assert not panel.index.duplicated().any();assert panel.raw_stock_return.equals(common.raw_stock_return) and panel.excess_return.equals(common.excess_return)
  calcomplete=~src[names].isna().any(axis=1);genuine=calcomplete&src.xrd_reported
  sel=df.model==model;df.loc[sel,'changed_rows_vs_M0']=int(changed.sum());df.loc[sel,'max_standardized_delta_vs_M0']=maxdiff;df.loc[sel,'calculation_complete_fraction']=calcomplete.mean();df.loc[sel,'true_xrd_disclosure_complete_fraction']=genuine.mean()
  if model in ['M3','M5']:df.loc[sel,'source_complete_fraction']=genuine.mean()
  path=R/'results/independent_ipca_alpha/phase2/l18_panel.parquet' if model=='M0' else O/f'{model}_panel.parquet';df.loc[sel,'sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
  print(model,'provenance PASS',len(panel),'maxdiff',maxdiff,flush=True)
 stats=pd.concat([stats,pd.DataFrame(records)],ignore_index=True);stats.to_csv(O/'variant_imputation_rates.csv',index=False);df.to_csv(O/'M0_M5_panel_comparison.csv',index=False)
 rates=pd.read_csv(O/'missingness_all18.csv');rates['missing_before_any_imputation']=rates.missing;rates.loc[rates.characteristic=='rd_at','missing_before_any_imputation']=int(mask.rd_at_before_any_imputation.sum());rates['missing_before_any_rate']=rates.missing_before_any_imputation/rates.universe_rows;rates.to_csv(O/'missingness_all18.csv',index=False)
 findings['M1_value_policy']='No confirmed correction changed an effective characteristic: M1 instruments exactly copied from immutable M0, avoiding tiny reconstruction rounding changes.';(O/'audit_findings.json').write_text(json.dumps(findings,indent=2),encoding='utf-8')
if __name__=='__main__':main()
