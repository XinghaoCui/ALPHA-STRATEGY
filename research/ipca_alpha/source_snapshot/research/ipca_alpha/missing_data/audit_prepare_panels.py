"""Latest-only pre-imputation audit and M0-M5 preparation. Never estimates IPCA."""
import sys,os,json,hashlib,gc
from pathlib import Path
R=Path(__file__).resolve().parents[3];sys.path.insert(0,str(R/'research/ipca_alpha'))
from config import PATHS
from data_adapter import bind
import numpy as np,pandas as pd,duckdb
from types import SimpleNamespace
from threadpoolctl import threadpool_limits
O=R/'results/independent_ipca_alpha/phase2_5_missing_data';P2=R/'results/independent_ipca_alpha/phase2';NAMES='size mom rev bm gp ag accr lev ep roe roa cfo_at ato pm capx_at issuance accr_bs rd_at'.split();FUND=NAMES[3:]
os.environ['MPLCONFIGDIR']=str(O/'mplconfig')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False

def main():
 dl=bind();import characteristics as ch
 base=pd.read_parquet(P2/'l18_panel.parquet').drop(columns=['t'],errors='ignore');dates=pd.DatetimeIndex(sorted(base.formation_date.unique()));con=duckdb.connect();con.execute("SET memory_limit='2GB'");con.execute('SET threads=2')
 path=str(PATHS['crsp']).replace("'","''");con.register('decisions',pd.DataFrame({'date':dates}))
 me=con.execute(f"SELECT c.permno,c.date,c.mktcap,c.mvel1,c.adjclose,c.prc,c.exchcd,c.siccd,c.securitybegdt FROM read_parquet('{path}') c JOIN decisions d USING(date)").fetchdf()
 market=me[['permno','date','mktcap']].dropna(subset=['mktcap']).copy();market['ME']=market.pop('mktcap').astype('float32')/1000
 me=me[me.exchcd.isin([1,2,3])&me.prc.abs().ge(5)&me.adjclose.notna()&me.mvel1.notna()].sort_values(['date','permno']);me['univ_rank']=me.groupby('date').mvel1.rank(method='first',ascending=False);u=me[me.univ_rank<=3000].reset_index(drop=True)
 calendar=pd.DatetimeIndex(con.execute(f"SELECT DISTINCT date FROM read_parquet('{path}') WHERE date>=DATE '2000-01-03' AND exchcd IN (1,2,3) ORDER BY date").fetchdf().date)
 at=calendar.get_indexer(dates);targets=pd.DataFrame({'date':dates,'lag21':calendar[at-21],'lag252':calendar[at-252]});con.register('needed',pd.DataFrame({'date':pd.DatetimeIndex(targets.lag21.tolist()+targets.lag252.tolist()).unique()}))
 lag=con.execute(f"SELECT c.permno,c.date,c.adjclose FROM read_parquet('{path}') c JOIN needed n USING(date) WHERE exchcd IN (1,2,3)").fetchdf()
 lag['adjclose']=lag.adjclose.astype('float32');pidx=lag.set_index(['date','permno']).adjclose
 raw=u[['date','permno']].rename(columns={'date':'t'}).copy();u=u.merge(targets,on='date',how='left',validate='many_to_one');p21=pidx.reindex(pd.MultiIndex.from_arrays([u.lag21,u.permno])).to_numpy();p252=pidx.reindex(pd.MultiIndex.from_arrays([u.lag252,u.permno])).to_numpy()
 raw['size']=np.log(u.mvel1.astype('float32').where(u.mvel1>0)).to_numpy();raw['mom']=(p21/p252-1).astype('float64');raw['rev']=(u.adjclose.to_numpy(dtype='float32')/p21-1).astype('float64')
 ids=con.execute(f"SELECT permno,min(date) first_date,max(date) last_date,count(*) daily_rows FROM read_parquet('{path}') GROUP BY permno").fetchdf();u=u.merge(ids,on='permno',how='left',validate='many_to_one')
 u['industry']=np.where(u.siccd.between(100,9999),np.floor(u.siccd/100),np.nan);u['cap_bucket']=pd.qcut(u.groupby('date').mvel1.rank(pct=True,method='first'),3,labels=['small','mid','large']).astype(str)
 age=(u.date-pd.to_datetime(u.securitybegdt).fillna(u.first_date)).dt.days/365.25;u['listing_age_years']=age;u['age_bucket']=pd.cut(age,[-np.inf,1,3,10,np.inf],labels=['under1','1to3','3to10','10plus']).astype(str)
 fa=dl.load_comp('a',columns=ch.FUND_COLS+ch.EXT_FUND_COLS+['fyear','fyr']);fa['gvkey']=fa.gvkey.astype(str);fa=fa.sort_values(['gvkey','datadate']);g=fa.groupby('gvkey')
 for col in ['at','ceq','act','che','lct','dlc','txp']:fa[col+'_lag']=g[col].shift(1)
 fa['shares']=fa.csho*fa.ajex;fa['shares_lag']=g['shares'].shift(1);fa['prev_datadate']=g.datadate.shift(1);fa['prev_fyear']=g.fyear.shift(1);fa['period_gap_days']=(fa.datadate-fa.prev_datadate).dt.days;fa['fyear_gap']=fa.fyear-fa.prev_fyear
 # A two-plus-year prior report is not the documented prior fiscal-year input.
 fa['confirmed_missing_prior_fiscal_year']=(fa.fyear_gap>1)&(fa.period_gap_days>550)
 evidence=fa[fa.confirmed_missing_prior_fiscal_year][['gvkey','datadate','fyear','prev_datadate','prev_fyear','period_gap_days','fyear_gap']];evidence.to_csv(O/'annual_gap_evidence.csv',index=False)
 m=dl.merge_comp_crsp(fa,market);m=m.set_index(['date','permno']).reindex(pd.MultiIndex.from_arrays([u.date,u.permno])).reset_index()
 dummy=SimpleNamespace(rebal=dates,close=pd.DataFrame(columns=pd.Index(sorted(me.permno.unique()))));ch.crsp_monthend_me=lambda **kwargs:market.copy()
 chars={**ch.fundamental_chars(dummy),**ch.fundamental_chars_ext(dummy)}
 for nm,v in chars.items():raw[nm]=v.to_numpy()[v.index.get_indexer(u.date),v.columns.get_indexer(u.permno)]
 del chars;gc.collect()
 raw.replace([np.inf,-np.inf],np.nan,inplace=True)
 missing=raw[NAMES].isna();missing.to_parquet(O/'pre_imputation_missingness_mask.parquet',compression='zstd',index=False)
 source=raw.copy();source['industry']=u.industry;source['market_cap_millions']=u.mvel1;source['listing_age_years']=u.listing_age_years;source['xrd_reported']=m.xrd.notna().to_numpy();source['xrd_reported_zero']=m.xrd.eq(0).to_numpy();source['accounting_age_days']=(u.date-pd.to_datetime(m.datadate)).dt.days;source['confirmed_fiscal_gap']=m.confirmed_missing_prior_fiscal_year.fillna(False).astype(bool).to_numpy();source.to_parquet(O/'pre_imputation_characteristics.parquet',compression='zstd',index=False)
 attributed=[];rates=[]
 for nm in NAMES:
  miss=missing[nm];rates.append(dict(characteristic=nm,universe_rows=len(raw),missing=int(miss.sum()),missing_rate=miss.mean()))
  for group in ['date','industry','cap_bucket','age_bucket']:
   temp=pd.DataFrame({'group':u[group].astype(str),'missing':miss.to_numpy()});z=temp.groupby('group').missing.agg(['size','sum','mean']).reset_index();z.insert(0,'dimension',group);z.insert(0,'characteristic',nm);attributed.extend(z.to_dict('records'))
 pd.DataFrame(rates).to_csv(O/'missingness_all18.csv',index=False);pd.DataFrame(attributed).to_csv(O/'missingness_by_month_industry_cap_age.csv',index=False)
 stale=source.accounting_age_days>549;unmatched=m.datadate.isna();causes=pd.DataFrame({'no_linked_report':unmatched,'stale_report':stale,'no_or_nonpositive_lag_assets':m.at_lag.isna()|m.at_lag.le(0),'current_act_missing':m.act.isna(),'lag_act_missing':m.act_lag.isna(),'current_che_missing':m.che.isna(),'lag_che_missing':m.che_lag.isna(),'current_lct_missing':m.lct.isna(),'lag_lct_missing':m.lct_lag.isna(),'current_dlc_missing':m.dlc.isna(),'lag_dlc_missing':m.dlc_lag.isna(),'current_txp_missing':m.txp.isna(),'lag_txp_missing':m.txp_lag.isna(),'dp_missing':m.dp.isna()})
 reasons=[];remaining=missing.accr_bs.copy()
 for col in causes:
  mask=causes[col].fillna(False)&missing.accr_bs;exclusive=remaining&mask;reasons.append(dict(cause=col,overlapping_missing_rows=int(mask.sum()),exclusive_priority_rows=int(exclusive.sum())));remaining&=~mask
 reasons.append(dict(cause='other',overlapping_missing_rows=int(remaining.sum()),exclusive_priority_rows=int(remaining.sum())));pd.DataFrame(reasons).to_csv(O/'accr_bs_root_causes.csv',index=False)
 pd.DataFrame([dict(xrd_missing=int(m.xrd.isna().sum()),xrd_zero_reported=int(m.xrd.eq(0).sum()),missing_xrd_zero_filled_with_valid_at=int((m.xrd.isna()&m['at'].gt(0)).sum()),rd_at_missing=int(missing.rd_at.sum()),rd_at_zero=int(raw.rd_at.eq(0).sum()),universe_rows=len(raw))]).to_csv(O/'rd_zero_fill_audit.csv',index=False)
 pd.DataFrame([dict(roe_missing=int(missing.roe.sum()),ceq_lag_missing=int((missing.roe&m.ceq_lag.isna()).sum()),ceq_lag_nonpositive=int((missing.roe&m.ceq_lag.le(0)).sum()),mom_missing=int(missing.mom.sum()),mom_no_full_listing_history=int((missing.mom&(u.first_date>u.lag252)).sum()),mom_lag_price_hole=int((missing.mom&(u.first_date<=u.lag252)).sum()),annual_boundary_history_truncation=int((u.lag252<pd.to_datetime((u.date.dt.year-1).astype(str)+'-01-01')).sum()))]).to_csv(O/'roe_momentum_warmup_audit.csv',index=False)
 pd.DataFrame([dict(linked=int((~unmatched).sum()),unmatched=int(unmatched.sum()),stale=int(stale.sum()),future_available=int((m.avail>u.date).sum()),formation_after_linkend=int((u.date>m.linkenddt).sum()),formation_before_linkstart=int((u.date<m.linkdt).sum()),annual_gap_reports=len(evidence),gap_stock_months=int(source.confirmed_fiscal_gap.sum()),universe_rows=len(raw))]).to_csv(O/'link_availability_continuity_audit.csv',index=False)
 # All transformations use formation-time universe, before labels are considered.
 def transform(frame,names,mode='market'):
  work=frame.copy();imputed=pd.DataFrame(False,index=frame.index,columns=names);fallback=pd.DataFrame(False,index=frame.index,columns=names)
  for nm in names:
   if nm not in FUND:continue
   miss=work[nm].isna();marketmed=work.groupby('t')[nm].transform('median')
   if mode=='industry':
    key=[work.t,u.industry];count=work.groupby(key,dropna=False)[nm].transform('count');med=work.groupby(key,dropna=False)[nm].transform('median');eligible=u.industry.notna()&(count>=30);fill=med.where(eligible,marketmed);fallback[nm]=miss&~eligible
   else:fill=marketmed
   imputed[nm]=miss&fill.notna();work[nm]=work[nm].fillna(fill)
  usable=work.dropna(subset=names).reset_index(drop=True);z=ch.standardize(usable,names)
  return z,imputed,fallback
 z0,_,_=transform(raw,NAMES);keys=['permno','t'];check=z0.merge(base.rename(columns={'formation_date':'t'}),on=keys,suffixes=('_new','_old'),validate='one_to_one')
 assert len(check)==len(base)==784100
 diffs=[dict(characteristic=nm,max_abs_diff=float(np.max(abs(check[nm+'_new']-check[nm+'_old'])))) for nm in NAMES];pd.DataFrame(diffs).to_csv(O/'M0_reconstruction_checks.csv',index=False)
 assert max(x['max_abs_diff'] for x in diffs)<2e-5,diffs
 corrected=raw.copy();gap=source.confirmed_fiscal_gap
 corrected.loc[gap,['ag','roe','roa','issuance','accr_bs']]=np.nan
 changed=(corrected[NAMES].isna()&~raw[NAMES].isna()).sum();pd.DataFrame({'characteristic':NAMES,'new_missing_from_confirmed_gap':changed.to_numpy()}).to_csv(O/'M1_correction_impact.csv',index=False)
 models={};imputations={};fallbacks={}
 for name,frame,mode in [('M1',corrected,'market'),('M2',corrected,'industry')]:models[name],imputations[name],fallbacks[name]=transform(frame,NAMES,mode)
 if int(changed.sum())==0:models['M1']=base[['permno','formation_date']+NAMES].rename(columns={'formation_date':'t'}).copy()
 cc=corrected.copy();cc.loc[~source.xrd_reported,'rd_at']=np.nan;cc=cc.dropna(subset=NAMES).reset_index(drop=True);models['M3']=ch.standardize(cc,NAMES);imputations['M3']=pd.DataFrame(False,index=raw.index,columns=NAMES)
 models['M4']=models['M1'].drop(columns='accr_bs').copy();imputations['M4']=imputations['M1'].drop(columns='accr_bs')
 rd=corrected.copy();rd.loc[~source.xrd_reported,'rd_at']=np.nan;models['M5'],imputations['M5'],fallbacks['M5']=transform(rd,NAMES)
 meta=base.drop(columns=NAMES+['constant']);meta=meta.rename(columns={'formation_date':'t'});comparison=[];impstats=[];composition=[]
 # M5 changes rd_at only; keep all other M1 instruments byte-for-byte.
 other=[x for x in NAMES if x!='rd_at'];models['M5']=models['M5'].drop(columns=other).merge(models['M1'][['permno','t']+other],on=['permno','t'],validate='one_to_one')
 for name,z in models.items():
  names=[nm for nm in NAMES if nm in z];joined=z.merge(meta,on=['permno','t'],validate='one_to_one',how='left');assert joined.execution_date.notna().all();joined=joined.rename(columns={'t':'formation_date'});joined['constant']=1.
  if name=='M4':assert set(zip(z.t,z.permno))==set(zip(models['M1'].t,models['M1'].permno))
  for nm in names:joined[nm+'_source_missing']=pd.MultiIndex.from_frame(joined[['formation_date','permno']]).map(pd.Series((corrected[nm].isna() | (~source.xrd_reported if name=='M5' and nm=='rd_at' else False)).to_numpy(),index=pd.MultiIndex.from_frame(corrected[['t','permno']]))).to_numpy()
  pathout=O/f'{name}_panel.parquet';joined.to_parquet(pathout,compression='zstd',index=False)
  aligned=joined.merge(base,on=['formation_date','permno'],suffixes=('_new','_M0'));changed_rows=np.zeros(len(aligned),bool);maxdelta=0.
  for nm in names:
   delta=np.abs(aligned[nm+'_new']-aligned[nm+'_M0']);changed_rows|=delta>2e-5;maxdelta=max(maxdelta,float(delta.max()))
  comparison.append(dict(model=name,path=str(pathout),rows=len(joined),labeled_rows=int(joined.label_available.sum()),months=joined.formation_date.nunique(),characteristics=len(names),source_complete_fraction=float((~corrected[names].isna().any(axis=1)).mean()),new_missing_cells=int(changed.sum()) if name=='M1' else 0,changed_rows_vs_M0=int(changed_rows.sum()),max_standardized_delta_vs_M0=maxdelta,common_M0_rows=len(aligned),sha256=hashlib.sha256(pathout.read_bytes()).hexdigest()))
  for nm in names:impstats.append(dict(model=name,characteristic=nm,universe_rows=len(raw),imputed_rows=int(imputations[name][nm].sum()),imputation_rate=float(imputations[name][nm].mean()),industry_fallback_rows=int(fallbacks[name][nm].sum()) if name in fallbacks else 0))
  composition_frame=joined[['formation_date','permno']].merge(u.rename(columns={'date':'formation_date'})[['formation_date','permno','industry','cap_bucket','age_bucket']],on=['formation_date','permno'],validate='one_to_one')
  for dimension in ['formation_date','industry','cap_bucket','age_bucket']:
   counts=composition_frame.groupby(dimension,dropna=False).size()
   for key,n in counts.items():composition.append(dict(model=name,dimension=dimension,group=str(key),rows=int(n)))
  print(name,len(joined),int(joined.label_available.sum()),'changed',int(changed_rows.sum()),flush=True)
 comparison.insert(0,dict(model='M0',path=str(P2/'l18_panel.parquet'),rows=len(base),labeled_rows=int(base.label_available.sum()),months=292,characteristics=18,source_complete_fraction=float((~raw[NAMES].isna().any(axis=1)).mean()),new_missing_cells=0,changed_rows_vs_M0=0,max_standardized_delta_vs_M0=0,common_M0_rows=len(base),sha256=hashlib.sha256((P2/'l18_panel.parquet').read_bytes()).hexdigest()))
 pd.DataFrame(comparison).to_csv(O/'M0_M5_panel_comparison.csv',index=False);pd.DataFrame(impstats).to_csv(O/'variant_imputation_rates.csv',index=False);pd.DataFrame(composition).to_csv(O/'variant_sample_composition.csv',index=False)
 # Audit missing labels without treating disappearance as a zero return.
 missinglabels=base[~base.label_available][['permno','formation_date','execution_date','realization_date']].merge(ids,on='permno',validate='many_to_one');con.register('missinglabels',missinglabels)
 labelinfo=con.execute(f"SELECT l.permno,l.formation_date,l.execution_date,l.realization_date,count(c.date) observed_return_days,min(c.date) first_observed,max(c.date) last_observed FROM missinglabels l LEFT JOIN read_parquet('{path}') c ON c.permno=l.permno AND c.date>l.execution_date AND c.date<=l.realization_date AND c.tot_ret IS NOT NULL GROUP BY ALL").fetchdf();labelinfo.to_csv(O/'missing_return_labels_872.csv',index=False);assert len(labelinfo)==872
 # Plot pre-imputation missingness; never empirical p-values for unestimated variants.
 attr=pd.DataFrame(attributed)
 for dim,file in [('date','missingness_month_heatmap.png'),('industry','missingness_industry_heatmap.png')]:
  temp=attr[attr.dimension==dim].pivot(index='characteristic',columns='group',values='mean').reindex(NAMES);fig,ax=plt.subplots(figsize=(13,6));im=ax.imshow(temp,aspect='auto',vmin=0,vmax=1,cmap='magma');ax.set_yticks(range(18));ax.set_yticklabels(NAMES);step=max(1,len(temp.columns)//10);ax.set_xticks(range(0,len(temp.columns),step));ax.set_xticklabels([str(x)[:10] for x in temp.columns[::step]],rotation=45,ha='right');ax.set_title('插补前缺失率：'+('形成月' if dim=='date' else '历史二位SIC'));fig.colorbar(im,ax=ax,label='缺失比例');fig.tight_layout();fig.savefig(O/file,dpi=170);plt.close(fig)
 (O/'audit_findings.json').write_text(json.dumps(dict(universe_rows=len(raw),confirmed_gap_reports=len(evidence),confirmed_gap_stock_months=int(gap.sum()),new_missing_cells=int(changed.sum()),max_M0_reconstruction_error=max(x['max_abs_diff'] for x in diffs),M1_changes='Only lag-dependent features whose prior report is more than550 days earlier AND more than one fiscal year earlier are set missing, then original imputation is reused. No continuity row filter.',industry_definition='historical formation-day two-digit SIC; unknown -> market fallback; >=30 finite per-feature observations required'),indent=2),encoding='utf-8')
 print('MISSING DATA AUDIT AND PANELS DONE',flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
