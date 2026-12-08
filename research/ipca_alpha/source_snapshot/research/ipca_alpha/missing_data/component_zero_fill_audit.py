from pathlib import Path
import sys,pandas as pd,numpy as np
R=Path(__file__).resolve().parents[3];sys.path.insert(0,str(R/'research/ipca_alpha'))
from data_adapter import bind
O=R/'results/independent_ipca_alpha/phase2_5_missing_data'
dl=bind();s=pd.read_parquet(O/'pre_imputation_characteristics.parquet');me=s[['t','permno']].rename(columns={'t':'date'});me['ME']=1.0
fa=dl.load_comp('a',columns=['gvkey','datadate','txditc','pstk','ceq','seq','xrd']);m=dl.merge_comp_crsp(fa,me)
f=m[['date','permno','gvkey','linkdt','linkenddt','avail','datadate','txditc','pstk','ceq','seq','xrd']].rename(columns={'date':'t'})
f['BE_txditc_zero_assumed']=f.txditc.isna();f['BE_pstk_zero_assumed']=f.pstk.isna();f['BE_uses_reported_seq_fallback']=f.ceq.isna()&f.seq.notna();f.to_parquet(O/'accounting_component_disclosure.parquet',compression='zstd',index=False)
cc=pd.read_parquet(O/'M3_panel.parquet',columns=['formation_date','permno']).rename(columns={'formation_date':'t'}).merge(f,on=['t','permno'],validate='one_to_one')
pd.DataFrame([dict(candidate_M3_rows=len(cc),txditc_zero_assumed=int(cc.BE_txditc_zero_assumed.sum()),pstk_zero_assumed=int(cc.BE_pstk_zero_assumed.sum()),any_BE_zero_assumed=int((cc.BE_txditc_zero_assumed|cc.BE_pstk_zero_assumed).sum()),strict_no_BE_zero_rows=int((~cc.BE_txditc_zero_assumed&~cc.BE_pstk_zero_assumed).sum()))]).to_csv(O/'M3_component_zero_fill_sensitivity.csv',index=False)
print(pd.read_csv(O/'M3_component_zero_fill_sensitivity.csv').to_string(index=False))

# Formation-time identity audit, without changing the production link rule.
import duckdb
con=duckdb.connect();con.execute("SET memory_limit='1GB'");con.register('u',f[['t','permno','gvkey','linkenddt']]);lk=dl.load_comp_link();lk['gvkey']=lk.gvkey.astype(str);con.register('lk',lk)
active=con.execute("SELECT u.t,u.permno,u.gvkey report_gvkey,u.linkenddt report_linkenddt, string_agg(DISTINCT lk.gvkey,',') active_gvkeys,count(DISTINCT lk.gvkey) active_count,bool_or(lk.gvkey=u.gvkey) same_company_active FROM u LEFT JOIN lk ON u.permno=lk.permno AND (lk.linkdt IS NULL OR u.t>=lk.linkdt) AND (lk.linkenddt IS NULL OR u.t<=lk.linkenddt) GROUP BY ALL").fetchdf()
active['different_company_active']=active.report_gvkey.notna()&active.active_count.gt(0)&~active.same_company_active.fillna(False)
active[active.different_company_active | (active.t>active.report_linkenddt)].to_csv(O/'formation_link_identity_exceptions.csv',index=False)
pd.DataFrame([dict(universe_rows=len(active),different_company_active=int(active.different_company_active.sum()),report_link_ended=int((active.t>active.report_linkenddt).sum()),no_current_link=int(active.active_count.eq(0).sum()),ambiguous_current_link=int(active.active_count.gt(1).sum()))]).to_csv(O/'formation_link_identity_summary.csv',index=False)
print(pd.read_csv(O/'formation_link_identity_summary.csv').to_string(index=False))
