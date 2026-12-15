from common import *
from refit import panel,trainset,names,frozen
from inputs import compute,ev
from account import data,Z,out
def main():
 if ready('verify'):return
 checks=[]
 def test(k,r,detail=''):
  checks.append(dict(test=k,result='PASS' if r else 'FAIL',detail=detail))
  if not r:raise AssertionError(k)
 for s in ['inputs','S0','S0R','S1','S2','S3','compare','account','reconciliation','hold']:test(s+'_hash',ready(s))
 test('events',read('events.json')==read('approved/precheck.json'),'93 facts, 91 amounts, 620 comparisons')
 test('D04 prior checks',csv(O/'D04_TESTS.csv').result.eq('PASS').all())
 test('S0 frozen maximum',max(read('S0/fit.json')[k] for k in ['target_max','score_max'])==0)
 test('reproduction',max(read('S0R/fit.json')['max_errors'].values())==0)
 test('K9',read('LOCK.json')['K']==9 and csv(S/'results/ipca_full_meta_20100101.csv',index_col=0).loc['Kstar_valsharpe','choice']=='9')
 x=pd.read_parquet(O/'universe.parquet')
 test('35 settled validation months',x.loc[x.panel&x.t.between('2007','2009-12-31')&x.realized.le('2010-01-29'),'t'].nunique()==35)
 y=pd.read_parquet(O/'selF1.parquet')
 reports=pd.read_parquet(O/'reports.parquet');cut=pd.read_parquet(O/'D04_FILING_LINKS.parquet')
 test('eligible reports',cut.F1.ge(cut.avail).all() and cut.F1[~cut.eligible].equals(cut.avail[~cut.eligible]))
 test('SEC clock',cut.loc[cut.eligible,'F1'].gt(cut.loc[cut.eligible,'filing']).all())
 test('candidate keys',y.permno.equals(x.permno) and y.row.equals(x.row))
 e=csv(O/'early.csv');test('early',len(e)==83 and e.t.lt(e.filing).sum()==80)
 # Recalculate raw inputs and monthly transformations on representative entire candidate cross sections.
 facts=ev.load(O/'D04_FACT_VINTAGES.parquet')
 window=pd.to_datetime(['2003-07-31','2006-07-31','2006-08-31','2006-11-30','2006-12-29','2007-01-31','2007-04-30','2010-07-30','2016-07-29'])
 ids=x.index[x.t.isin(window)]
 xx=x.loc[ids].reset_index(drop=True);yy=y.loc[ids].reset_index(drop=True)
 assert xx.t.nunique()==len(window)
 m=reports.set_index('rid');hist=ev.build(facts)
 # Independently choose visible records for each month, including late old reports and contemporaneous links.
 f=reports.copy();f['F1']=cut.F1
 use(O/'local.py',{'choose'},globals())
 src=Path.cwd()
 try:
  os.chdir(O)
  selected=globals()['choose'](xx,f,'F1')
 finally:os.chdir(src)
 test('F1_selection_replay',np.array_equal(yy[['rid','lag']],selected[['rid','lag']]))
 selected_v=pd.read_parquet(O/'D04_FACT_VINTAGES.parquet')
 for tag in ('S1','S2','S3'):
  def patch(xx,yy,cur,lag):
   for (g,dt,field),events in hist.items():
    if tag=='S1' or tag=='S2' and g!='001690':continue
    rid=m.index[m.gvkey.eq(g)&m.datadate.eq(dt)][0]
    for col,frame in [('rid',cur),('lag',lag)]:
     if field not in frame:continue
     for j in yy.index[yy[col].eq(rid)]:
      now=xx.at[j,'t']
      rows=selected_v[(selected_v.gvkey==g)&selected_v.datadate.eq(dt)&selected_v.field.eq(field)&selected_v.available.le(now)].sort_values('available')
      if len(rows):frame.at[j,field]=np.float32(rows.iloc[-1].usd_m)
  r,z=compute(xx,reports,yy,patch)
  z.index=ids[z.index]
  zr=pd.read_parquet(O/'zF1.parquet' if tag=='S1' else tag+'/panel.parquet').set_index('row')
  rr=pd.read_parquet(O/'rawF1.parquet' if tag=='S1' else tag+'/raw.parquet')
  test('asof_replay_'+tag,r.equals(rr.loc[ids].reset_index(drop=True)) and z.equals(zr.loc[z.index]),len(z))
  test('labels_'+tag,zr[['t','permno','ret']].equals(pd.read_parquet(O/'z6.parquet').set_index('row')[['t','permno','ret']]))
 b=csv('OLS_MONTHLY.csv').groupby('path')[names].mean()
 for tag in ['S0R','S1','S2','S3']:
  h=read(tag+'/fit.json');pars=dict(np.load(tag+'/parameters.npz'))
  test('ALS_'+tag,h['converged'] and h['last_update']<=h['tolerance']==1e-5 and h['max_iter']==100 and h['n']==183127 and h['months']==65,h['last_update'])
  test('OLS_'+tag,np.max(abs(pars['ols']-b.loc[tag].values))<1e-14)
  test('covariance_'+tag,np.allclose(np.cov(pars['factors']),pars['cov'],atol=1e-14,rtol=0))
  pred=pd.read_parquet(tag+'/pred.parquet')
  err=0.
  for t,g in pred.groupby('t'):
   risk=g.risk.values;B0=g[['b'+str(j) for j in range(9)]].values
   white=B0@np.linalg.cholesky(pars['cov'])/np.sqrt(risk[:,None])
   alpha=g.score.values/np.sqrt(risk)
   coef=np.linalg.lstsq(np.vstack([white,np.eye(9)]),np.r_[alpha,np.zeros(9)],rcond=None)[0]
   w=(alpha-white@coef)/np.sqrt(risk);w/=np.abs(w).sum()
   err=max(err,np.max(abs(w-g.weight.values)))
  test('independent_LS_'+tag,err<1e-12,float(err))
 t=csv('TARGET_DIFF_MONTHLY.csv')
 test('190 and 130 months',len(t)==1900 and t.formation.ge('2015').sum()==1300)
 test('no member difference',t[['null_weights','entrants','exits','explicit_zero']].sum().sum()==0)
 test('fixed_channel',t[t.path.isin(['S1','S2'])&t.channel.eq('fixed')].L1.max()==0)
 test('repro_target',t[t.path.eq('S0R')].L1.max()==0)
 gate=read('GATE.json')
 test('trigger',gate['run'] and gate['material_rows']>0 and gate['scaled_max']==0 and gate['warm_start_delta']==0,gate['material_rows'])
 s=csv('ACTUAL_FUNDING.csv');test('funded flips',s.flips.sum()==t[(t.path=='S2')&(t.base=='S0R')&(t.channel=='refit')&(t.formation>='2015')].sign_flips.sum())
 test('close positions',len(csv('HOLDINGS_MONTHLY.csv'))==130)
 recon=read('RECON.json')
 test('independent_reconciliation',max(recon[k] for k in ['nav_error','cash_error','max_pool_error','claim_error'])<=recon['money_tol'] and recon['share_error']<=1e-8 and recon['return_error']<=1e-10)
 # Prefix replay uses the S2 instructions only and temporary output, never a second account.
 import validate_final as vf
 vf.OUT=out
 original=vf.load_inputs
 def shadow_inputs():
  market,_,fixed,w,vendor=original()
  return market,pd.read_parquet('S2_instructions.parquet'),fixed,w,vendor
 vf.load_inputs=shadow_inputs
 vf.unit_checks();test('settlement unit',True)
 test('19_session_truncation',vf.actual_prefix()==19)
 v=csv('ACCOUNT_COMPARISON.csv')
 test('FINAL_anchors',np.allclose(v.iloc[0][['end_nav','cagr','excess_sharpe','ff6_alpha_annual','ff6_nw5_t','daily_mdd','coverage']].to_numpy(float),[1988106.09,.065487,1.6575,.024914,3.8077,-.031409,.988155],rtol=0,atol=[.005,.0000005,.00005,.0000005,.00005,.0000005,.0000005]))
 fields={'interest':1,'stock_gain':1,'market_gain':1,'hedge_gain':1,'trade_fee':-1,'market_fee':-1,'hedge_fee':-1,'roll':-1,'financing':-1,'borrow':-1,'borrow_penalty':-1,'post_delist_borrow':-1}
 rows=[]
 for k,sign in fields.items():
  d0,d1=[data(folder,'DAILY',[k])[k].sum() for folder in (Z,out)]
  rows.append(dict(field=k,FINAL=d0,S2=d1,contribution=sign*(d1-d0)))
 q=pd.DataFrame(rows);q.to_csv('NAV_BRIDGE.csv',index=False)
 test('NAV bridge',abs(q.contribution.sum()-v.end_nav.iloc[2])<1e-6,q.contribution.sum())
 test('paired_alpha',abs(read('PAIRED_NW5.json')['annual_alpha']-v.ff6_alpha_annual.iloc[2])<1e-12)
 before=read('LOCK.json')['sha256']|read('account_pre.json');after=locked()|{k:sha(k) for k in read('account_pre.json')}
 test('hashes',before==after,len(after));dump('AFTER.json',after)
 pd.DataFrame(checks).to_csv('TESTS.csv',index=False)
 mark('verify',['TESTS.csv','NAV_BRIDGE.csv','AFTER.json'])
 log('verification complete',len(checks))
if __name__=='__main__':main()
