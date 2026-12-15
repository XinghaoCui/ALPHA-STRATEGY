from common import *
sys.path.insert(0,str(F))
from run_final import load_inputs, FINAL
from final_account import account
from run_ledger02 import TOL,INITIAL
import pyarrow.parquet as pq
Z=F/'artifacts';out=B/'S2_account'
def path(folder,part):return folder/(FINAL+'_'+part+'.parquet')
def data(folder,part,cols=None):return pd.read_parquet(path(folder,part),columns=cols)
def mapping():
 extra=R.parents[1]/'src/alpha_lab/inference.py'
 p=Path('account_pre.json')
 h={str(extra):sha(extra)}
 if p.exists():assert read(p)==h
 else:dump(p,h)
 fixed=csv(U/'V10_FROZEN_BUDGET.csv',index_col=0,parse_dates=True)
 ow=csv(P/'artifacts/OWN_RISK_W5.csv',index_col=0,parse_dates=True)
 instr=pd.read_parquet(P/'artifacts/REFINE02_V10_TARGET_INSTRUCTIONS.parquet')
 k=instr.leg.eq('K9');q=instr[k].copy()
 assert q.action.eq('target').all() and q.date.equals(q.formation) and len(q)==341313
 assert set(instr.loc[instr.action.eq('warm_start_shares'),'leg'])=={'Modified_WQ40Q','NEISSQ'}
 first=data(Z,'DAILY').iloc[0]
 assert first.before==INITIAL and first.formation==fixed.index[0]
 iv=pd.read_parquet(path(Z,'INVENTORY'),filters=[('date','=',first.date)],columns=['prev_shares','prior_mark'])
 init_stock=iv.prev_shares@iv.prior_mark
 assert abs(first.cash_open+init_stock-INITIAL)<1e-7
 orders=data(Z,'ORDERS',['formation','date','permno','ref_price','ipca_target_shares','ipca_drifted_shares','reason'])
 assert orders[orders.date.eq(first.date)].ipca_drifted_shares.abs().max()==0
 nav=data(Z,'DAILY').groupby('formation').before.first()
 idx=['formation','permno']
 def attach(tag):
  r=pd.read_parquet(tag+'/pred.parquet',columns=['t','permno','weight']).rename(columns={'t':'formation'})
  return r[r.formation.ge(fixed.index[0])].set_index(idx).weight
 g=q.set_index(idx)
 g['S0']=attach('S0')
 assert g.S0.notna().all()
 g['fixed_scale']=g.date.map(fixed.ipca)*.9
 err=(g.S0*g.fixed_scale-g.new).abs().max();assert err<1e-12,err
 g['budget_usd']=g.date.map(nav)*.9*g.date.map(ow.ipca)
 g=g.join(orders.set_index(idx).drop(columns='date'),validate='1:1')
 g['S0_usd']=g.S0*g.budget_usd
 g['order_usd']=g.ipca_target_shares*g.ref_price
 ok=g.ref_price.gt(0)
 err2=(g.S0_usd-g.order_usd).abs()[ok].max()
 assert err2<1e-7,err2
 gate=dict(starting_ipca_shares=0,initial_stock=init_stock,initial_cash=first.cash_open,first_date=str(first.date),mapped=len(g),scaled_max=err,order_matches=int(ok.sum()),unpriced_or_no_order=int((~ok).sum()),order_max_usd=err2)
 log(gate)
 if not ready('S2'):return
 assert ready('S0R') and ready('S1')
 for tag in ['S0R','S2']:g[tag]=attach(tag)
 assert g[['S0R','S2']].notna().all().all()
 assert (g.S0R-g.S0).abs().max()<=1e-12
 diff=g.S2-g.S0R
 g['delta_usd']=diff*g.budget_usd
 g['delta_shares']=g.delta_usd/g.ref_price.where(ok)
 g['material']=ok&diff.abs().gt(1e-12)&g.delta_shares.abs().gt(TOL)&g.reason.isin(['complete','PB_margin'])
 gate.update(max_delta_weight=diff.abs().max(),material_rows=int(g.material.sum()),max_shares=g.delta_shares.abs().max(),max_dollar=g.delta_usd.abs().max(),warm_start_delta=0,run=bool(g.material.any()),tolerance=TOL)
 log('S2 gate',gate);dump('GATE.json',gate);save(g.reset_index(),'S2_executable.parquet')
 if not gate['run']:return
 instr.loc[k,'new']=(g.S2*g.fixed_scale).to_numpy()
 save(instr,'S2_instructions.parquet')
 return instr
def main():
 if ready('account'):return
 instr=mapping()
 if instr is None:return
 out.mkdir(exist_ok=True)
 assert not (out/'COMPLETE').exists()
 market,original,fixed,w,vendor=load_inputs()
 assert instr.drop(columns='new').equals(original.drop(columns='new')) and instr[~instr.leg.eq('K9')].equals(original[~original.leg.eq('K9')])
 log('S2 start FINAL engine, independent output')
 account('FINAL','V10_ACCOUNT',market,instr,fixed,w,out,vendor)
 assert len(data(out,'DAILY'))==2724
 mark('account',[*out.glob('FINAL_V10_ACCOUNT_*.parquet'),'S2_instructions.parquet','S2_executable.parquet','GATE.json'])
 (out/'COMPLETE').write_text('S2\n');log('S2 ledger complete')
if __name__=='__main__':main()
