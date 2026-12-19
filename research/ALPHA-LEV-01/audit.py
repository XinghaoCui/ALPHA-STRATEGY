import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from simulate import *
from statsmodels.api import OLS,add_constant
def read(n):return pd.read_csv(S/(n+'.csv'))
def write(n,a): pd.DataFrame(a).to_csv(S/(n+'.csv'),index=False,float_format='%.15g')
t=read('metrics').set_index('key');r=data('reference');M=read('months');q=read('returns')
def check(x,y,eps=1e-10):
 err=np.max(np.abs(np.asarray(x)-np.asarray(y)));assert err<eps,err
 return float(err)
def main():
 cal=inp('cal');dates=cal[1:,6].astype(int)
 assert (np.diff(dates)>0).all() and len(np.unique(inp('id')))==10663
 starts=inp('starts').astype(int)
 assert (np.array(pd.to_datetime(r.formation_date).dt.strftime('%Y%m%d').astype(int))==cal[starts[:-1],6]).all()
 check(r.v10,r.mkt*.1+.9*r.v0)
 check(r.v0,r.ls_net+r.rf*(r.free_cash+1.15*r.short_notional+.1*abs(r.futures_notional))-(r.rf+.005/12)*r.borrowing-r.borrow_fee-r.unborrowable_cost-r.futures_basis_roll_cost)
 check(r.margin_required,.15*r.gross_exposure+.1*abs(r.futures_notional))
 check(r.free_cash,1-r.long_notional-.15*r.short_notional-.1*abs(r.futures_notional))
 check(r.rf,[np.prod(cal[b+1:e+1,0]+1)-1 for b,e in zip(starts,starts[1:])])
 check(data('daily').nav,load('P5_anchor')[0].nav,.01)
 check(data('target_clock').sum_abs,pd.read_csv(B/'clock.csv').sum_abs)
 rows=[];extra=[];shock=[]
 for p in sorted(P.glob('*.npz')):
  k=p.stem;d,x,c,mix=load(k)
  with np.load(p) as f:assert str(f['stamp'])==sha(B/'account.c')+sha(B/'locks.json')
  z=t.loc[k];assert np.isfinite(d.to_numpy()).all()
  opening=np.r_[c[0],d.nav[:-1]];check(opening,d.open)
  cash=d.funded-d.loan
  e1=check((cash+d.long+d.recv+d.market)/opening,(d.short+d.due+d.nav)/opening)
  e2=check((cash-d.cash)/opening,0)
  e3=check(d.cash/opening,(np.r_[c[0],d.cash[:-1]]+d.interest-d.financing-d.rebate+d.hedge-d.roll-d.retired-d.borrow-(d.market-np.r_[0,d.market[:-1]]-d.mkt)-d.fees-d.impact-d.proxyFee-d.futuresFee+d.sell+d.newShort-d.buy-d.cover+d.receipt-d.payment+d.stock-(d.long-d.short-np.r_[0,(d.long-d.short)[:-1]])+d.buy+d.cover-d.sell-d.newShort+d.move-d.recv+d.due+np.r_[0,(d.recv-d.due)[:-1]]-d.receipt+d.payment)/opening)
  e4=check(d.H/opening,(d.nav-d.market-d.recv-d.margin)/opening)
  reserve=d.reserve+(1+c[2])*d.cover*(c[8]>=0)
  expected=np.zeros(2926)
  np.add.at(expected,cal[1:,3].astype(int),reserve)
  holds=np.cumsum(reserve.to_numpy()-expected[1:2725])
  e5=check(d.lag/opening,holds/opening)
  frozen=(1+c[2])*(d.short+d.locked)+.1*abs(d.future)+holds
  e6=check(d.Q/opening,(cash+(1-c[2])*d.long-frozen)/opening)
  e7=check(d.loan/opening,np.maximum(frozen-cash,0)/opening)
  check(d.traded/opening,(d.buy+d.sell+d.cover+d.newShort)/opening)
  check(d.financing/opening,np.r_[0,d.loan[:-1]]*c[3]/252/opening)
  check(d.interest/opening,np.r_[c[0],d.cash[:-1]]*cal[1:,0]/opening)
  check(d.fees/opening,c[4]*d.traded/opening)
  check(d.forced[1:],d.called[:-1])
  month=np.add.reduceat(d['fill'].values,starts[:-1])/d.demand.values[starts[:-1]]
  check(month,M.loc[M.key==k,'completion'])
  check(z.fill,d['fill'].sum()/d.demand.sum())
  check(z.mdd,np.min(d.nav/np.maximum.accumulate(np.r_[c[0],d.nav])[1:]-1))
  ret=np.expm1(np.add.reduceat(np.log((d.nav/d.open).values),starts[:-1]));check(ret,q[k])
  check(z.cagr,(d.nav.iloc[-1]/c[0])**(12/130)-1)
  assert z.screen==bool(z.fill>=.95 and month.min()>=.9 and np.minimum(d.H,d.Q).min()>=-.0001)
  assert z.strict==bool(z.screen and x[:,0].min()>=.99 and (x[:,1]-x[:,2]).max()<=1e-6 and d.pre.min()>=-.0001)
  rows.append([k,len(d),max(e1,e2,e3,e4,e5,e6,e7),max(abs(d.residual)),(d.loan>(1-c[2])*d.long+.0001).sum(),(d.pre<-.0001).sum(),z.screen,z.strict])
  if k in [tag(100,j) for j in grid]+['P5_'+tag(100,j) for j in grid]+['ewma100','matched_ewma100']:
   for day in [1,5,10]:
    h=d.loc[d.day==day].reset_index(drop=True)
    for m in [.15,.25,.35]:
     for a,b in [(0,0),(-.05,.15)]:
      S1=h.short*(1+b);L1=h.long*(1+a)
      n=h.nav+a*(h.long+h.market+h.future)-b*h.short
      H=n-h.market*(1+a)-h.recv-m*(L1+S1+h.locked)-.10*abs(h.future*(1+a))
      Q=H+h.due-h.locked-h.lag
      gap=np.minimum(H,Q)/h.nav
      shock.append([k,day,m,a,b,(gap<0).sum(),gap.min(),r.month[gap.idxmin()]])
      if day==1 and m==.35 and a!=0:check(gap,x[:,3+12*4+1])
   if k in [tag(100,j) for j in [1,1.5,2,3]]+['P5_'+tag(100,1.5),'ewma100','matched_ewma100']:
    d.insert(0,'date',dates);d.to_csv(S/(k+'_daily.csv'),index=False,float_format='%.15g')
  if k.startswith('ewma'):
   base=load(tag(int(c[0]/1e6),1))[0];ret=np.array(base.nav/base.open-1)
   expected=[]
   for b in starts[:-1]:
    if b<63:expected.append(1);continue
    v=np.sum([.06*.94**j*ret[b-j-1]**2 for j in range(63)])/(1-.94**63)
    expected.append(min(2,max(.75,.06/(252*v)**.5)))
   check(d.leverage.values[starts[:-1]],expected)
   for b in [125,1490,2400]:
    fake=ret.copy();fake[b:]=-.2
    for kind in ['rv','ewma','quarter','smooth','defense','cap15']:
     check(dynamic(fake,kind)[starts[:-1]<=b],load(kind+str(int(c[0]/1e6)))[0].leverage.values[starts[:-1][starts[:-1]<=b]])
 write('audit_paths',pd.DataFrame(rows,columns='key days relativeError pnlUSD overLimit daysPre screen strict'.split()))
 write('shock_grid',pd.DataFrame(shock,columns='key day margin longShock shortShock calls minRoom worstMonth'.split()))
 al=read('alpha');fac=pd.read_csv(U/'Pricing/results/factors.csv')
 for k in ['R1',tag(100,1),tag(100,1.5),'P5_'+tag(100,1.5),'ewma100']:
  for name,cols in [('FF6',fac.columns[1:7]),('A5R',fac.filter(regex='^A5R_').columns),('B5R',fac.filter(regex='^B5R_').columns)]:
   fit=OLS(q[k]-q.rf,add_constant(fac[cols])).fit(cov_type='HAC',cov_kwds={'maxlags':5,'use_correction':False})
   v=al[(al.key==k)&(al.model==name)&(al.lag==5)].iloc[0]
   check([v.alpha,v.se],[12*fit.params.iloc[0],12*fit.bse.iloc[0]])
   if k=='R1':
    hist=pd.read_csv(U/'Pricing/results/headline.csv')
    check(v.alpha*1e4,hist.loc[(hist.account=='ref')&(hist.model==name),'annual_bp'].iloc[0],1e-6)
 sol=pd.read_csv(U/'Data/solver.csv')
 assert len(sol)==260 and sol.accepted.all() and not sol.fallback.any() and sol.rechecked.max()<1e-11
 assert (sol.inner_LBFGS=='[]').all()
 stats=dict(paths=len(rows),days=len(rows)*2724,monthly=len(rows)*130,maxRelative=max(v[2] for v in rows),maxDollar=max(v[3] for v in rows),strict=int(t.strict.sum()),earliestDeliveryTooLate=int((cal[starts[:-1]+2,3]>cal[starts[:-1]+1,4]).sum()),historicalSolves=len(sol),maxSolverError=sol.rechecked.max(),callsHere=0,version=sys.version)
 (S/'audit.json').write_text(json.dumps(stats,indent=2),'utf8');print(stats)
if __name__=='__main__':main()



