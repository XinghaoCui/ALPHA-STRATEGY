import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from simulate import *
def save(a,k):pd.DataFrame(a).to_csv(S/(k+'.csv'),index=False,float_format='%.15g')
ref=data('reference');months=ref.month.values;rf=ref.rf.values
factors=pd.read_csv(U/'Pricing/results/factors.csv')
assert np.array_equal(months,factors.month)
ff=factors.columns[1:7].tolist()
mods={'FF6':ff,'A5R':list(factors.filter(regex='^A5R_')),'B5R':list(factors.filter(regex='^B5R_')),'FF6_AP':ff+['AP10_B'],'FF6_A5_AP':ff+list(factors.filter(regex='^A5R_'))+['AP10_B']}
def pricing(k,ex):
 rows=[]
 for n,cols in mods.items():
  x=np.c_[np.ones(130),factors[cols].values]
  inv=np.linalg.inv(x.T@x);coef=inv@x.T@ex
  u=(ex-x@coef)*(x@inv[:,0])
  for lag in (3,4,5):
   v=u@u+2*sum((1-i/(lag+1))*(u[i:]@u[:-i]) for i in range(1,lag+1))
   se=12*np.sqrt(v);alpha=12*coef[0]
   rows.append(dict(key=k,model=n,lag=lag,alpha=alpha,se=se,t=alpha/se,lo=alpha-1.96*se,hi=alpha+1.96*se,beta=coef[1]))
 return rows
def dd(r):
 w=np.cumprod(np.r_[1,1+np.array(r)])
 return (w/np.maximum.accumulate(w)-1)[1:]
def es(r):return r[r<=np.quantile(r,.05)].mean()
def perf(k,r,dr=None):
 r=np.asarray(r);e=r-rf;v=np.log1p(r).mean()*12;draw=dd(r if dr is None else dr)
 z=dict(key=k,net=12*r.mean(),excess=12*e.mean(),vol=r.std(ddof=1)*12**.5,sharpe=e.mean()/e.std(ddof=1)*12**.5,sortino=e.mean()/np.minimum(0,e).dot(np.minimum(0,e))**.5*(12*130)**.5,wealth=(1+r).prod(),cagr=np.expm1(v),mdd=draw.min(),monthDD=dd(r).min(),calmar=np.expm1(v)/-draw.min(),es=es(r),worst=r.min(),worstMonth=months[r.argmin()],hit=(r>0).mean(),tailMarket=np.mean(r[factors.mktrf<=factors.mktrf.quantile(.05)]<=np.quantile(r,.05)))
 for g in [3,10,25,50]:z['ce'+str(g)]=np.mean((1+r)**(1-g))**(12/(1-g))-1
 for key,q in [('early',r[:59]),('late',r[59:])]:z[key]=np.expm1(np.log1p(q).mean()*12)
 if dr is not None:z.update(worstDay=min(dr),dailyES=es(dr))
 return z
def calculate():
 metrics=[];price=[];series={};mm=[];st=[];config=[]
 for name,r in [('R1',ref.v10.values),('P5_history',data('accounts').implementation.values)]:
  metrics.append(perf(name,r));price.extend(pricing(name,r-rf));series[name]=r
 for p in sorted(P.glob('*.npz')):
  k=p.stem;d,x,c,mix=load(k)
  g=d.groupby('month')
  op=g.open.first().values;end=g.nav.last().values;nav=d.nav
  r=end/op-1;series[k]=r;dr=(d.nav/d.open-1).values
  a=perf(k,r,dr);price.extend(pricing(k,r-rf))
  costs=g['fees impact borrow retired financing rebate roll proxyFee futuresFee timing traded'.split()].sum().values/op[:,None]
  a.update(dict(zip('fee impact borrow retired finance rebate roll proxyFee futuresFee timing turnover'.split(),costs.mean(0)*12)))
  z=g[['demand','fill','orders','blocked','targetOver','unsized','exceptions']].sum().reset_index(drop=True)
  z['completion']=z['fill']/z.demand
  gross=(d.long+d.short+d.market+d.future.abs())/nav
  employed=1-d.free/nav
  breach=(d.H<-.0001)|(d.Q<-.0001)
  a.update(A=c[0]/1e6,h=c[1],lev=g.leverage.first().mean(),nominal=c[0]*d.leverage.iloc[0]/1e6,gross=gross.mean(),sGross=((d.long+d.short)/nav).mean(),netStock=((d.long-d.short)/nav).mean(),netDelta=((d.long-d.short+d.market+d.future)/nav).mean(),beta=((d.beta+d.market+d.future)/nav).mean(),avgLoan=(d.loan/nav).mean(),loanDays=(d.loan>.0001).sum(),maxLoan=(d.loan/nav).max(),peakLag=(d.lag/nav).max(),maxUtil=(d.margin/(nav-d.market-d.recv)).max(),margin=(d.margin/nav).mean(),collateral=((1+c[2])*(d.short+d.locked)/nav).mean(),employed=employed.mean(),roc=a['excess']/employed.mean(),rog=a['excess']/gross.mean(),breaches=breach.sum(),negativeH=(d.H<-.0001).sum(),negativeQ=(d.Q<-.0001).sum(),forced=d.forced.sum(),preGap=(d.pre<-.0001).sum(),minPre=(d.pre/nav).min(),minQ=(d.Q/nav).min(),minH=(d.H/nav).min(),shortfallUSD=max(0,-min(d.Q.min(),d.H.min())),fill=d['fill'].sum()/d.demand.sum(),minFill=z.completion.min(),exit5=x[:,0].min(),recall=(x[:,1]-x[:,2]>1e-6).sum(),recallAmount=x[:,1].sum(),delivered=x[:,2].sum(),blocked=d.blocked.sum(),avgOrder=d.demand.sum()/d.orders.sum(),participation=d.participation.max(),exceptions=d.exceptions.sum()/d['fill'].sum(),missing=(d.missing/nav).mean(),unpriced=d.unsized.sum()/d.demand.sum(),turnOneWay=a['turnover']/2,daysLimited=(d.fraction<1-1e-10).sum(),breachUSD=d.targetOver.sum(),worstDate=int(inp('cal')[1+dr.argmin(),6]),residual=abs(d.residual).max())
  a['grossReturn']=a['net']+sum(a[w] for w in 'fee impact borrow retired finance rebate roll proxyFee futuresFee'.split())
  a['screen']=a['fill']>=.95 and a['minFill']>=.90 and a['breaches']==0
  a['strict']=a['screen'] and a['exit5']>=.99 and a['recall']==0 and a['preGap']==0
  metrics.append(a)
  z['key']=k;z['month']=months;z['open']=op;z['close']=end;z['net']=r;z['lev']=g.leverage.first().values;z['exit5']=x[:,0];z['recall']=x[:,1];z['deliver']=x[:,2]
  for j,n in enumerate(['core','ibes','neiss','model']):z[n]=mix[:,j]
  mm.append(z)
  for j,t in enumerate(['price','funding','joint','thin','feedback']):
   frame=pd.DataFrame(x[:,3+12*j:15+12*j],columns=TAIL);frame['month']=months;frame['key']=k;frame['case']=t;st.append(frame)
  config.append([k]+list(c))
 save(pd.DataFrame(config,columns='key usd days haircut spread fee impact borrow volume settle rebate locate buffer'.split()),'config')
 save(pd.concat(mm),'months');save(price,'alpha')
 s=pd.concat(st);save(s,'stress_paths')
 z=s.groupby(['key','case']).agg(calls=('initialRoom',lambda r:(r<0).sum()),active10=('pending','sum'),gap10=('finalRoom',lambda r:(r<0).sum()),minRoom=('minRoom','min'),worst=('finalReturn','min'),loss=('finalReturn','mean'),maxFees=('costs','max'),avgFees=('costs','mean'),sold5=('sold5','mean'),sold10=('sold10','mean'),days=('days','mean')).reset_index()
 save(z,'stress')
 met=pd.DataFrame(metrics);save(met,'metrics');save(pd.DataFrame(dict(month=months,rf=rf,**series)),'returns')
 return met.set_index('key'),series
def additional(tab,series):
 a=data('attribution')
 v=(a.pivot(index='month',columns='leg',values='excess')[['core','ibes','neiss','ipca']].values*.9)
 np.testing.assert_allclose(v.sum(1),.9*(ref.v0-rf),atol=1e-12)
 q=v.sum(1);rc=np.cov(v.T)@np.ones(4)/q.var(ddof=1)
 legs=[];w=tab.loc[tag(100,1.5)]
 for j,k in enumerate(['core','ibes','neiss','model']):
  d=a[a.leg==('ipca' if j==3 else k)]
  u=tab.loc[k+'0.2'];l=tab.loc[k+'-0.2'];b=tab.loc[k+'-1']
  legs.append(dict(leg=k,budget=d.weight.mean(),gross=d.gross_held.mean()*.9,vol=v[:,j].std(ddof=1)*12**.5,rc=rc[j],contribution=12*v[:,j].mean(),borrow=d.borrow_with_penalty.mean()*10.8,fees=d.trade.mean()*10.8,cost_share=(d.borrow_with_penalty.sum()+d.trade.sum())/d.gross_profit.sum(),minusCAGR=w.cagr-b.cagr,minusSharpe=w.sharpe-b.sharpe,dRet=(u.net-l.net)/.4,dCost=((u.grossReturn-u.net)-(l.grossReturn-l.net))/.4,dCapital=(u.employed-l.employed)/.4,dVol=(u.vol-l.vol)/.4,dGross=(u.gross-l.gross)/.4,dFill=(u.fill-l.fill)/.4))
 save(legs,'legs')
 vv=pd.DataFrame(v,columns=['core','ibes','neiss','model']);vv['month']=months;vv['allDown']=(v<0).all(1);vv['active']=q
 for k in [1,1.5,2,3]:vv[str(k)]=series[tag(100,k)]
 save(vv,'sleeve_months')
 t=inp('target')
 capital=pd.DataFrame(dict(month=months,long=.9*ref.long_notional,short=.9*ref.short_notional,future=.9*ref.futures_notional,market=.1,stock=.9*ref.gross_exposure,net=.9*ref.net_exposure,loan=.9*ref.borrowing,free=.9*ref.free_cash,margin=.9*ref.margin_required,employed=.1+.9*ref.margin_actual,restricted=.9*(1.15*ref.short_notional+.1*abs(ref.futures_notional)),cash=.9*(1-ref.net_exposure),targetBeta=.9*(t[:,:,0]*t[:,:,1]).sum(1)+.1+.9*inp('future')))
 capital['gross']=capital.stock+.1+abs(capital.future);capital['delta']=capital.net+.1+capital.future
 save(capital,'reference')
 raw=ref.v10+.9*(ref.trade_cost+ref.borrow_fee+ref.unborrowable_cost+ref.futures_basis_roll_cost+ref.financing_cost)
 bridge=[]
 for l in grid:
  r=tab.loc[tag(100,l)]
  b=dict(lev=l,ideal=12*(rf+l*(raw-rf)).mean(),linearOnly=12*(rf+l*(raw-.9*ref.trade_cost-rf)).mean(),formalScale=12*(rf+l*(ref.v10-rf)).mean(),idealVol=np.std(rf+l*(raw-rf),ddof=1)*12**.5,limited=tab.loc[f'gross_{l:g}'].net,noImpact=tab.loc[f'linear_{l:g}'].net if l!=.75 else np.nan,noFee=tab.loc[f'nofee_{l:g}'].net if l!=.75 else np.nan,noSpread=tab.loc[f'nospread_{l:g}'].net if l!=.75 else np.nan)
  bridge.append({**b,**r.to_dict()})
 b=pd.DataFrame(bridge)
 for var in ['vol','employed','gross','lev']:b['dNet_'+var]=b.net.diff()/b[var].diff()
 b['dCost']=(b.grossReturn-b.net).diff()/b.lev.diff();save(b,'frontier')
 pairs=[];rng=np.random.default_rng(1219)
 take=((rng.integers(0,130,(4000,22,1))+np.arange(6))%130).reshape(4000,-1)[:,:130]
 def compare(a,b):
  v=series[a];w=series[b]
  for metric in ['growth','mean','SR']:
   def fun(y,r):
    return np.expm1(12*np.log1p(y).mean(-1)) if metric=='growth' else 12*y.mean(-1) if metric=='mean' else (y-r).mean(-1)*np.sqrt(12)/(y-r).std(-1,ddof=1)
   draws=fun(v[take],rf[take])-fun(w[take],rf[take]);lo,hi=np.quantile(draws,[.025,.975])
   pairs.append(dict(key=a,base=b,metric=metric,estimate=fun(v,rf)-fun(w,rf),lo=lo,hi=hi,positive=(draws>0).mean()))
 for p in ['','P5_']:
  for a in [1,10,50,100,250]:
   for l in grid:
    if l!=1:compare(p+tag(a,l),p+tag(a,1))
 for k in series:
  if 'matched_' in k:compare(k[8:],k)
 for k in ['budget','liquidity','P5_'+tag(100,1.5)]:compare(k,tag(100,1.5))
 save(pairs,'paired')
 mix=[]
 for a in [1,10,100]:
  for l in [1,1.5,2]:
   if a==1:continue
   d1=load(tag(a,l,1))[0]
   for h in [5,10]:
    d=load(tag(a,l,h))[0]
    mix.append(dict(A=a,lev=l,h=h,waitCurrency=d.timing.sum(),day1Gap=(series[tag(a,l,h)]-series[tag(a,l,1)]).mean()*12,impactSaved=tab.loc[tag(a,l,1)].impact-tab.loc[tag(a,l,h)].impact,firstFill=d[d.day==1]['fill'].sum()/d.demand.sum(),completion=d['fill'].sum()/d.demand.sum()))
 save(mix,'delay')
 print('allDown',vv[vv.allDown].to_string(index=False),'diversification',sum(r['vol'] for r in legs)/np.std(q,ddof=1)/np.sqrt(12))
if __name__=='__main__':additional(*calculate())

