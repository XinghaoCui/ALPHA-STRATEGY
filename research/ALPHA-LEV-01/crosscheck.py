"""Independent NumPy stock book, no native code. No cash binding on selected accounts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from simulate import *
def check():
 day=inp('day');market=inp('market');cal=inp('cal');t=inp('target');starts=inp('starts').astype(int)
 W=np.load(A.parent/'pool/pool_100000000_187500000/weight.npy',allow_pickle=False)
 out=[];mt=[];f=[];advtest=[]
 for key in [tag(100,1),tag(100,1.5),tag(100,2),'P5_'+tag(100,1),'P5_'+tag(100,1.25),'P5_'+tag(100,1.5),'P5_'+tag(50,1.25)]:
  d,x,c,_=load(key)
  assert d.fraction.min()==1 and d.forced.max()==0
  shares=np.zeros(10663)
  for m,(b,end) in enumerate(zip(starts,starts[1:])):
   goal=d.open.iloc[b]*d.leverage.iloc[b]*(W[m] if key.startswith('P5') else .9*t[m,:,0])
   price=market[b,:,0];ref=day[b,:,0].copy()
   rem=np.divide(goal,price,out=np.zeros_like(goal),where=price>0)-shares
   unknown=(price<=0)&(goal!=0);rem[unknown]=0
   usd=np.abs(rem)*ref+unknown*np.abs(goal)
   np.testing.assert_allclose(usd.sum(),d.demand.iloc[b],atol=.0002,rtol=0)
   dead=np.zeros_like(unknown);noadv=np.ones_like(unknown);noquote=noadv.copy();initial=usd.copy()
   for k in range(b+1,end+1):
    split=day[k,:,1];dead|=day[k,:,3]>=0
    shares*=split;shares[dead]=0
    if k<=b+5:
     rem*=split;ref/=split
     ratio=[.4,.25/.6,.2/.35,2/3,1][k-b-1];plan=rem*ratio
     adv=np.nan_to_num(market[k-1,:,6]);noadv&=adv<=0
     avail=np.divide(adv*split,day[k-1,:,0],out=np.zeros_like(goal),where=day[k-1,:,0]>0)
     order=np.zeros_like(shares)
     for index,weight,part in [(2,.1,.001),(1,.9,.0075)]:
      ok=(market[k,:,index]>0)&(~dead)
      noquote&=~ok
      order+=np.where(ok,np.sign(plan)*np.minimum(np.abs(plan)*weight,part*avail),0)
     shares+=order;rem-=order
     np.testing.assert_allclose(abs(order)@ref,d['fill'].iloc[k-1],atol=.001,rtol=0)
    value=shares*day[k,:,0]
    np.testing.assert_allclose([value.clip(0).sum(),(-value).clip(0).sum()],[d.long.iloc[k-1],d.short.iloc[k-1]],atol=.001,rtol=0)
    if k==b+5:
     rest=abs(rem)*ref+unknown*usd
     code=np.select([unknown,dead,noadv,noquote],[0,1,2,3],default=4)
     mt.append([key,m,initial.sum(),rest.sum()]+[rest[code==j].sum() for j in range(5)])
    if k!=b+1:continue
    av=market[k,:,6];gross=abs(value).sum()
    score=np.where(value<=-.01,np.divide(-value,av,out=np.full_like(value,np.inf),where=av>0),-1);ii=np.argmax(np.where(score==score.max(),-value,-1))
    valid=(value<=-.01)&(av>0)
    jj=np.argmax(np.where(valid,score,-1))
    assert valid[jj]
    usdvalid=-value[jj];ontime=0;late2=0
    left=abs(value);delivered=0;px=day[k,:,0].copy();still=np.ones_like(unknown);today=left[ii];extra=0
    for h in range(k+1,k+6):
     still&=day[h,:,3]<0
     v=np.nan_to_num(market[h-1,:,6]);p=day[h-1,:,0]
     qty=np.divide(px*v,p,out=np.zeros_like(px),where=p>0)*still*(market[h,:,1]>0)
     px/=day[h,:,1]
     left=np.maximum(left-.0075*qty,0)
     if cal[h,3]<=cal[k,4]:delivered+=.00375*qty[ii];ontime+=.00375*qty[jj]
     if cal[h,3]<=cal[k,4]+2:extra+=.00375*qty[ii];late2+=.00375*qty[jj]
    advtest.append([key,m,usdvalid,min(ontime,usdvalid),min(late2,usdvalid),int(cal[k+1,3]>cal[k,4]),score[jj]])
    exit=1-left.sum()/gross
    np.testing.assert_allclose(exit,x[m,0],atol=1e-10,rtol=0)
    np.testing.assert_allclose([today,min(delivered,today)],x[m,1:3],atol=.0001,rtol=0)
    out.append([key,m,int(cal[k,6]),exit,int(cal[k+1,3]>cal[k,4]),today,min(delivered,today),min(extra,today),int(not(av[ii]>0)),left.sum()])
  print(key,'verified',flush=True)
 pd.DataFrame(advtest,columns='key m required delivered extra2 late dtl'.split()).to_csv(S/'valid_recall.csv',index=False)
 a=pd.DataFrame(out,columns='key m date exit late required delivered extra2 missingADV residual'.split())
 a.to_csv(S/'exit_check.csv',index=False)
 z=pd.DataFrame(mt,columns='key m usd remaining unknown event lackD price other'.split())
 z.to_csv(S/'residual.csv',index=False)
 print(a.groupby('key')[['late','required','delivered','extra2','missingADV']].sum().to_string())
 print(z.groupby('key').sum().to_string())
if __name__=='__main__':check()


