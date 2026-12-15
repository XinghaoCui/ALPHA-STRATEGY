from local import *
def nextday(d):
 j=days.searchsorted(pd.Timestamp(d),side='right')
 return days[j] if j<len(days) else pd.NaT
def visible(events,end,t,months=6):
 t=pd.Timestamp(t)
 if t<nextday(pd.Timestamp(end)+pd.DateOffset(months=months)):return None
 val=None
 for d,kind,num,scale in sorted(events):
  if nextday(d)>t:break
  if kind=='void':val=None
  if kind in ('original','restate') and pd.notna(num):val=num*scale/1e6
 return val
def tests():
 e=[('2005-12-01','original',1335,1e6),('2006-08-04','void',None,1),('2006-12-29','restate',1328,1e6)]
 end='2005-09-24'
 dates=['2006-06-30','2006-09-29','2007-01-31']
 f=lambda a,t:visible(a,end,t)
 t=dates[0]
 o={'three_events':[f(e,d) for d in dates]==[1335,None,1328],'12M_void':visible(e,end,dates[1],12)==None,
 'governance':f(e+[('2006-04-10','governance',2,1e6)],t)==1335,
 'units':f([('2005-12-01','original',1335000,1e3)],t)==1335,
 'null':f([('2005-12-01','original',None,1e3)],t)==None,'no_filing':f([],t)==None,
 '53_week':visible(e,'2005-10-01','2006-03-31')==None,
 'mutation_prefix':all(f(e,d)==f(e[:2]+[('2006-12-29','restate',99999,1e6)],d)==f(e[:j+1],d) for j,d in enumerate(dates[:2])),
 'append':all(f(e,d)==f(e+[('2007-02-01','restate',5,1e6)],d) for d in dates)}
 assert all(o.values());dump(o,'offline.json');print(o)
if __name__=='__main__':tests()
