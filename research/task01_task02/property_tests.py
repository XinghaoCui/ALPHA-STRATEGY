"""Independent piecewise cost and dual-capacity oracle, no external data."""
from itertools import product
from admission import hedge,execute,tools
from ledger import pb
import numpy as np

def run():
    n=m=0
    worst=0.
    for old,target,pool in product([-200.,-100.,0.,100.,200.],[-500.,-100.,-20.,0.,20.,100.,500.],
                                    [-1.,0.,.05,.1,2.,9.999,10.,10.1,10.19,10.2,10.21,20.,40.,51.]):
        # From zero for a reversal, from old for a same-side increase.
        cost=lambda v:abs(v)/10+abs(v-old)/1000
        floor=0. if old*target<=0 else (target if abs(target)<abs(old) else old)
        low,high=floor,target
        for _ in range(80):
            mid=(low+high)/2
            if cost(mid)>pool:high=mid
            else:low=mid
        fill=hedge(old,target,pool)
        assert abs(low-fill)<1e-10,(old,target,pool,low,fill)
        assert cost(fill)<=max(pool,cost(floor))+1e-12
        worst=max(worst,abs(low-fill))
        n+=1
    for c,b,p,f in product([0.,10.,100.,120.,300.],[0.,50.,100.],[0.,4.,110.],[-40.,0.,25.]):
        for due in sorted(set([0.,p])):
            x=np.array([[10.,-10.,0.,0.]])
            req=np.array([[-12.,15.,90.,-70.]])
            marks=np.ones(4);eligible=marks>0
            diag={}
            fill,fees=execute(x,req,marks,eligible,c,f,b,p,due,diag)
            q0=c-1.15*b-.1*abs(f)-.02
            cap=min(q0-due,q0+b-p)
            scale=max(0.,min(1.,cap/(167*.151)))
            np.testing.assert_allclose(fill[0],[-10-2*scale,10+5*scale,90*scale,-70*scale],rtol=0,atol=1e-10)
            end=c-fees.sum()-fill.sum()
            stock=(x+fill)[0]
            q=end+.85*stock.clip(min=0).sum()-1.15*((-stock).clip(min=0).sum()+b)-abs(f)/10
            assert min(q-due,q+b-p)>=min(0.,cap)-1e-10
            assert abs(pb(end-due-1.15*b,stock,f,marks,0.)[3]-max(0.,due-q))<1e-10
            m+=1
    print('PASS hedge',n,'max delta',worst,'PASS stock',m)
if __name__=='__main__':run()
