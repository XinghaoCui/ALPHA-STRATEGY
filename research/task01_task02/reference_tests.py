"""Independent decimal examples. These checks cannot certify the local engine."""
from decimal import Decimal as D, getcontext
getcontext().prec = 36
z = D(0)
def bounds(c, l, s, f, b, p):
    c,l,s,f,b,p = (D(str(x)) for x in (c,l,s,f,b,p))
    free = c - D('1.15')*(s+b) - D('.1')*abs(f)
    q = free + D('.85')*l
    h = c + l - s - p - D('.15')*(l+s+b) - D('.1')*abs(f)
    if h-q != b-p:
        raise AssertionError("bridge")
    return h,q,free
def cost(f0,f):
    return D('.1')*abs(f) + D('.001')*abs(f-f0)
def check(label,got,want,tol='0.000000001'):
    if abs(got-D(str(want)))>D(tol):
        raise AssertionError((label,str(got),str(want)))
    print('PASS',label,str(got))
def main():
    h,q,free = bounds(120,0,0,0,100,0)
    check('old_eligibility_H',h,105)
    check('old_eligibility_Q',q,5)
    check('old_post_trade_Q',bounds('19.90',100,0,0,100,0)[1],'-10.10')
    check('old_post_trade_H',bounds('19.90',100,0,0,100,0)[0],'89.90')
    cap=min(h,q)/D('.151')
    check('max_continuous_stock',cap,'33.11258278146')
    check('Q_after_resize',q-D('.151')*cap,0)
    check('buy_100_free',bounds(0,100,0,0,0,0)[2],0)
    check('buy_100_H',bounds(0,100,0,0,0,0)[0],85)
    check('short_100_free',bounds(220,0,100,0,0,0)[2],105)
    check('after_payment_H',bounds(120,0,0,0,100,0)[0],105)
    check('after_release_Q',bounds(120,0,0,0,0,0)[1],120)
    check('H_binds',min(bounds(120,0,0,0,0,100)[:2]),20)
    check('future_old_overage',cost(D(100),-D('10.20')/D('.101'))-D('10.20'),'.10')
    for direction in [D(1),D(-1)]:
        old=direction*100
        check('reverse_exact',cost(old,-old),'10.20')
        check('close',cost(old,z),'.10')
        check('same',cost(old,old),'10')
        check('increase',cost(old,2*old),'20.10')
        check('reduce',cost(old,old/2),'5.05')
    h,q,free=bounds('921483.011864','470103.256719','481687.367912','13282.325498','13862.817790','14054.102718')
    for key,value,ref in [('H',h,'749668.549040'),('Q',q,'749859.833968'),('free',free,'350272.065757')]:
        check('20160502_'+key,value,ref,'0.000002')
    end=bounds('922311.475068','470103.256719','481687.367912','13282.325498','13862.817790','13960.678369')
    check('delta_H',end[0]-h,'921.887553')
    check('delta_Q',end[1]-q,'828.463204')
    print('REFERENCE_ONLY; local engine and full accounts require separate tests')
if __name__=='__main__':
    main()
