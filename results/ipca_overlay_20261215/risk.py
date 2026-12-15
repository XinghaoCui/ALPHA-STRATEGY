"""Box-constrained minimum variance on the two sides of an existing stock book."""
import numpy as np
from scipy.optimize import minimize


def balance(w, d, exposures):
    # Work in absolute positions. K latent returns and two side constraints
    # give an 8-dimensional dual instead of a dense thousands-by-thousands QP.
    x0 = np.abs(w)
    bounds = .5*x0, 1.5*x0
    sides = np.column_stack((w>0, w<0)).astype(float)
    load = np.sign(w)[:,None]*exposures
    k = load.shape[1]
    z = np.column_stack((load,sides))
    target = np.r_[np.zeros(k), sides.T@x0]
    ridge = np.diag(np.r_[np.ones(k),0.,0.])
    if not ((target[-2:]>0).all() and (d>0).all() and (x0>0).all()):
        raise ValueError("degenerate book")
    # Precondition using the Hessian without the position bounds.
    transform = np.linalg.inv(np.linalg.cholesky((z.T/d)@z + ridge)).T
    a, b, h = z@transform, transform.T@target, transform.T@ridge@transform

    def dual(u):
        cost = a@u
        x = np.clip(-cost/d, *bounds)
        hu = h@u
        return (.5*hu@u + b@u - (.5*d*x+cost)@x, hu + b - a.T@x)

    opt = minimize(dual, -b, jac=True, method="BFGS", options={"gtol":1e-13,"maxiter":500})
    u = opt.x
    # Refine and certify the KKT conditions independently of the solver status.
    for _ in range(12):
        x = np.clip(-(a@u)/d, *bounds)
        free = (x>bounds[0]) & (x<bounds[1])
        grad = dual(u)[1]
        if np.max(abs(grad)) < 1e-15:
            break
        step = np.linalg.lstsq(h + (a[free].T/d[free])@a[free], grad, rcond=None)[0]
        if np.linalg.norm(dual(u-step)[1])>=np.linalg.norm(grad):
            break
        u -= step
    coef = transform@u
    x = np.clip(-(z@coef)/d,*bounds)
    net_error = np.max(abs(sides.T@(x-x0)))
    marginal = d*x + load@(load.T@x) + sides@coef[k:]
    kkt = np.max(abs(x-np.clip(x-marginal/d,*bounds)))
    if not (net_error < 1e-9 and kkt < 1e-9 and np.isfinite(x).all()):
        raise ValueError(("unverified QP",net_error,kkt,opt.message))
    return np.sign(w)*x,net_error,kkt


def tilt(book,p,load,d,fallback,kind):
    gross = np.abs(book).sum()
    active = book[p]!=0
    idx = p[active]
    w, f = book[idx],load[active]
    var = d[idx]
    if kind=="raw":
        x, err, kkt = w,0.,0.
    else:
        if kind not in ("diag","full"):
            raise ValueError(kind)
        x, err, kkt = balance(w,var,f if kind=="full" else f[:,:0])
    delta = np.zeros_like(book)
    delta[idx] = x-w
    systematic = lambda v: float(np.square(v@f).sum())
    residual = lambda v: float((v*var)@v)
    before = systematic(w)+residual(w)
    after = systematic(x)+residual(x)
    if ((kind=="full" and after > before+1e-13) or
        (kind=="diag" and residual(x)>residual(w)+1e-13)):
        raise ValueError("objective increased")
    return delta, dict(gross=gross,covered=np.abs(w).sum(),fallback=np.abs(w[fallback[idx]]).sum(),
        common_before=systematic(w),common_after=systematic(x),idio_before=residual(w),
        idio_after=residual(x),shift=np.abs(delta).sum(),max_rel=np.max(abs((x-w)/w)),
        side_error=err,kkt=kkt)


def test():
    # Compare to an independent dense QP on a small long/short book.
    rng = np.random.default_rng(714)
    w = np.r_[rng.uniform(.01,.1,12),-rng.uniform(.01,.12,11)]
    d = rng.uniform(.0025,.04,len(w))
    f = rng.normal(0,.045,(len(w),6))
    for a in (f,f[:,:0]):
        x,_,_ = balance(w,d,a)
        cov = np.diag(d) + a@a.T
        sides = np.stack([w>0,w<0]).astype(float)
        dense = minimize(lambda v: 1e4*v@cov@v,w,jac=lambda v:2e4*cov@v,method="SLSQP",
            constraints=dict(type="eq",fun=lambda v:sides@(v-w),jac=lambda v:sides),
            bounds=list(zip(w-.5*abs(w),w+.5*abs(w))),options={"ftol":1e-12,"maxiter":500})
        np.testing.assert_allclose(x,dense.x,atol=2e-6,rtol=0)
        np.testing.assert_allclose(sides@x,sides@w,atol=1e-10,rtol=0)
    adj,_ = tilt(w,np.arange(20),f[:20],d,np.zeros(len(w),bool),"full")
    np.testing.assert_array_equal(adj[20:],0.)
    print("Independent dense QP and uncovered positions passed")
