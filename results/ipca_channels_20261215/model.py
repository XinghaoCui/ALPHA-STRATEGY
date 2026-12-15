"""Full cross-sectional OLS and instrumented PCA. No portfolio ranking on development returns."""
from dataclasses import dataclass
from unittest.mock import patch
import numpy as np
import pandas as pd
import characteristics as ch
from factor_eval import forward_returns_delayed
from walkforward_protocol import return_realization_dates
from ipca_kselect import InstrumentedPCA, fit_ipca
from ipca_portfolio import clean_D, fm_ols_b, tangency_ls, D_FLOOR
from ipca_full import covf_stable
from results.ipca_channels_20261215.financial import corrected

GROUPS = dict(price=["size","mom","rev"], value=["bm","ep"],
              profit=["gp","accr","roe","roa","cfo_at","ato","pm","accr_bs"],
              invest=["ag","capx_at","rd_at"], issue=["issuance","lev"])
SPECS = ("four_iv","financial","dynamic","once","expanding","rolling60","selected",
         *("no_"+g for g in GROUPS))
EDGES = [("four_iv","financial")]+[("financial",s) for s in SPECS[2:]]


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


@dataclass
class Risk:
    gamma: np.ndarray
    cov: np.ndarray
    d: np.ndarray
    fallback: np.ndarray
    median: float


def risk(train,names,cols,k,tag,log,limit=100):
    # Observe the actual package stopping rule without changing inputs or estimates.
    step = InstrumentedPCA._ALS_fit_portfolio
    history = []
    def observe(self,*args,**kwargs):
        g,f = step(self,*args,**kwargs)
        history.append((g.copy(),f.copy()))
        return g,f
    with patch.object(InstrumentedPCA,"_ALS_fit_portfolio",observe):
        model,g,_,cf,ds = fit_ipca(train,names,k,limit)
    cf,ridge = covf_stable(cf,k)
    need(len(history)>=2 and np.linalg.eigvalsh(cf).min()>0,"IPCA fit")
    update = max(np.abs(x-y).max() for x,y in zip(history[-2],history[-1]))
    raw = ds.reindex(cols).to_numpy(float)
    med = np.nanmedian(raw)
    log.append(dict(spec=tag,k=k,n=len(train),months=train.t.nunique(),securities=len(ds),
                    median=med,iterations=len(history),last_update=update,converged=update<=model.iter_tol,
                    ridge=ridge,condition=np.linalg.cond(cf)))
    return Risk(g,cf,clean_D(raw),~np.isfinite(raw),med)


def weights(x,beta,r,pos,var=None):
    d = r.d[pos] if var is None else var
    w = tangency_ls(x@beta,x@r.gamma,r.cov,d)
    need(np.isfinite(w).all() and abs(np.abs(w).sum()-1)<1e-10,"target")
    return w


def build(d,dates,rawpath):
    fwd = forward_returns_delayed(d)
    known = return_realization_dates(d.rebal,d.close.index,lag=1)
    cols = d.close.columns
    chars = ch.all_chars_ext(d)
    names = list(chars)
    need(sorted(sum(GROUPS.values(),[]))==sorted(names) and len(names)==18,"features")
    def panel(data):
        _,complete,n,_ = ch.build_panel(d,fwd,data)
        need(n==names and not complete.duplicated(["t","permno"]).any(),"panel keys")
        z = ch.standardize(complete,n)
        z = z[z.t.map(known).notna()].copy()
        need(np.isfinite(z[n]).all().all() and z.t.max()==dates[-1],"panel")
        return z
    def training(z):
        fit = z[z.t.lt("2007-01-01") & z.t.map(known).le("2007-01-31")
                & np.isfinite(z.ret)].reset_index(drop=True)
        need((len(fit),fit.permno.nunique(),fit.t.nunique())==(183127,4778,65)
             and known.loc[fit.t].max()==pd.Timestamp("2007-01-03"),"support")
        return fit
    original = panel(chars)
    train = training(original)
    log = []
    oldrisk = risk(train,names,cols,9,"four_iv",log)
    oldb = fm_ols_b(train,names)
    arc = pd.read_csv(rawpath,parse_dates=["date"],usecols=["date","permno","target_weight"])
    arc = arc[arc.date.isin(dates)].set_index(["date","permno"],verify_integrity=True)
    old = np.zeros((len(dates),len(cols)+1))
    count,err = 0,0.
    for j,(t,g) in enumerate(original[original.t.isin(dates)].groupby("t")):
        p = cols.get_indexer(g.permno)
        w = weights(g[names].to_numpy(float),oldb,oldrisk,p)
        ref = arc.loc[t].target_weight
        need(dates[j]==t and min(p)>=0 and len(ref)==len(g),"original membership")
        diff = np.max(np.abs(ref.loc[g.permno].to_numpy()-w))
        need(diff<1e-9,"original targets")
        old[j,p] = w
        err = max(err,diff)
        count += len(g)
    need(count==len(arc) and (old!=0).any(axis=1).all(),"original support")
    print("Reproduced raw K9",count,err,flush=True)
    fixed,info = corrected(d,chars)
    z = panel(fixed)
    pd.testing.assert_frame_equal(original[["t","permno","ret"]],z[["t","permno","ret"]])
    train = training(z)
    change = (z[names]-original[names]).abs().gt(1e-12).any(axis=1)
    info.update(original_target_n=count,original_target_max_error=float(err),
                train_z_rows=int((change & z.t.isin(train.t) & np.isfinite(z.ret)).sum()),
                post_z_rows=int((change & z.t.isin(dates)).sum()))
    need(info["train_z_rows"]>0,"no financial correction")
    return z,train,names,known,old,info,log


def fit_set(train,names,cols,log):
    risks = {}
    rank = {str(t.date()):int(np.linalg.matrix_rank(g[names].to_numpy(float)))
            for t,g in train.groupby("t")}
    for k in (9,*[i for i in range(1,19) if i!=9]):
        tag = f"k{k:02d}"
        try:
            r = risk(train,names,cols,k,tag,log)
        except (np.linalg.LinAlgError,ValueError) as err:
            if k==9 or (not isinstance(err,np.linalg.LinAlgError)
                        and str(err)!="Γ/F 含非有限值（病态拟合）"):
                raise
            log.append(dict(spec=tag,k=k,n=len(train),months=train.t.nunique(),
                            securities=train.permno.nunique(),error=str(err)))
        else:
            if min(rank.values())>=k:
                risks[tag] = r
            else:
                log[-1]["error"] = "Not identified in every training cross section"
        log[-1]["min_rank"] = min(rank.values())
        log[-1]["rank_deficient_months"] = sum(v<k for v in rank.values())
        print(tag,log[-1].get("error",log[-1].get("last_update")),flush=True)
    need("k09" in risks and len(risks)>=2,"no K comparison")
    b = fm_ols_b(train,names)
    betas = {"financial":b}
    for group,drop in GROUPS.items():
        keep = [i for i,x in enumerate(names) if x not in drop]
        coef = np.zeros(len(names))
        coef[keep] = fm_ols_b(train,[names[i] for i in keep])
        betas["no_"+group] = coef
    return dict(sorted(risks.items())),betas


def dynamic(resid,idx,r,p):
    sample = resid[idx[-60:]][:,p]
    n = np.isfinite(sample).sum(0)
    eligible = n>=12
    var = r.d[p].copy()
    var[eligible] = ((n[eligible]*np.nanvar(sample[:,eligible],axis=0,ddof=1)+24*r.median)
                      /(n[eligible]+24))
    return np.maximum(var,D_FLOOR),eligible


def forecasts(z,names,cols,r):
    slopes,dates = [],[]
    residuals = np.full((z.t.nunique(),len(cols)),np.nan)
    for j,(t,g) in enumerate(z.groupby("t")):
        g = g[np.isfinite(g.ret)]
        dates.append(t)
        x,y = g[names].to_numpy(float),g.ret.to_numpy(float)
        p = cols.get_indexer(g.permno)
        need(min(p)>=0 and len(p)>50,"residual cross section")
        exposures = x@r.gamma
        f,_,rank,_ = np.linalg.lstsq(exposures,y,rcond=None)
        need(rank==9,"realized factors")
        residuals[j,p] = y-exposures@f
        slopes.append(fm_ols_b(g,names))
    return pd.DataFrame(slopes,index=dates,columns=names),residuals


def targets(z,names,known,cols,dates,old,risks,betas,winner):
    r = risks["k09"]
    b,resid = forecasts(z,names,cols,r)
    observed = known.reindex(b.index)
    need(observed.is_monotonic_increasing and observed.notna().all(),"settlement")
    np.testing.assert_allclose(b.iloc[:65].mean(),betas["financial"],atol=1e-11,rtol=0)
    plans = np.zeros((len(dates),len(SPECS),len(cols)+1))
    plans[:,0] = old
    diag,coefs = [],[]
    for j,(t,g) in enumerate(z[z.t.isin(dates)].groupby("t")):
        need(dates[j]==t,"date drift")
        idx = np.flatnonzero(observed.le(t))
        need(len(idx)==101+j and observed.iloc[idx[-1]]<=t,"time leakage")
        p = cols.get_indexer(g.permno)
        need(min(p)>=0,"unknown security")
        x = g[names].to_numpy(float)
        if t.month==1:
            jan = t
            history = b.iloc[idx]
            if j==0:
                once = history.mean().to_numpy()
            mapped = dict(betas,once=once,expanding=history.mean().to_numpy(),
                          rolling60=history.tail(60).mean().to_numpy(),
                          selected=betas["financial"],dynamic=betas["financial"])
            for s,beta in mapped.items():
                win = (history.tail(60) if s=="rolling60" else history if s=="expanding"
                       else history.iloc[:101] if s=="once" else history.iloc[:65])
                coefs.append(dict(spec=s,decision=t,months=len(win),first=win.index[0],
                                  settled=observed.loc[win.index[-1]],**dict(zip(names,beta))))
        updated,use = dynamic(resid,idx,r,p)
        for a,s in enumerate(SPECS[1:],1):
            risk_model = risks[winner] if s=="selected" else r
            var = updated if s=="dynamic" else risk_model.d[p]
            w = weights(x,mapped[s],risk_model,p,var)
            plans[j,a,p] = w
            missing = risk_model.fallback[p]
            fallback = missing & ~use if s=="dynamic" else missing
            diag.append(dict(spec=s,date=t,decision=jan,latest=observed.iloc[idx[-1]],
                gross_fallback=np.abs(w[fallback]).sum(),hhi=w@w,
                covered_original=np.abs(plans[j,1,p][missing & use]).sum() if s=="dynamic" else 0.,
                l1_to_original=np.abs(plans[j,a]-plans[j,0]).sum(),
                l1_to_fixed=np.abs(plans[j,a]-plans[j,1]).sum(),
                sign_changes=int((plans[j,a]*plans[j,0]<0).sum())))
    np.testing.assert_allclose(np.abs(plans).sum(2),1.,atol=1e-10,rtol=0)
    return plans,pd.DataFrame(diag),pd.DataFrame(coefs)
