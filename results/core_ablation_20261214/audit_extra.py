"""Additional post-run audit. Does not import strategy code or experimental modules."""
from pathlib import Path
import json
import hashlib
import pandas as pd
import numpy as np

D=Path(__file__).resolve().parent/"out"
BASE="mih_12_15"
ERROR={}


def check(key,actual,expected,tol=1e-10):
    diff=np.max(np.abs(np.asarray(actual,float)-np.asarray(expected,float)))
    if not np.isfinite(diff) or diff>tol:
        raise ValueError(f"{key}: {diff}")
    ERROR[key]=max(ERROR.get(key,0.),float(diff))


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(name):
    return pd.read_csv(D/(name+".csv"),float_precision="round_trip",low_memory=False)


def validate():
    manifest=json.loads((D/"manifest.json").read_text(encoding="utf8"))
    lock=json.loads((D/"lock.json").read_text(encoding="utf8"))
    if set(lock["sha256"])!={"training.csv","training_grid.csv","registry.csv","selection.csv"}:
        raise ValueError("missing lock entries")
    if hash_file(D/"lock.json")!=manifest["lock_sha256"] or lock["through"]!="2009-12":
        raise ValueError("selection lock")
    for hashes in [lock["sha256"],manifest["outputs"]]:
        for file,value in hashes.items():
            if hash_file(D/file)!=value:
                raise ValueError(file)
    df=read("monthly").sort_values(["mode","spec","month"])
    yearly=read("yearly").set_index(["mode","portfolio","year","spec"])
    summary=read("summary").set_index(["mode","portfolio","period","spec"])
    styles=read("attribution").set_index(["mode","portfolio","model","spec"])
    if not all(x.index.is_unique for x in (yearly,summary,styles)):
        raise ValueError("duplicate keys")
    ff=pd.read_parquet(D.parents[2]/"DAta.updated/Compustat/raw/ff_fivefactors.parquet")
    ff=ff.set_index(pd.to_datetime(ff["date"])).sort_index()[["mktrf","smb","hml","rmw","cma","umd"]]
    factors=np.expm1(np.log1p(ff).groupby(ff.index.strftime("%Y-%m")).sum())
    ny=ns=na=0
    for mode,data in df.groupby("mode"):
        cash=data.loc[data.spec==BASE].set_index("month").rf
        market=data.loc[data.spec==BASE].set_index("month").mkt
        for portfolio in (["V0"] if mode=="core" else ["V0","V10"]):
            panel=data.pivot(index="month",columns="spec",values=portfolio.lower())
            for yr,sub in panel.groupby(panel.index.str[:4]):
                saved=yearly.loc[(mode,portfolio,int(yr))].loc[panel.columns]
                ny+=len(saved)
                net=np.expm1(np.log1p(sub).sum())
                excess=sub.sub(cash.loc[sub.index],axis=0)
                check("year months",saved.n,len(sub))
                check("year net",saved.net,net)
                check("year base",saved.delta_base,net-net.loc[BASE])
                check("year market",saved.active_market,net-((1+market.loc[sub.index]).prod()-1))
                check("year excess",saved.excess_rf,net-((1+cash.loc[sub.index]).prod()-1))
                check("year Sharpe",saved.sharpe,np.sqrt(12)*excess.mean()/excess.std())
                check("year risk",saved.vol,np.sqrt(12)*sub.std())
                nav=(1+sub).cumprod()
                check("year drawdown",saved.mdd,(nav/nav.cummax().clip(lower=1)-1).min())
            periods={"full":("2015-02","2025-11"),"early":("2015-02","2020-01"),
                     "late":("2020-02","2025-11")}
            if mode=="core":
                periods.update(train=("2005-01","2009-12"),validation=("2010-01","2014-12"))
            for period,(start,end) in periods.items():
                r=panel.loc[start:end]
                sm=summary.loc[(mode,portfolio,period)].loc[panel.columns]
                ns+=len(sm)
                excess=r.sub(cash.loc[r.index],axis=0)
                active=r.sub(market.loc[r.index],axis=0)
                check("tracking error",sm.te,np.sqrt(12)*active.std())
                check("IR",sm.ir,np.sqrt(12)*active.mean()/active.std())
                sr=(excess.rolling(36).mean()/excess.rolling(36).std()).iloc[35:]
                # Numerical ties for economically identical paths must not decide the audit.
                delta=sr.sub(sr[BASE],axis=0)
                lo=(delta>1e-11).mean()
                hi=(delta>=-1e-11).mean()
                check("rolling wins",sm.roll36_sharpe_win,sm.roll36_sharpe_win.clip(lower=lo,upper=hi))
                subset=data[data.month.between(start,end)].groupby("spec")
                check("cap count",sm.cap_hits,subset.cap_hit.sum().loc[panel.columns])
                for field,target in [("lev","mean_lev"),("sigma","mean_sigma"),("wm","wm"),
                                     ("wi","wi"),("wh","wh"),("core_weight","pb_core_weight")]:
                    check(field,sm[target],subset[field].mean().loc[panel.columns])
            if mode not in ("fixed","core"):
                continue
            r=panel.loc["2015-02":]
            y=r.sub(cash.loc[r.index],axis=0).to_numpy()
            for model,x in (("market",(market-cash).loc[r.index].values[:,None]),
                            ("FF6",factors.loc[r.index].to_numpy())):
                a=styles.loc[(mode,portfolio,model)].loc[panel.columns]
                na+=len(a)
                X=np.column_stack([np.ones(len(y)),x])
                coeff=np.linalg.lstsq(X,y,rcond=None)[0]
                resid=y-X@coeff
                projection=np.linalg.pinv(X)[0,:,None]*resid
                v=(projection**2).sum(axis=0)
                for j in range(1,6):
                    v+=2*(1-j/6)*(projection[j:]*projection[:-j]).sum(axis=0)
                check("alpha",a.alpha_ann,12*coeff[0])
                check("alpha HAC low",a.lo,12*(coeff[0]-1.96*np.sqrt(v)))
                check("alpha HAC high",a.hi,12*(coeff[0]+1.96*np.sqrt(v)))
                check("beta",a.market_beta,coeff[1])
                check("r squared",a.r2,1-(resid*resid).sum(axis=0)/((y-y.mean(axis=0))**2).sum(axis=0))
                if model=="FF6":
                    check("UMD",a.umd,coeff[-1])
    if (ny,ns,na)!=(len(yearly),len(summary),len(styles)):
        raise ValueError("wrong scope")
    # One-to-one matching to the approved V10 and V0 saved comparison.
    original=pd.read_csv(D.parents[1]/"ibes6_baseline_20261209/blend_summary.csv")
    for code,w in (("V0",0.),("V10",.1)):
        frozen=original[original.w_mkt==w].iloc[0]
        trial=summary.loc[("fixed",code,"full",BASE)]
        for col in ["sharpe","cagr","vol","mdd","cvar95","beta","te","cagr_gap_mkt"]:
            check("original "+col,frozen[col],trial[{"cvar95":"cvar05","cagr_gap_mkt":"geo_market"}.get(col,col)])
    return dict(status="PASS",yearly=ny,summary=ns,attribution=na,errors=ERROR)


if __name__=="__main__":
    result=validate()
    (D/"audit_extra.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)
