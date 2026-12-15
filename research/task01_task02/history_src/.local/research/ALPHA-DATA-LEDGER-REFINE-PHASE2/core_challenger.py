"""Run only locked ih_12_15 on local inputs. Benchmark the reconstruction with production."""
import hashlib
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd

from run import CACHE,D01,OUT,csv
from stages import WINDOW,SYNC,decile_target
from portfolio_multifactor import zscore_frame
from sota_additions import iv3_weights
from holdings_ledger import target_book
from exp_combo_methods import _natural_book_series
from fiveleg_variant_utils import daily_returns_from_targets
from momentum_targetvol import realized_vol


def reconstruct(market):
    output=OUT/"CORE_V2_RECONSTRUCTED_TARGETS.parquet"
    risk_path=OUT/"CORE_V2_RISK.csv"
    validation=OUT/"CORE_V2_VALIDATION.json"
    if output.exists() and risk_path.exists() and validation.exists():
        return pd.read_parquet(output),csv(risk_path,index_col=0,parse_dates=True)
    card=json.loads((SYNC/"results/core_v2_20261214/core_v2.json").read_text(encoding="utf8"))
    lock_path=SYNC/"results/core_ablation_20261214/out/lock.json"
    lock=json.loads(lock_path.read_text(encoding="utf8"))
    assert card["status"]=="formal_challenger" and not card["auto_promote"]
    assert lock["through"]==card["selection_through"]=="2009-12"
    assert lock["choices"]["signal"]==card["challenger_spec"]=="ih_12_15"
    assert lock["choices"]["primary"]==card["production_spec"]=="mih_12_15"
    lock_sha=hashlib.sha256(lock_path.read_bytes()).hexdigest()
    history=csv(WINDOW/"window_layer_signal_component_returns.csv",index_col=0,parse_dates=True)
    wi=iv3_weights({s:history[s] for s in "ih"},36,.60)
    dates,ids=market.days,market.ids
    me=dates[~dates.to_period("M").duplicated(keep="last")]
    me=me[(me>=pd.Timestamp("2008-12-01"))&(me<=pd.Timestamp("2025-11-30"))]
    me=me.intersection(wi.index.union(pd.DatetimeIndex(["2025-11-28"])))
    frozen=csv(D01/"CORE_FROZEN_RISK.csv",index_col=0,parse_dates=True)
    live=frozen.loc["2015-01":"2025-10"].index
    hi=np.load(CACHE/"adjhigh.npy",mmap_mode="r")
    opened=np.load(CACHE/"adjopen.npy",mmap_mode="r")
    cap,close,price=market.mvel1,market.adjclose,market.prc
    targets={}
    for date in me[:-1]:
        i=dates.get_loc(date)
        eligible=pd.Series(cap[i],index=ids).where((abs(price[i])>=5)&np.isfinite(close[i]))
        eligible=eligible.rank(method="first",ascending=False).le(3000)
        j=np.flatnonzero(eligible)
        with np.errstate(divide="ignore",invalid="ignore"):
            mom=close[i-21,j]/close[i-252,j]-1
            op=opened[i-125:i-20,j].astype(float)
            intra=close[i-125:i-20,j].astype(float)/np.where(op>0,op,np.nan)-1
            day=np.nansum(intra,axis=0)
            day[np.isfinite(intra).sum(0)<60]=np.nan
            high=close[i,j]/np.nanmax(hi[i-251:i+1,j],axis=0)
        high[~np.isfinite(high)]=np.nan
        mask=pd.DataFrame(True,index=[date],columns=ids[j])
        z=[zscore_frame(pd.DataFrame([v],index=mask.index,columns=mask.columns),mask).iloc[0]
           for v in (mom,day,high)]
        score=(z[1].fillna(0)*wi.loc[date,"i"]+z[2].fillna(0)*wi.loc[date,"h"]).where(
            z[0].notna()&(z[1].notna()|z[2].notna()))
        targets[date]=decile_target(score,eligible,ids)
    previous=pd.read_parquet(D01/"Core_REBUILT_TARGETS.parquet")
    original={d:g.set_index("permno").weight for d,g in previous[previous.date.isin(me)].groupby("date")}
    selected=pd.Index(sorted(set().union(*(t.index for t in list(targets.values())+list(original.values())))))
    ix=ids.get_indexer(selected)
    i0,i1=dates.get_indexer([me[0],me[-1]])
    days=dates[i0:i1+1]
    px=pd.DataFrame(close[i0:i1+1,ix],index=days,columns=selected)
    rets=pd.DataFrame(np.load(CACHE/"tot_ret.npy",mmap_mode="r")[i0:i1+1,ix],index=days,columns=selected)
    market_return=csv(WINDOW/"window_layer_core_market_daily.csv",index_col=0,parse_dates=True).mktrf.reindex(days)
    realized=(1+market_return).groupby(days.to_period("M")).prod()-1
    forward_market=realized.reindex(me.to_period("M")).set_axis(me).shift(-1)
    data=SimpleNamespace(close=px,ret=rets,rebal=me)

    def risk(vectors):
        unit=target_book(data,lambda date,i:vectors.get(date,pd.Series(dtype=float)),me,
                         execution_prices=px,execution_clock="next_close")
        net=_natural_book_series(unit,cost=0.)["net"]
        mk=forward_market.reindex(net.index)
        beta=(net.rolling(36).cov(mk)/mk.rolling(36).var()).shift(1)
        daily=daily_returns_from_targets(vectors,rets,me,execution_lag=1)
        sigma=realized_vol(daily,live,126)
        return pd.DataFrame(dict(sigma=sigma,beta=beta.reindex(live),
                                 leverage=(.12/sigma).clip(upper=1.5)))

    reconstructed=risk(targets)
    controls=risk(original)
    assert np.isfinite(reconstructed.values).all()
    assert np.isfinite(controls.values).all()
    difference=(controls-frozen[["sigma","beta","leverage"]]).loc[live]
    overlap=[]
    for t in live:
        a,b=targets[t].align(original[t],fill_value=0)
        overlap.append(dict(date=t,core_target_l1=abs(a-b).sum(),shared_names=(a.ne(0)&b.ne(0)).sum(),
                            direction_changes=(a*b<0).sum()))
    result=pd.concat([targets[t].rename("weight").reset_index().assign(date=t) for t in live],ignore_index=True)
    pd.concat({"candidate":reconstructed,"original_rebuilt":controls,"original_frozen":frozen.loc[live]},
              axis=1).to_csv(OUT/"CORE_RISK_COMPARISON.csv")
    pd.DataFrame(overlap).to_csv(OUT/"CORE_TARGET_COMPARISON.csv",index=False)
    result.to_parquet(output,index=False)
    reconstructed.assign(wi=wi.i,wh=wi.h).to_csv(risk_path)
    validation.write_text(json.dumps(dict(lock_sha256=lock_sha,locked_spec="ih_12_15",
        risk_rows=len(reconstructed),target_rows=len(result),
        original_risk_reconstruction_max_abs=difference.abs().max().to_dict(),
        condition="Local daily cache and reconstructed components; original uploaded per-security score panel absent.",
        exact_source="Archived Core scores unavailable; report fixed-risk replay differences."),indent=2))
    return result,reconstructed
