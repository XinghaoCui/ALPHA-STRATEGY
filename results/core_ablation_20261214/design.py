"""Core choices and pre-2010 selection. No evaluation rows enter the selector."""
from __future__ import annotations
import hashlib
import json
import math
import numpy as np
import pandas as pd

BASE = "mih_12_15"
GROUPS = ("mih", "mi", "mh", "ih", "m", "i", "h")
TRAIN = pd.period_range("2005-01","2009-12",freq="M").astype(str)
TEST = pd.period_range("2015-02","2025-11",freq="M").astype(str)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def registry():
    rows = []
    def add(key, signals, target=12, cap=15, family="grid", signal_weight="iv36",
            vol_days=126, hedge=True):
        rows.append(dict(spec=key, signals=signals, target=target/100, cap=cap/10,
                         family=family, signal_weight=signal_weight, vol_days=vol_days, hedge=hedge))
    for name in GROUPS:
        for v in (8, 10, 12, 15):
            for c in (10, 15, 20, 0):
                add(f"{name}_{v}_{c}", name, v, c)
        add(f"{name}_flat", name, 0, 0)
    for name in GROUPS:
        add(f"{name}_common", name, family="common")
    for method in ("equal","iv60"):
        add("mih_"+method, "mih", family="extra", signal_weight=method)
    for n in (63,252):
        add(f"mih_vol{n}", "mih", family="extra", vol_days=n)
    add("mih_nohedge", "mih", family="extra", hedge=False)
    add("mih_plain", "mih", 0, 0, family="extra", hedge=False)
    add("cash","none",0,0,family="cash",hedge=False)
    reg = pd.DataFrame(rows)
    require(reg.spec.is_unique and len(reg)==133,"registry")
    return reg


def multipliers(sig, target, cap):
    s = np.asarray(sig, float)
    require(np.isfinite(s).all() and (s>0).all(),"invalid trailing vol")
    raw = target/s if target else np.ones_like(s)
    return (np.minimum(raw,cap),raw>cap) if cap else (raw,np.zeros(len(s),bool))


def trailing_mix(history, signals, method, dates):
    import exp_combo_methods as ecm
    if len(signals)==1:
        w = pd.DataFrame(1.,index=dates,columns=list(signals))
    elif signals=="mih":
        w = ecm._core_signal_weights(history,dates,60 if method=="iv60" else 36,
                                      .60, "equal" if method=="equal" else "iv")
    else:
        w = ecm.iv3_weights({s:history[s] for s in signals},36,.60).reindex(dates)
    w = w.reindex(columns=list("mih"),fill_value=0.)
    live = w.loc["2004-12":]
    require(np.isfinite(live.values).all() and (live.values>=0).all()
            and live.values.max() <= (1 if len(signals)==1 else .6)+1e-12
            and np.allclose(live.sum(axis=1),1.,rtol=0,atol=1e-10),"signal weights")
    return w


def composite(z,w,signals,common):
    eligible = z["m"].notna()
    if common:
        eligible &= z["i"].notna() & z["h"].notna()
    if "m" not in signals:
        present = z[signals[0]].notna()
        for s in signals[1:]:
            present |= z[s].notna()
        eligible &= present
    vals = [z[s].fillna(0.).mul(w[s],axis=0) for s in signals]
    return sum(vals).where(eligible)


def sh(a,axis=0):
    sd = np.std(a,axis=axis,ddof=1)
    require(np.isfinite(sd).all() and (sd>0).all(), "degenerate selection history")
    return np.sqrt(12.)*np.mean(a,axis=axis)/sd


def choose(frame, reg):
    reg = reg.loc[reg.family=="grid"].reset_index(drop=True)
    require(len(reg)==119 and frame["mode"].eq("core").all(),"training set")
    x = frame.assign(e=frame.v0-frame.rf).pivot(index="month",columns="spec",values="e")
    require(x.index.equals(TRAIN) and set(x.columns)==set(reg.spec),"training dates or paths")
    X = x[reg.spec].to_numpy(float)
    require(np.isfinite(X).all(),"nonfinite training P&L")
    scores = sh(X)
    ref = int(reg.index[reg.spec==BASE][0])
    ds = scores-scores[ref]
    loo = np.stack([sh(np.delete(X,np.s_[j:j+12],axis=0)) for j in range(0,60,12)])
    floors = (loo-loo[:,ref,None]).min(axis=0)
    signal = ((reg.cap==1.5)&(reg.target==.12)).to_numpy()
    risk = reg.signals.eq("mih").to_numpy()
    single = np.where((risk|signal)&(reg.spec!=BASE).to_numpy())[0]
    require(len(single)==22, "one-axis family")
    starts = np.random.default_rng(20261214).integers(0,60,size=(5000,5))
    idx = ((starts[:,:,None]+np.arange(12))%60).reshape(5000,60)
    b = sh(X[:,np.r_[single,ref]][idx],axis=1)
    critical = float(np.quantile((b[:,:-1]-b[:,[-1]]-ds[single]).max(axis=1),.95))
    eligible = np.zeros(len(reg),bool)
    eligible[single] = (floors[single]>1e-12)&(ds[single]>max(0.,critical)+1e-12)
    eligible[ref] = True
    def winner(mask):
        tied = np.flatnonzero(mask & (scores>=scores[mask].max()-1e-12))
        return BASE if ref in tied else str(reg.spec.iloc[tied[0]])
    decisions = {k:winner(v) for k,v in (("primary",eligible),("signal",signal),
                        ("risk",risk),("joint",np.ones(len(reg),bool)))}
    grid = reg.assign(train_sharpe=scores,delta=ds,loo_floor=floors,
                      one_axis=(signal|risk)&(reg.spec!=BASE),
                      simultaneous_critical=critical,admissible=eligible)
    return decisions,grid


def lock(frame,reg,out):
    choices,stats = choose(frame,reg)
    frame.to_csv(out/"training.csv",index=False)
    stats.to_csv(out/"training_grid.csv",index=False)
    pd.DataFrame(choices.items(),columns=["channel","chosen"]).to_csv(out/"selection.csv",index=False)
    obj = dict(choices=choices,through="2009-12",protocol=digest(out.parent/"PREREG.md"),
               sha256={f:digest(out/f) for f in ("training.csv","training_grid.csv",
                                                    "registry.csv","selection.csv")})
    with (out/"lock.json").open("x",encoding="utf8") as f:
        json.dump(obj,f,indent=2)
    return digest(out/"lock.json")
