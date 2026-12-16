"""Replay ten and twenty bp from flat accounts against the signed historical control."""
import gc
import json
from pathlib import Path
import shutil
import sys
import tempfile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE/"out"
sys.path.insert(0,str(ROOT))
from results.k6_repair_20261216 import orders,daily,snapshot
from ipca_portfolio import tangency_ls

p = orders.p
q,b,e,need,sha,L = p.q,p.b,p.e,p.need,p.sha,p.LOCAL
OLD,NEW = "four_iv_k6","four_iv_k6_r1"
MATCH = "k6_same_clock"


def historical(d,dates):
    need(sha(b.CACHE)=="16ed971c716886b9094926aaa98c6a6aa97f06f075a5e9d6458ad2dcc49aefa9","old K6 inputs")
    with np.load(b.CACHE,allow_pickle=False) as f:
        data = dict(f)
    np.testing.assert_array_equal(data["cols"],d.close.columns)
    need(any(np.array_equal(data["dates"],dates.as_unit(u).asi8) for u in ("ns","us","ms","s")),"K6 dates")
    result = np.zeros((len(dates),len(d.close.columns)))
    for i,sl in enumerate(np.split(np.arange(len(data["p"])),np.cumsum(data["sizes"])[:-1])):
        idx = data["p"][sl]
        result[i,idx] = tangency_ls(data["mu"][sl],data["B"][sl],data["cov"],data["d"][idx])
    need(np.count_nonzero(result)==501859,"control membership")
    return result


def budgets(legs):
    hist = legs[list(snapshot.SOURCES)].copy()
    hist.index = hist.index.to_period("M")+1
    return np.insert(snapshot.sleeve_weights(hist.iloc[:-1]).to_numpy(),2,0.,axis=1)


def source(out):
    frozen,stamp = [json.loads((L/(k+".json")).read_bytes()) for k in ("freeze","orders")]
    need(stamp["freeze"]==sha(L/"freeze.json") and stamp["script"]==sha(Path(orders.__file__))
         and stamp["target"]==sha(L/"orders.npz") and stamp["quarter_continuations"]==126
         and stamp["quarter_continuation_max_order"]==0,"target evidence")
    src = frozen["sources"]
    for key,val in src.items():
        if not key.startswith("output/"):
            need(sha(ROOT/key)==val,key)
    for name,h in frozen["outputs"].items():
        need(sha(L/name)==h,name)
        if name.endswith((".csv",".json")):
            shutil.copyfile(L/name,out/name)
    need(sha(Path(snapshot.__file__))=="b551623b7dc7fad090cb906c28e945e00af7fc4a00213843016c0897ec414f81","IV implementation")
    for path in [*HERE.glob("*.py"),HERE/"ACCOUNT_PROTOCOL.md",ROOT/"report_ibes_h9_scoring.py",
                 L/"orders.json",L/"freeze.json"]:
        src[path.relative_to(ROOT).as_posix()] = sha(path)
    src["old_model_cache"]=sha(b.CACHE)
    return src


def replay(d,dates,panel,windows,budget,out,spec):
    rf,mkt,tier,cfg = p.ch.account_data(d,dates)
    last = np.zeros((2,panel.shape[-1]))
    carry = np.zeros(2)
    rates = np.array([.001,.002])
    rows,checks,bridges,detail,held_events = [],[],[],[],[]
    ids = d.close.columns
    age = np.zeros(len(ids),int)
    next_missing,next_value,next_events = np.zeros(2,int),np.zeros(2),np.zeros(2,int)
    for j,(t,w,weight) in enumerate(zip(dates,windows,budget,strict=True)):
        m = t.to_period("M")+1
        want = np.tile(weight@panel[j],(2,1))
        held = np.where(w.valid,want,last)[:,:-1]
        need(not (held-last[:,:-1])[:,w.bad].any(),"ineligible order")
        def account(i,h,r,v):
            return q.account(t,weight,h,r,v,rates[i],tier[j],rf.loc[m],mkt.loc[m],cfg)
        rec,last,carry,ck,bridge = p.audit.step(w,want,last,carry,rates,True,account)
        missing,value,count = next_missing,next_value,next_events
        next_missing,next_value,next_events = np.zeros(2,int),np.zeros(2),np.zeros(2,int)
        pos = held.copy()
        start = d.close.index.get_loc(t)+2
        for k in range(len(w.returns)-int(j==len(dates)-1)):
            day = d.close.index[start+k]
            gap = w.missing[k] & (pos!=0)
            event = w.events[k,:-1]
            amounts = np.where(gap,np.abs(pos),0.).sum(1)
            occurred = (event & (pos!=0)).sum(1)
            if k==len(w.returns)-1:
                next_missing,next_value,next_events = gap.sum(1),amounts/(1+np.array([r["v0"] for r in rec])),occurred
            else:
                missing += gap.sum(1)
                value += amounts
                count += occurred
            age = np.where(gap[0],age+1,0)
            capital = 1+rec[0]["v0"] if k==len(w.returns)-1 else 1.
            for ix in np.flatnonzero(gap[0]):
                detail.append((day,ids[ix],pos[0,ix]/capital,age[ix]))
            for ix in np.flatnonzero(event & (pos[0]!=0)):
                held_events.append((day,ids[ix],pos[0,ix]/capital))
            pos *= 1+w.returns[k,:-1]
            pos[:,event]=0.
        bridge.update(bad_fills=np.zeros(2),bad_volume=np.zeros(2),
            bad_targets=(want[:,:-1][:,w.bad]!=0).sum(1),missing_days=missing,missing_notional_days=value)
        for i,mode in enumerate(("fixed","stress")):
            ck["settled"] = count
            key = dict(mode=mode,spec=spec,month=str(m))
            rows.append(dict(**rec[i],mode=mode,spec=spec))
            checks.append(dict(**key,**{k:x[i] for k,x in ck.items()}))
            bridges.append(dict(**key,**{k:x[i] for k,x in bridge.items()}))
    if spec!=NEW:
        return [pd.DataFrame(x) for x in (rows,checks,bridges)],tier
    evidence = pd.DataFrame(held_events,columns=["date","permno","amount"]).merge(
        pd.read_parquet(L/"event_keys.parquet"),on=["date","permno"],how="left",validate="1:1")
    need(evidence.source.notna().all(),"unmatched exits")
    evidence.to_parquet(L/"held_events.parquet",index=False)
    gaps = pd.DataFrame(detail,columns=["date","permno","amount","age"])
    gaps.to_parquet(L/"missing.parquet",index=False)
    tail = np.where(age>0,pos[0]/(1+rec[0]["v0"]),0.)
    p.ch.save(out,"lifecycle",dict(missing=len(gaps),securities=gaps.permno.nunique(),
        longest=int(gaps.age.max()) if len(gaps) else 0,end=int((tail!=0).sum()),over252=int((age>=252).sum()),
        long=float(tail.clip(min=0).sum()),short=float(-tail.clip(max=0).sum()),
        events=len(evidence),sources=evidence.source.value_counts().to_dict(),
        missing_hash=sha(L/"missing.parquet"),events_hash=sha(L/"held_events.parquet")))
    return [pd.DataFrame(x) for x in (rows,checks,bridges)],tier


def main(out):
    src = source(out)
    d,tape = orders.read()
    dates = d.rebal[-192:-2]
    with np.load(L/"orders.npz",allow_pickle=False) as inputs:
        panel,formation = inputs["panel"],inputs["formation"]
    windows = []
    for t,x in zip(dates,p.windows(d,dates,tape[3],tape[2]),strict=True):
        i = d.close.index.get_loc(t)+2
        fr = d.ff.mktrf.iloc[i:i+len(x.returns)].to_numpy(float)
        w = q.ex.Window(np.r_[x.valid,True],np.column_stack([x.returns,fr]),
                        np.column_stack([x.events,np.zeros(len(fr),bool)]))
        w.bad,w.missing = x.bad,x.missing
        windows.append(w)
    legs = q.unit_history(dates,panel,windows)
    alloc = budgets(legs)
    risk = legs[["ih","ibes","neissQ","ipca"]].copy()
    risk.index = (dates.to_period("M")+1).rename("month")
    risk.to_csv(out/"risk_history.csv")
    e.log("Two monthly accounts and event attribution")
    tables,tier = replay(d,dates[60:],panel[60:],windows[60:],alloc,out,NEW)
    match = panel.copy()
    match[:,4,:-1] = historical(d,dates)
    control = q.unit_history(dates,match,windows)
    comparison,_ = replay(d,dates[60:],match[60:],windows[60:],budgets(control),out,MATCH)
    legs[MATCH] = control.ipca
    tables = [pd.concat([x,y],ignore_index=True) for x,y in zip(comparison,tables,strict=True)]
    del match
    del windows
    gc.collect()
    e.log("Independent daily share accounts")
    panel[:,3,:-1] = formation
    daily.run(out,d,dates[60:],panel[60:],alloc,tier,*tape)
    del d,tape,panel
    gc.collect()
    merged = {}
    for name,table in zip(("monthly","checks","bridge"),tables,strict=True):
        old = pd.read_csv(p.ARCH/(name+".csv"),float_precision="round_trip")
        need(set(table)==set(old),"control schema "+name)
        merged[name] = pd.concat([old[old.spec==OLD],table],ignore_index=True)
    b.finish(out,OUT,merged.pop("monthly"),dict(legs=legs.reset_index(),**merged),
             src,sha(L/"orders.npz"),(OLD,NEW,MATCH),[(OLD,NEW),(MATCH,NEW),(OLD,MATCH)])


if __name__=="__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1:]==["--test"]:
            daily.test()
            p.test()
        else:
            need(len(sys.argv)==1 and not OUT.exists(),"output exists or incorrect arguments")
            with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                stage = Path(tmp)/"stage"
                stage.mkdir()
                main(stage)
