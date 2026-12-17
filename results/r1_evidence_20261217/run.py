"""R1 ablations: one pass over verified targets, 29 independent accounts per cost."""
from pathlib import Path
import json
import math
import sys
import tempfile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE/"out"
sys.path.insert(0, str(ROOT))
from results.k6_repair_20261216 import run as r
import strategy_current as live

p, q, sha, need, L = r.p, r.q, r.sha, r.need, r.L
BASE = "four_iv_k6_r1"
SPECS = [BASE] + [f"{policy}{mask:02d}" for policy in ("cash", "iv") for mask in range(1,15)]
EDGES = [(BASE,s) for s in SPECS[1:]]
LEGS = ["core","ibes","neissQ","ipca"]
MODES = ["fixed","stress"]
SIDE = ["long","short","future"]
R1 = HERE.parent/"k6_repair_20261216"


def sources():
    doc = live.evidence()
    need(doc["spec"] == BASE and doc["manifest"] == "87ad2ac92520a0a5ba3164725168d45ffe87f9053dd74d2581792493282ec3eb", "R1 version")
    old = json.loads((R1/"out/manifest.json").read_bytes())
    src = {}
    def check(path, pin):
        h = sha(path)
        key = path.relative_to(ROOT).as_posix()
        need(h == pin, key)
        src[key] = h

    for name,h in old["sources"].items():
        if name.endswith((".py", "p03_config_pb.json", "ff_factors_daily.parquet","ff_fivefactors.parquet",
                          "/freeze.json","/orders.json")) and name != "strategy_current.py":
            check(ROOT/name,h)
    for f in ("decision.json", "risk_history.csv","current_monthly.csv","stress_monthly.csv"):
        check(live.OUT/f,live.RELEASE_HASH if f=="decision.json" else doc["outputs"][f])
    check(ROOT/"results/k6_adoption_20261215/verify.py","45098824d997b8cca9a486bfc5905fb9013b442148956bef9e9e383fc7a9ca14")
    check(R1/"out/manifest.json",doc["manifest"])
    check(R1/"out/audit.json",doc["audit"])
    stamp = json.loads((L/"freeze.json").read_bytes())
    for f in ("axes.npz","valid.npy","events.npy","terminal.npy","ordinary.npy"):
        check(L/f,stamp["outputs"][f])
    check(L/"orders.npz",old["local_cache_sha256"])
    check(ROOT/r.e.u.balance.SIC,"cb1d432e7fcb92161a969bc548f17a75c35a1726e421c2ae5b0752e1556b19b4")
    check(Path(r.e.u.balance.__file__),"9125cd97187704c770d5dad30004f65cfb91ddc07d500bc5bc9770d0ccd4b74b")
    for f in (HERE/"PREREG.md",HERE/"run.py",HERE/"verify.py",ROOT/"strategy_current.py"):
        src[f.relative_to(ROOT).as_posix()] = sha(f)
    return src


def plans(weights):
    blocked = np.arange(1,15)[:,None] & np.array([1,2,0,4,8])
    partial = (blocked!=0)*weights
    return np.vstack([weights,partial,partial/partial.sum(axis=1,keepdims=True)])


def split(held,unit):
    stocks = held[:,:-1]
    return np.column_stack([stocks.clip(min=0)@unit[:-1],stocks.clip(max=0)@unit[:-1],
                            held[:,-1]*unit[-1]])


def breakdown(month, now, prior, group, last_group):
    # A position held into the execution close keeps the previous decision's bucket.
    rows = []
    def save(category, bucket, value):
        rows.append(dict(month=month,group=category,bucket=bucket,gross=value))
    for key in group:
        totals = np.bincount(group[key],weights=now,minlength=100)
        if last_group:
            totals += np.bincount(last_group[key],weights=prior,minlength=100)
        np.testing.assert_allclose(totals.sum(),(now+prior).sum(),rtol=0,atol=1e-12)
        for i in (range(3) if key=="size" else np.flatnonzero(totals)):
            label = (["large","mid","small"][i] if key=="size" else ("unknown" if i==0 else f"{i:02d}"))
            save(key,label,totals[i])
    ordered = np.sort(now+prior)
    for k in (1,10):
        save("concentration","bottom"+str(k),ordered[:k].clip(max=0).sum())
        save("concentration","top"+str(k),ordered[-k:].clip(min=0).sum())
    save("concentration","positive",ordered.clip(min=0).sum())
    save("concentration","negative",ordered.clip(max=0).sum())
    return rows


def shapley(frame):
    result = []
    for mode,g in frame.groupby("mode"):
        x = g.pivot(index="month",columns="spec",values="v0")
        y = [g.loc[g.spec==BASE].set_index("month").rf.reindex(x.index)]
        y.extend(x[f"cash{i:02d}"] for i in range(1,15))
        y.append(x[BASE])
        z = pd.DataFrame(index=x.index)
        for j,key in enumerate(LEGS):
            bit = 1<<j
            z[key] = sum((y[m+bit]-y[m])/(4*math.comb(3,m.bit_count()))
                         for m in range(16) if not m&bit)
        np.testing.assert_allclose(z.sum(axis=1),x[BASE]-y[0],atol=1e-12,rtol=0)
        result.append(z.assign(mode=mode).reset_index())
    return pd.concat(result,ignore_index=True)

def replay():
    from types import SimpleNamespace
    d,tape = r.orders.read()
    dates = d.rebal[-192:-2]
    history = live.risk_history()
    need((dates.to_period("M")+1).equals(history.index),"orders calendar")
    with np.load(L/"orders.npz",allow_pickle=False) as f:
        panel = f["panel"]
    need(panel.shape==(190,5,len(d.close.columns)+1) and not panel[:,2].any()
         and np.isfinite(panel).all(),"frozen orders")
    # Same IV36 series as the current entry point, independently recomputed during verification.
    budget = np.insert(live.sleeve_weights(history.iloc[:-1]).to_numpy(),2,0.,axis=1)
    rf,mkt,tier,cfg = p.ch.account_data(d,dates[60:])
    industry = r.e.u.balance.mapping(SimpleNamespace(rebal=dates[60:],univ=d.univ,mcap=d.mcap))["industry"]
    keys = [(s,m) for s in SPECS for m in MODES]
    rates = np.tile([.001,.002],len(SPECS))
    last = np.zeros((len(keys),panel.shape[-1]))
    carry = np.zeros(len(keys))
    pending = np.zeros((len(keys),3))
    legs = []
    unit = np.zeros_like(panel[0])
    unit_due = np.zeros(5)
    stock_due = np.zeros(last.shape[1]-1)
    last_group = None
    rows,checks,bridges,sides,buckets = [],[],[],[],[]
    for i,(t,x) in enumerate(zip(dates,p.windows(d,dates,tape[3],tape[2]),strict=True)):
        start = d.close.index.get_loc(t)+2
        fr = d.ff.mktrf.iloc[start:start+len(x.returns)].to_numpy(float)
        w = q.ex.Window(np.r_[x.valid,True],np.column_stack([x.returns,fr]),
                        np.column_stack([x.events,np.zeros(len(fr),bool)]))
        _,unit,unit_due,ls,_,_ = w.advance(panel[i],unit,unit_due,.001,True)
        legs.append(ls)
        if i < 60:
            continue
        j,m = i-60,t.to_period("M")+1
        alloc = np.repeat(plans(budget[j]),2,axis=0)
        want = alloc @ panel[i]
        want[:2] = budget[j] @ panel[i]  # retain original single-vector reduction
        held = np.where(w.valid,want,last)
        def account(k,h,pnl,vol):
            return q.account(t,alloc[k],h,pnl,vol,rates[k],tier[j],rf.loc[m],mkt.loc[m],cfg)
        rec,last,carry,ck,br = p.audit.step(w,want,last,carry,rates,True,account)
        den = 1+np.array([x["v0"] for x in rec])
        gross = pending + split(held,w.current)
        due = split(held,w.carry)
        pending = due/den[:,None]
        group = dict(size=tier[j],industry=industry[t].reindex(d.close.columns).fillna(0).to_numpy(int))
        buckets.extend(breakdown(str(m),held[0,:-1]*w.current[:-1],stock_due,group,last_group))
        last_group,stock_due = group,held[0,:-1]*w.carry[:-1]/den[0]
        for k,(s,mode) in enumerate(keys):
            key = dict(mode=mode,spec=s,month=str(m))
            rows.append(dict(**rec[k],mode=mode,spec=s))
            checks.append(dict(**key,**{a:b[k] for a,b in ck.items()}))
            bridges.append(dict(**key,**{a:b[k] for a,b in br.items()}))
            sides.append(dict(**key,**{name+"_gross":gross[k,l] for l,name in enumerate(SIDE)},
                              **{name+"_due":due[k,l] for l,name in enumerate(SIDE)}))
        if (j+1)%30==0:
            print("Replayed",j+1,flush=True)
    hist = pd.DataFrame(legs,index=dates,columns=q.e.SOURCES)
    np.testing.assert_allclose(hist[list(live.SOURCES)],history,rtol=0,atol=1e-12)
    np.testing.assert_allclose(r.budgets(hist),budget,rtol=0,atol=1e-12)
    monthly = pd.DataFrame(rows)
    for mode in MODES:
        ref = live.monthly(stress=mode=="stress")
        actual = monthly[(monthly.spec==BASE)&(monthly["mode"]==mode)]
        np.testing.assert_allclose(actual[["v0","v10"]],ref[["v0","v10"]],atol=1e-12,rtol=0)
    tables = dict(legs=hist.rename_axis("formation_date").reset_index(),checks=pd.DataFrame(checks),
                  bridge=pd.DataFrame(bridges),sides=pd.DataFrame(sides),concentration=pd.DataFrame(buckets),
                  contribution=shapley(monthly))
    return monthly,tables


def run():
    need(not OUT.exists(), "archive exists")
    src = sources()
    print("Verified frozen sources; starting R1 replay",flush=True)
    monthly,tables = replay()
    print("Signed control matched. Computing paired intervals",flush=True)
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        stage = Path(folder)/"stage"
        stage.mkdir()
        r.b.finish(stage,OUT,monthly,tables,src,src["output/k6_repair_20261216/orders.npz"],SPECS,EDGES)


def test():
    q.ex.test()
    w = plans(np.array([.1,.2,0,.3,.4]))
    np.testing.assert_allclose(w[14],[0,.2,0,.3,.4])
    np.testing.assert_allclose(w[21],[1/6,2/6,0,.5,0])
    np.testing.assert_allclose(w[15:].sum(axis=1),1)
    # Interaction only between 1 and 4, half credited to each participant.
    sample = [dict(mode="fixed",month="2015-02",spec=(BASE if i==15 else f"cash{i:02d}"),
                   v0=.001+.01*(i&5==5),rf=.001) for i in range(1,16)]
    np.testing.assert_allclose(shapley(pd.DataFrame(sample))[LEGS],[[.005,0,.005,0]])
    np.testing.assert_allclose(split(np.array([[1.,-2.,-.5]]),np.array([.05,.02,-.1])),[[.05,-.04,.05]])
    print("Synthetic tests passed")


if __name__=="__main__":
    need(sys.argv[1:] in (["--test"],["--run"]),"specify --test or --run")
    with threadpool_limits(limits=1):
        (test if sys.argv[1]=="--test" else run)()
