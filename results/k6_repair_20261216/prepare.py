"""Build the R1 orders and freeze the early decision before the evaluation replay."""
import gc
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from results.current_audit_20261216 import run as audit
from results.k6_adoption_20261215 import gate
from fiveleg_current import core_scores
from results.four_sleeves_20261214 import revision

b, sig, ch, e, q = audit.b, audit.signals, audit.ch, audit.e, audit.q
model, need, ec = ch.model, audit.need, sig.ec
ARCH = audit.OUT
LOCAL = ROOT/"output/k6_repair_20261216"
PIN = "aa8fd391f4ef097a969d66fa396d74e20bf3266f1a186a82a376f98a36e41af0"
STAMP = "284627d6166b14fb0dbed8c3a6482ede81c67316b58fadd914f976646c93157b"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def sources():
    need(sha(ARCH/"manifest.json")==PIN and sha(ARCH/"audit.json")==STAMP,"control release")
    manifest = json.loads((ARCH/"manifest.json").read_bytes())
    files = {k:v for k,v in manifest["sources"].items()
             if k!="strategy_current.py" and (k.endswith(".py") or k.endswith(".parquet") or
                 k.endswith("p03_config_pb.json") or k.endswith("signal_component_returns.csv"))}
    files.update({(ARCH/k).relative_to(ROOT).as_posix():manifest["outputs"][k]
                  for k in ("legs.csv","monthly.csv","bridge.csv","checks.csv","training.csv")})
    for name,expected in files.items():
        need(sha(ROOT/name)==expected,name)
    for path in (Path(__file__),HERE/"PREREG.md",Path(gate.__file__),ARCH/"manifest.json",
                 ARCH/"audit.json",ch.OUT/"financial.json"):
        files[path.relative_to(ROOT).as_posix()] = sha(path)
    return files


RAW = ROOT/"output/k6_source_raw_20261216"
T12 = ROOT/"research/task01_task02"
sys.path.insert(0,str(T12))
from raw_market import RawInputs
sys.path.pop(0)


def projection(days,ids,folder,tmp):
    # Supply the historical reader's native cache format. pandas 3 can expose
    # read-only views; sanitize only an explicitly owned array.
    shape = len(days),len(ids)
    ret = np.full(shape,np.nan)
    flag = np.zeros(shape,np.uint8)
    coverage = []
    for month in days.to_period("M").unique():
        x = pd.read_parquet(folder/f"{month}.parquet",columns=["date","permno","ret","delflg"])
        dates = pd.DatetimeIndex(x.date)
        i,j = days.get_indexer(dates),ids.get_indexer(x.permno)
        keep = j>=0
        need((dates.to_period("M")==month).all() and (i>=0).all()
             and not x.duplicated(["date","permno"]).any(),f"raw keys {month}")
        v = pd.to_numeric(x.ret,errors="coerce").to_numpy(dtype=float,copy=True)
        v[(v < -1)|~np.isfinite(v)] = np.nan
        tag = x.delflg.fillna("?")
        codes = np.select([tag.eq("N").to_numpy(bool),tag.eq("Y").to_numpy(bool)],[1,2],3)
        ret[i[keep],j[keep]]=v[keep]
        flag[i[keep],j[keep]]=codes[keep]
        n,y,u = (int(((codes==c)&keep).sum()) for c in (1,2,3))
        normal = keep & (codes==1) & np.isfinite(v)
        need(u==0 and n>0 and normal.sum()>.9*n and
             len(np.unique(i[normal]))==(days.to_period("M")==month).sum(),f"raw flags or coverage {month}")
        coverage.append(dict(month=str(month),ordinary=n,embedded=y,unknown=u,priced=int(normal.sum())))
    np.save(tmp/"CIZ_RET.npy",ret)
    np.save(tmp/"CIZ_FLAG.npy",flag)
    np.savez(tmp/"CIZ_KEYS.npz",ids=ids.to_numpy(dtype=np.int64),days=days.to_numpy())
    return pd.DataFrame(coverage)


def tape(d,local,src):
    days,cols = d.close.axes
    folder = RAW/"Raw/crsp_daily_raw"
    events = folder/"_delist.parquet"
    need(sha(events)=="6183966b4edd0c09e0e1123108f6b91b4b71144eb9f3dbcedfff69ebc5691903","StkDelists")
    for path in (events,T12/"raw_market.py",T12/"events.py",T12/"ledger.py",
                 *(folder/f"{m}.parquet" for m in days.to_period("M").unique())):
        src[path.relative_to(ROOT).as_posix()]=sha(path)
    raw = RawInputs()
    raw.days,raw.ids = days,cols
    with tempfile.TemporaryDirectory(dir=local) as tmp:
        projection(days,cols,folder,Path(tmp)).to_csv(local/"raw_coverage.csv",index=False)
        raw.raw_init(RAW,Path(tmp),"2000-01-01","2025-12-31")
        need(raw.row0==0 and raw.raw_ret.shape==d.close.shape,"raw calendar")
        trade,dead = (np.zeros(d.close.shape,bool) for _ in range(2))
        ordinary,terminal = (np.full(d.close.shape,np.nan) for _ in range(2))
        records = []
        for k,day in enumerate(days):
            ordinary[k],dead[k],terminal[k] = raw.session_components(k)
            for j,meta in raw.session_metadata.items():
                records.append((day,cols[j],*meta))
        del raw
        gc.collect()
    meta = pd.DataFrame(records,columns="date permno action reason payment status source value".split())
    meta.to_parquet(local/"event_keys.parquet",index=False)
    need(len(meta)==dead.sum() and len(meta)>0 and not meta.duplicated(["date","permno"]).any(),"events")
    prev = np.zeros(d.close.shape,bool)
    for part in pq.ParquetFile(ROOT/"Data/crsp_clean_daily.parquet").iter_batches(
            batch_size=400000,columns=["date","permno","prcflg","vol","adjclose","prc","delret"]):
        rows = part.to_pandas()
        x = rows.loc[rows.permno.isin(cols)]
        i,j = days.get_indexer(x.date),cols.get_indexer(x.permno)
        need((i>=0).all() and (j>=0).all(),"tape keys")
        prev[i,j] = x.delret.notna().to_numpy()
        trade[i,j] = (x.prcflg.eq("TR") & x.vol.gt(0) & x.adjclose.gt(0) & x.prc.gt(0)
                      & np.isfinite(x.adjclose) & np.isfinite(x.prc)).fillna(False).to_numpy(bool)
    need(prev.sum()==6984,"control event count")
    pd.DataFrame(dict(date=days,old=prev.sum(1),current=dead.sum(1),
                      both=(dead&prev).sum(1),unpriced=(dead&np.isnan(terminal)).sum(1))
                 ).to_csv(local/"events.csv",index=False)
    trade &= ~dead
    valid = trade.copy()
    suspended = np.zeros(len(cols),bool)
    for k in range(len(days)):
        valid[k] &= ~suspended
        suspended &= ~trade[k]
        suspended |= dead[k]
    # A Y row never enters ordinary return. Use the actual day even when the
    # legacy return pointed at a quote weeks earlier. Unknown exits keep the mark.
    total = ordinary.copy()
    total[dead] = (1+np.nan_to_num(ordinary[dead]))*(1+np.nan_to_num(terminal[dead]))-1
    need(np.nanmin(total)>=-1 and not np.isinf(total).any(),"raw returns")
    d.ret = pd.DataFrame(total,index=days,columns=cols)
    for key,x in dict(ordinary=ordinary,terminal=terminal,events=dead,valid=valid).items():
        np.save(local/(key+".npy"),x,allow_pickle=False)
    return valid,dead


def windows(d,axis,valid,dead):
    days = d.close.index
    for t in axis:
        start = days.get_loc(t)+1
        stop = days.get_loc(d.rebal[d.rebal.get_loc(t)+1])+1
        r = d.ret.to_numpy()[start+1:stop+1]
        ev = dead[start+1:stop+1]
        need(len(r)==stop-start and not np.isinf(r).any() and np.nanmin(r)>=-1,"returns")
        w = q.ex.Window(valid[start],np.nan_to_num(r),ev)
        w.missing = np.isnan(r)
        w.bad = ~valid[start] & (d.close.to_numpy()[start]>0) & ~dead[start]
        yield w


def train_set(d,dates,book,out):
    me = b.dl.crsp_monthend_me(decisions=d.rebal)
    with patch.object(model.ch,"crsp_monthend_me",side_effect=lambda decisions:me.copy()):
        chars,financial = model.corrected(d,model.ch.all_chars_ext(d))
    ref = json.loads((ch.OUT/"financial.json").read_bytes())
    need(all(ref[k]==v for k,v in financial.items()),"financial evidence changed")
    ch.save(out,"financial",financial)
    known = model.return_realization_dates(d.rebal,d.close.index,lag=1)
    # Membership and z scores never use an outcome, even for the training set.
    blank = pd.DataFrame(np.nan,index=d.rebal,columns=d.close.columns)
    _,complete,names,_ = model.ch.build_panel(d,blank,chars)
    del chars,me
    need(len(names)==18 and sorted(names)==sorted(sum(model.GROUPS.values(),[])),"features")
    z = model.ch.standardize(complete,names)
    need(z.ret.isna().all() and np.isfinite(z[names]).all().all()
         and not z.duplicated(["t","permno"]).any(),"feature keys")
    rows,fit,slopes = [],[],[]
    train = z[z.t.lt("2007-01-01") & z.t.map(known).le("2007-01-31")]
    for t,g in train.groupby("t"):
        w = book[t]
        p = d.close.columns.get_indexer(g.permno)
        need(min(p)>=0,"training keys")
        hit = np.maximum.accumulate(w.events[:,p],axis=0)
        before = np.vstack([np.ones(len(g),bool),~hit[:-1]])
        observed = before & ~w.missing[:,p]
        valid = w.valid[p] & observed.any(0)
        y = np.prod(1+np.where(observed,w.returns[:,p],0.),axis=0)-1
        part = g.loc[valid].copy()
        part["ret"] = y[valid]
        fit.append(part)
        x = part[names].to_numpy(float)
        design = np.column_stack([np.ones(len(part)),x])
        rank = int(np.linalg.matrix_rank(design))
        use = rank==len(names)+1 and len(part)>=50
        if use:
            slopes.append(part)
        rows.append(dict(date=t,settled=known[t],universe=len(g),no_entry=int((~w.valid[p]).sum()),
            no_returns=int((w.valid[p]&~observed.any(0)).sum()),n=len(part),ols=use,rank=rank,
            feature_rank=int(np.linalg.matrix_rank(x)),unpriced_exit=int(
                (valid & ~hit[-1] & w.missing[-1,p]).sum())))
    report = pd.DataFrame(rows)
    need(report.date.dt.to_period("M").tolist()==list(pd.period_range("2001-07","2006-11",freq="M"))
         and report.settled.max()==pd.Timestamp("2007-01-03") and report.feature_rank.min()==13
         and len(slopes)==64,"training support")
    report.to_csv(out/"training.csv",index=False)
    beta = model.fm_ols_b(pd.concat(slopes,ignore_index=True),names)
    pd.DataFrame([beta],columns=names).to_csv(out/"coefficients.csv",index=False)
    return z,known,pd.concat(fit,ignore_index=True),names,beta


def fit_and_gate(d,dates,book,out):
    z,known,train,names,beta = train_set(d,dates,book,out)
    log,risks = [],{}
    for k,tag in enumerate(gate.K,1):
        risks[tag] = model.risk(train,names,d.close.columns,k,tag,log)
        if not log[-1]["converged"]:
            risks["long_"+tag] = model.risk(train,names,d.close.columns,k,"long_"+tag,log,1000)
            need(log[-1]["converged"],"extended fit failed")
    pd.DataFrame(log).to_csv(out/"fits.csv",index=False)
    need("long_k06" not in risks,"K6 convergence")
    def orders(t,keys):
        g = z[z.t==t]
        p = d.close.columns.get_indexer(g.permno)
        need(len(p)>0 and min(p)>=0,"prediction keys")
        x = g[names].to_numpy(float)
        target = np.zeros((len(keys),len(d.close.columns)))
        for i,tag in enumerate(keys):
            target[i,p] = model.weights(x,beta,risks[tag],p)
        return target
    def early(ix,keys):
        rf,mkt,tier,cfg = ch.account_data(d,ix)
        old = np.zeros((len(keys),len(d.close.columns)))
        carry = np.zeros(len(keys))
        records = []
        for i,t in enumerate(ix):
            m = t.to_period("M")+1
            def capital(j,h,r,v):
                return q.account(t,[0,0,0,0,1],np.r_[h,0.],r,v,.001,tier[i],rf.loc[m],mkt.loc[m],cfg)
            rows,old,carry,_,bridge = audit.step(book[t],orders(t,keys),old,carry,.001,True,capital)
            for j,(name,row) in enumerate(zip(keys,rows,strict=True)):
                records.append(dict(**row,spec=name,date=t,settled=known[t],**{k:x[j] for k,x in bridge.items()}))
        return pd.DataFrame(records)
    vd = d.rebal[(d.rebal.year>=2007)&(d.rebal<pd.Timestamp("2009-12-01"))]
    grid = early(vd,list(risks))
    grid.to_csv(out/"validation.csv",index=False)
    pre = early(dates[:58],["k06","k09"])
    pre.to_csv(out/"pre.csv",index=False)
    raw = gate.panel(grid,gate.K,"2007-02",35,"2010-01-04")
    ext = raw.copy()
    for tag in set(risks)-set(gate.K):
        ext[tag[5:]] = gate.panel(grid,[tag],"2007-02",35,"2010-01-04")[tag]
    early_table = gate.panel(pre,["k06","k09"],"2010-02",58,"2014-12-01")
    scores,positive,draws = {},{},[]
    for name,table in (("grid",raw),("converged",ext),("direction",early_table)):
        scores[name] = dict(zip(table.columns,gate.sharpe(table.to_numpy()).tolist()))
        if name!="direction":
            positive[name] = sum(int(row["delta"]>0) for row in gate.omit(table,name,"k06","k09"))
            draws.extend(gate.bootstrap(table,name,"k06",["k05","k07","k08","k09"]))
        else:
            draws.extend(gate.bootstrap(table.rename(columns={"k09":"ref"}),"pre","k06",["ref"]))
    passed = all(max(scores[k],key=scores[k].get)=="k06" and positive[k]>15 for k in positive)
    passed &= scores["direction"]["k06"]>scores["direction"]["k09"]
    pd.DataFrame(draws).to_csv(out/"early_intervals.csv",index=False)
    ch.save(out,"gate",dict(eligible=passed,sharpe=scores,omit_wins=positive))
    e.log("Pre-development decision",passed,scores,positive)
    need(passed,"frozen K6 gate failed; halt release")
    panel = np.stack([orders(t,["k06"])[0] for t in dates])
    coverage = np.abs(panel[:,risks["k06"].fallback]).sum(1)
    pd.DataFrame(dict(date=dates,fallback=coverage)).to_csv(out/"coverage.csv",index=False)
    return panel


def base():
    raw = ec.prepare(None,None,top_univ=3000)
    ids = raw.close.columns[raw.univ.any(axis=0)]
    d = ec.FactorData(raw.close[ids],raw.ret[ids],raw.mcap[ids],None,
                      raw.ff,raw.rebal,raw.univ[ids])
    need(d.close.shape==(6539,10663) and d.ff.index.equals(d.close.index),"input axes")
    return d


def main(local):
    src = sources()
    e.log("Building CRSP and restoring dated CIZ events")
    d = base()
    valid,dead = tape(d,local,src)
    axis = d.rebal[:-2]
    dates = axis[axis>="2010-01-01"]
    need(len(dates)==190 and dates[-1]==pd.Timestamp("2025-10-31"),"risk months")
    np.savez(local/"axes.npz",days=d.close.index.to_numpy(),cols=d.close.columns.to_numpy(dtype=np.int64),
        close=d.close.to_numpy(),dates=d.rebal.to_numpy(),mcap=d.mcap.loc[d.rebal].to_numpy(),
        univ=d.univ.to_numpy(),ff=d.ff[["rf","mkt","mktrf","smb","hml"]].to_numpy(float))
    early = axis[axis<="2014-10-31"]
    book = dict(zip(early,windows(d,early,valid,dead),strict=True))
    e.log("Rebuilding OLS, IPCA and early accounts")
    panel = fit_and_gate(d,dates,book,local)
    np.save(local/"ipca.npy",panel,allow_pickle=False)
    hashes = {p.name:sha(p) for p in local.iterdir() if p.is_file()}
    ch.save(local,"freeze",dict(sources=src,outputs=hashes))
    e.log("Early evidence frozen")


def test():
    from types import SimpleNamespace
    days = pd.bdate_range("2001-01-31","2001-03-02")
    axis = days[[0,-3]]
    ret = np.zeros((len(days),2))
    ret[1]=.8
    ret[2]=[.1,np.nan]
    ret[3,0]=-.5
    ret[4,0]=.9
    ev = np.zeros_like(ret,bool)
    ev[3,0]=True
    d = SimpleNamespace(close=pd.DataFrame(ret,index=days),ret=pd.DataFrame(ret),rebal=axis)
    w = next(windows(d,axis[:1],~ev,ev))
    np.testing.assert_allclose(w.current,[-.45,0.])
    need(w.missing[0,1] and w.drift[0]==0,"unknown mark and first event")
    with tempfile.TemporaryDirectory() as tmp:
        x = pd.DataFrame(dict(date=days[:1],permno=[1],ret=[.1],delflg=["N"]))
        x.to_parquet(Path(tmp)/"2001-01.parquet",index=False)
        projection(days[:1],pd.Index([1]),Path(tmp),Path(tmp))
        np.testing.assert_allclose(np.load(Path(tmp)/"CIZ_RET.npy"),[[.1]])
    audit.test()


if __name__=="__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1:]==["--test"]:
            test()
        else:
            need(len(sys.argv)==1 and not LOCAL.exists(),"local archive already exists or wrong arguments")
            LOCAL.mkdir(parents=True)
            main(LOCAL)
