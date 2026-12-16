"""Independent attribution of the frozen control's missing returns, no return substitution."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parents[1]
ROOT,OUT = HERE.parents[1],HERE/"out"
sys.path.insert(0,str(ROOT))
from ipca_portfolio import tangency_ls


def need(ok,label):
    if not ok:
        raise ValueError(label)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load():
    temp = Path(tempfile.gettempdir())
    t = temp/"alpha-four-4ae403dfc0d2c4db515abf05d91c418d54232c982f455702d5b663c183bd58cf.npy"
    f = temp/"alpha-ipca6-exposure-20261215.npz"
    need(sha(t)=="199021b26dac50b93995de8de7e40d1423011e7d28bda313d44e1afe0996bd02"
         and sha(f)=="16ed971c716886b9094926aaa98c6a6aa97f06f075a5e9d6458ad2dcc49aefa9","cache")
    panel = np.load(t,allow_pickle=False)
    with np.load(f,allow_pickle=False) as bundle:
        c = dict(bundle)
    panel[:,4] = 0.
    for i,sl in enumerate(np.split(np.arange(len(c["p"])),np.cumsum(c["sizes"])[:-1])):
        p = c["p"][sl]
        panel[i,4,p] = tangency_ls(c["mu"][sl],c["B"][sl],c["cov"],c["d"][p])
    return panel[60:],pd.Index(c["cols"]),c["dates"][60:]


def lifecycle(cols,held,x,days,end):
    # Ex-post evidence only. Never supply end dates to the trade or mark logic.
    asset = cols[held]
    cut = pd.Timestamp("2025-11-28")
    dates = pd.Series(days[end[held]],index=asset)
    need(min(end[held])>=0 and len(dates)==25,"terminal positions")
    source = ROOT/"DAta.updated/CRSP/CRSP/crsp_clean_daily.parquet"
    master = ROOT/"DAta.updated/Compustat/raw/crsp_secinfo.parquet"
    rules = [("permno","in",asset.tolist())]
    info = pd.read_parquet(master,columns=["permno","securityenddt"],filters=rules)
    info["securityenddt"] = pd.to_datetime(info.securityenddt,errors="coerce")
    ends = info.groupby("permno").securityenddt.max().reindex(asset)
    raw = pd.read_parquet(source,columns=["date","permno","tot_ret","delret","delret_imputed"],filters=rules)
    raw["date"] = pd.to_datetime(raw.date)
    raw = raw[raw.date<=cut]
    later = raw.date.gt(raw.permno.map(dates))
    event = raw.date.ge(raw.permno.map(dates)) & raw.delret.notna()
    retire = asset.isin(raw.loc[event,"permno"])
    finished = ends.le(cut).to_numpy()
    return dict(secondary=sha(source),master=sha(master),script=sha(Path(__file__)),
                covered=int(asset.isin(raw.permno).sum()),known_end=int(ends.notna().sum()),
                ended=int(finished.sum()),ended_at_last_return=int(ends.eq(dates).sum()),
                later_returns=int(raw.loc[later & raw.tot_ret.notna(),"permno"].nunique()),
                event_on_or_after=int(retire.sum()),
                imputed=int(raw.loc[event & raw.delret_imputed.eq(True),"permno"].nunique()),
                ended_without_event=int((finished & ~retire).sum()),
                ended_gross=float(abs(x[held][finished]).sum()))


def main():
    manifest = json.loads((OUT/"manifest.json").read_bytes())
    digest = sha(OUT/"manifest.json")
    need(digest=="aa8fd391f4ef097a969d66fa396d74e20bf3266f1a186a82a376f98a36e41af0","audit version")
    for name in ("monthly.csv","bridge.csv"):
        need(sha(OUT/name)==manifest["outputs"][name],name)
    def read(name):
        return pd.read_csv(OUT/name,float_precision="round_trip").query(
            "spec=='four_iv_k6' and mode=='fixed'").set_index("month",verify_integrity=True)
    df = read("monthly.csv").join(read("bridge.csv").drop(columns=["mode","spec"]))
    panel,cols,clock = load()
    formed = pd.DatetimeIndex(df.formation_date)
    need(len(df)==len(panel)==130 and
         any(np.array_equal(formed.as_unit(u).asi8,clock) for u in ("ns","us","ms","s")),"dates")
    ff = "Data/ff_factors_daily.parquet"
    data = "Data/crsp_clean_daily.parquet"
    for key in (ff,data):
        need(sha(ROOT/key)==manifest["sources"][key],key)
    days = pd.DatetimeIndex(pd.read_parquet(ROOT/ff,columns=["date"]).date).sort_values()
    days = days[days>=pd.Timestamp("2009-12-01")]
    need(days.is_unique and days[0]<=formed[0],"daily axis")
    z = (len(days),len(cols))
    ret = np.full(z,np.nan,np.float32)
    seen,dead,valid = (np.zeros(z,bool) for _ in range(3))
    for part in pq.ParquetFile(ROOT/data).iter_batches(batch_size=300000,
            columns=["date","permno","tot_ret","delret","adjclose"]):
        x = part.to_pandas()
        a,b = days.get_indexer(x.date),cols.get_indexer(x.permno)
        ok = (a>=0)&(b>=0)
        ix = (a[ok],b[ok])
        seen[ix] = True
        ret[ix] = x.tot_ret.to_numpy()[ok]
        dead[ix] = x.delret.notna().to_numpy()[ok]
        valid[ix] = x.adjclose.gt(0).to_numpy()[ok]&~dead[ix]
    # Do not let a December observation resolve a November gap.
    last = days.searchsorted(pd.Timestamp("2025-12-01"))
    starts = days.get_indexer(formed)+1
    need(starts.min()>0 and last>starts[-1],"coverage")

    x = np.zeros(len(cols))
    suspended = np.zeros(len(cols),bool)
    active = np.zeros(len(cols),int)
    names = ["core_weight","weight_ibes","weight_wq40Q","weight_neissQ","weight_ipca"]
    counts, peaks, depths = [], [], []
    prior = 0
    for i,((month,row),start,stop) in enumerate(zip(df.iterrows(),starts,np.r_[starts[1:]+1,last],strict=True)):
        for k in range(prior,start):
            suspended &= ~valid[k]
            suspended |= dead[k]
        prior = start
        order = row[names].to_numpy(float)@panel[i,:,:-1]
        can = valid[start]&~suspended
        x[can] = order[can]
        np.testing.assert_allclose([np.abs(x).sum(),x.sum()],[row.gross_exposure,row.net_exposure],
                                   rtol=0,atol=1e-11)
        amount = 0.
        n = 0
        for k in range(start+1,stop):
            miss = (x!=0)&np.isnan(ret[k])
            active = np.where(miss,active+1,0)
            n += int(miss.sum())
            amount += np.abs(x[miss]).sum()
            if miss.any():
                ids = np.flatnonzero(miss)
                counts.extend((k,j,float(x[j]),bool(seen[k,j])) for j in ids)
                peaks.append(float(np.abs(x[miss]).sum()))
                depths.append(int(active.max()))
            x *= 1+((1.+np.nan_to_num(ret[k]))-1.).astype(float)
            x[dead[k]]=0.
        np.testing.assert_allclose([n,amount],[row.missing_days,row.missing_notional_days],
                                   rtol=0,atol=1e-11)
        x /= 1+row.ls_net
    # Retrospective classification only; never affect past trades or P&L.
    end = np.where(np.isfinite(ret[:last]),np.arange(last)[:,None],-1).max(0)
    gap = pd.DataFrame(counts,columns=["day","id","position","present"])
    still = gap.day.to_numpy()>end[gap.id.to_numpy()]
    held = (x!=0)&(active>0)
    def exposure(mask):
        return dict(n=int(mask.sum()),long=float(np.maximum(x[mask],0).sum()),
                    short=float(np.maximum(-x[mask],0).sum()))
    report = dict(manifest=digest,script=sha(Path(__file__)),months=len(df),sessions=int(last-starts[0]),
                  missing=len(gap),absent_rows=int((~gap.present).sum()),securities=gap.id.nunique(),
                  recovered_days=int((~still).sum()),no_later_return_days=int(still.sum()),
                  no_later_return_securities=int(gap.id[still].nunique()),
                  peak=float(max(peaks)),longest=int(max(depths)),end=exposure(held),
                  end_21=exposure(held&(active>=21)),end_252=exposure(held&(active>=252)))
    doc = json.loads((HERE/"gaps.json").read_bytes())
    need({k:v for k,v in report.items() if k!="script"}==
         {k:v for k,v in doc.items() if k!="script"},"frozen gaps")
    report["scanned_return_days"] = report["sessions"]-1
    report["cross_check"] = lifecycle(cols,held,x,days,end)
    print(json.dumps(report,indent=2))
    target = HERE/"lifecycle.json"
    if target.exists():
        need(json.loads(target.read_bytes())==report,"existing audit differs")
    else:
        with target.open("x",encoding="utf8") as f:
            json.dump(report,f,indent=2)


if __name__=="__main__":
    main()
