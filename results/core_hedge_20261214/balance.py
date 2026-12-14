"""事前分组并压低超配侧。仅使用决策日已知的原始目标和当期分组。"""
import numpy as np
import pandas as pd
from data_loader import iter_parquet_slice
from design import require

SIC = "Data/Compustat/raw/crsp_secinfo.parquet"
OTHER = ("industry", "size")


def mapping(d):
    src = pd.concat(iter_parquet_slice(SIC, columns=[
        "permno","secinfostartdt","secinfoenddt","siccd"]),ignore_index=True)
    start = src.secinfostartdt.astype("datetime64[us]")
    end = src.secinfoenddt.astype("datetime64[us]")
    src["sector"] = (src.siccd//100).where(src.siccd.between(100,9899))
    industry, size = {}, {}
    for t in d.rebal:
        row = src.loc[(start<=t) & (end.isna() | (end>=t)),["permno","sector"]].drop_duplicates()
        row = row.loc[~row.permno.duplicated(keep=False)].dropna()
        industry[t] = row.set_index("permno").sector
        mc = d.mcap.loc[t].where(d.univ.loc[t]).dropna()
        size[t] = pd.qcut(mc.rank(method="first"),10,labels=False) if len(mc)>=10 else pd.Series(dtype=float)
    return {"industry":industry, "size":size}


def matched(w, g):
    g = g.reindex(w.index)
    unknown = w[g.isna()].abs().sum()/2
    x = w[g.notna()]
    sides = pd.DataFrame({"L":x.clip(lower=0),"S":-x.clip(upper=0)})
    total = sides.groupby(g.reindex(x.index)).transform("sum")
    available = total.min(axis=1)
    y = x * available / total.L.where(x>0,total.S)
    retained = y.abs().sum()/2
    require(retained>0 and np.isfinite(y).all(), "没有可配平的组")
    y = y[y!=0] / retained
    require(abs(y.abs().sum()-2)<1e-10 and y.groupby(g.reindex(y.index)).sum().abs().max()<1e-10,
            "组内净额或总仓位")
    return y, dict(unknown=unknown, retained=retained, imbalance=1-unknown-retained,
                   count=len(y), max_weight=y.abs().max(),before_count=len(w))


def rebalance(targets, groups, spec, live):
    new, rows = {}, []
    for t, w in targets.items():
        if not len(w):
            new[t] = w
            continue
        new[t], audit = matched(w, groups[t])
        if t in live:
            rows.append(dict(spec=spec,formation_date=t,**audit))
    require(len(rows)==len(live), "配平记录缺月")
    return new, pd.DataFrame(rows)
