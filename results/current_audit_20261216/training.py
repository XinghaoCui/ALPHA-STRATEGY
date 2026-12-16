"""Training-only execution checks; keep the original universe standardization."""
import numpy as np
import pandas as pd
from results.ipca_budget_20261215 import run as b


def inspect(d,train,names,out):
    dates = pd.DatetimeIndex(sorted(train.t.unique()))
    rows, filtered, full = [], [], []
    for (t,g),window in zip(train.groupby("t"),b.ch.validation_windows(d,dates),strict=True):
        p = d.close.columns.get_indexer(g.permno)
        b.need((p>=0).all(),"training key")
        x = g[names].to_numpy(float)
        rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(g)),x])))
        if rank == len(names)+1:
            full.append(g)
        flat = "|".join(np.array(names)[np.ptp(x,axis=0)==0])
        start = d.close.index.get_loc(t)+1
        sl = slice(start+1,start+1+len(window.returns))
        ret = d.ret.to_numpy()[sl][:,p]
        original = np.nanprod(1.+ret,axis=0)-1.
        np.testing.assert_allclose(g.ret,original,atol=1e-6,rtol=1e-6)
        past = np.maximum.accumulate(window.events[:,p],axis=0)
        after = np.vstack([np.zeros(len(g),bool),past[:-1]])
        adj = ret.copy()
        adj[after] = np.nan
        valid = window.valid[p]
        # Preserve original labels bit for bit if no post-event return was included.
        changed = (after & np.isfinite(ret) & (ret!=0)).any(0)
        cleaned = g.copy()
        cleaned.loc[changed,"ret"] = (np.nanprod(1.+adj,axis=0)-1.)[changed]
        filtered.append(cleaned.loc[valid])
        rows.append(dict(date=t,n=len(g),rank=rank,flat=flat,no_entry=int((~valid).sum()),
                         clean_rank=int(np.linalg.matrix_rank(x[valid])),
                         post_event=int(changed.sum()),missing_observations=int(np.isnan(ret).sum()),
                         valid_n=int(valid.sum())))
    pd.DataFrame(rows).to_csv(out/"training.csv",index=False)
    keep = pd.concat(filtered,ignore_index=True)
    b.need(keep.t.nunique()==65 and keep.t.max()<pd.Timestamp("2007-01-01"),"training support")
    return keep,b.model.fm_ols_b(pd.concat(full,ignore_index=True),names)
