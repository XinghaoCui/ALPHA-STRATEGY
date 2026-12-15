"""Compare only the specified GitHub WQ40 branches with cached DATA01 scores."""
import sys
import warnings
import numpy as np
import pandas as pd
from data_raw import CACHE, D01, HERE, STRATEGY

sys.path.insert(0,str(STRATEGY))
from alpha_ops import cs_rank, ts_corr
from fiveleg_variant_utils import decile_target


def evaluate(high,vol,eligible,day_pool,ever):
    def ranked_corr(pool,pit):
        r=[np.stack([cs_rank(row) for row in np.where(pool,m,np.nan)])[:,eligible]
           for m in (high,vol)]
        score = -ts_corr(*r,min_obs=8)
        if pit:
            valid=np.isfinite(r[0])&np.isfinite(r[1])
            for side in r:
                score[np.max(side,axis=0,where=valid,initial=-np.inf)
                      <= np.min(side,axis=0,where=valid,initial=np.inf)]=np.nan
        return score
    return {"GH_PIT":ranked_corr(day_pool,True),"GH_FORMATION":ranked_corr(eligible,False),
            "GH_LEGACY":ranked_corr(ever,False)}


def main():
    with np.load(CACHE/"keys.npz") as k:
        dates=pd.DatetimeIndex(k["days"])
        ids=pd.Index(k["ids"])
    a={s:np.load(CACHE/f"{s}.npy",mmap_mode="r") for s in ["prc","high","vol","mvel1","adjclose"]}
    me=dates[~dates.to_period("M").duplicated(keep="last")]
    loc=dates.get_indexer(me)
    cap=pd.DataFrame(a["mvel1"][loc],index=me,columns=ids)
    eligible=cap.where((abs(a["prc"][loc])>=5)&np.isfinite(a["adjclose"][loc])).rank(
        axis=1,ascending=False,method="first").le(3000)
    cached=pd.read_parquet(D01/"Modified_WQ40Q_SCORES.parquet")
    target=pd.read_parquet(D01/"Modified_WQ40Q_TARGETS.parquet")
    rows=[]; proofs=[]
    for date,g in cached.groupby("date"):
        day=dates.get_loc(date)
        last=np.searchsorted(loc,np.arange(day-9,day+1),side="right")-1
        now=eligible.loc[date].to_numpy()
        byday=eligible.to_numpy()[last]
        h,v=(a[field][day-9:day+1] for field in ("high","vol"))
        full=eligible.to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            values=evaluate(h,v,now,byday,full.any(axis=0))
            # Make a stock that is absent in all ten masks look extreme solely after formation.
            future_only=~byday.any(axis=0)
            h_alt=h.copy();v_alt=v.copy()
            h_alt[:,future_only]=1e9;v_alt[:,future_only]=1e9
            ref=evaluate(h_alt,v_alt,now,byday,full[:me.get_loc(date)+1].any(axis=0))
            np.testing.assert_array_equal(values["GH_PIT"],ref["GH_PIT"])
        old=g.set_index("permno").score_new
        w=target[target.date.eq(date)].set_index("permno").weight_new.dropna()
        wold=target[target.date.eq(date)].set_index("permno").weight_old.dropna()
        cache_legacy=g.set_index("permno").score_old
        t_pairs=[("DATA01_PIT","GH_PIT"),("GH_FORMATION","GH_PIT"),("GH_LEGACY","GH_PIT"),
                 ("DATA01_LEGACY","GH_LEGACY")]
        series={k:pd.Series(x,index=ids[now]) for k,x in values.items()}
        series.update(DATA01_PIT=old,DATA01_LEGACY=cache_legacy)
        weights={k:decile_target(x.reindex(ids),pd.Series(now,index=ids),ids) for k,x in series.items()}
        weights.update(DATA01_PIT=w,DATA01_LEGACY=wold)
        for left,right in t_pairs:
            x,y=series[left].align(series[right]); p,q=weights[left].align(weights[right],fill_value=0)
            rows.append(dict(section="WQ40 GitHub fixed variants",scope=f"{left} vs {right}",date=date,
                 old_scores=x.notna().sum(),new_scores=y.notna().sum(),joint_scores=(x.notna()&y.notna()).sum(),
                 score_mae=(x-y).abs().mean(),score_max=(x-y).abs().max(),score_corr=x.corr(y),
                 score_changes=(x.isna().ne(y.isna())|(x-y).abs().gt(1e-12)).sum(),
                 old_targets=p.ne(0).sum(),new_targets=q.ne(0).sum(),target_l1=(p-q).abs().sum(),
                 target_changes=(p-q).abs().gt(1e-12).sum()))
        proofs.append(dict(test="GH PIT vs future membership and raw quotes",scope="latest known month-end pool",
                           date=date,result="PASS",rows=int(future_only.sum()),
                           evidence="Unseen columns set to extreme values and future monthly membership dropped"))
    pd.DataFrame(rows).to_csv(HERE/"WQ_COMPARISON_CHECKPOINT.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(proofs).to_csv(HERE/"PIT_WQ_CHECKPOINT.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":
    main()
