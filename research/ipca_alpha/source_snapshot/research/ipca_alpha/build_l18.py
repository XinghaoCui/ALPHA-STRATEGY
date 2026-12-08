"""Limited historical smoke tests only. No model fitting."""
from config import OUTPUT
from data_adapter import bind

def main():
    dl = bind()
    import numpy as np
    import pandas as pd
    import characteristics as ch
    from factors import prepare
    from factor_eval import forward_returns_delayed
    rows, summaries, lag_checks = [], [], []
    for year in (2010, 2020, 2025):
        d = prepare(start=f"{year-1}-01-01", end=f"{year}-04-07", top_univ=3000)
        # Keep lookback daily prices; construct only three decision months.
        d.rebal = d.rebal[(d.rebal.year == year) & (d.rebal.month <= 3)]
        d.univ = d.univ.reindex(d.rebal)
        original_me = dl.crsp_monthend_me
        def bounded_me(start=None, end=None, decisions=None):
            return original_me(start=f"{year}-01-01", end=f"{year}-03-31", decisions=decisions)
        ch.crsp_monthend_me = bounded_me
        fa=dl.load_comp('a',columns=ch.FUND_COLS+ch.EXT_FUND_COLS)
        me=bounded_me(decisions=d.rebal)
        merged=dl.merge_comp_crsp(fa,me)
        matched=merged['avail'].notna()
        lag_checks.append(dict(year=year,me_rows=len(me),matched=int(matched.sum()),future_available=int((merged.loc[matched,'avail']>merged.loc[matched,'date']).sum()),annual_lag_mismatch=int((merged.loc[matched,'avail']!=(merged.loc[matched,'datadate']+pd.DateOffset(months=6)).dt.normalize()).sum()),duplicate_stock_month=int(merged.duplicated(['permno','date']).sum())))
        del fa,me,merged
        chars = ch.all_chars_ext(d)
        fwd = forward_returns_delayed(d)
        panel, complete, names, coverage = ch.build_panel(d, fwd, chars)
        z = ch.standardize(complete, names)
        for name in names:
            x = panel[name].replace([np.inf,-np.inf],np.nan)
            zz = z[name]
            rows.append(dict(year=year,characteristic=name,coverage=coverage[name],missing=int(x.isna().sum()),p01=x.quantile(.01),median=x.median(),p99=x.quantile(.99),minimum=x.min(),maximum=x.max(),standardized_mean=zz.mean(),standardized_std=zz.std(ddof=0),max_month_mean=float(z.groupby("t")[name].mean().abs().max()),max_month_std_error=float((z.groupby("t")[name].std(ddof=0)-1).abs().max()),finite=bool(np.isfinite(zz).all())))
        summaries.append(dict(year=year,months=len(d.rebal),rows=len(panel),usable=len(complete),duplicate_keys=int(panel.duplicated(["permno","t"]).sum()),rf_missing=int(d.ff.rf.isna().sum()),characters=len(names),forward_rf_finite=bool(np.isfinite([np.prod(1+d.ff.rf.iloc[d.ret.index.get_loc(d.rebal[k])+2:d.ret.index.get_loc(d.rebal[k+1])+2])-1 for k in range(len(d.rebal)-1)]).all())))
        print(summaries[-1],flush=True)
        del d,chars,panel,complete,z
    OUTPUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(lag_checks).to_csv(OUTPUT/"l18_lag_checks.csv",index=False)
    pd.DataFrame(rows).to_csv(OUTPUT/"l18_characteristic_audit.csv",index=False)
    pd.DataFrame(summaries).to_csv(OUTPUT/"l18_smoke_test_summary.csv",index=False)
if __name__ == "__main__": main()
