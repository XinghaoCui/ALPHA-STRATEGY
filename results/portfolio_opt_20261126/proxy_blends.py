"""Conditional OAP proxy blends on the published realization month. Run from any working directory."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OAP = ROOT / "DAta.updated" / "OpenAssetPricing"
NAMES = ["DivSeason", "CustomerMomentum"]


def sr(x):
    return np.mean(x, axis=-1) / np.std(x, axis=-1, ddof=1) * np.sqrt(12)


def stats(x):
    nav = (1+x).cumprod()
    return dict(months=len(x), annual_mean=x.mean()*12, volatility=x.std()*np.sqrt(12),
                sharpe=sr(x.to_numpy()), mdd=(nav/nav.cummax().clip(lower=1)-1).min())


def main():
    doc = pd.read_csv(OAP/"SignalDoc.csv", index_col="Acronym").loc[NAMES]
    raw = pd.read_parquet(OAP/"PredictorLSretWide.parquet", columns=["date", *NAMES])
    raw.index = pd.to_datetime(raw.pop("date")).dt.to_period("M")
    assert raw.index.is_unique and (doc.Sign == 1).all()
    daily = pd.read_parquet(OAP/"PredictorVW.parquet", filters=[("signalname","in",NAMES)])
    checks = []
    for n in NAMES:
        t = daily[daily.signalname==n].pivot(index="date",columns="port",values="ret")
        endpoints = sorted(c for c in t.columns if c.isdigit())
        p = t[[endpoints[0],endpoints[-1],"LS"]].dropna()
        err = (p.iloc[:,1]-p.iloc[:,0]-p.LS).abs().max()
        assert len(p)>20 and err<1e-8, (n,err)
        month = pd.to_datetime(p.index).to_period("M")
        # Daily VW differs from source monthly portfolio weighting (especially DivSeason).
        compounded=(1+p.LS/100).groupby(month).prod()-1
        pair=pd.concat([compounded,raw[n]/100],axis=1).dropna()
        corr=pair.iloc[:,0].corr(pair.iloc[:,1]); ratio=pair.iloc[:,1].std()/pair.iloc[:,0].std()
        assert corr>0 and .15<ratio<6,(n,corr,ratio)
        op=raw[n].loc[str(int(doc.loc[n,'SampleStartYear'])):str(int(doc.loc[n,'SampleEndYear']))]
        checks.append(dict(signal=n,raw_sign=doc.loc[n,'Sign'],source_weight=doc.loc[n,'Stock Weight'],
                            endpoint_error=err,daily_monthly_corr=corr,monthly_to_daily_vol_ratio=ratio,
                            original_paper_monthly_percent=doc.loc[n,'Return'],raw_window_mean=op.mean(),
                            adopted_monthly_scale=.01))
    base=pd.read_csv(ROOT/'results/riskparity_baseline_series.csv',index_col=0,parse_dates=True)['风险平价iv'].dropna()
    base.index=base.index.to_period('M')+1
    data=pd.concat([base.rename('IV'),raw[NAMES]/100],axis=1).reindex(base.index)
    assert len(base)==131 and base.index.is_unique and not data.isna().any().any()
    assert base.index.equals(pd.period_range(base.index[0],base.index[-1],freq='M'))
    n=len(data);block=6; rng=np.random.default_rng(20261126)
    starts=rng.integers(0,n-block+1,(4000,int(np.ceil(n/block))))
    idx=(starts[:,:,None]+np.arange(block)).reshape(len(starts),-1)[:,:n]
    rows=[];sub=[]; seq=data.copy()
    worst=base.nsmallest(10).index
    for label, signals in [('DivSeason',[NAMES[0]]),('CustomerMomentum',[NAMES[1]]),('equal_pair',NAMES)]:
        f=data[signals].mean(axis=1)
        for budget in [.05,.10,.20]:
            for haircut in [0,.25,.50]:
                # A fixed, ex-post stress on expected gross return. Preserve the volatility path.
                for drag in [0,10,25,50]:
                    adjusted=f-haircut*f.mean()-drag*1e-4
                    blend=(1-budget)*base+budget*adjusted
                    common=dict(proxy=label,weight=budget,mean_haircut=haircut,monthly_sleeve_bps=drag)
                    delta_boot=sr(blend.to_numpy()[idx])-sr(base.to_numpy()[idx])
                    rows.append(dict(**common,**stats(blend),delta_sr=sr(blend.to_numpy())-sr(base.to_numpy()),
                                     delta_sr_lo=np.quantile(delta_boot,.025),delta_sr_hi=np.quantile(delta_boot,.975),
                                     worst_iv10_monthly_delta=(blend-base).loc[worst].mean(),corr_iv=base.corr(f)))
                    if haircut==0 and drag==0 and budget==.10:
                        seq[label+'_10pct']=blend
                        for window,get in [('full',base.index),('pre2021',base.index[base.index.year<2021]),('2021plus',base.index[base.index.year>=2021])]:
                            sub.append(dict(proxy=label,window=window,**stats(blend.loc[get]),delta_sr=sr(blend.loc[get].to_numpy())-sr(base.loc[get].to_numpy())))
    pd.DataFrame(checks).to_csv(HERE/'proxy_direction_units.csv',index=False)
    pd.DataFrame(rows).to_csv(HERE/'proxy_scenarios.csv',index=False)
    pd.DataFrame(sub).to_csv(HERE/'proxy_subperiod.csv',index=False)
    seq.index.name='realization_month';seq.to_csv(HERE/'proxy_monthly.csv')
    ((1+seq).cumprod()).to_csv(HERE/'proxy_nav.csv')
    seq.loc[worst].sort_index().to_csv(HERE/'proxy_worst_iv_months.csv')
    print(pd.DataFrame(rows).query('weight==.1 and mean_haircut==0 and monthly_sleeve_bps==0')[['proxy','sharpe','delta_sr','delta_sr_lo','delta_sr_hi','mdd','worst_iv10_monthly_delta']].to_string(index=False))
    print('Baseline',stats(base),'dates',str(base.index[0]),str(base.index[-1]))
    print(pd.DataFrame(checks).to_string(index=False))


if __name__=='__main__':
    main()
