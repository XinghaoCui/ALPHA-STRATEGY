import pandas as pd, numpy as np
from e1_common import *
X=load_features(); L=load_labels_dev()
print(pd.read_csv(OUT/'feature_coverage_by_decade.csv',index_col=0).round(2).T.to_string())
D=X.merge(L,on=['t','permno']); D=D.sort_values(['t','permno']).reset_index(drop=True)
print('dev rows',len(D),'t range',D.t.min(),D.t.max(),'months',D.t.nunique(),'univ/month med',D.groupby('t').size().median())
g=month_groups(D.t.values)
rows=[]
for f in FEATS:
    for nm,(a,b) in {'1963-89':('1963','1989-11-30'),'1990-99':('1990','1999-12-31')}.items():
        m=(D.t>=a)&(D.t<=b); Dm=D[m].reset_index(drop=True); gm=month_groups(Dm.t.values)
        ic=monthly_rank_ic(Dm['r_'+f].to_numpy(),Dm.y.to_numpy(),gm)
        rows.append(dict(f=f,per=nm,ic=np.nanmean(ic),t=np.nanmean(ic)/np.nanstd(ic)*np.sqrt(np.sum(~np.isnan(ic)))))
r=pd.DataFrame(rows).pivot(index='f',columns='per',values=['ic','t']).loc[FEATS]
print(r.round(4).to_string())
print('missing indicator means dev:', D[MISS].mean().round(3).to_dict())
print(D[[ 'r_'+f for f in ['mom12_1','mom6_1','vol1m','ivol','maxret','turn','dolvol','size','amihud']]].corr().round(2).to_string())
print('fwd NaN in univ (dev):', D.fwd.isna().mean())
