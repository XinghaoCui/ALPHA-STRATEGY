"""Evaluate frozen 36-cross-section plan on reusable real formation snapshots."""
from pathlib import Path
import time

import numpy as np
import pandas as pd

from canonical_real_validation import SUBSPACES, OUT, ROOT, evaluate_month
from phase46b_keys import resources

def main():
    frames=pd.read_parquet(OUT/"L10_VALIDATION_PANEL.parquet")
    ff=pd.read_parquet(ROOT/"CRSP/ff_factors_daily.parquet",columns=["date","rf"])
    rf=(1+ff.rf).groupby(ff.date.dt.to_period("M")).prod()-1
    start=time.perf_counter()
    available,_=resources()
    checks=[]
    names=["path","depth","members","missing_weight","eligible","A","B",
           "C_minus100","C_minus30","C_zero","C_plus100"]
    for i,pair in enumerate(SUBSPACES,1):
        rows=[]
        for month,group in frames.groupby("formation"):
            realized_month=pd.Period(group.holding.iloc[0])
            assert group.holding.nunique()==1
            data=evaluate_month(group,["LME",*pair],rf.loc[realized_month])
            table=pd.DataFrame(data,columns=names)
            assert len(table)==1507
            table.insert(0,"formation",month)
            rows.append(table)
        result=pd.concat(rows,ignore_index=True)
        result.to_parquet(OUT/f"XS{i:02d}_FOUR_MONTH.parquet",index=False)
        groups=result.groupby("path")
        admitted=int(groups.eligible.all().sum())
        checks.append(dict(cross_section=f"XS{i:02d}",feature_2=pair[0],feature_3=pair[1],
              formations=result.formation.nunique(),paths=groups.ngroups,
              eligible_in_all_four=admitted,observed_B=int(result.B.notna().sum())))
    summary=pd.DataFrame(checks)
    summary.to_csv(OUT/"CROSS_SECTION_FOUR_MONTH_COVERAGE.csv",index=False)
    print("4-month x36 eligible",summary.eligible_in_all_four.min(),summary.eligible_in_all_four.median(),
          summary.eligible_in_all_four.max(),"secs",time.perf_counter()-start,
          "RAM available/peak bytes",available,resources()[1])

if __name__=="__main__":
    main()
