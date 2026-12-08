"""Verify complete pre-test feature shards against independently assembled real snapshots."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from canonical_features import CANONICAL
from canonical_panel_cache import PANEL
from canonical_hierarchy import PRETEST

OUT=Path("results/aptree_alpha_20261204/phase_04_10_l10/run_002")

def main():
    bounded=pd.read_parquet(OUT/"L10_VALIDATION_PANEL.parquet")
    checks={}
    for month,g in bounded.groupby("holding"):
        frame=pd.read_parquet(PANEL/f"{month}.parquet").set_index("permno")
        b=g.set_index("permno")
        a=frame.reindex(b.index)
        for feature in (*CANONICAL,"holding_return"):
            np.testing.assert_allclose(a[feature],b[feature],rtol=1e-9,atol=1e-11,equal_nan=True)
        checks[month]=len(g)
    rows=[]
    for month in PRETEST:
        p=PANEL/f"{month}.parquet"
        data=pd.read_parquet(p)
        assert data.holding.eq(str(month)).all() and data.permno.is_unique
        assert data.formation_date.lt(month.start_time).all()
        rows.append({"month":str(month),"eligible":len(data),
                     **data[[*CANONICAL,"holding_return"]].count().to_dict()})
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/"FULL_L10_PRETEST_COVERAGE.csv",index=False)
    info=dict(real_snapshot_parity=checks,pretest_months=len(frame),
              security_months=int(frame.eligible.sum()),
              coverage={key:int(frame[key].sum()) for key in (*CANONICAL,"holding_return")})
    (OUT/"PANEL_PARITY.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(json.dumps(info,indent=2))

if __name__=="__main__":
    main()
