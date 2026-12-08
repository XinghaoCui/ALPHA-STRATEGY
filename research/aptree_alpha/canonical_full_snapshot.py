"""One full eligible cross-section benchmark for reusable L10 panel assembly."""
import json
import time

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from canonical_real_validation import ROOT, OUT, EVENTS, CANONICAL, panel_for
from phase46b_keys import resources

if __name__=="__main__":
    start=time.perf_counter()
    available,_=resources()
    ff=pd.read_parquet(ROOT/"CRSP/ff_factors_daily.parquet")
    events=pd.read_parquet(EVENTS,columns=["permno","delistingdt","delret"])
    events["delistingdt"]=pd.to_datetime(events.delistingdt)
    source=ROOT/"CRSP/crsp_clean_daily.parquet"
    panel=panel_for(pd.Period("1984-12"),ff,ds.dataset(source),
                    pq.ParquetFile(source),events,sample_size=None)
    panel.to_parquet(OUT/"FULL_1984_12_L10_PANEL.parquet",index=False)
    coverage=panel[list(CANONICAL)].count().to_dict()
    stats=dict(formation="1984-12",eligible=len(panel),coverage=coverage,
               seconds=time.perf_counter()-start,ram_available=available,peak_bytes=resources()[1])
    (OUT/"FULL_1984_12_RESOURCES.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    print(json.dumps(stats,indent=2),flush=True)
