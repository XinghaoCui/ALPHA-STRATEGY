"""Offline checks for the approved D04-B sample. Applies to already eligible reports only."""
import argparse
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path
from bisect import bisect_right
from math import isclose
import pandas as pd

DIGEST = '282e262d0f8a3dca8a1a1c41a64a54656ada38516a9a7ff3ac6baec64d9037bf'
APPLE = ('001690', '2005-09-30')
PILOT = {('027914','2003-12-31'), ('061490','2015-12-31'), ('063559','2001-10-31'),
         ('157020','2004-12-31'), ('158736','2008-12-31')}

def require(ok, why):
    if not ok:
        raise ValueError(why)

def load(path):
    path = Path(path)
    require(hashlib.sha256(path.read_bytes()).hexdigest()==DIGEST, 'Unexpected facts file. Reconcile with original manifest.')
    try:
        x = pd.read_parquet(path)
    except ImportError:
        import duckdb
        x = duckdb.read_parquet(str(path)).df()
    for c in ('datadate','available','filing'):
        x[c] = pd.to_datetime(x[c])
    return x

def build(x):
    """No retrieval or filling. Each key uses its own actual decision date."""
    events = {}
    for t in x.itertuples(index=False):
        pair = (str(t.gvkey).zfill(6),t.datadate.date().isoformat())
        if not ((pair==APPLE and t.field in ('at','ni')) or (pair in PILOT and t.field=='at')):
            continue
        require(pd.notna(t.available) and t.available>t.filing, 'Unsafe availability')
        require(t.currency=='USD' and t.event in ('A','C','comparison','void'), 'Unexpected fact')
        require((t.event=='void')==pd.isna(t.usd_m),'Ambiguous missing value')
        key=(*pair,t.field)
        events.setdefault(key,[]).append((t.available.date(),t.event,float(t.usd_m),float(t.D)))
    for key,rows in events.items():
        rows.sort()
        require(len({v[0] for v in rows})==len(rows), 'Conflicting facts')
    return events

def apply(events, path, gvkey, datadate, field, decision, frozen_value):
    """Return (USD millions, evidence state). Never use this to choose the report.
    Supply the source period's actual datadate even for lagged denominators.
    Date inputs: date-like or ISO-8601 strings. Call before imputation."""
    require(path in ('S0','S0R','S1','S2','S3'),'Unknown path')
    pair = (str(gvkey).zfill(6),pd.Timestamp(datadate).date().isoformat())
    if not ((path in ('S2','S3') and pair==APPLE and field in ('ni','at')) or
            (path=='S3' and pair in PILOT and field=='at')):
        return frozen_value,'unchanged'
    require(pd.notna(decision), 'Missing decision date')
    rows = events.get((*pair,field),[])
    j = bisect_right([r[0] for r in rows], pd.Timestamp(decision).date())-1
    if j < 0:
        return frozen_value,'no_visible_event'
    _,kind,val,d = rows[j]
    require(pd.notna(frozen_value) and isclose(float(frozen_value),d,abs_tol=1e-9,rel_tol=0),
            'Reconcile frozen amount, unit and key before applying')
    if kind=='void':
        return float('nan'),'void'
    if kind=='A' or val==d:
        return frozen_value,'original'
    return val,'updated'

def check(x):
    require(x.shape==(93,34), 'Unexpected dimensions')
    require(not x.duplicated(['CIK','accession','field','period_end']).any(),'Duplicate fact')
    a = x[x.usd_m.notna()]
    raw = a.original_text.str.replace(',','',regex=False).astype(float)*a.multiplier/1e6
    require((raw-a.usd_m).abs().max()<1e-10,'Conversion mismatch')
    t = x[x['sample'].eq('pilot') & x.event.isin(['A','C']) & ~x.basis.str.contains('unresolved',na=False)]
    pairs = t.pivot(index=['gvkey','datadate','D','period_end'],columns='event',values='usd_m').dropna().reset_index()
    diff = pairs[pairs.A.ne(pairs.C)]
    require(len(pairs)==32 and len(diff)==5 and diff.A.eq(diff.D).all(),'Unexpected comparison')
    require(set(zip(diff.gvkey,diff.datadate.dt.strftime('%Y-%m-%d')))==PILOT,'Unexpected keys')
    ev = build(x)
    require(len(ev)==7,'Unexpected number of field histories')
    count = 0
    for (g,k,f), rows in ev.items():
        d=rows[0][3]
        for day,kind,amt,_ in rows:
            for asof in [day-timedelta(days=1),day]:
                seen=x[x.available<=pd.Timestamp(asof)]
                cut=build(seen)
                future=x.copy()
                future.loc[future.available>pd.Timestamp(asof),'usd_m']*=2
                alt=build(future)
                for path in ('S0','S0R','S1','S2','S3'):
                    ref=apply(ev,path,g,k,f,asof,d)
                    for test in (cut,alt):
                        other=apply(test,path,g,k,f,asof,d)
                        require((ref[0]==other[0] or (pd.isna(ref[0]) and pd.isna(other[0]))) and ref[1]==other[1],
                                'Future leakage in event overlay')
                        count+=1
                    if path in ('S0','S0R','S1') or (path=='S2' and g!='001690'):
                        require(ref==(d,'unchanged'),'Cross-path contamination')
    for f,d,updated in [('at',11551,11516),('ni',1335,1328)]:
        fun=lambda day: apply(ev,'S2',*APPLE,f,day,d)
        require(fun('2006-08-04')[0]==d and fun('2007-01-03')[0]==updated,'Apple version date')
        for day in ['2006-08-07','2006-08-31','2006-09-29','2006-10-31','2006-11-30','2006-12-29']:
            require(pd.isna(fun(day)[0]),'Apple void interval')
    require(apply(ev,'S2',*APPLE,'ib','2006-09-29',42)==(42,'unchanged'),'ib incorrectly changed')
    for day,z in [('2009-05-11',4825.249),('2009-05-12',4845.881),('2010-02-26',4845.881),('2010-03-01',4890.131)]:
        require(apply(ev,'S3','158736','2008-12-31','at',day,4825.249)[0]==z,'Atlas version date')
    return {'scope':'D04-B selected fact overlay only','sha256':DIGEST,'facts':len(x),'amounts':len(a),
            'strict_pairs':len(pairs),'changed_pairs':len(diff),'series':len(ev),'prefix_and_future_checks':count,
            'apple_and_atlas_boundaries':'PASS','panel_rebuild':'NOT_RUN','model_refit':'NOT_RUN','ledger':'NOT_RUN'}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('facts')
    print(json.dumps(check(load(p.parse_args().facts)),indent=2))
