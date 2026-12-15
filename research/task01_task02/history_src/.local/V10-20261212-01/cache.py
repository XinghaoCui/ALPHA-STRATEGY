from pathlib import Path
import sys,os,hashlib,json
import pandas as pd,numpy as np,pyarrow.parquet as pq,pyarrow as pa
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
R=Path(__file__).resolve().parent
P=Path(os.environ['STRATEGY']).resolve()
D=Path(os.environ['ALPHADATA']).resolve()
V=D/'_legacy/V1'
F=V/'CRSP/ff_factors_daily.parquet'
C=V/'CRSP/crsp_clean_daily.parquet'
I=D/'IBES/ibes_eps.parquet'
FF=D/'Raw/compustat/ff_fivefactors.parquet'
K=P/'results/ipca_full_ols_holdings_20100101.csv'
A=P/'results/ibes6_baseline_20261209'
L=P/'results/window_layer_20261204'
B=R/'private2'
sys.path[:0]=[str(R/'V10_Capacity_Kit'),str(P)]+[str(P/'results'/x) for x in ['fiveleg_improvement_20261201','market_outperformance_20261127','sharpe_offensive_20261202','core_window_20261203']]
def sha(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def build():
    B.mkdir(exist_ok=False)
    old=json.loads((P/'results/sharpe_offensive_20261202/ff6_config.json').read_text(encoding='utf8'))
    inventory={p.name:sha(p) for p in [C,F,I,FF,K,*list((V/'Compustat/clean').glob('comp_fund?.parquet')),V/'Compustat/link.parquet']}
    print(inventory,flush=True)
    for p in [C,F,FF]:
        assert inventory[p.name] in json.dumps(old),p
    (B/'sources.json').write_text(json.dumps(inventory,indent=2))
    q=pq.ParquetFile(C)
    def batches(cols):
        for b in q.iter_batches(columns=['date','permno','exchcd']+cols,batch_size=80000,use_threads=False):
            yield b.to_pandas()
    dates=set();ids=set()
    for z in batches([]):
        z=z[z.exchcd.isin([1,2,3])]
        dates.update(z.date.unique());ids.update(z.permno.unique())
    days=pd.DatetimeIndex(sorted(dates)); ids=pd.Index(sorted(ids))
    print(len(days),len(ids),flush=True)
    np.savez(B/'keys.npz',days=days,ids=ids)
    cols='adjclose adjopen tot_ret prc vol mvel1 shrout cfacshr high adjhigh delret'.split()
    for group in [cols[:5],cols[5:]]:
        maps={c:np.lib.format.open_memmap(B/(c+'.npy'),mode='w+',dtype='f4',shape=(len(days),len(ids))) for c in group}
        for m in maps.values():m[:]=np.nan
        seen=np.zeros(len(ids)*len(days),bool)
        for z in batches(group):
            i=ids.get_indexer(z.permno);j=days.get_indexer(z.date)
            ii=(i>=0)&(j>=0);i=i[ii];j=j[ii];z=z[ii]
            if not len(i):continue
            key=i*len(days)+j
            assert len(np.unique(key))==len(key) and not seen[key].any()
            seen[key]=True
            for c,m in maps.items():
                val=z[c].to_numpy('f4')
                if c not in ['adjopen','high','vol','shrout','cfacshr','adjhigh']:
                    val=np.where(z.exchcd.isin([1,2,3]),val,np.nan)
                m[j,i]=val
        del seen
        for m in maps.values():m.flush()
        print(group,flush=True)
        del maps,m
    (B/'cache.done').touch()
def ibes():
    assert (B/'cache.done').exists() and not list(B.glob('ib*.parquet'))
    import research_ibes_alpha as ia
    ia.SOURCE=I
    dates=pd.DatetimeIndex(np.load(B/'keys.npz')['days'])
    dec=dates[(dates.year>=2010)&(~dates.to_period('M').duplicated(keep='last'))]
    rows=[];n=0
    for o in ia.iter_ibes_monthly(dec,batch_size=30000):
        rows.append(o[['permno','signal_month','source_date','revision_breadth']])
        if len(rows)>=500:
            pd.concat(rows,ignore_index=True).to_parquet(B/f'ib{n:04}.parquet');n+=1;rows=[]
            print(n,flush=True)
    if rows:pd.concat(rows,ignore_index=True).to_parquet(B/f'ib{n:04}.parquet')
    (B/'ibes.done').touch()
if __name__=='__main__':
    if sys.argv[1]=='build':build()
    if sys.argv[1]=='ibes':ibes()
