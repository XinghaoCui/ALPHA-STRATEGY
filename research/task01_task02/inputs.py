"""Market projection and account I/O from LEDGER02 / REFINE02 / FINAL."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from raw_market import RawInputs
from ledger import stock_mark, net_orders, margin, pb, MARKET_FEE, HEDGE_FEE
LOCAL=Path(os.environ.get("ALPHA_LOCAL",".local")).resolve()
DATA=Path(os.environ.get("ALPHA_DATA","data")).resolve()
SOURCE=Path(os.environ.get("ALPHA_DELIST","stkdelists.csv")).resolve()
BASE=LOCAL/"V10-20261212-01"
CACHE=BASE/"private2"
DAILY=LOCAL/"audit/GLOBAL-AUDIT-03/DAILY-02-963cf7146420"
D=LOCAL/"research"
D01=D/"ALPHA-DATA-01/artifacts"
P2=D/"ALPHA-DATA-LEDGER-REFINE-PHASE2/artifacts"
S=D/"ALPHA-D04-SHADOW-REFIT"
F=D/"ALPHA-DATA-LEDGER-FINAL/artifacts"
FINAL="FINAL_V10_ACCOUNT"
BASELINE="REFINE02_V10_ACCOUNT"
LEGS = ["Core", "IBES6", "Modified_WQ40Q", "NEISSQ", "K9"]
BUDGET = ["core", "ibes", "wq40Q", "neissQ", "ipca"]
INITIAL = 1_000_000.
TOL = 1e-10


def csv(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


class Writer:
    def __init__(self,path):
        self.path=path
        self.handle=None

    def append(self,df):
        if df.empty:
            return
        data=pa.Table.from_pandas(df,preserve_index=False)
        if self.handle is None:
            self.handle=pq.ParquetWriter(self.path,data.schema,compression="zstd")
        self.handle.write_table(data)

    def __enter__(self):
        return self

    def __exit__(self,*args):
        if self.handle:
            self.handle.close()


class Market:
    def borrow_rate(self, i):
        cap = self.mvel1[i].astype(float)
        ok = (np.abs(self.prc[i])>=5)&np.isfinite(self.adjclose[i])&np.isfinite(cap)&(cap>0)
        sorted_cap = np.sort(cap[ok])[-3000:]
        lo, hi = np.quantile(sorted_cap,[1/3,2/3])
        cp = cap[self.pos]
        return np.select([cp>=hi,cp>=lo],[.005,.015],.035), ~np.isfinite(cp)|(cp<=0)


class Market2(RawInputs,Market):
    def __init__(self,securities,out):
        with np.load(CACHE/"keys.npz",allow_pickle=False) as key:
            self.days=pd.DatetimeIndex(key["days"])
            self.ids=pd.Index(sorted(set(securities)),name="permno")
            self.pos=pd.Index(key["ids"]).get_indexer(self.ids)
        assert min(self.pos)>=0
        for name in ("prc","vol","cfacshr","mvel1","adjclose"):
            setattr(self,name,np.load(CACHE/f"{name}.npy",mmap_mode="r"))
        self.flags=np.load(DAILY/"flags.npy",mmap_mode="r")
        self.raw_init(DATA,out)

    def session(self,i,last_factor):
        pos=self.pos
        current=self.cfacshr[i,pos].astype(float)
        ok=np.isfinite(current)&(current>0)
        split=np.divide(last_factor,current,out=np.ones(len(pos)),where=(last_factor>0)&ok)
        last_factor[ok]=current[ok]
        px=self.prc[i,pos].astype(float)
        flag=self.flags[i,pos]
        ordinary,event,ret=self.session_components(i)
        # Use the last ordinary mark when a vendor row contains only a delisting return.
        px[self.raw_flag[i-self.row0]==2]=np.nan
        eligible=(flag==1)&(px>0)&(self.vol[i,pos]>0)&~event
        return np.abs(px),flag,ordinary,split,event,ret,eligible


def load_inputs():
    from final_settlement import vendor_events
    assert all((P2/name).is_file() for name in ["CIZ_RET.npy","CIZ_FLAG.npy","CIZ_KEYS.npz"])
    market=Market2(np.load(CACHE/"keys.npz")["ids"],P2)
    instr=pd.read_parquet(P2/"REFINE02_V10_TARGET_INSTRUCTIONS.parquet")
    fixed=csv(D01/"V10_FROZEN_BUDGET.csv",index_col=0,parse_dates=True)
    ow=csv(P2/"OWN_RISK_W5.csv",index_col=0,parse_dates=True)
    vendor=vendor_events(market.days)
    assert fixed.index.equals(ow.index) and instr.date.nunique()==len(ow)==130
    return market,instr,fixed,ow,vendor


