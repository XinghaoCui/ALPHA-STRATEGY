"""Run predeclared paths with unchanged L2 clock, shares and starting capital."""
from pathlib import Path
import argparse
import sys

HERE=Path(__file__).resolve().parent
LEDGER=HERE.parent/"ALPHA-LEDGER-02"
sys.path.insert(0,str(LEDGER))
from run_ledger02 import Market, CACHE, DAILY, DATA, D01, BUDGET, np, pd, csv
from raw_market import RawInputs
from phase2_account import account

OUT=HERE/"artifacts"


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


def start(out):
    out.mkdir(parents=True,exist_ok=True)
    instr=pd.read_parquet(D01/"V10_TARGET_INSTRUCTIONS.parquet")
    market=Market2(np.load(CACHE/"keys.npz")["ids"],out)
    fixed=csv(D01/"V10_FROZEN_BUDGET.csv",index_col=0,parse_dates=True)
    w=csv(LEDGER/"artifacts/REBUILT_W5.csv",index_col=0,parse_dates=True)
    assert fixed.index.equals(w.index) and len(w)==130
    return market,instr,fixed,w


def run(path,market,instr,fixed,w,out,limit=None):
    mode="V10_ACCOUNT"
    dest=out/f"{path}_{mode}_COMPLETE"
    if dest.exists():
        print(path,"run marker exists",flush=True)
        return
    account(path,mode,market,instr,fixed,w,out,limit)
    dest.write_text("COMPLETE\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("path",nargs="*",default=["R1","R2","R3"])
    args=p.parse_args()
    market,instr,fixed,w=start(OUT)
    for path in args.path:
        run(path,market,instr,fixed,w,OUT)
