"""One complete account on frozen REFINE02 instructions, budget and market inputs."""
from pathlib import Path
import argparse
import sys

HERE=Path(__file__).resolve().parent
PHASE2=HERE.parent/"ALPHA-DATA-LEDGER-REFINE-PHASE2"
sys.path.insert(0,str(PHASE2))
from run import Market2, CACHE, csv, np, pd, D01
from final_settlement import vendor_events
from build_final_account import build

P2=PHASE2/"artifacts"
OUT=HERE/"artifacts"
FINAL="FINAL_V10_ACCOUNT"
BASELINE="REFINE02_V10_ACCOUNT"


def load_inputs():
    assert all((P2/name).is_file() for name in ["CIZ_RET.npy","CIZ_FLAG.npy","CIZ_KEYS.npz"])
    market=Market2(np.load(CACHE/"keys.npz")["ids"],P2)
    instr=pd.read_parquet(P2/"REFINE02_V10_TARGET_INSTRUCTIONS.parquet")
    fixed=csv(D01/"V10_FROZEN_BUDGET.csv",index_col=0,parse_dates=True)
    ow=csv(P2/"OWN_RISK_W5.csv",index_col=0,parse_dates=True)
    frozen=pd.read_parquet(P2/f"{BASELINE}_EVENTS.parquet")
    vendor=vendor_events(market.days,frozen)
    assert fixed.index.equals(ow.index) and instr.date.nunique()==len(ow)==130
    return market,instr,fixed,ow,vendor


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    out=args.output.resolve()
    out.relative_to(HERE)
    out.mkdir(parents=True,exist_ok=True)
    dest=out/f"{FINAL}_COMPLETE"
    if dest.exists():
        print("Verified path already rerun; reusing complete checkpoint.")
        return
    build()
    from final_account import account
    market,instr,fixed,w,vendor=load_inputs()
    account("FINAL","V10_ACCOUNT",market,instr,fixed,w,out,vendor)
    dest.write_text("COMPLETE\n",encoding="utf-8")


if __name__=="__main__":
    main()
