"""Read only frozen snapshots. No strategy, signal or account loop is invoked."""
import sys
sys.dont_write_bytecode = True
import ast
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from math import fsum

import numpy as np
import pandas as pd
import duckdb

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
FINAL = ROOT / "ALPHA-DATA-LEDGER-FINAL"
REVIEW = ROOT / "ALPHA-DATA-LEDGER-FINAL-REVIEW"
PHASE = ROOT / "ALPHA-DATA-LEDGER-REFINE-PHASE2"
BASE = ROOT / "ALPHA-LEDGER-02"
PB = Path(__import__("os").environ["ALPHA_PB_SOURCE"])
CONFIG = PB / "p03_config_pb.json"
OLD = PB / "p03_capital_ledger.py"
CACHE = ROOT.parent / "V10-20261212-01/private2"
STEM = FINAL / "artifacts/FINAL_V10_ACCOUNT"
TRADE_FLAGS = ROOT.parent / "audit/GLOBAL-AUDIT-03/DAILY-02-963cf7146420/flags.npy"
BUDGET = PHASE / "artifacts/OWN_RISK_W5.csv"
CORE = ROOT / "ALPHA-DATA-01/artifacts/V10_FROZEN_BUDGET.csv"
sys.path[:0] = [str(BASE),str(PHASE),str(FINAL)]
import ledger
from final_settlement import FinalSettlement
from events import Settlement
TOL = 1e-6


def read_csv(path):
    return pd.read_csv(path,index_col=0,parse_dates=True,float_precision="round_trip")


def write(rows,name):
    pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding="utf-8-sig")


def check(a,b,tol=TOL):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0)


def artifact(part):
    return Path(f"{STEM}_{part}.parquet")


def sources():
    assert json.loads((REVIEW/"TASK03_STATUS.json").read_text())["status"]=="HOLD_PENDING_USER_REVIEW"
    files = [REVIEW/n for n in ["TASK03_STATUS.json","review_ledger.py","ACCOUNT_ACCEPTANCE.csv",
             "DAILY_NAV_ACCEPTANCE.parquet","REVIEW_ACCEPTANCE_MANIFEST.json"]]
    files += [FINAL/n for n in ["FINAL_FREEZE_MANIFEST.json","REPRODUCE_CN.md","run_final.py","final_account.py",
              "final_settlement.py","reconcile_final.py","TASK03_INTERFACE.json"]]
    files += [PHASE/"events.py",PHASE/"run.py",BASE/"ledger.py",BASE/"run_ledger02.py",
              CORE,BUDGET,CONFIG,OLD,TRADE_FLAGS,CACHE/"vol.npy",CACHE/"prc.npy",CACHE/"keys.npz",
              PHASE/"artifacts/CIZ_FLAG.npy",Path(__import__("os").environ["ALPHA_COLLATERAL_BRIEF"])]
    files += [artifact(s) for s in ("DAILY","INVENTORY","ORDERS","EVENTS")]
    fm=json.loads((FINAL/"FINAL_FREEZE_MANIFEST.json").read_text(encoding="utf8"))
    ref={str(FINAL/k):v for k,v in fm["outputs"].items()}
    ref.update(fm["frozen_inputs"])
    ref.update(json.loads((REVIEW/"REVIEW_ACCEPTANCE_MANIFEST.json").read_text(encoding="utf8"))["locked_evidence"])
    rows=[]
    for f in files:
        with f.open("rb") as fd:
            sha=hashlib.file_digest(fd,"sha256").hexdigest()
        if str(f) in ref:
            assert ref[str(f)]==sha,f
        functions=""
        if f.suffix==".py":
            tree=ast.parse(f.read_text(encoding="utf8"))
            functions=" | ".join(f"{n.name} L{n.lineno}-{n.end_lineno}" for n in ast.walk(tree)
                                 if isinstance(n,(ast.FunctionDef,ast.ClassDef)))
        rows.append(dict(file=str(f),sha256=sha,freeze_checked=str(f) in ref,functions=functions))
    write(rows,"INPUT_SHA256.csv")


def inventory():
    conn=duckdb.connect(config={"threads":1,"memory_limit":"480MB"})
    agg=conn.execute("""
      WITH lots AS (
        SELECT *,end_shares*mark AS val, prev_shares*prior_mark AS opening,
               IF(event,0,prev_shares*split)*mark AS drift
        FROM read_parquet(?))
      SELECT date, fsum(greatest(opening,0)) AS l0, fsum(greatest(-opening,0)) AS s0,
         fsum(greatest(drift,0)) AS prelong, fsum(greatest(-drift,0)) AS preshort,
         fsum(greatest(val,0)) AS l, fsum(greatest(-val,0)) AS s,
         fsum(distribution) AS dist, fsum(greatest(-opening,0)*borrow_rate)/252 AS borrow,
         fsum(IF(flag=2 AND NOT missing_quote,greatest(val,0),0)) AS ba_long,
         fsum(IF(missing_quote,greatest(val,0),0)) AS stale_long,
         fsum(IF(flag<>1 OR missing_quote,greatest(val,0),0)) AS quote_limited_long,
         max(abs(end_shares-IF(event,0,prev_shares*split)-net_fill)) AS share_error
      FROM lots GROUP BY date ORDER BY date""",[str(artifact("INVENTORY"))]).df().set_index("date")
    conn.close()
    assert agg.share_error.max()<1e-8
    return agg


def events(e,days):
    def sums(k,amount):
        return amount.groupby(e[k]).sum().reindex(days,fill_value=0.)
    v=pd.DataFrame(index=days)
    for col,amount in (("a",e.claim.clip(lower=0)),("p",(-e.claim).clip(lower=0)),
                       ("b",e.loan_shares*e.loan_unit_mark),
                       ("annual",e.loan_shares*e.loan_unit_mark*e.annual_tier)):
        pay="release_date" if col in ("b","annual") else "settled_date"
        v[col+"_new"]=sums("date",amount)
        v[col+"_out"]=sums(pay,amount)
        v[col+"_end"]=(v[col+"_new"]-v[col+"_out"]).cumsum()
        v[col]=v[col+"_end"]+v[col+"_out"]
    v["postfee"]=v.annual_end.shift(fill_value=0)/252
    v["settlement"]=v.a_out-v.p_out
    return v


def order_flows():
    legs=["core","ibes","wq40Q","neissQ","ipca"]
    names=[l+"_drifted_shares" for l in legs]
    o=pd.read_parquet(artifact("ORDERS"),columns=["date","permno","net_requested","net_filled","reason",
                                                "close_mark","fee",*names])
    assert not o.duplicated(["date","permno"]).any()
    old=o[names].sum(axis=1)
    buy=o.net_filled.clip(lower=0)
    sell=(-o.net_filled).clip(lower=0)
    cover=np.minimum(buy,(-old).clip(lower=0))
    close=np.minimum(sell,old.clip(lower=0))
    parts=pd.DataFrame(dict(buy_long=buy-cover,close_long=close,open_short=sell-close,cover=cover))
    parts=parts.mul(o.close_mark,axis=0)
    check(parts.sum(axis=1)*.001,o.fee)
    flow=parts.groupby(o.date).sum()
    flow["fee"]=flow.sum(axis=1)*.001
    flow["netbuy"]=flow.buy_long+flow.cover-flow.close_long-flow.open_short
    return flow,o


def readback():
    d=pd.read_parquet(artifact("DAILY")).set_index("date")
    e=pd.read_parquet(artifact("EVENTS"))
    g=inventory()
    assert g.index.equals(d.index)
    f,o=order_flows()
    assert f.index.equals(d.index[d.requested>1e-10])
    x=g.join(events(e,d.index)).join(f.reindex(d.index,fill_value=0.))
    x["cash0"]=d.cash_open
    x["m0"]=d.market_open
    x["f0"]=d.future_open
    x["vm"]=d.future_open*d.hedge_return
    x["f_drift"]=x.f0+x.vm
    x["roll"]=abs(x.f0)*.002/252
    x["m_drift"]=x.m0*(1+d.market_return)
    x["loan0"]=d.loan.shift(fill_value=0)
    x["interest"]=(x.cash0+x.loan0)*d.rf
    x["fin"]=x.loan0*(d.rf+.005/252)+d.shortfall.shift(fill_value=0)*.005/252
    check(x.interest,d.interest)
    check(x.fin,d.financing)
    check(x.borrow,d.borrow)
    check(x.postfee,d.post_delist_borrow)
    x["cash_pre"]=x.cash0+x.interest-x.fin-x.borrow-x.postfee-x.roll+x.vm+x.dist
    x["market_transfer"]=d.market_transfer
    x["market_fee"]=abs(x.market_transfer)*.0001
    x["market"]=x.m_drift+x.market_transfer
    x["future"]=d.future
    x["hedge_fee"]=abs(x.future-x.f_drift)*.001
    x["cash_stock"]=x.cash_pre-x.market_transfer-x.market_fee-x.hedge_fee
    x["cash"]=x.cash_stock-x.netbuy-x.fee
    check(x.cash+x.settlement,d.cash)
    check(x.netbuy,d.signed_trade)
    check(x.l,d.long)
    check(x.s,d.short)
    check(x.market,d.market)
    check(x.a_end,d.positive_claims)
    check(x.p_end,-d.negative_claims)
    check(x.b_end,d.retired_short_collateral)
    x["before_orders"]=x.cash_pre+.85*x.prelong-1.15*x.preshort-.1*abs(x.f_drift)-x.p-.15*x.b
    x["after_fills"]=x.cash+.85*x.l-1.15*x.s-.1*abs(x.future)-x.p-.15*x.b
    x["after_close"]=x.cash+x.settlement+.85*x.l-1.15*x.s-.1*abs(x.future)-x.p_end-.15*x.b_end
    x["liquid"]=x.cash+.85*x.l-1.15*(x.s+x.b)-.1*abs(x.future)
    x["free_pre"]=x.liquid-.85*x.l
    x["gap"]=x.b-x.p
    check(x.after_fills-x.liquid,x.gap)
    check(x.after_close,d.buying_power)
    check(x.after_close-x.after_fills,x.a_out+.15*x.b_out)
    check(x.cash+x.market+x.l-x.s+x.a-x.p,d.net_asset)
    r=pd.read_parquet(REVIEW/"DAILY_NAV_ACCEPTANCE.parquet").query("account=='FINAL'").set_index("date")
    check(x.after_fills,r.pre_settlement_headroom_after_fills)
    order=d.requested.gt(1e-10)
    date=r.loc[order,"pre_settlement_headroom_after_fills"].idxmin()
    old=pd.read_csv(REVIEW/"ACCOUNT_ACCEPTANCE.csv",float_precision="round_trip").set_index("account").loc["FINAL"]
    original=old.minimum_final_pre_receipt_margin_headroom_on_order_days
    assert r.loc[date,"pre_settlement_headroom_after_fills"]==original
    assert x.after_fills[order].idxmin()==date
    print("MIN",date,repr(original),repr(x.at[date,"after_fills"]),repr(x.at[date,"after_fills"]-original))
    return x,d,o,e,date,original


def baskets(x,d,o,date):
    """One local check per recorded order basket. No carry state across dates."""
    w=read_csv(BUDGET)
    core=read_csv(CORE)
    keys=np.load(CACHE/"keys.npz")
    ids=pd.Index(keys["ids"])
    days=pd.DatetimeIndex(keys["days"])
    prc=np.load(CACHE/"prc.npy",mmap_mode="r")
    vol=np.load(CACHE/"vol.npy",mmap_mode="r")
    flags=np.load(PHASE/"artifacts/CIZ_FLAG.npy",mmap_mode="r")
    tr=np.load(TRADE_FLAGS,mmap_mode="r")
    rawday=pd.DatetimeIndex(np.load(PHASE/"artifacts/CIZ_KEYS.npz")["days"])
    take=["date","permno","prev_shares","split","event","mark","flag","net_fill","end_shares","fee"]
    orders=x.index[d.requested.gt(1e-10)]
    inv=pd.read_parquet(artifact("INVENTORY"),columns=take,filters=[("date","in",orders.to_pydatetime().tolist())])
    grouped={t:g.set_index("permno") for t,g in o.groupby("date")}
    for t,v in inv.groupby("date"):
        rec=grouped[t]
        z=v.set_index("permno").join(rec[["net_requested","net_filled"]],how="outer")
        ix=ids.get_indexer(z.index)
        assert ix.min()>=0
        row=days.get_loc(t)
        held=(z.prev_shares*z.split).where(z.event.eq(False),0.).to_numpy()
        raw=prc[row,ix]
        check(z.flag.dropna(),tr[row,ix[z.flag.notna()]],0)
        eligible=(raw>0)&(vol[row,ix]>0)&(tr[row,ix]==1)&~z.event.eq(True).to_numpy()&(flags[rawday.get_loc(t),ix]!=2)
        # The inventory writer always includes events and nonzero inventory or fills.
        absent=z["mark"].isna()
        if absent.any():
            missing=z.index[absent]
            z.loc[missing,"mark"]=rec.loc[missing,"close_mark"]
            assert z.loc[absent,"net_filled"].abs().max()<1e-12
        mark=z.mark.to_numpy()
        qty=z.net_requested.fillna(0).to_numpy()
        allowed=np.where(eligible,qty,0.)
        reduction=np.sign(allowed)*np.where(held*allowed<0,np.minimum(abs(held),abs(allowed)),0.)
        grow=allowed-reduction
        pre=held*mark
        u=x.loc[t]
        fm=d.loc[t,"formation"]
        nav=d.at[t,"before"]
        eq=u.cash_pre+fsum(pre)-u.p-.15*u.b
        budget=max(0.,eq-ledger.margin(pre,u.f_drift))
        request=.1*nav-u.m_drift
        market=min(request,budget/1.0001) if request>0 else request
        check(market,u.market_transfer)
        hedge=-.9*nav*w.loc[fm,"core"]*core.loc[fm,"core_leverage"]*core.loc[fm,"core_beta"]
        hedge_cap=max(0.,(eq-market-abs(market)*.0001-.15*abs(pre).sum())/.101)
        cap=max(abs(u.f_drift),hedge_cap)
        approved=np.clip(hedge,-cap,cap)
        check(approved,u.future)
        stock_eq=eq-market-.0001*abs(market)-.001*abs(approved-u.f_drift)
        reduce_fee=.001*fsum(abs(reduction*mark))
        reduced=ledger.margin((held+reduction)*mark,approved)
        left=stock_eq-reduce_fee-reduced
        right=.151*fsum(abs(grow*mark))
        alloc,fee=ledger.execute(held[None,:],qty[None,:],mark,eligible,stock_eq,approved)
        check(alloc[0],z.net_filled.fillna(0.),1e-8)
        check(held+alloc[0],z.end_shares.fillna(0.),1e-8)
        check(fee.sum(),u.fee)
        check(left-right,u.after_fills)
        if t==date:
            z["inventory_row_present"]=~absent
            z["raw_flag"]=tr[row,ix]
            z["raw_volume"]=vol[row,ix]
            z["ledger_closing_qty"]=z.end_shares.fillna(0.)
            z["eligible"]=eligible
            z["drifted_qty"]=held
            z["reduce_qty"]=reduction
            z["grow_qty"]=grow
            z["signed_close_value"]=z.end_shares.fillna(0)*z.mark
            z.reset_index().to_csv(OUT/"MIN_DAY_STOCK_DETAIL.csv",index=False,encoding="utf-8-sig")
        results=dict(order_equity=eq,market_cap=budget/1.0001,market_request=request,
            hedge_target=hedge,hedge_cap=cap,stock_equity=stock_eq,reduce_fee=reduce_fee,
            reduced_margin=reduced,growth_budget=left,growth_cost=right,
            candidate=left-right,scale=min(1.,max(0.,left/right)) if right else 0.,
            ineligible_long=fsum(np.maximum(held+alloc[0],0)*mark*(~eligible)))
        for k,val in results.items():
            x.loc[t,k]=val
    assert x.candidate.count()==len(orders)


def scopes(x,d,e):
    order=d.requested.gt(1e-10)
    cash=d.claim_cash_received.abs().gt(1e-10)
    release=d.released_borrow_basis.gt(1e-10)
    x["order_day"]=order
    x["cash_day"]=cash
    x["release_day"]=release
    sets=dict(all_days=order|~order,order=order,order_cash=order&cash,order_release=order&release,
              order_union=order&(cash|release),order_overlap=order&cash&release)
    records=[]
    for s,mask in sets.items():
        for stage in ("before_orders","candidate","after_fills","after_close","liquid"):
            y=x.loc[mask,stage].dropna()
            q=y.quantile([.05,.25,.5,.75,.95])
            records.append(dict(scope=s,stage=stage,sample_days=int(mask.sum()),observations=len(y),
                cash_and_release_days=int((cash&release&mask).sum()),
                min_usd=y.min(),min_dates="|".join(y.index[y.sub(y.min()).abs().le(TOL)].strftime("%Y-%m-%d")),
                p05=q.iloc[0],p25=q.iloc[1],p50=q.iloc[2],p75=q.iloc[3],p95=q.iloc[4],maximum=y.max(),
                per_order_min="NOT_OBSERVABLE",basis="RECONSTRUCTED"))
    write(records,"SCOPE_MINIMA.csv")
    x.to_csv(OUT/"DAILY_COLLATERAL.csv",encoding="utf-8-sig")
    print("order, cash, release, union, both",[(k,int(v.sum())) for k,v in sets.items()])
    for k in ["after_fills","liquid","gap","free_pre","ineligible_long","quote_limited_long","ba_long","stale_long"]:
        for sel in [order|~order,order]:
            y=x.loc[sel,k].dropna()
            print(k,len(y),y.min(),y.max(),(y>1e-6).sum(),(y< -1e-6).sum(),y.index[y.abs()>1e-6].min())
    print("gross days",int(x.a_out.add(x.p_out).gt(1e-10).sum()),int(cash.sum()),
          int(e.settled_date.nunique()),"release days",e.release_date.nunique())


def snapshots():
    sources()
    x,d,o,e,date,original=readback()
    baskets(x,d,o,date)
    scopes(x,d,e)
    print(x.loc[date].to_string())


if __name__=="__main__":
    snapshots()
