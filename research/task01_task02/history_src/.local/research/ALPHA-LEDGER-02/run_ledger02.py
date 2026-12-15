"""Replay the four authorized V10 paths from frozen targets and local quotes."""
from pathlib import Path
import argparse
import json
import os
from contextlib import ExitStack

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from ledger import stock_mark, net_orders, margin, execute, pb, MARKET_FEE, HEDGE_FEE, STOCK_FEE

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOCAL = ROOT / ".local"
BASE = LOCAL / "V10-20261212-01"
CACHE = BASE / "private2"
GA = LOCAL / "audit/GLOBAL-AUDIT-03"
DAILY = GA / "DAILY-02-963cf7146420"
D01 = LOCAL / "research/ALPHA-DATA-01/artifacts"
DATA = Path(__import__("os").environ["ALPHA_DATA"])
LEGS = ["Core", "IBES6", "Modified_WQ40Q", "NEISSQ", "K9"]
BUDGET = ["core", "ibes", "wq40Q", "neissQ", "ipca"]
INITIAL = 1_000_000.
TOL = 1e-10


def csv(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


class Market:
    def __init__(self, securities):
        with np.load(CACHE/"keys.npz", allow_pickle=False) as keys:
            self.days = pd.DatetimeIndex(keys["days"])
            ids = pd.Index(keys["ids"])
        self.ids = pd.Index(sorted(securities), name="permno")
        self.pos = ids.get_indexer(self.ids)
        assert min(self.pos)>=0
        for field in ("prc", "vol", "tot_ret", "delret", "cfacshr", "mvel1", "adjclose"):
            setattr(self, field, np.load(CACHE/(field+".npy"), mmap_mode="r", allow_pickle=False))
        self.flags = np.load(DAILY/"flags.npy", mmap_mode="r", allow_pickle=False)
        self.events = {}
        self.backdated = {}
        source = DATA/"Raw/crsp_daily_raw/_delist.parquet"
        ev = pd.read_parquet(source, columns=["permno", "delistingdt", "delret"]).drop_duplicates()
        ev["delistingdt"]=pd.to_datetime(ev.delistingdt)
        ev = ev[ev.permno.isin(self.ids) & ev.delistingdt.between("2009-12-01", "2025-11-30")]
        ev = ev.assign(session=self.days.searchsorted(pd.to_datetime(ev.delistingdt)))
        for (i, permno), g in ev.groupby(["session","permno"]):
            j = self.ids.get_loc(permno)
            p = self.pos[j]
            k0 = max(0,i-63)
            cache = self.delret[k0:i+1,p]
            endpoint = np.flatnonzero(np.isfinite(cache))
            ret = g.delret.where(g.delret.ge(-1)).dropna().unique()
            value = float(ret[0]) if len(ret)==1 else np.nan
            if len(endpoint):
                k = k0+endpoint[-1]
                if not np.isfinite(value) and len(g)==1:
                    value = float(cache[endpoint[-1]])  # upstream bad-delisting imputation
                self.backdated.setdefault(k,{})[j] = self.delret[k,p]
            self.events.setdefault(i,{})[j] = value

    def session(self, i, last_factor):
        pos = self.pos
        factor = self.cfacshr[i,pos].astype(float)
        factor_ok = np.isfinite(factor)&(factor>0)
        split = np.divide(last_factor,factor,out=np.ones(len(pos)),
                          where=(last_factor>0)&factor_ok)
        last_factor[factor_ok] = factor[factor_ok]
        px = self.prc[i,pos].astype(float)
        flag = self.flags[i,pos]
        total = self.tot_ret[i,pos].astype(float)
        event = np.zeros(len(pos), bool)
        er = np.full(len(pos), np.nan)
        embedded = self.delret[i,pos]
        embedded_ids = np.flatnonzero(np.isfinite(embedded))
        delayed = self.backdated.get(i,{})
        due = self.events.get(i,{})
        for j in embedded_ids:
            dl = float(embedded[j])
            total[j] = (1+total[j])/(1+dl)-1 if dl>-1 and np.isfinite(total[j]) else np.nan
            if j not in delayed and j not in due:
                event[j], er[j] = True, dl
        for j, value in due.items():
            event[j], er[j] = True, value
        eligible = (flag==1)&(px>0)&(self.vol[i,pos]>0)&~event
        return np.abs(px), flag, total, split, event, er, eligible

    def borrow_rate(self, i):
        cap = self.mvel1[i].astype(float)
        ok = (np.abs(self.prc[i])>=5)&np.isfinite(self.adjclose[i])&np.isfinite(cap)&(cap>0)
        sorted_cap = np.sort(cap[ok])[-3000:]
        lo, hi = np.quantile(sorted_cap,[1/3,2/3])
        cp = cap[self.pos]
        return np.select([cp>=hi,cp>=lo],[.005,.015],.035), ~np.isfinite(cp)|(cp<=0)


def budget(out):
    fixed = csv(D01/"V10_FROZEN_BUDGET.csv", index_col=0, parse_dates=True)
    history = csv(DAILY/"returns.csv", index_col=0, parse_dates=True)[["core","small","wq40Q","neissQ","ipca"]]
    source = pd.read_parquet(D01/"K9_REBUILT_TARGETS.parquet")
    market = Market(source.permno.unique())
    days = market.days
    end_dates = days[~days.to_period("M").duplicated(keep="last")]
    by_date = source.groupby("date")
    n = len(market.ids)
    hold = np.zeros((1,n)); mark = np.zeros(n); factor = np.zeros(n)
    cash = 1.; receivable = 0.; results = []
    for t in history.index:
        i = days.get_loc(t)
        j = days.get_loc(end_dates[end_dates.get_loc(t)+1])
        beginning = cash+np.dot(hold[0],mark)+receivable
        if t==history.index[0]:
            mark = np.nan_to_num(abs(market.prc[i,market.pos]).astype(float))
            factor = np.nan_to_num(market.cfacshr[i,market.pos].astype(float))
        raw = by_date.get_group(t).set_index("permno").weight.reindex(market.ids,fill_value=0).to_numpy()
        # Standalone legacy natural-leg clock, no overlay PB finance or Market.
        decision_price = np.where(mark>0,mark,np.nan)
        goals = np.divide(raw*beginning,decision_price,out=hold[0].copy(),
                          where=np.isfinite(decision_price))
        for day in range(i+1,j+1):
            px, _, ret, sp, event, er, elig = market.session(day,factor)
            hold, mark, dist, claim, _ = stock_mark(hold,mark,sp,px,ret,event,er)
            cash += dist.sum(); receivable += claim.sum()
            if day==i+1:
                fill = np.where(elig,goals*sp-hold[0],0.)
                value = fill*mark
                cash -= value.sum()+STOCK_FEE*abs(value).sum()
                hold[0] += fill
        results.append((cash+np.dot(hold[0],mark)+receivable)/beginning-1)
    history["ipca"] = results
    history["realized_through"] = [end_dates[end_dates.get_loc(t)+1] for t in history.index]
    weights = []
    for offset,t in enumerate(fixed.index):
        if offset%6==0:
            past = history[(history.index<t)&(history.realized_through<=t)]
            assert len(past)==60+offset and len(past.tail(36))==36
            sigma = past.iloc[-36:,:5].std(ddof=1)
            assert np.isfinite(sigma).all() and (sigma>0).all()
            w = (1/sigma)/(1/sigma).sum()
            last = past.realized_through.iloc[-1]
        weights.append(dict(date=t,last_input_realization=last,**w.to_dict()))
    history.to_csv(out/"LEG_RETURNS.csv")
    w = pd.DataFrame(weights).set_index("date").rename(columns={"small":"ibes"})
    w.to_csv(out/"REBUILT_W5.csv")
    return fixed,w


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


def account(path, mode, market, instructions, fixed, w5, out):
    mix = .1 if mode=="V10_ACCOUNT" else 0.
    names = market.ids.to_numpy()
    n=len(names)
    dates=market.days
    position=np.zeros((5,n))
    original_budget=fixed[BUDGET]
    budget_values=w5[BUDGET] if path=="L2" else original_budget
    calendar=csv(BASE/"d02/calendar.csv",index_col=0,parse_dates=True)
    marks=np.zeros(n); factor=np.zeros(n)
    cash=INITIAL; claim_balance=np.zeros(n); unknown=np.zeros(n)
    market_value=0.; future=0.; rows=[]; close_equity=INITIAL
    current_rate=np.zeros(n); rate_unknown=np.zeros(n,bool)
    first=dates.get_loc(fixed.index[0])
    marks=np.nan_to_num(abs(market.prc[first,market.pos]).astype(float))
    factor=np.nan_to_num(market.cfacshr[first,market.pos].astype(float))
    prior_budget=None
    orders_file=out/f"{path}_{mode}_ORDERS.parquet"
    inventory_file=out/f"{path}_{mode}_INVENTORY.parquet"
    with Writer(orders_file) as orders, Writer(inventory_file) as inventory:
        for m,(t,target_month) in enumerate(instructions.groupby("date")):
            i=dates.get_loc(t); last=dates.get_loc(calendar.loc[calendar.index.to_period("M")==t.to_period("M")+1].index[-1])
            targets=np.zeros_like(position)
            weight=budget_values.loc[t].to_numpy()
            ratio=weight/original_budget.loc[t].to_numpy()
            if m==0:
                close_equity=INITIAL
            active=(1-mix)*close_equity
            current_rate,rate_unknown=market.borrow_rate(i)
            rb_market=close_equity*mix
            rb_future=-active*weight[0]*fixed.loc[t,"core_leverage"]*fixed.loc[t,"core_beta"]
            for leg,g in target_month.groupby("leg"):
                l=LEGS.index(leg)
                key="old" if path=="L0" or (path=="L1F" and leg=="K9") else "new"
                ix=market.ids.get_indexer(g.permno)
                assert min(ix)>=0
                targets[l,ix]=g[key].to_numpy()/.9*ratio[l]*active
            q=[2,3]
            if m==0:
                position[q]=targets[q]
                cash-=np.dot(position.sum(axis=0),marks)
            goal=np.divide(targets,marks,out=np.zeros_like(targets),where=marks>0)
            carry_ratio={}
            for l in q:
                if m==0 or t.month%3:
                    k=weight[l]/prior_budget[l] if m and weight[l]!=prior_budget[l] else 1.
                    goal[l]=position[l]*k
                    carry_ratio[l]=k
            goal[:,marks<=0]=position[:,marks<=0]
            month_inventory=[]
            for day in range(i+1,last+1):
                date=dates[day]
                rf,mr,fr=calendar.loc[date,["rf","mkt","mktrf"]]
                carry=position.copy()
                last_marks=marks.copy()
                old_fut=future
                old_market=market_value
                before_cash=cash
                old_stock=carry.sum(axis=0)*last_marks
                nav0=cash+old_stock.sum()+old_market+claim_balance.sum()
                loan,free,proceeds,shortage,interest,fin,borrow,penalty=pb(cash,old_stock,future,current_rate,rf)
                borrow_uncertain=np.maximum(-old_stock[rate_unknown],0).sum()
                hedgain=future*fr; mktgain=market_value*mr
                roll=.002*abs(future)/252
                cash+=interest-fin-borrow-penalty-roll+hedgain
                market_value+=mktgain; future+=hedgain
                px,flag,ret,sp,event,er,eligible=market.session(day,factor)
                position,marks,dist,claim,pnl=stock_mark(position,marks,sp,px,ret,event,er)
                cash+=dist.sum()
                claim_balance+=claim
                unknown+=np.where(event&~np.isfinite(er),np.abs(claim),0)
                after_event=position.copy()
                net_fill=np.zeros(n); fees=np.zeros(n); hedge_fee=market_fee=market_transfer=0.
                req=miss=crossed=0.; blocked_tools=0.
                if day==i+1:
                    desired=goal*sp
                    for l,k in carry_ratio.items():
                        desired[l]=position[l]*k
                    # Zero dollar instructions for unsized rows remain observable and unfilled.
                    unsized=(last_marks<=0)&(np.abs(targets).sum(axis=0)>0)
                    req_share,internal,external=net_orders(desired,position)
                    position+=internal
                    margin_equity=cash+np.dot(position.sum(axis=0),marks)+min(claim_balance.sum(),0.)
                    mark_val=position.sum(axis=0)*marks
                    desired_mkt=rb_market-market_value
                    # Market transfers and added hedge margin may only consume free collateral.
                    avail=max(0.,margin_equity-margin(mark_val,future))
                    market_transfer=min(desired_mkt,avail/(1+MARKET_FEE)) if desired_mkt>0 else desired_mkt
                    market_fee=MARKET_FEE*abs(market_transfer)
                    market_value+=market_transfer;cash-=market_transfer+market_fee
                    available_hedge=max(0., (margin_equity-market_transfer-market_fee-.15*abs(mark_val).sum())/(.1+HEDGE_FEE))
                    max_hedge=max(abs(future),available_hedge)
                    fut_goal=np.clip(rb_future,-max_hedge,max_hedge)
                    hedge_fee=HEDGE_FEE*abs(fut_goal-future)
                    future=fut_goal;cash-=hedge_fee
                    blocked_tools=abs(desired_mkt-market_transfer)+abs(rb_future-fut_goal)
                    margin_equity-=market_transfer+market_fee+hedge_fee
                    alloc,fees=execute(position,external,marks,eligible,margin_equity,future)
                    position+=alloc
                    net_fill=alloc.sum(axis=0)
                    cash-=np.dot(net_fill,marks)+fees.sum()
                    net_req=external.sum(axis=0)
                    request_px=np.divide(last_marks,sp)
                    unpriced=abs(targets[:,unsized]).sum(axis=0)
                    req=abs(net_req*request_px).sum()+unpriced.sum()
                    miss=abs((net_req-net_fill)*request_px).sum()+unpriced.sum()
                    crossed=abs(internal*marks).sum()/2
                    keep=np.any(np.abs(req_share)>1e-11,axis=0)|unsized
                    why=np.select([unsized,event,~(px>0),flag==2,flag!=1,~eligible,
                                   abs(net_req-net_fill)>1e-10],
                                  ["missing_decision_mark","delisting","missing_close","BA_quote","non_TR","no_volume","PB_margin"],
                                  default="complete")
                    ords=dict(date=date,formation=t,permno=names[keep],flag=flag[keep],
                              ref_price=request_px[keep],close_mark=marks[keep],
                              net_requested=net_req[keep],net_filled=net_fill[keep],
                              fee=fees[keep],reason=why[keep],
                              missing_target_dollars=np.where(unsized,abs(targets).sum(axis=0),0.)[keep])
                    for l in range(5):
                        label=BUDGET[l]
                        for what,v in [("target_shares",desired),("drifted_shares",after_event),
                                       ("requested",req_share),("internal",internal),("filled",alloc)]:
                            ords[f"{label}_{what}"]=v[l,keep]
                    orders.append(pd.DataFrame(ords))
                val=position.sum(axis=0)*marks
                closing_long=np.maximum(val,0).sum()
                closing_short=np.maximum(-val,0).sum()
                net_claim=claim_balance.sum()
                equity=cash+closing_long-closing_short+market_value+net_claim
                closure=nav0+interest-fin-borrow-penalty-roll+hedgain+mktgain+pnl.sum()-fees.sum()-market_fee-hedge_fee
                err=equity-closure
                assert abs(err)<=max(1e-6,TOL*nav0),(path,date,err)
                assert equity>0
                traded=net_fill*marks
                stale=np.where(~(px>0),np.abs(val),0.)
                stock_end=position.sum(axis=0)
                keep=(abs(carry).sum(axis=0)>1e-12)|(abs(position).sum(axis=0)>1e-12)|event|(abs(net_fill)>1e-12)
                stock=dict(date=date,permno=names[keep],prev_shares=carry.sum(axis=0)[keep],
                           prior_mark=last_marks[keep],split=sp[keep],event=event[keep],ret=ret[keep],
                           mark=marks[keep],flag=flag[keep],net_fill=net_fill[keep],
                           end_shares=stock_end[keep],distribution=dist[keep],claim=claim[keep],
                           stock_pnl=pnl[keep],fee=fees[keep],borrow_rate=current_rate[keep],
                           missing_quote=~(px[keep]>0))
                for l,label in enumerate(BUDGET):
                    stock[label+"_shares"]=position[l,keep]
                month_inventory.append(pd.DataFrame(stock))
                daily_pb=pb(cash,val,future,current_rate,0.)
                rows.append(dict(date=date,month=str(date.to_period("M")),formation=t,before=nav0,net_asset=equity,
                                 cash_open=before_cash,cash=cash,long=closing_long,short=closing_short,
                                 market_open=old_market,market=market_value,future_open=old_fut,future=future,
                                 future_margin=.10*abs(future),short_margin=.15*closing_short,
                                 market_transfer=market_transfer,hedge_fee=hedge_fee,market_fee=market_fee,
                                 rf=rf,market_return=mr,hedge_return=fr,market_gain=mktgain,hedge_gain=hedgain,
                                 interest=interest,financing=fin,borrow=borrow,borrow_penalty=penalty,roll=roll,
                                 borrow_unknown=borrow_uncertain,trade_fee=fees.sum(),stock_gain=pnl.sum(),
                                 distribution=dist.sum(),claims_created=claim.sum(),claim_cash_received=0.,
                                 claims=net_claim,gross_claims=abs(claim_balance).sum(),unknown_claims=unknown.sum(),
                                 traded=abs(traded).sum(),signed_trade=traded.sum(),requested=req,unfilled=miss,
                                 internal_cross=crossed,stale_value=stale.sum(),
                                 BA_value=np.abs(val[flag==2]).sum(),missing_return_value=np.abs(val[~np.isfinite(ret)]).sum(),
                                 blocked_tools=blocked_tools,loan=daily_pb[0],free_cash=daily_pb[1],
                                 proceeds=daily_pb[2],shortfall=daily_pb[3],required_margin=margin(val,future),
                                 error=err))
                close_equity=equity
            inventory.append(pd.concat(month_inventory,ignore_index=True))
            prior_budget=weight
            if m%30==29:
                print(path,mode,m+1,flush=True)
    df=pd.DataFrame(rows)
    assert df.date.equals(pd.Series(calendar.index)) and df.month.nunique()==130
    df.to_parquet(out/f"{path}_{mode}_DAILY.parquet",index=False)
    print(path,mode,len(df),df.net_asset.iloc[-1],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=HERE/"artifacts")
    parser.add_argument("--path",choices=["L0","L1F","L1","L2","all"],default="all")
    args=parser.parse_args()
    out=args.output.resolve()
    out.relative_to(HERE)
    out.mkdir(parents=True,exist_ok=True)
    fixed,w=budget(out) if not (out/"REBUILT_W5.csv").exists() else (
        csv(D01/"V10_FROZEN_BUDGET.csv",index_col=0,parse_dates=True),
        csv(out/"REBUILT_W5.csv",index_col=0,parse_dates=True))
    instr=pd.read_parquet(D01/"V10_TARGET_INSTRUCTIONS.parquet")
    assert instr.date.nunique()==130 and not instr.duplicated(["date","leg","permno"]).any()
    assert np.isfinite(instr[["old","new"]].to_numpy()).all()
    for i,(date,month) in enumerate(instr.groupby("date")):
        expected=set(LEGS) if i==0 or date.month%3==0 else set(LEGS)-{"Modified_WQ40Q","NEISSQ"}
        assert set(month.leg)==expected,(date,set(month.leg),expected)
        assert month.action.eq(np.where((i==0)&month.leg.isin(LEGS[2:4]),"warm_start_shares","target")).all()
    market=Market(instr.permno.unique())
    for path in ["L0","L1F","L1","L2"] if args.path=="all" else [args.path]:
        for mode in ("V0","V10_ACCOUNT"):
            account(path,mode,market,instr,fixed,w,out)


if __name__=="__main__":
    main()
