"""Read existing inventories and match external-event evidence without account replay."""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"ALPHA-LEDGER-02"))
from run_ledger02 import CACHE, DATA, D01, Market
from ledger_stats import PATHS, LEGS

RAW=DATA/"Raw/crsp_daily_raw"


def audit():
    con=duckdb.connect(config={"threads":2,"memory_limit":"1600MB"})
    source=pd.read_parquet(D01/"V10_TARGET_INSTRUCTIONS.parquet")
    market=Market(source.permno.unique())
    days,ids=market.days,market.ids
    raw=pd.read_parquet(RAW/"_delist.parquet").drop_duplicates()
    raw.delistingdt=pd.to_datetime(raw.delistingdt)
    raw["date"]=days[days.searchsorted(raw.delistingdt.clip(upper=days[-1]))]
    labels=[x for x in raw if x not in ("date","permno")]
    # Preserve all conflicting supplier values in the audit instead of choosing first row.
    rawgroup=raw.groupby(["permno","date"],as_index=False).agg(
        **{c:(c,lambda s:"|".join(sorted(set(s.dropna().astype(str))))) for c in labels})
    rawgroup["raw_event"]=True
    rawgroup=rawgroup.rename(columns={"delret":"raw_delret"})
    rel=[]
    for day,events in market.events.items():
        for j,ret in events.items():
            cache=market.delret[max(0,day-63):day+1,market.pos[j]]
            prior=np.flatnonzero(np.isfinite(cache))
            k=prior[-1]+max(0,day-63) if len(prior) else None
            rel.append(dict(date=days[day],permno=ids[j],ledger_event_return=ret,
                 cached_event_date=days[k] if k is not None else pd.NaT,
                 cached_delret=float(cache[prior[-1]]) if len(prior) else np.nan))
    lookup=pd.DataFrame(rel)
    events=[]; coverage=[]; gaps=[]; checks=[]
    for name,folder in PATHS:
        path=folder/f"{name}_INVENTORY.parquet"
        account=pd.read_parquet(folder/f"{name}_DAILY.parquet").set_index("date")
        columns=[l+"_shares" for l in LEGS]
        e=con.execute("SELECT * FROM read_parquet(?) WHERE event",[str(path)]).df()
        e=e.merge(rawgroup,on=["permno","date"],how="left",validate="m:1")
        e=e.merge(lookup,on=["permno","date"],how="left",validate="m:1")
        i=days.get_indexer(e.date); j=ids.get_indexer(e.permno)
        assert (i>=0).all() and (j>=0).all()
        fallback=~e.raw_event.eq(True)
        e.loc[fallback,"ledger_event_return"]=market.delret[i[fallback],market.pos[j[fallback]]]
        e.loc[fallback,"cached_delret"]=e.loc[fallback,"ledger_event_return"]
        e.loc[fallback,"cached_event_date"]=e.loc[fallback,"date"]
        e["last_trade_or_prior_session"]=pd.NaT
        for r in e.index:
            # Last observable eligible transaction, bounded to the last 126 sessions.
            start=max(0,i[r]-126)
            col=market.pos[j[r]]
            f=market.flags[start:i[r]+1,col]
            t=market.vol[start:i[r]+1,col]
            good=np.flatnonzero((f==1)&(t>0))
            if len(good):
                e.loc[r,"last_trade_or_prior_session"]=days[start+good[-1]]
        e["previous_day"]=days[i-1]
        query="""SELECT e.date,e.permno,%s FROM e
          LEFT JOIN read_parquet(?) v ON v.date=e.previous_day AND v.permno=e.permno"""
        with_cols=", ".join("v."+c+" AS prior_"+c for c in columns)
        con.register("e",e[["date","permno","previous_day"]])
        prev=con.execute(query%with_cols,[str(path)]).df()
        con.unregister("e")
        e=e.merge(prev,on=["date","permno"],how="left",validate="1:1")
        prior_cols=["prior_"+l for l in columns]
        e[prior_cols]=e[prior_cols].fillna(0.)
        first=e.date.eq(account.index[0])
        # Opening quarter inventory is stored as the signed warm-start quantity per unit equity.
        init=source[source.action.eq("warm_start_shares")]
        if first.any():
            for leg,source_leg in [("wq40Q","Modified_WQ40Q"),("neissQ","NEISSQ")]:
                block=init[init.leg.eq(source_leg)].set_index("permno")
                selected="old" if name.startswith("L0_") else "new"
                mul=1. if name.endswith("_V0") else .9
                ratio=1.
                if name.startswith("L2_"):
                    fixed=pd.read_csv(D01/"V10_FROZEN_BUDGET.csv").iloc[0]
                    w5=pd.read_csv(HERE.parent/"ALPHA-LEDGER-02/artifacts/REBUILT_W5.csv").iloc[0]
                    ratio=w5[leg]/fixed[leg]
                e.loc[first,"prior_"+leg+"_shares"]=e.loc[first,"permno"].map(block[selected]).fillna(0.)/.9*1e6*mul*ratio
        np.testing.assert_allclose(e[prior_cols].sum(axis=1),e.prev_shares,atol=1e-8,rtol=0)
        for leg in LEGS:
            e["claim_"+leg]=e["prior_"+leg+"_shares"]*e.split*e.mark*(1+e.ledger_event_return.fillna(0))
        e["held_net"]=e.prev_shares.abs()>1e-10
        e["held_virtual"]=e[prior_cols].abs().sum(axis=1)>1e-10
        e["event_marked"]=e.ledger_event_return.notna()
        e["raw_return_available"]=e.raw_delret.fillna("").ne("")
        e["value_source"]=np.select([e.raw_return_available&e.event_marked,e.event_marked],
             ["raw_delret","cached_delret_or_imputation"],default="unresolved_last_mark")
        e["locked_age_days"]=(account.index[-1]-e.date).dt.days
        e["model_short"]=e.prev_shares.lt(-1e-10)
        e["borrow_release"]="LEDGER02 removes stock borrow base from next session; broker release unknown"
        e["payout_evidence"]="NONE; no ledger cash received"
        e["vendor_known_at"]=pd.NaT
        e["raw_cash_date"]=pd.NaT
        e["model_prior_short_notional"]=(-e.prev_shares*e.prior_mark).clip(lower=0)
        e["economic_price_value"]=e.prev_shares*e.split*e.mark
        e["embedded_component_early_days"]=(e.date-e.cached_event_date).dt.days
        e["account"]=name
        np.testing.assert_allclose(e.claim,e.economic_price_value*(1+e.ledger_event_return.fillna(0)),
                                   rtol=0,atol=1e-8)
        np.testing.assert_allclose(e[["claim_"+l for l in LEGS]].sum(axis=1),e.claim,rtol=0,atol=1e-8)
        assert not e.net_fill.abs().gt(1e-9).any() and not account.claim_cash_received.any()
        events.append(e)
        held=e[e.held_net].copy()
        terminal=held.groupby("permno").claim.sum()
        np.testing.assert_allclose([terminal.sum(),terminal.abs().sum()],
                 account.iloc[-1][["claims","gross_claims"]].to_numpy(float),rtol=0,atol=1e-7)
        for key,mask in [("any_event",held.index==held.index),("raw_event",held.raw_event.eq(True)),
                         ("raw_delret",held.raw_return_available),("cached_delret",held.cached_delret.notna()),
                         ("unknown_valuation",~held.event_marked),("broker_cash_payment",np.zeros(len(held),bool)),
                         ("post_exit_borrow_release_evidence",np.zeros(len(held),bool)),
                         ("embedded_before_event",held.embedded_component_early_days.gt(0)),
                         ("short_at_exit",held.model_short)]:
            v=held.loc[mask]
            # An issuer is covered if all its held event rows have the evidence.
            complete=held.assign(hit=np.asarray(mask)).groupby("permno").hit.all()
            amt=terminal[complete].abs().sum()
            coverage.append(dict(account=name,evidence=key,event_count=len(v),denominator_events=len(held),
                 event_abs_amount=v.claim.abs().sum(),all_event_abs=held.claim.abs().sum(),
                 terminal_issuer_abs=amt,all_terminal_issuer_abs=terminal.abs().sum(),
                 terminal_issuer_amount_share=amt/terminal.abs().sum(),
                 event_fraction=len(v)/len(held),
                 event_abs_amount_share=v.claim.abs().sum()/held.claim.abs().sum(),
                 terminal_net=terminal.sum()))
        # Gross locked liabilities with no legal netting proof vs existing signed net.
        liability=held.assign(debt=(-held.claim).clip(lower=0)).groupby("date").debt.sum()
        right=account.index.to_series().map(liability).fillna(0.).cumsum()
        net_liability=(-account.claims).clip(lower=0)
        checks.append(dict(test="gross obligations vs signed-net capacity offset",scope=name,result="POLICY_GAP",
                           evidence="run_ledger02.py margin_equity uses min(claim_balance.sum(),0)",
                           rows=int((right-net_liability>1e-6).sum()),
                           amount=float((right-net_liability).iloc[-1])))
        # Missing quote episodes are counted by consecutive trading sessions while economically held.
        g=con.execute("""SELECT date,permno,mark,end_shares,missing_quote,flag FROM read_parquet(?)
            WHERE abs(end_shares)>1e-10 AND (missing_quote OR flag=2)""",[str(path)]).df()
        g=g.sort_values(["permno","date"]).assign(day=lambda z:days.get_indexer(z.date))
        g["gap_kind"]=np.where(g.missing_quote,"missing","BA")
        g["segment"]=(g.permno.ne(g.permno.shift())|g.day.diff().ne(1)|g.gap_kind.ne(g.gap_kind.shift())).cumsum()
        for _,segment in g.groupby("segment",sort=False):
            last=segment.iloc[-1]; col=market.pos[ids.get_loc(last.permno)]
            start=int(last.day)+1
            end=days.get_loc(account.index[-1])+1
            traded=(market.flags[start:end,col]==1)&(market.vol[start:end,col]>0)
            following=np.flatnonzero(traded)
            gaps.append(dict(account=name,permno=last.permno,kind=last.gap_kind,
                 first=segment.date.iloc[0],last=last.date,sessions=len(segment),
                 last_abs_mark=abs(last.mark*last.end_shares),
                 next_TR=days[start+following[0]] if len(following) else pd.NaT,
                 next_TR_lag=int(following[0]+1) if len(following) else np.nan))
        for key in held.loc[held.embedded_component_early_days.gt(0)].head(2).itertuples():
            now=days.get_loc(key.cached_event_date)
            future_cut=key.date>days[now]
            assert future_cut
            col=ids.get_loc(key.permno)
            assert col in market.backdated.get(now,{})
            # Exact session guard: deleting the not-yet-effective raw record
            # removes the map membership and fires the cache-only event now.
            checks.append(dict(test="future delist raw row truncated",scope=name,result="FAIL_PIT",
                 case=key.permno,date=key.cached_event_date,
                 evidence="run_ledger02.py Market.backdated created from future raw event; session fallback then differs",
                 amount=key.claim,rows=1,raw_event_date=key.date))
        print(name,len(e),len(held),float(terminal.abs().sum()),flush=True)
    pd.concat(events,ignore_index=True).to_parquet(HERE/"DELISTING_EVENT_AUDIT.parquet",index=False)
    pd.DataFrame(coverage).to_csv(HERE/"DELISTING_EVIDENCE_COVERAGE.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(gaps).to_csv(HERE/"QUOTE_GAP_EPISODES.csv",index=False,encoding="utf-8-sig")
    return checks


if __name__=="__main__":
    audit_tests=audit()
    # Persist independently from raw validation, which can be restarted separately.
    pd.DataFrame(audit_tests).to_csv(HERE/"PIT_LEDGER_CHECKPOINT.csv",index=False,encoding="utf-8-sig")
