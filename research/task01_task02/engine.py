"""Phase 2 derivative of the frozen LEDGER02 stock/PB account."""
from final_settlement import FinalSettlement
from admission import execute, limits, tools
from inputs import (np, pd, BASE, LEGS, BUDGET, INITIAL, TOL, csv, Writer,
                          stock_mark, net_orders, pb, margin, MARKET_FEE, HEDGE_FEE)


def account(path, mode, market, instructions, fixed, w5, out, vendor, limit=None, capital=INITIAL, static=False):
    audit=[]
    mix = .1 if mode=="V10_ACCOUNT" else 0.
    names = market.ids.to_numpy()
    n=len(names)
    dates=market.days
    position=np.zeros((5,n))
    original_budget=fixed[BUDGET]
    budget_values=w5[BUDGET]
    calendar=csv(BASE/"d02/calendar.csv",index_col=0,parse_dates=True)
    marks=np.zeros(n); factor=np.zeros(n)
    cash=capital; events=FinalSettlement(path,dates,vendor)
    market_value=0.; future=0.; rows=[]; close_equity=capital
    current_rate=np.zeros(n); rate_unknown=np.zeros(n,bool)
    first=dates.get_loc(fixed.index[0])
    marks=np.nan_to_num(abs(market.prc[first,market.pos]).astype(float))
    factor=np.nan_to_num(market.cfacshr[first,market.pos].astype(float))
    prior_budget=None
    orders_file=out/f"{path}_{mode}_ORDERS.parquet"
    inventory_file=out/f"{path}_{mode}_INVENTORY.parquet"
    with Writer(orders_file) as orders, Writer(inventory_file) as inventory:
        for m,(t,target_month) in enumerate(instructions.groupby("date")):
            if limit is not None and m>=limit: break
            i=dates.get_loc(t); last=dates.get_loc(calendar.loc[calendar.index.to_period("M")==t.to_period("M")+1].index[-1])
            targets=np.zeros_like(position)
            weight=budget_values.loc[t].to_numpy()
            ratio=weight/original_budget.loc[t].to_numpy()
            if m==0:
                close_equity=capital
            active=(1-mix)*close_equity
            current_rate,rate_unknown=market.borrow_rate(i)
            rb_market=close_equity*mix
            rb_future=-active*weight[0]*fixed.loc[t,"core_leverage"]*fixed.loc[t,"core_beta"]
            for leg,g in target_month.groupby("leg"):
                l=LEGS.index(leg)
                key="new"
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
            if static: last=i+1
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
                nav0=cash+old_stock.sum()+old_market+events.net
                loan,free,proceeds,shortage,_,fin,borrow,penalty=pb(events.pb_cash(cash),old_stock,future,current_rate,rf)
                interest=(cash+loan)*rf
                if events.full_tier:
                    borrow=borrow/.98
                    penalty=0.
                post_borrow=events.post_borrow()
                open_loan_basis=events.loan_basis
                full_tier_borrow=(np.dot(np.maximum(-old_stock,0),current_rate)+events.loan_rate_basis)/252
                borrow_uncertain=np.maximum(-old_stock[rate_unknown],0).sum()
                hedgain=future*fr; mktgain=market_value*mr
                roll=.002*abs(future)/252
                cash+=interest-fin-borrow-penalty-post_borrow-roll+hedgain
                market_value+=mktgain; future+=hedgain
                px,flag,ret,sp,event,er,eligible=market.session(day,factor)
                position,marks,dist,claim,pnl=stock_mark(position,marks,sp,px,ret,event,er)
                cash+=dist.sum()
                events.recognize(day,names,market.session_metadata,event,claim,carry.sum(axis=0),
                                 sp,marks,last_marks,current_rate)
                loan_margin=.15*events.loan_basis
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
                    rec=dict(date=date)
                    audit.append(rec)
                    mark_val=position.sum(axis=0)*marks
                    desired_mkt=rb_market-market_value
                    due=sum(max(0.,-row["claim"]) for row in events.receipts.get(day,[]))
                    basis,payable=events.loan_basis,-events.claim_neg
                    market_transfer,market_fee,fut_goal,hedge_fee=tools(
                        cash,mark_val,future,basis,payable,due,desired_mkt,rb_future,rec)
                    market_value+=market_transfer;cash-=market_transfer+market_fee
                    future=fut_goal;cash-=hedge_fee
                    blocked_tools=abs(desired_mkt-market_transfer)+abs(rb_future-fut_goal)
                    alloc,fees=execute(position,external,marks,eligible,cash,future,basis,payable,due,rec)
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
                    h,q0=limits(cash,position.sum(axis=0)*marks,future,basis,payable)
                    rec.update(H_fill=h,Q_fill=q0,Q_after_debit=q0-due)
                    assert abs(h-rec["H_project"])<1e-6 and abs(q0-rec["Q_project"])<1e-6
                    assert min(h,q0-due)>=rec["inherited_deficit"]-1e-6
                settlement=events.pay_and_release_at_close(day)
                cash+=settlement
                loan_margin=.15*events.loan_basis
                val=position.sum(axis=0)*marks
                if day==i+1:
                    h,q0=limits(cash,val,future,events.loan_basis,-events.claim_neg)
                    rec.update(H_close=h,Q_close=q0,settlement=settlement,released=events.released_basis)
                closing_long=np.maximum(val,0).sum()
                closing_short=np.maximum(-val,0).sum()
                net_claim=events.net
                equity=cash+closing_long-closing_short+market_value+net_claim
                closure=nav0+interest-fin-borrow-penalty-post_borrow-roll+hedgain+mktgain+pnl.sum()-fees.sum()-market_fee-hedge_fee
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
                daily_pb=pb(events.pb_cash(cash),val,future,current_rate,0.)
                rows.append(dict(date=date,month=str(date.to_period("M")),formation=t,before=nav0,net_asset=equity,
                                 cash_open=before_cash,cash=cash,long=closing_long,short=closing_short,
                                 market_open=old_market,market=market_value,future_open=old_fut,future=future,
                                 future_margin=.10*abs(future),short_margin=.15*closing_short,
                                 market_transfer=market_transfer,hedge_fee=hedge_fee,market_fee=market_fee,
                                 rf=rf,market_return=mr,hedge_return=fr,market_gain=mktgain,hedge_gain=hedgain,
                                 interest=interest,financing=fin,borrow=borrow,borrow_penalty=penalty,roll=roll,
                                 borrow_unknown=borrow_uncertain,trade_fee=fees.sum(),stock_gain=pnl.sum(),
                                 distribution=dist.sum(),claims_created=claim.sum(),claim_cash_received=settlement,
                                 claims=net_claim,gross_claims=events.claim_pos-events.claim_neg,unknown_claims=events.unknown,
                                 positive_claims=events.claim_pos,negative_claims=events.claim_neg,
                                 collateral_equity=equity-market_value-(events.claim_pos if events.strict else max(events.net,0)),
                                 buying_power=equity-market_value-(events.claim_pos if events.strict else max(events.net,0))-margin(val,future)-loan_margin,
                                 post_delist_borrow=post_borrow,retired_short_collateral=events.loan_basis,
                                 released_borrow_basis=events.released_basis,
                                 retired_short_collateral_open=open_loan_basis,full_tier_borrow=full_tier_borrow,
                                 cumulative_cash_in=events.cash_in,cumulative_cash_out=events.cash_out,
                                 traded=abs(traded).sum(),signed_trade=traded.sum(),requested=req,unfilled=miss,
                                 internal_cross=crossed,stale_value=stale.sum(),
                                 BA_value=np.abs(val[flag==2]).sum(),missing_return_value=np.abs(val[~np.isfinite(ret)]).sum(),
                                 blocked_tools=blocked_tools,loan=daily_pb[0],free_cash=daily_pb[1],
                                 proceeds=daily_pb[2],shortfall=daily_pb[3],required_margin=margin(val,future)+loan_margin,
                                 error=err))
                close_equity=equity
            inventory.append(pd.concat(month_inventory,ignore_index=True))
            prior_budget=weight
            if m%30==29:
                print(path,mode,m+1,flush=True)
    pd.DataFrame(audit).to_csv(out/"admission.csv",index=False)
    df=pd.DataFrame(rows)
    assert df.date.equals(pd.Series(calendar.index[:len(df)]))
    assert df.month.nunique()==(limit or 130)
    pd.DataFrame(events.events).to_parquet(out/f"{path}_{mode}_EVENTS.parquet",index=False)
    df.to_parquet(out/f"{path}_{mode}_DAILY.parquet",index=False)
    print(path,mode,len(df),df.net_asset.iloc[-1],flush=True)

