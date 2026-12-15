"""Produce signed bridges and isolated counterexamples from check_collateral.py snapshots."""
from check_collateral import (OUT,FINAL,OLD,CONFIG,REVIEW,artifact,read_csv,write,check,
                              ledger,FinalSettlement,ast,hashlib,json,np,pd,fsum,dataclass,field)


def bridge(x,d,t):
    u=x.loc[t]
    r=d.loc[t]
    rows=[]
    sums={}
    def add(table,phase,key,label,source,base,coef=1,mode="RECONSTRUCTED",memo=False):
        amount=base*coef if base is not None else None
        if not memo and amount is not None:
            sums[table]=sums.get(table,0)+amount
        rows.append(dict(date=t.date(),table=table,stage=phase,field=key,item_cn=label,source=source,
                         sign=("+" if amount>=0 else "-") if amount is not None else None,
                         raw_usd=base,coefficient=coef if amount is not None else None,signed_usd=amount,
                         subtotal_usd=None if memo else sums.get(table),status=mode,
                         operation="memo" if memo else "add"))
    def note(phase,key,label,source,base,coef=1,mode="RECONSTRUCTED"):
        add("08 备查科目",phase,key,label,source,base,coef,mode,True)
    def cash(phase,key,label,source,amount,coef=1):
        add("01 现金",phase,key,label,source,amount,coef)
    cash("期初","cash_open","上日结转现金，含受限资金","日账 cash_open",u.cash0)
    cash("期初","external_flow","月中外部入金，代码无外流入","final_account.py:65-83",0)
    for k,label,src,coef in [("interest","利息","期初现金及借款 × 日RF",1),("fin","融资","借款及缺口 × 原费率",-1),
        ("borrow","交易空仓借券","库存逐券期初空仓 × borrow_rate / 252",-1),
        ("postfee","退市借券","事件未解除基数 × 档位 / 252",-1),("roll","期货基差","|future_open| × 0.002/252",-1),
        ("vm","期货变动损益","future_open × hedge_return",1),("dist","普通分配净额","库存 distribution",1)]:
        cash("订单前",k,label,src,u[k],coef)
    for k,label in [("market_transfer","市场腿划款，负划款回流"),("market_fee","市场腿成本"),("hedge_fee","期货交易成本")]:
        cash("股票篮子前",k,label,"日账划款及名义变化 × 费率" if k!="market_transfer" else "日账 market_transfer",u[k],-1)
    for k,label,coef in [("buy_long","开多买入",-1),("close_long","卖出平多",1),("open_short","开空卖款",1),
                          ("cover","空头回补",-1),("fee","股票佣金",-1)]:
        cash("成交后结算前",k,label,"母单按漂移数量拆反手 × close_mark" if k!="fee" else "外部成交双向绝对额 × 0.001",u[k],coef)
    check(sums["01 现金"],u.cash)
    cash("结算后","a_out","退市收款","事件当日正 claim",u.a_out)
    cash("结算后","p_out","退市付款","事件当日负 claim 绝对额",u.p_out,-1)
    check(sums["01 现金"],r.cash)
    for i,(phase,c,l,s,m,a,p) in enumerate([
            ("期初",u.cash0,u.l0,u.s0,u.m0,u.a-u.a_new,u.p-u.p_new),
            ("成交后结算前",u.cash,u.l,u.s,u.market,u.a,u.p),
            ("日终",u.cash+u.settlement,u.l,u.s,u.market,u.a_end,u.p_end)],2):
        tab=f"0{i} 资产负债表 {phase}"
        for key,label,src,base,coef in [
            ("cash","含受限现金","01 现金",c,1),("long","股票多头","逐券股数 × 标价，正部",l,1),
            ("short","股票空头负债","逐券股数 × 标价，负部绝对值",s,-1),
            ("market","市场资产","期初资产 + 市场收益 + 划款",m,1),
            ("positive_claims","退市应收","未结正 claim",a,1),
            ("negative_claims","退市应付，计入一次","未结负 claim 绝对额",p,-1),
            ("loan","实际模型融资，本日为零","pb 资金需求与上限，净现金口径不再扣借款",0,0)]:
            add(tab,phase,key,label,src,base,coef)
        check(sums[tab],r.before if i==2 else r.net_asset)
    stage="成交后结算前"
    h="05 净权益减最低要求"
    for k,label,source,value,rate in [
        ("nav","净值","03 资产负债表",sums["03 资产负债表 成交后结算前"],1),
        ("market","市场代理全额排除","市场腿余额",u.market,-1),
        ("positive_claims","正应收全额排除","未结应收",u.a,-1),
        ("negative_claims","应付已进净值，额外扣减率为零","未结应付",u.p,0),
        ("long_margin","股票多头最低要求","库存多头",u.l,-.15),
        ("short_margin","交易空仓最低要求","库存空仓",u.s,-.15),
        ("future_margin","期货最低要求","绝对名义",abs(u.future),-.10),
        ("loan_margin","退市借券最低要求","未解除 loan_shares × loan_unit_mark",u.b,-.15)]:
        add(h,stage,k,label,source,value,rate)
    check(sums[h],u.after_fills)
    alt="06 现金与贷款价值"
    for k,label,src,v,c in [
        ("cash","总现金","01 现金",u.cash,1),("proceeds","按当前市值受限的卖空款","交易空仓",u.s,-1),
        ("short_margin","空头追加抵押","交易空仓",u.s,-.15),("future_margin","期货抵押","期货绝对名义",abs(u.future),-.1),
        ("retired_proceeds","退市借券冻结本金","未解除借券",u.b,-1),
        ("retired_margin","退市借券追加抵押","未解除借券",u.b,-.15),
        ("loan","已借入金额，加后为模型自由现金","原 pb 计算，观测无融资",0,1),
        ("loan_limit","未用合格贷款价值，加后为资金池边界","全部标价多头",u.l,.85),
        ("retired_principal_bridge","转换至权益口径，撤回资金池本金限制","仅为差额解释，无现金释放",u.b,1),
        ("payable_bridge","转换至权益口径，扣未结应付","全部未结退市负债",u.p,-1)]:
        add(alt,stage,k,label,src,v,c)
    check(sums[alt],u.after_fills)
    gate="07 实际篮子准入"
    for k,label,src,v,c in [
        ("cash_pre","工具划款前现金","01 现金",u.cash_pre,1),
        ("prelong","调仓前标价多头","库存漂移股数 × 当日标价",u.prelong,1),
        ("preshort","调仓前空头负债","库存漂移空头 × 当日标价",u.preshort,-1),
        ("claim_neg","应付扣一次","事件 claim 负部绝对额",u.p,-1),
        ("loan_margin","退市义务要求","事件未解除基数",u.b,-.15),
        ("market_transfer","市场划款","实际转入负值代表收回",u.market_transfer,-1),
        ("market_fee","市场费用","划款绝对额",abs(u.market_transfer),-.0001),
        ("hedge_fee","期货交易费用，扣后为股票准入权益","名义变化绝对额",abs(u.future-u.f_drift),-.001),
        ("reduced_fee","减仓费用","平多和回补金额",u.close_long+u.cover,-.001),
        ("need_stock","减仓后存量最低要求","减仓后股票绝对市值",u.prelong+u.preshort-u.close_long-u.cover,-.15),
        ("need_future","期货保证金，扣后为左操作数","期货名义绝对额",abs(u.future),-.1),
        ("increment","右操作数，增仓要求及费用","新开多空总额",u.buy_long+u.open_short,-.151)]:
        add(gate,"篮子准入",k,label,src,v,c)
    check(sums[gate],u.candidate)
    for k,label,base,coef in [
        ("market_open","期初市场资产",u.m0,1),("market_gain","市场资产内增值",r.market_return*u.m0,1),
        ("future_open","期初期货名义",u.f0,1),("future","期货名义，净值资产计入率为零",u.future,0),
        ("total_restricted","成交后受限总额",1.15*(u.s+u.b)+.1*abs(u.future),1),
        ("free_cash","模型自由现金",u.free_pre,1),("loan_unused","未使用贷款额度",u.l,.85),
        ("ba_long","BA 多头可贷价值",u.ba_long,.85),("stale_long","无价多头可贷价值",u.stale_long,.85),
        ("growth_budget","准入左操作数",u.growth_budget,1),("growth_cost","准入右操作数",u.growth_cost,1),
        ("scale","篮子增仓比例，单位为倍",u.scale,1),("market_cap","工具时点正向市场划款上限",u.market_cap,1),
        ("hedge_cap","工具时点期货绝对名义上限",u.hedge_cap,1),
        ("bp_stock","单独开多或开空边际名义上界",u.after_fills,1/.151),
        ("bp_market","单独加市场代理名义上界",u.after_fills,1/1.0001),
        ("bp_future","单独同向增持期货名义上界",u.after_fills,1/.101),
        ("freeze_change","相对期初受限资金增量，重分类",1.15*(u.s+u.b-u.s0-u.b+u.b_new)+.1*(abs(u.future)-abs(u.f0)),1),
        ("released_basis","退市解除本金",u.b_out,1),("cash_after","日终自由现金",r.free_cash,1),
        ("buying_power","日终权益余量",r.buying_power,1)]:
        note(stage if k not in {"released_basis","cash_after","buying_power"} else "日终",k,label,"冻结余额及对应模型公式",base,coef)
    for key,label in [("settled_sales","已结普通卖款"),("pending_sales","未结普通卖款"),("trade_payable","普通买款应付"),
                      ("withdrawable","实际可提款现金"),("order_reserve","独立挂单预留"),("other","其他券商科目")]:
        note(stage,key,label,"无独立分户或凭证",None,mode="NOT_OBSERVABLE" if key in {"withdrawable","other"} else "NOT_MODELED")
    write(rows,"MIN_DAY_BRIDGE.csv")
    print("BRIDGES",sums)


def p03():
    # Execute only the two definitions whose normalized bytes match the fixed Git tree.
    for path,expected in [(OLD,"2201c5668a29e1785513dbb09df847fd4a66ba76"),(CONFIG,"9ee5fe7cbb4c0ba49a1c291ca0a9611fe689a10d")]:
        raw=path.read_bytes().replace(b"\r\n",b"\n")
        assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\x00"+raw).hexdigest()==expected
    tree=ast.parse(OLD.read_text(encoding="utf8"))
    tree.body=[n for n in tree.body if getattr(n,"name","") in {"CapitalConfig","ledger_month"}]
    ns=dict(dataclass=dataclass,field=field,np=np)
    exec(compile(tree,str(OLD),"exec"),ns)
    obj=ns["CapitalConfig"](**json.loads(CONFIG.read_text()))
    z=ns["ledger_month"](0,.50,.45,.03,0,obj)
    out=[z[n]*1e6 for n in ("free_cash","margin_required","margin_actual")]
    check(out,[429500,145500,570500])
    return out


def five(x,d,t):
    rows=[]
    def record(n,case,status,**kw):
        rows.append(dict(check=n,case=case,conclusion=status,**kw))
    def state(n,case,c,l=0,s=0,f=0,b=0,p=0,status="已证实",**extra):
        loan,free,_,shortage,*_=ledger.pb(c-1.15*b,np.array([l,-s]),f,np.zeros(2),0.)
        equity=c+l-s-p
        margin=ledger.margin(np.array([l,-s]),f)+.15*b
        h=equity-margin
        liquidity=free+(.85*l-loan)
        check(h-liquidity,b-p)
        record(n,case,status,cash=c,long_usd=l,short_usd=s,future=f,retired_basis=b,payable=p,nav_ex_market_receivables=equity,
               required_margin=margin,headroom=h,free_cash=free,loan=loan,unused_limit=.85*l-loan,
               funding_bound=liquidity,pb_shortage=shortage,**extra)
        return h,free,shortage

    # Deliberately remove fees only for the stipulated isolated identities.
    state(1,"购入前",100)
    check(state(1,"无费用即时付款买股",100-100,l=100),[85,0,0])
    record(1,"未付款手算对照","条件假设",cash=100,long_usd=100,payable=100,nav_ex_market_receivables=100,
           reserved_cash=100,free_cash=0,headroom=85,detail="冻结模型无普通应付层，隔离算例按未付款全额预留")
    for day in [d.index[0],t,x.netbuy.idxmax()]:
        u=x.loc[day]
        check(u.cash_stock+u.close_long+u.open_short-u.cover-u.buy_long-u.fee,u.cash)
        check(u.cash+u.settlement,d.at[day,"cash"])
        record(1,"历史现金勾稽","已证实",date=day.date(),cash_open=u.cash0,cash_at_stock_gate=u.cash_stock,
               buy=u.buy_long,sale=u.close_long,short_sale=u.open_short,cover=u.cover,trade_fee=u.fee,
               cash=u.cash,settlement=u.settlement,eod_cash=d.at[day,"cash"],net_purchase=u.netbuy,
               post_trade_nav=u.cash+u.l-u.s+u.a-u.p+u.market,free_cash=u.free_pre,headroom=u.after_fills)
    check(state(2,"全额持有合格股票100",0,l=100),[85,0,0])
    check(state(2,"贷款已提用40，现金为扣除负债后净额",-40,l=100),[45,0,0])
    z=p03()
    record(2,"固定上游P03隔离回归","已证实",free_cash=z[0],required_margin=z[1],actual_locked_equity=z[2],
           headroom=1e6-z[1],unused_limit=1e6-z[1]-z[0])
    k=x[x.order_day]
    for tag,v in [("完整订单资格",k.ineligible_long),("BA",k.ba_long),("末次估值",k.stale_long)]:
        record(2,tag+"多头计入贷款价值","条件假设",days=int(v.gt(1e-6).sum()),first_day=v[v>1e-6].index.min().date(),
               peak_date=v.idxmax().date(),max_lending_value=.85*v.max(),target_lending_value=.85*v[t],
               min_if_excluded=(k.liquid-.85*v).min())
    state(3,"开空前",120)
    check(state(3,"开空100，所得全额受限",220,s=100),[105,105,0])
    check(state(3,"空头价格上涨20%，所得未动",220,s=120),[82,82,0])
    check(state(3,"按120全额回补",100),[100,100,0])
    days=pd.bdate_range("2025-01-06",periods=9)
    payload=dict(delactiontype="MER",delreasontype="UNAV",delpaymenttype="CASH",delstatustype="FPAY",
        delamtdt=days[1],deldlydt=days[1],deldivamt=100.,deldtprc=100.,delret=0.,delnextprcflg="DA",
        deldistype="D1",source_date=days[0],delpermno=0,delpermco=0,delnextdt=pd.NaT,
        delnextprc=np.nan,deldtprcflg="TR")
    ev=FinalSettlement("FINAL",days,{(days[0],1):payload})
    qty,mark,div,claims,_=ledger.stock_mark(np.array([[-1.]]),np.array([100.]),np.ones(1),
                                      np.array([100.]),np.zeros(1),np.array([True]),np.zeros(1))
    assert not qty.any() and not div.any()
    ev.recognize(0,np.array([1]),{0:("MER","UNAV","CASH","FPAY","raw_stkdelists",0.)},
                 np.array([True]),claims,np.array([-1.]),np.ones(1),mark,mark,np.array([.015]))
    cash=220.
    for i in range(7):
        cash+=ev.pay_and_release_at_close(i)
        check(cash+ev.net,120)
        if i in (0,1,6):
            state(3,{0:"空头原价退市",1:"应付已结借券仍在",6:"五工作日后解除"}[i],cash,b=ev.loan_basis,p=-ev.claim_neg,
                  date=days[i].date(),status="条件假设")
        if i==1:
            equity=cash+ev.collateral_claim()-.15*ev.loan_basis
            fill,fees=ledger.execute(np.zeros((1,1)),np.ones((1,1)),np.array([100.]),np.array([True]),equity,0.)
            check(fill[0,0],1)
            check(state(3,"已结未解除时再买100，原函数全成",cash-100-fees[0],l=100,b=ev.loan_basis,
                        status="确定错误",trade_fee=fees[0],detail="权益测试通过但pb产生资金缺口，原函数没有执行后流动性拦截"),
                  [89.9,-10.1,10.1])
    for s,v in [("全窗",x),("下单日",k)]:
        record(3,s+"权益与资金边界差","已证实",days=int(v.gap.abs().gt(1e-6).sum()),positive_days=int(v.gap.gt(1e-6).sum()),
               first_day=v[v.gap.abs()>1e-6].index.min().date(),first_positive=v[v.gap>1e-6].index.min().date(),
               max_gap=v.gap.max(),min_gap=v.gap.min(),peak_date=v.gap.idxmax().date(),
               observed_shortfall_days=int(v.free_pre.lt(-1e-6).sum()),min_funding_bound=v.liquid.min())

    def regular_day(day):
        n=3 if day<pd.Timestamp("2017-09-05") else 2 if day<pd.Timestamp("2024-05-28") else 1
        return n,day+pd.offsets.CustomBusinessDay(n=n,holidays=["2017-09-04","2024-05-27"])
    orders=pd.read_parquet(artifact("ORDERS"))
    held=orders[[n for n in orders if n.endswith("_drifted_shares")]].sum(axis=1)
    orders["long_sale"]=np.minimum(held.clip(lower=0),(-orders.net_filled).clip(lower=0))*orders.close_mark
    orders["long_buy"]=(orders.net_filled-(-held).clip(lower=0)).clip(lower=0)*orders.close_mark
    samples=["2016-05-02","2017-09-01","2017-09-05","2017-10-02","2021-01-04","2024-05-01","2024-05-24","2024-05-28","2024-06-03"]
    for ds in samples:
        day=pd.Timestamp(ds)
        n,due=regular_day(day)
        if day not in k.index:
            record(4,"制度边界日历算例","条件假设",date=ds,regular_lag=n,regular_due=due.date(),detail="当日无策略订单")
            continue
        u=k.loc[day]
        sample=orders[orders.date==day]
        sell=sample.loc[sample.long_sale.idxmax()]
        buy=sample.loc[sample.long_buy.idxmax()]
        assert sell.permno!=buy.permno
        check(sample.long_sale.sum(),u.close_long)
        check(sample.long_buy.sum(),u.buy_long)
        record(4,"同日平多卖A买B","条件假设",date=ds,regular_lag=n,regular_due=due.date(),sale=u.close_long,buy=u.buy_long,
               sale_permno=int(sell.permno),sale_usd=sell.long_sale,buy_permno=int(buy.permno),buy_usd=buy.long_buy,
               free_cash=u.free_pre,without_sale=u.free_pre-u.close_long,loan=d.loc[day,"loan"],
               first_interest_basis=x.index[x.index.get_loc(day)+1].date(),broker_value_date="NOT_OBSERVABLE",
               withdrawable_date="NOT_OBSERVABLE",detail="执行日净额入现金，下一交易日余额计息，真实可用日与垫资来源未观测")
    record(4,"仅排除平多卖款的隔离边界","条件假设",days=int((k.close_long>0).sum()),
           negative_free_days=int((k.free_pre<k.close_long).sum()),peak_date=(k.free_pre-k.close_long).idxmin().date(),
           min_free_ex_sale=(k.free_pre-k.close_long).min(),min_funding_ex_sale=(k.liquid-k.close_long).min(),
           min_joint_exclusion=(k.liquid-k.close_long-.85*k.ineligible_long).min())
    check(state(5,"期货建仓前",100),[100,100,0])
    check(state(5,"无费用期货名义增加100",100,f=100),[90,90,0])
    check(state(5,"仅持股无现金，期货由模拟借款支持",0,l=100,f=100,status="条件假设"),[75,0,0])
    check(state(5,"同一股票担保下期货反向100",0,l=100,f=-100,status="条件假设"),[75,0,0])
    # Evaluate the actual hedge cap expressions alone with synthetic operands.
    tree=ast.parse((FINAL/"final_account.py").read_text(encoding="utf8"))
    chosen=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and n.lineno in [106,107,108,109]]
    assert len(chosen)==4
    env=dict(np=np,abs=abs,max=max,margin_equity=10.2,market_transfer=0.,market_fee=0.,
             mark_val=np.zeros(1),future=100.,rb_future=-200.,HEDGE_FEE=ledger.HEDGE_FEE)
    exec(compile(ast.Module(body=sorted(chosen,key=lambda n:n.lineno),type_ignores=[]),"hedge-only","exec"),env)
    head=10.2-env["hedge_fee"]-.1*abs(env["fut_goal"])
    check(head,-.1)
    record(5,"期货反向且接近限额的隔离反例","确定错误",future=env["fut_goal"],headroom=head,
           trade_fee=env["hedge_fee"],days=int((k.f_drift*k.future<0).sum()),
           detail="原名义+100，可用权益10.2，目标-200。上限未涵盖反向平旧仓的手续费。本窗无反向。")
    write(rows,"FIVE_CHECKS.csv")
    print("CASES",len(rows),"nominal upper",x.loc[t,"after_fills"]/np.array([.151,.101,1.0001]))


def main():
    x=read_csv(OUT/"DAILY_COLLATERAL.csv")
    d=pd.read_parquet(artifact("DAILY")).set_index("date")
    t=x.loc[x.order_day,"after_fills"].idxmin()
    bridge(x,d,t)
    five(x,d,t)


if __name__=="__main__":
    main()
