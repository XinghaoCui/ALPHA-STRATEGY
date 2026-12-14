"""四腿复核。运行前先审查，再用 py -B -u study.py。"""
from pathlib import Path
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"
import sys
import gc
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
OUT=HERE/"out"
sys.path[:0]=[str(HERE.parent/x) for x in ("core_ablation_20261214","core_hedge_20261214")]
import run as ab
import metrics
from design import require,digest,TRAIN,TEST,sh
from results.core_v2_20261214 import challenger
from engine import Panel,batch,LEGS,tiers
import flow,revision,balance
import universe as u
from books import Calendar,verify_book,overlay,natural
from analysis4 import analyze,decay,selection_audit
FULL=metrics.CORE
REF=dict(u.KEYS,wq40Q="legacy",joint="all15")
M=ab.h8
log=ab.log
CHOICE={"core":"mih mi mh ih m i h","ibes":"base m3 m12 front",
        "wq40Q":"pit original raw weighted pit5 pit21 pit42",
        "neissQ":"base n63 n126 n504 skip"}

def choose(records):
    require(records["mode"].eq("solo").all() and set(records.leg)==set(u.KEYS),"训练入口")
    sel={}
    rows=[]
    for leg,ref in u.KEYS.items():
        a=records.loc[records.leg.eq(leg)]
        ids=list(a.spec.unique())
        require(ids==CHOICE[leg].split(),"候选集")
        x=a.assign(e=a.v0-a.rf).pivot(index="month",columns="spec",values="e")[ids]
        require(x.index.equals(TRAIN) and np.isfinite(x.values).all(),"训练月份")
        X=x.to_numpy()
        sr=sh(X)
        loo=np.array([sh(np.delete(X,np.s_[i:i+12],axis=0)) for i in range(0,60,12)])
        sel[leg]=ids[np.flatnonzero(sr>=sr.max()-1e-12)[0]]
        for j,name in enumerate(ids):
            rows.append(dict(leg=leg,spec=name,sharpe=sr[j],delta=sr[j]-sr[0],
                loo_positive=int(((loo[:,j]-loo[:,0])>1e-12).sum()),chosen=name==sel[leg]))
    return sel,pd.DataFrame(rows)


def signals(d,data,leg):
    if leg=="core":
        return u.momentum(d)
    if leg=="ibes":
        return revision.variants(d,data.ibes)
    if leg=="wq40Q":
        return flow.variants(d,data.wq)
    return u.issuance(d,data.adj)


def templates(leg,key,description,can,training):
    freq,q=u.defaults(leg)
    def spec(s,desc,method="equal",f=freq,width=q,offset=0,side="both",rule="plain",
             pick=False,mult=1.):
        return dict(leg=leg,spec=s,signal=key,description=desc,method=method,freq=f,
                    q=width,offset=offset,side=side,rule=rule,selectable=pick,mult=mult)
    yield spec(key,description,pick=can)
    if training:
        return
    if leg=="wq40Q" and key in u.BRIDGE:
        yield spec(key+"_monthly",description+"，月度更新",f=1)
    if key!=u.KEYS[leg]:
        return
    for w in ((10,25) if q==20 else (5,20)):
        yield spec("tail"+str(w),f"多空各取{w}%尾部",width=w)
    for k,txt in (("industry","行业配平"),("size","市值配平"),("sqrt","根号市值加权"),
                  ("buffer","持仓缓冲区"),("delay","信号延后一月")):
        yield spec(k,txt,k)
    for f,txt in ((1,"月度"),(3,"季度"),(6,"半年度")):
        if f!=freq and not (leg=="wq40Q" and f==1):
            yield spec("freq"+str(f),txt+"刷新",f=f)
    for off in (1,2):
        yield spec("shift"+str(off),f"季度刷新错开{off}个月",f=3,offset=off)
    for side in ("long","short"):
        yield spec("only_"+side,"只持多头" if side=="long" else "只持空头",side=side)
    if leg!="core":
        for rule in ("hedge","vol8_1","vol8_15","vol12_1","vol12_15","both"):
            txt={"hedge":"36个月市场对冲","both":"对冲并缩放至12%，上限1.5"}
            yield spec(rule,txt.get(rule,rule.replace("vol","波动目标").replace("_15","%，上限1.5").replace("_1","%，上限1")),rule=rule)
    yield spec("half","预算减半",mult=.5)
    yield spec("cash","去腿留现金",mult=0.)


def stage(d,data,chosen=None):
    train=chosen is None
    require(d.ff.index.equals(d.close.index) and np.isfinite(d.ff[["rf","mkt","mktrf"]]).all().all(),"日历")
    ab.align(d.ff.mkt,d.ff.rf+d.ff.mktrf,"市场收益")
    months=TRAIN if train else FULL
    live=d.rebal[(d.rebal.to_period("M")+1).astype(str).isin(months)]
    require((live.to_period("M")+1).astype(str).equals(months),"月份")
    dst=live[-130:]
    c=Calendar(d)
    tier=tiers(d,live)
    rf=M.p01.rf_monthly(d.ff.rf.astype(float))
    market=M.p01.rf_monthly(d.ff.mkt.astype(float))
    cfg=M.c1.load_cap_configs()["PB"]
    groups={} if train else balance.mapping(d)
    saved,meta,checks,attributes,decays=[],[],[],[],[]
    references,selected={},{}
    def single(leg,name,panel):
        risk={"spec":[name],"lev":np.ones((1,len(live)))}
        a=batch(live,[panel],np.full((1,len(live),1),.5),risk,tier,rf,market,cfg,"core")
        a["mode"]="solo"
        if leg!="core":
            a["weight_"+leg]=a.core_weight
            a["core_weight"]=0.
            a["core_gross"]=0.
        saved.append(a.assign(leg=leg))
    def packet(unit):
        return SimpleNamespace(unit=unit,panel=Panel(dst,c.cols,unit),
                   net=natural(unit,.001).reindex(legs.index))
    def check(tag,err,n):
        checks.append(dict(reference=tag,max_abs=err,n=n))
    def stock(leg,spec,score):
        w=u.targets(d,leg,score.shift(1) if spec["method"]=="delay" else score,
                    spec["freq"],spec["q"],spec["method"],groups,spec["offset"])
        raw=c.book(w,spec["side"])
        if leg=="ibes":
            missing=live[~live.isin(list(raw))]
            if len(missing) or (train and not any(len(w.get(t,())) for t in live)):
                gap=dict(spec=spec["spec"],unobserved=[str(t) for t in missing],
                         reason="no initial holdings or no eligible training portfolio",through="2009-12" if train else "2025-11")
                (OUT/"coverage_gap.json").write_text(json.dumps(gap),encoding="utf8")
                raise ValueError("IBES 历史不可估计：见 coverage_gap.json；不后移窗口或补零")
        key=spec["spec"]
        if not train and (key==REF[leg] or (leg=="wq40Q" and key=="original")):
            check(leg+"_"+key+"_native",verify_book(c,w,raw,leg=="core"),len(raw))
        unit=overlay(c,raw,leg=="core",w,spec["side"],spec["rule"])
        require(live.isin(list(unit)).all(),leg+"/"+key+" 持有月缺失")
        return unit
    if not train:
        legs=ab.table("leg_returns")
        legs=legs.loc[legs.inner_window==36,list(M.LEGS)]
        fixed=ab.allocation(legs)
        require(fixed.index.equals(dst) and len(legs)==191,"冻结预算")
        prior=ab.table("outer_weights")
        prior=prior.loc[prior.spec_id.eq("inner36_outer36_reest6")].loc[dst]
        check("H8_weight",ab.align(fixed,prior[list(M.LEGS)],"原外层预算"),len(dst))
        # IPCA 直接复用归档，其他四腿用可见信号逐一重建。
        k="common_ipca"
        month=ab.table("book_months")
        vec=pd.read_parquet(ab.WIN/"window_layer_book_vectors.parquet",filters=[("book_id","==",k)])
        require(vec.instrument_id.str.fullmatch("int:[0-9]+").all(),"IPCA 标识")
        vec["id"]=vec.instrument_id.str.slice(4).astype("int64")
        vg=vec.groupby("formation_date")
        unit={}
        for t,m in month.loc[month.book_id.eq(k)].loc[dst].iterrows():
            row=vg.get_group(t).set_index("id",verify_integrity=True)
            require(len(row)==m.n_instruments,"IPCA 截断")
            unit[t]=ab.Month(m.gross,row.target,row.end_value,m.internal_cost,
                             m.internal_turnover,m.overnight_carry,m.execution_clock)
        references["ipca"]=SimpleNamespace(unit=unit,panel=Panel(dst,c.cols,unit),net=legs.ipca)
        del vec,vg
        for leg,key in REF.items():
            if leg=="joint":
                continue
            log("重建原版",leg)
            it=signals(d,data,leg)
            k,desc,can,score=next(it)
            require(k==key,"基准顺序 "+leg)
            unit=stock(leg,next(templates(leg,k,desc,can,False)),score)
            references[leg]=packet(unit)
            if leg!="ibes":
                check(leg+"_monthly",ab.align(references[leg].net,legs[leg],leg+"自然月"),len(legs))
            else:
                counts=pd.read_csv(M.OUT/"h7_target_counts.csv",parse_dates=["formation_date"])
                counts=counts.loc[counts.signal.eq("ibes6")].set_index("formation_date")
                # 按 H8 的月末决策名单（执行前）核验，包括空信号。
                targets=u.targets(d,leg,score,1,20,"equal",{})
                require(len(counts)==190 and counts.index.equals(d.rebal[120:-2]),"H8完整月份")
                check("IBES_counts",ab.align([[(targets[t]>0).sum(),(targets[t]<0).sum()] for t in counts.index],
                           counts[["n_long","n_short"]],"H8目标人数"),len(counts))
            del it,score
        corrected=None
    def combined(leg,key,changes,scales):
        books={**references,**changes}
        history=legs.copy()
        for name,obj in books.items():
            history["small" if name=="ibes" else name]=obj.net
        require(np.isfinite(history.values).all(),key+" 重配历史")
        control={**references,"wq40Q":corrected,**changes}
        # clean 中不允许 legacy 再覆盖修正版；该行仅作为同一修正版基准。
        if leg=="wq40Q" and key in ("legacy","half","cash"):
            control["wq40Q"]=corrected
        for mode,group,budget in (("fixed",books,fixed),("stress",books,fixed),
                     ("clean",control,clean),("adaptive",books,ab.allocation(history))):
            weights=budget.mul(pd.Series(scales,index=LEGS),axis=1)
            risk=dict(spec=[key],lev=np.ones((1,len(dst))))
            frame=batch(dst,[group[k].panel for k in LEGS],weights.to_numpy()[None],
                        risk,tier[-130:],rf,market,cfg,mode).assign(leg=leg)
            saved.append(frame)
            if mode=="fixed" and leg=="core" and key=="mih":
                checks.extend(ab.baseline(frame.assign(spec=ab.BASE)))
            if (mode=="fixed" and (leg,key) in (("core","mih"),("wq40Q","original"),("joint","locked"))) or (
                    mode=="clean" and (leg,key)==("core","mih")):
                ref=SimpleNamespace(books={k:group[k].unit for k in LEGS[1:]})
                checks.append(ab.compare_exact(d,ref,group["core"].unit,key,risk["lev"][0],weights,frame,rf,cfg,mode))

    # 先得到修正后的 WQ 基准，以便后三类实验用同一个参照。
    for leg in ("wq40Q","core","ibes","neissQ"):
        log("训练" if train else "完整复算",leg)
        anchor=None
        queue=[]
        for k,txt,allowed,score in signals(d,data,leg):
            require(score.index.equals(d.rebal) and score.columns.equals(c.cols),k+" 信号轴")
            if train and not allowed:
                continue
            if not train and k=="legacy":
                queue.append((k,txt,allowed,score))
                continue
            todo=[(k,txt,allowed,score)]
            if not train and leg=="wq40Q" and k=="pit":
                todo+=queue
                queue=[]
            for key,desc,can,s in todo:
                if not train and key==u.KEYS[leg]:
                    anchor=s
                for p in templates(leg,key,desc,can,train):
                    meta.append(p)
                    spec=p["spec"]
                    if not train and spec==REF[leg]:
                        unit=references[leg].unit
                    elif spec in ("half","cash"):
                        unit=references[leg].unit
                    else:
                        unit=stock(leg,p,s)
                    if spec not in ("half","cash"):
                        single(leg,spec,Panel(live,c.cols,unit))
                    if train:
                        continue
                    obj=references[leg] if spec in ("half","cash") else packet(unit)
                    if spec==u.KEYS[leg]:
                        base=obj
                        if leg=="wq40Q":
                            corrected=obj
                            clean=ab.allocation(legs.assign(wq40Q=corrected.net))
                    if spec==chosen[leg]:
                        selected[leg]=obj
                    if leg=="core" and spec=="ih":
                        v2=obj
                    if spec==key:
                        attributes.extend(profile(s,anchor,unit,base.unit,leg,spec,dst,d))
                        if leg=="wq40Q" and key in (*u.BRIDGE,"legacy","original_full","pit_full"):
                            decays.extend(decay(c,s,key,dst))
                    scales=np.ones(5)
                    scales[LEGS.index(leg)]=p["mult"]
                    combined(leg,spec,{leg:obj},scales)
        require(not queue,"缺失修正对照")
    if not train:
        for i in range(16):
            scales=[float((i>>j)&1) for j in range(4)]+[1.]
            key="all"+str(i)
            meta.append(dict(leg="joint",spec=key,description="保留"+"、".join(
                u.LABELS[LEGS[j]] for j in range(4) if scales[j])+"及风险腿",selectable=False))
            combined("joint",key,{},scales)
        others={k:v for k,v in selected.items() if k!="core"}
        for key,desc,changes in (("locked","四腿同时换训练优胜者",selected),
            ("three","只换后三条训练优胜者",others),("dual","双信号核心加后三条优胜者",{**others,"core":v2})):
            meta.append(dict(leg="joint",spec=key,description=desc,selectable=False))
            combined("joint",key,changes,np.ones(5))
        pd.DataFrame(checks).to_csv(OUT/"checks.csv",index=False)
        pd.DataFrame(attributes).to_csv(OUT/"profile.csv",index=False)
        pd.DataFrame(decays).to_csv(OUT/"decay.csv",index=False)
    return pd.concat(saved,ignore_index=True),pd.DataFrame(meta)


def profile(score,anchor,unit,base,leg,key,dates,d):
    for t in dates:
        a=unit[t].target.drop("index_future",errors="ignore")
        b=base[t].target.drop("index_future",errors="ignore")
        s=score.loc[t].where(d.univ.loc[t])
        ref=anchor.loc[t].where(d.univ.loc[t])
        item=dict(leg=leg,spec=key,formation_date=t,n=int(s.count()),rank_corr=s.corr(ref,method="spearman"),
                  largest=a.abs().max() if len(a) else 0.)
        for sign,name in ((1,"long"),(-1,"short")):
            x=a.index[a*sign>0]
            y=b.index[b*sign>0]
            item[name]=len(x)
            item[name+"_retained"]=len(x.intersection(y))/len(y) if len(y) else np.nan
        yield item


def coverage(d,panel,through):
    raw=panel.breadth.loc[:through]
    pool=d.univ.loc[raw.index] & d.mcap.loc[raw.index].gt(0)
    count=raw.where(pool).count(axis=1)
    # 12月广度是本批最慢的训练信号，先覆盖首次形成日前11个月。
    relevant=count.loc["2004-01":through]
    if through=="2009-11":
        count.to_csv(OUT/"ibes_coverage.csv",header=["n_breadth"])
    else:
        count.to_csv(OUT/"ibes_coverage_full.csv",header=["n_breadth"])
    bad=relevant[relevant<100]
    if len(bad):
        (OUT/"coverage_gap.json").write_text(json.dumps(dict(through=through,
            insufficient={str(t):int(n) for t,n in bad.items()})),encoding="utf8")
        raise ValueError("快照不足100只，见coverage_gap.json，不补零")


def run_all():
    require(not OUT.exists(),"输出目录已存在")
    hashes=ab.artifacts()
    challenger.specs()
    for x in [*HERE.glob("*.py"),*HERE.glob("*.md"),HERE.parent/"core_hedge_20261214/balance.py",
              ab.ROOT/balance.SIC,ab.ROOT/"alpha_ops.py",ab.ROOT/"research_ibes_fiveleg_ablation.py",
              ab.ROOT/"characteristics_alpha3.py",ab.ROOT/"characteristics_alpha4.py"]:
        hashes[x.relative_to(ab.ROOT).as_posix()]=digest(x)
    OUT.mkdir()
    log("单进程读取公共面板")
    d0=ab.ecm.prepare(None,None,top_univ=3000)
    cols=d0.close.columns[d0.univ.any(axis=0)]
    d=ab.ecm.FactorData(d0.close[cols],d0.ret[cols],d0.mcap[cols],d0.dollarvol[cols],
                        d0.ff,d0.rebal,d0.univ[cols])
    del d0
    gc.collect()
    require(d.close.shape==(6539,10663),"原股票池")
    log("加载价量和拆股调整股数")
    data=SimpleNamespace(wq=flow.load(d),adj=u.shares(d))
    log("流式读取 IBES，不读取未来标签")
    try:
        data.ibes=revision.load(d)
    except (OSError,ValueError) as exc:
        (OUT/"coverage_gap.json").write_text(json.dumps(dict(reason=str(exc))),encoding="utf8")
        raise
    coverage(d,data.ibes,"2009-11")
    train,reg=stage(ab.restrict(d,"2000-01-01","2009-12-31"),data)
    picks,grid=choose(train)
    for name,obj in (("training",train),("selection",grid),("candidates",reg)):
        obj.to_csv(OUT/(name+".csv"),index=False)
    lock=dict(through="2009-12",chosen=picks,sources=hashes,
              files={p.name:digest(p) for p in OUT.glob("*.csv")})
    frozen=OUT/"lock.json"
    frozen.write_text(json.dumps(lock,indent=2),encoding="utf8")
    seal=digest(frozen)
    log("训练锁",seal,picks)
    coverage(d,data.ibes,"2025-10")
    full,reg=stage(d,data,picks)
    del d,data
    gc.collect()
    require(not reg.duplicated(["leg","spec"]).any(),"编号冲突")
    reg.to_csv(OUT/"registry.csv",index=False)
    keys=["leg","spec","month"]
    a=train.set_index(keys).sort_index()
    b=full[full["mode"].eq("solo")].set_index(keys).loc[a.index]
    fields=["v0","ls_net","turnover","borrow_fee","rf","long_notional","short_notional","futures_notional"]
    gap=ab.align(a[fields],b[fields],"截断训练与完整复算")
    require(digest(frozen)==seal,"锁漂移")
    full=full.sort_values(["leg","mode","spec","month"])
    full.to_csv(OUT/"monthly.csv",index=False)
    log("保存完成",len(full),"月，训练重放差",gap)
    selection_audit(OUT)
    analyze(full,OUT,REF)
    result=dict(lock_sha256=seal,max_gap=gap,outputs={p.name:digest(p) for p in OUT.glob("*.csv")})
    (OUT/"manifest.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    log("等待独立复核")


if __name__=="__main__":
    from synthetic import check
    check(sys.modules[__name__])
    if "--test" not in sys.argv:
        run_all()


