"""仅加速无月中交易的次收盘持有账。完整 PB、跨腿净额、风险和外层复用原研究。"""
import numpy as np
import pandas as pd
import run as ab
from design import require
from holdings_ledger import Month, scaled_core


class Calendar:
    def __init__(self,d):
        self.d=d
        self.cols=d.close.columns
        self.idx=d.close.index.get_indexer(d.rebal)
        self.dates=d.rebal[:-1]
        self.mkt,self.carry=ab.ecm._delayed_market(d,d.rebal)
        self.valid=(d.close.iloc[self.idx[:-1]+1].to_numpy()>0)
        self.valid &= np.isfinite(d.close.iloc[self.idx[:-1]+1].to_numpy())
        self.gain,self.bound,self.drift,self.path=[],[],[],[]
        for a,b in zip(self.idx,self.idx[1:]):
            # 同 holdings_ledger.target_book，next_close 时开收盘桥恒为 1。
            # 模仿 float32 总收益运算的舍入，持仓与美元损益用 float64。
            t=d.ret.iloc[a+2:b+2].fillna(0.).to_numpy()
            tr=(1.+t)-1.
            before=np.vstack([np.ones((1,len(self.cols))),np.cumprod(1.+tr,axis=0,dtype=float)])
            pnl=before[:-1]*tr
            self.path.append(np.ascontiguousarray(np.cumsum(pnl,axis=0).T))
            self.gain.append(pnl.sum(0))
            self.bound.append(pnl[-1] if b+1<len(d.close) else np.zeros(len(self.cols)))
            self.drift.append(before[-1])

    def book(self,targets,side="both"):
        prev=pd.Series(dtype=float)
        result={}
        active=False
        for j,t in enumerate(self.dates):
            if t in targets:
                w=targets[t]
                if side!="both":
                    w=w[w>0] if side=="long" else w[w<0]
                loc=self.cols.get_indexer(w.index)
                require((loc>=0).all(),"未知证券")
                w=w.where(self.valid[j][loc],0.)
                fee=.001*w.subtract(prev,fill_value=0.).abs().sum()
                active=active or len(w)>0
            else:
                w=prev
                loc=self.cols.get_indexer(w.index)
                fee=0.
            if not active:
                continue
            gross=w.to_numpy() @ self.gain[j][loc]
            boundary=w.to_numpy() @ self.bound[j][loc]
            end=w*self.drift[j][loc]
            require((1.+w.to_numpy() @ self.path[j][loc]>fee).all() and 1+gross>fee,f"腿破产 {t}")
            result[t]=Month(gross,w,end,0.,0.,boundary,"next_close")
            prev=end/(1.+gross-fee)
        return result


def natural(book,cost):
    out={}
    prev=pd.Series(dtype=float)
    boundary=0.
    for t,m in book.items():
        volume=m.target.subtract(prev,fill_value=0.).abs().sum()
        now=boundary+(m.gross-m.overnight_carry)-cost*volume
        require(1+now>0,"自然月破产")
        prev=m.end_value/(1+now)
        boundary=m.overnight_carry/(1+now)
        out[t]=now
    return pd.Series(out,dtype=float)


def proxy(c,targets,side):
    """等价于 fiveleg_variant_utils.daily_returns_from_targets，执行后固定股数漂移。"""
    r=c.d.ret
    series=np.full(len(r),np.nan)
    dates=list(targets)
    for t,following in zip(dates,dates[1:]+[None]):
        w=targets[t]
        if side!="both":
            w=w[w>0] if side=="long" else w[w<0]
        if not len(w):
            continue
        start=r.index.get_loc(t)+2
        stop=r.index.get_loc(following)+2 if following is not None else len(r)
        values=r.iloc[start:stop,r.columns.get_indexer(w.index)].fillna(0.).to_numpy()
        mult=np.cumprod(1.+values,axis=0,dtype=float)
        if len(values):
            pnl=(values*np.vstack([np.ones(len(w)),mult[:-1]])) @ w.to_numpy()
            nav=1.+np.cumsum(pnl)
            require((nav>0).all(),"日波动代理破产")
            series[start:stop]=pnl/np.r_[1.,nav[:-1]]
    return pd.Series(series,index=r.index).dropna()


def overlay(c,book,core,targets,side,rule):
    if not core and rule=="plain":
        return book
    gross=natural(book,0.)
    b=ab.ecm.hedge_series(gross,c.d,36)[1]
    if core:
        sig=ab.ecm.realized_vol(proxy(c,targets,side),gross.index,126)
        lev=(.12/sig).clip(upper=1.5).where(sig.notna(),1.)
    else:
        b=b.fillna(0.) if rule in ("hedge","both") else b*0.
        b=b.fillna(0.)
        sig=gross.rolling(36).std().shift(1)*np.sqrt(12.)
        target=.08 if rule.startswith("vol8_") else .12
        cap=1. if rule.endswith("_1") else 1.5
        lev=(target/sig).clip(upper=cap).where(sig>0,1.)
        if rule=="hedge":
            lev[:]=1.
    return scaled_core(book,lev,b,c.mkt,c.carry)


def verify_book(c,w,result,core=False):
    expected=ab.ecm._target_sleeve(c.d,w,pd.DatetimeIndex(w),c.d.close,"next_close")
    if core:
        day=ab.ecm.daily_returns_from_targets(w,c.d.ret,pd.DatetimeIndex(w),execution_lag=1)
        est=proxy(c,w,"both")
        require(day.index.equals(est.index),"日代理日期")
        ab.align(est,day,"日风险代理")
    require(list(expected)==list(result),"持有月份")
    err=0.
    for t,x in expected.items():
        y=result[t]
        for a,b in ((x.target,y.target),(x.end_value,y.end_value)):
            require(a.index.equals(b.index),"证券标识或顺序")
            if len(a):
                err=max(err,abs(a.to_numpy()-b.to_numpy()).max())
        err=max(err,abs(x.gross-y.gross),abs(x.overnight_carry-y.overnight_carry))
    require(err<1e-10,f"次收盘账本偏差 {err}")
    return err


