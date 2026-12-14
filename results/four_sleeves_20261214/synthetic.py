"""运行前合成与负向测试。"""
from types import SimpleNamespace
import numpy as np
import pandas as pd


def check(s):
    s.flow.selftest()
    s.revision.selftest()
    days=pd.bdate_range("2004-01-01","2004-10-29")
    me=pd.DatetimeIndex(days.to_series().groupby(days.to_period("M")).max())
    gen=np.random.default_rng(783)
    for dtype in ("float32","float64"):
        close=pd.DataFrame(gen.uniform(5,100,(len(days),12)).astype(dtype),index=days)
        ret=pd.DataFrame(gen.normal(.0002,.02,close.shape).astype(dtype),index=days)
        close.iat[days.get_loc(me[2])+1,3]=np.nan
        i=days.get_loc(me[2])
        ret.iloc[i+2:i+8,1]=np.nan
        ret.iloc[i+9,8]=-1.
        d=SimpleNamespace(close=close,ret=ret,rebal=me,ff=pd.DataFrame({"mktrf":.0001},index=days))
        c=s.Calendar(d)
        for step in (1,3):
            w={t:pd.Series([.5,.5,-.5,-.5],index=[1,3,7,8]) for t in me[2:-1:step]}
            book=c.book(w)
            s.verify_book(c,w,book,True)
            np.testing.assert_allclose(s.natural(book,.001),s.ab.ecm._natural_book_series(book).net,atol=1e-12,rtol=0)
            assert book[me[2]].target[3]==0
            assert book[me[2]].end_value[8]==0
            assert set(s.u.inventory(d,me[2],me[3],w[me[2]]).index)=={1,7}
        ret.iloc[i+2,7]=4.
        ret.iloc[i+3,7]=-.85
        try:
            s.Calendar(d).book(w)
        except ValueError as err:
            assert "腿破产" in str(err)
        else:
            raise AssertionError("月内破产反例")
    hist=[]
    for leg,names in s.CHOICE.items():
        for name in names.split():
            hist.append(pd.DataFrame(dict(leg=leg,spec=name,mode="solo",
                v0=np.linspace(-.1,.1,60),rf=.001,month=s.TRAIN)))
    train=pd.concat(hist,ignore_index=True)
    assert s.choose(train)[0]==s.u.KEYS
    train.loc[12,"month"]="2015-02"
    try:
        s.choose(train)
    except ValueError:
        pass
    else:
        raise AssertionError("训练日期防线")
    s.log("合成测试通过：WQ40、IBES、跨月持仓与漂移、训练边界")
