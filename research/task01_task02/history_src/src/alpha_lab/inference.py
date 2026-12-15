"""公共统计：固定样本的时间序列 OLS 与 Bartlett Newey-West 推断。"""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class AlphaResult:
    """截距与标准误均为单期小数收益，统计量使用未年化单位。"""
    alpha: float
    standard_error: float
    t_stat: float | None
    exposures: tuple
    rows: int
    lags: int

def fixed_alpha(excess,factors,*,lags):
    """excess 为 n 向量；factors 为 n×k。固定月对齐由调用者校验，不补缺。"""
    import numpy as np
    y=np.asarray(excess,dtype=float)
    x=np.asarray(factors,dtype=float)
    if y.ndim!=1 or x.ndim!=2 or y.shape[0]!=x.shape[0] or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("样本轴、类型或非有限值")
    n,k=x.shape
    if not isinstance(lags,int) or lags<0 or lags>=n or n<=k+1:
        raise ValueError("有效行数或HAC滞后无效")
    design=np.column_stack((np.ones(n),x))
    beta,_,rank,_=np.linalg.lstsq(design,y,rcond=None)
    if rank!=k+1:
        raise ValueError("公共因子列不满秩")
    resid=y-design@beta
    score=design*resid[:,None]
    meat=score.T@score
    for lag in range(1,lags+1):
        gamma=score[lag:].T@score[:-lag]
        meat+=(1-lag/(lags+1))*(gamma+gamma.T)
    # R from QR avoids forming the Gram matrix before inversion.
    _,tri=np.linalg.qr(design)
    triangle_inverse=np.linalg.solve(tri,np.eye(tri.shape[0]))
    bread=triangle_inverse@triangle_inverse.T
    var=float((bread@meat@bread)[0,0])
    if not isfinite(var) or var < -1e-14:
        raise ValueError("截距方差异常")
    se=max(0.0,var)**0.5
    return AlphaResult(float(beta[0]),se,float(beta[0]/se) if se>1e-14 else None,tuple(map(float,beta[1:])),n,lags)

def align_frozen(portfolio,factors,fields):
    """输入都是按月唯一键的映射。要求等窗，RF 必须由上游显式处理。"""
    if portfolio.keys()!=factors.keys():
        raise ValueError("组合与定价因子的月份不一致")
    months=sorted(portfolio)
    return [portfolio[m] for m in months],[[factors[m][f] for f in fields] for m in months]
