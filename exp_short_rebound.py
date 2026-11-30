"""题6 空头反弹风险（任务书 Section 五·6，彩票空头过滤机制）。

H：相同输家动量排名下，对市场急涨敏感的股票空头在反弹月吐回收益。
仅用建仓前日收益估空头候选上涨日敏感度（upside beta），稀疏向常规beta收缩。
最小实验：底动量档内按 upside beta 分组，比低/高敏感度空头的后续收益；
反弹月（mktrf>阈值）vs 正常月归因；检验改善是否只靠2009一次事件。
用法：py exp_short_rebound.py
"""
from __future__ import annotations
import gc
from pathlib import Path
import numpy as np
import pandas as pd

from factors import FactorData, prepare, raw_momentum
from factor_eval import forward_returns
from portfolio_multifactor import zscore_frame

R = Path(__file__).resolve().parent / "results"


def ic_t(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 3 and x.std() > 0 else float("nan")


def market_holding_return(market, left, right):
    window = market.loc[(market.index > left) & (market.index <= right)]
    if window.empty or window.isna().any():
        return np.nan
    return float((1 + window).prod() - 1)


def main():
    print("[1/3] 数据 + upside beta ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    fwd = forward_returns(d)
    mk = d.ff["mktrf"].reindex(d.ret.index)
    ret = d.ret
    mom = zscore_frame(raw_momentum(d), d.univ)
    rpos = [d.ret.index.get_loc(t) for t in d.rebal]
    # upside beta： trailing 252日，市场上涨日回归斜率；稀疏向全beta收缩
    rv = ret.values; mkv = mk.values
    upbeta = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    fullbeta = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for k in range(len(d.rebal)):
        i = rpos[k]; a, b = i - 252, i
        if a < 0:
            continue
        raw_seg = rv[a:b]; mseg = mkv[a:b]
        cnt = np.isfinite(raw_seg).sum(0)
        seg = np.nan_to_num(raw_seg)   # 缺失日填0（稀疏，偏差小）
        X = np.column_stack([np.ones(len(mseg)), mseg])
        fb = np.linalg.lstsq(X, seg, rcond=None)[0][1]   # 全beta（N维）
        up = mseg > 0
        Xu = X[up]
        ub = np.linalg.lstsq(Xu, seg[up], rcond=None)[0][1]
        nup = int(up.sum()); w = nup / (nup + 60)
        ub_shrink = w * ub + (1 - w) * fb
        fb[cnt < 120] = np.nan; ub_shrink[cnt < 120] = np.nan
        fullbeta.iloc[k] = fb; upbeta.iloc[k] = ub_shrink
    upbeta = upbeta.where(d.univ); fullbeta = fullbeta.where(d.univ)

    print("[2/3] 底动量档内 upside beta 分组 ...", flush=True)
    # 每月取底动量 quintile（空头候选），按 upside beta 中位分低/高，比下一月收益
    lo_ret, hi_ret, spread, spread_dates = [], [], [], []
    rebound_spread, normal_spread = [], []
    for k, t in enumerate(d.rebal[:-1]):
        m = mom.loc[t]; ub = upbeta.loc[t]; ff = fwd.loc[t]
        ok = m.notna() & ub.notna()
        if ok.sum() < 100:
            continue
        df = pd.DataFrame({"m": m[ok], "ub": ub[ok], "f": ff[ok]})
        bottom = df[df["m"] <= df["m"].quantile(0.2)]
        if len(bottom) < 20:
            continue
        med = bottom["ub"].median()
        lo = bottom.loc[bottom["ub"] <= med, "f"].mean()   # 低上涨敏感空头
        hi = bottom.loc[bottom["ub"] > med, "f"].mean()    # 高上涨敏感空头
        if not (np.isfinite(lo) and np.isfinite(hi)):
            continue
        lo_ret.append(lo); hi_ret.append(hi); spread.append(lo - hi); spread_dates.append(t)
        mk_t = market_holding_return(mk, t, d.rebal[k + 1])
        if not np.isfinite(mk_t):
            continue
        if mk_t > 0.02:
            rebound_spread.append(lo - hi)
        else:
            normal_spread.append(lo - hi)
    spread = pd.Series(spread, index=pd.DatetimeIndex(spread_dates))
    # 空头腿收益 = −股票收益；低ub空头组合收益 = −lo，高ub = −hi；低ub−高ub空头收益差 = −(lo−hi) = hi−lo
    short_diff = -spread   # 低上涨敏感空头 相对 高上涨敏感空头 的超额（做空视角）
    print(f"底动量档 低ub vs 高ub 股票收益差(lo-hi)均值 {spread.mean():.5f}/月, t={ic_t(spread):.2f}", flush=True)
    print(f"空头视角 低ub空头−高ub空头 超额 {short_diff.mean():.5f}/月, t={ic_t(short_diff):.2f}", flush=True)
    print(f"反弹月(mk>2%) spread均值 {np.mean(rebound_spread):.5f}（n={len(rebound_spread)}）", flush=True)
    print(f"正常月 spread均值 {np.mean(normal_spread):.5f}（n={len(normal_spread)}）", flush=True)
    # 剔除2009
    sp_no09 = spread.loc[~((spread.index.year == 2009))]
    print(f"剔除2009后 spread t={ic_t(sp_no09):.2f}（检验是否只靠2009）", flush=True)

    print("[3/3] 汇总 ...", flush=True)
    out = dict(底档lo_hi股票差=float(spread.mean()), 差t=ic_t(spread),
               空头低ub超额=float(short_diff.mean()), 空头超额t=ic_t(short_diff),
               反弹月spread=float(np.mean(rebound_spread)), 正常月spread=float(np.mean(normal_spread)),
               剔2009_t=ic_t(sp_no09))
    pd.Series(out).to_csv(R / "exp_short_rebound.csv")
    print(pd.Series(out).round(5).to_string(), flush=True)
    print("已存 results/exp_short_rebound.csv", flush=True)


if __name__ == "__main__":
    main()
