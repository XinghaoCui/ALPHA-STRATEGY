"""batch-9 日频调仓回测引擎（负责人 2026-11-18 指令：日频调仓 + 近10/15年 + 复用/新搜因子
含 IPCA/AP-tree 对比 + 与月频策略对比；**先写代码→多子智能体审查→通过后才跑**）。

设计（两层对比）：
  D1 日频快信号（每日打分、持仓1天）：rev1d / rev5d / on1d(小盘带) / intra1d / wq40d(符号学习)
  D2 日频慢信号（每日打分但信号慢变）：mom12-1 / high52w / lowvol126
  D3 实施频率对照：月频核心信号·日频drift回锚（月内目标权重每日回锚，只付drift成本）
     + 同构月频基线（同一核心信号·月频调仓·月内每日等权再平衡·无overlay无腿，
       审计 P1-L 补齐可比性；R2-N4-D：build_ls 毛收益=月内每日等权再平衡复利，
       并非"买入持有"，旧标签不实）
  基准：月频 SOTA O1/O2（同窗切片）+ IPCA K*切线 / AP-tree SDF（其原生近年OOS窗 2022+/2023+，
        日频结果同窗切片对齐；AP-tree 净=毛−2c·0.60 假设换手，R2-N8-B1 统一双腿口径）

口径（与月频可比）：
  * 每日 t 收盘用 ≤t 数据打分 → 持仓 t→t+1；gross[t+1]=mean(多腿ret[t+1])−mean(空腿ret[t+1])
  * 十分位等权多空（top3000 当月掩码 ffill 到日；小盘带 band1000-3000 月频 ffill）
  * 单边换手 to_t = 0.5·(Σ|ΔwL|+Σ|ΔwS|)（统一口径 to=Σ|Δw|/2，双腿和；
    R2-D-1：旧 docstring 0.25 为笔误，代码一直是 0.5/腿；等权下与月频 name-based 口径数学等价）；首日0
  * net[t+1] = gross[t+1] − 2·c·to_t（c=10bp 默认；另报15bp）
  * overlay 变体：w_t=min(0.12/σ̂_t,1.5)，σ̂=std(过去126日gross LS)·√252（≤t）；
    β̂_t=rolling126日 OLS(gross LS, mktrf) shift(1)；
    netH[t+1] = w_t·(gross[t+1]−β̂_t·mk[t+1]) − 2c·(w_t·to_t + |w_t−w_{t−1}| + |Δ(w·β)|/2)
  * 日净收益按日历月复利聚合→月序列→perf(√12) 与月频基准同口径；另报日频Sharpe(√252)
  * 窗口：2011+（近15年）/2016+（近10年）/2022+/2023+（IPCA/AP-tree OOS对齐窗）
  * wq40d 符号学习：日频IC全历史计算，训练窗<2010均值定符号（事前规则，2试验），评估窗应用

无前视清单：信号窗口止于t；universe/band 用≤t的最近月掩码；overlay shift(1)；
ret 含退市(tot_ret)；NaN信号剔除；成本用≤t的to_t作用于t+1。
结果 -> results/daily_rebalance_*。用法：PYTHONIOENCODING=utf-8 py daily_rebalance.py
"""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from data_loader import load_crsp
from factors import FactorData, prepare
from momentum_targetvol import perf
from overnight_smallcap_leg import rank_band
from labels_zh import zh

R = Path(__file__).resolve().parent / "results"
C10, C15 = 0.0010, 0.0015
NQ = 10
WINDOWS = {"2011+": "2011-01-01", "2016+": "2016-01-01",
           "2022+": "2022-01-01", "2023+": "2023-01-01"}
# R2-N8-B1 修复：统一成本口径 to=Σ|Δw|/2（双腿和）。旧值 0.30 是 batch-6 单腿替换
# 比例语义（τL≈τS≈0.30），双腿 to≈0.60；净=毛−2c·to 不变 → 旧版少扣一半成本，
# 偏袒 AP-tree 基线。0.60 为假设值（标注为假设，非实测）。
APT_TO = 0.60


def daily_mask(monthly: pd.DataFrame, daily_idx: pd.DatetimeIndex) -> pd.DataFrame:
    """月频掩码 ffill 到日：日 t 用 ≤t 的最近调仓月掩码（无前视）。
    reindex 后 dtype 为 object（含 NaN），须显式转 bool 才能布尔索引。"""
    m = monthly.reindex(daily_idx, method="ffill")
    return m.fillna(False).astype(bool)


def decile_weights(sig_row: np.ndarray, mask_row: np.ndarray):
    """返回 (long_idx, long_w, short_idx, short_w)；等权十分位。
    分组与月频 build_ls 逐字同口径：pd.qcut(rank(method='first'), 10)。"""
    idx = np.where(mask_row & np.isfinite(sig_row))[0]
    if len(idx) < NQ * 5:
        return None
    sv = pd.Series(sig_row[idx], index=idx)
    q = pd.qcut(sv.rank(method="first"), NQ, labels=False).values
    li, si = idx[q == NQ - 1], idx[q == 0]
    return li, np.full(len(li), 1.0 / len(li)), si, np.full(len(si), 1.0 / len(si))


def leg_turnover(prev, cur):
    """单边换手贡献 = 0.5·Σ|Δw|（等权下=名替换比例，与月频口径等价）。"""
    if prev is None or cur is None:
        return 0.0
    pi, pw = prev
    ci, cw = cur
    allidx = np.union1d(pi, ci)
    wprev = np.zeros(len(allidx))
    wcur = np.zeros(len(allidx))
    wprev[np.searchsorted(allidx, pi)] = pw
    wcur[np.searchsorted(allidx, ci)] = cw
    return 0.5 * np.abs(wcur - wprev).sum()


def run_daily_signal(d, sig: pd.DataFrame, mask: pd.DataFrame, mk: pd.Series,
                     overlay: bool):
    """逐日十分位多空，持仓1天。返回 dict(gross/net/netH/to/daily_idx)。"""
    rv = d.ret.values
    sv = sig.values
    mv = mask.values
    n = len(d.close.index)
    gross = np.full(n, np.nan)
    to = np.zeros(n)
    prevL = prevS = None
    for t in range(n - 1):
        w = decile_weights(sv[t], mv[t])
        if w is None:
            prevL = prevS = None
            continue
        li, lw, si, sw = w
        rnext = rv[t + 1]
        gl = np.nanmean(rnext[li]) if np.isfinite(rnext[li]).any() else np.nan
        gs = np.nanmean(rnext[si]) if np.isfinite(rnext[si]).any() else np.nan
        gross[t + 1] = gl - gs
        to[t + 1] = leg_turnover(prevL, (li, lw)) + leg_turnover(prevS, (si, sw))
        prevL, prevS = (li, lw), (si, sw)
    idx = d.close.index
    g = pd.Series(gross, index=idx).dropna()
    tos = pd.Series(to, index=idx).reindex(g.index).fillna(0.0)
    net = g - 2 * C10 * tos
    net15 = g - 2 * C15 * tos
    out = dict(gross=g, net=net, net15=net15, to=tos)
    if overlay:
        sd = g.rolling(126, min_periods=60).std().shift(1) * np.sqrt(252)
        w = (0.12 / sd).clip(upper=1.5).where(sd.notna(), 1.0)
        mka = mk.reindex(g.index)
        beta = g.rolling(126, min_periods=60).cov(mka).shift(1) / \
            mka.rolling(126, min_periods=60).var().shift(1)
        wh = w.reindex(g.index).fillna(1.0)
        bh = beta.reindex(g.index).fillna(0.0)
        # 统一成本口径：成分 w·to + 杠杆两腿 |Δw| + 期货对冲单腿 |Δ(w·β)|/2
        # （审计 P1-L：旧版漏对冲腿交易，与月频 core_net 口径不一致）
        lev_to = wh * tos.reindex(g.index).fillna(0.0) + wh.diff().abs().fillna(0.0) \
            + 0.5 * (wh * bh).diff().abs().fillna(0.0)
        out["netH"] = wh * (g - bh * mka) - 2 * C10 * lev_to
        out["w"] = wh
        out["beta"] = bh          # 暴露供自审直接值断言（shift(1) 无前视，审计 P1-K）
    return out


def drift_reanchor(d, comp, rv):
    """D3 月频核心信号·日频 drift 回锚（生产函数，自审 T7 直接调用，审计 P1-K）。

    月内每日回锚到目标权重，只付 drift 回锚交易 + 月边界成分换手成本。
    返回 (drift_net 日, drift_gross 日)。成本口径 to=Σ|Δw|/2（双腿和），净=毛−2c·to。

    已披露近似（R2-D-5/N12，量级≤0.28bp/月，不改变结论方向）：
      * 月边界成本 b_to 按【目标→目标】名集计，忽略月内累积漂移（漂移部分在边界
        被免费回锚）→ 轻微少收；精确版需跨月追踪漂移权重。
      * 停牌名（r=NaN）gross 按有效名归一、漂移保旧权 → 次日回锚对停牌名计交易
        （实际未成交）；top3000 停牌稀少，影响可忽略。
    """
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    drift_net = pd.Series(np.nan, index=d.close.index)
    drift_g = pd.Series(np.nan, index=d.close.index)
    prevL = prevS = None
    for k in range(len(d.rebal) - 1):
        w = decile_weights(comp.iloc[k].values, d.univ.iloc[k].values)
        if w is None:
            prevL = prevS = None
            continue
        li, lw, si, sw = w
        b_to = leg_turnover(prevL, (li, lw)) + leg_turnover(prevS, (si, sw))
        prevL, prevS = (li, lw), (si, sw)
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        wl, ws_ = lw.copy(), sw.copy()
        for j, t in enumerate(range(a, b)):
            r = rv[t]
            vl, vs = np.isfinite(r[li]), np.isfinite(r[si])
            gl = np.sum(lw[vl] * r[li][vl]) / lw[vl].sum() if vl.any() else 0.0
            gs = np.sum(sw[vs] * r[si][vs]) / sw[vs].sum() if vs.any() else 0.0
            dl = 0.5 * np.abs(wl - lw).sum() if j > 0 else 0.0
            ds = 0.5 * np.abs(ws_ - sw).sum() if j > 0 else 0.0
            cost_to = dl + ds + (b_to if j == 0 else 0.0)
            drift_g.iloc[t] = gl - gs
            drift_net.iloc[t] = (gl - gs) - 2 * C10 * cost_to
            wl = lw * (1 + np.where(vl, r[li], 0.0))
            wl = wl / wl.sum() if wl.sum() > 0 else lw.copy()
            ws_ = sw * (1 + np.where(vs, r[si], 0.0))
            ws_ = ws_ / ws_.sum() if ws_.sum() > 0 else sw.copy()
    return drift_net, drift_g


def to_monthly(s: pd.Series) -> pd.Series:
    """日净收益按日历月复利→月序列。披露（R2-D-7）：日 t 净收益对应 t−1 收盘信号
    的持有期，日历月聚合与月频 rebal→rebal 窗口在月边界错开约 1 个交易日（非 1 月）；
    同窗切片对比时边界月含跨月持有段，属口径近似，夏普影响≪0.01。"""
    return (1 + s).groupby(s.index.to_period("M")).prod() - 1


def sharpe_m(s): return perf(to_monthly(s.dropna()))["sharpe"]
def sharpe_d(s):
    x = s.dropna()
    return x.mean() / x.std() * np.sqrt(252) if x.std() else np.nan


def rev5d_signal(rv: np.ndarray) -> np.ndarray:
    """rev5d 原始信号＝过去5日累计乘积比 C[t]/C[t−5]−1（NaN填0计乘积＋有效日计数==5守卫）。
    生产函数（R2-P1-13④：自审 T8 直接调用本函数，不再内联复制＝测不到生产 bug）。
    返回原始值（取负定向由调用方做）。"""
    fin = np.isfinite(rv)
    C = np.cumprod(1 + np.where(fin, rv, 0.0), axis=0)
    cnt5 = pd.DataFrame(fin.astype(float)).rolling(5).sum().values
    out = np.full(rv.shape, np.nan)
    out[5:] = C[5:] / C[:-5] - 1
    out[cnt5 < 5] = np.nan
    return out


def main():
    print("[1/5] 数据 + 日频掩码/带 ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active],
                   d.dollarvol[active], d.ff, d.rebal, d.univ[active])
    px = load_crsp(columns=["permno", "date", "adjopen", "adjhigh", "vol"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    ah = px.pivot(index="date", columns="permno", values="adjhigh").sort_index()
    vol = px.pivot(index="date", columns="permno", values="vol").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    ah = ah.reindex(index=d.close.index, columns=d.close.columns)
    vol = vol.reindex(index=d.close.index, columns=d.close.columns)
    dmask = daily_mask(d.univ, d.close.index)
    band_m = rank_band(d, d.rebal, 1000, 3000, top=3000)
    bmask = daily_mask(band_m, d.close.index)
    mk = d.ff["mktrf"].reindex(d.close.index) if "mktrf" in d.ff else None
    if mk is None:
        from factors import _monthly_factors
        mk = pd.Series(_monthly_factors(d)["mktrf"], index=d.rebal).reindex(
            d.close.index, method="ffill")
    cv, rv = d.close.values, d.ret.values
    ov, hv, vv = op.values, ah.values, vol.values
    n, N = cv.shape
    print(f"    {n} 交易日 × {N} 股", flush=True)

    print("[2/5] 日频信号构造（全部 ≤t）...", flush=True)
    sigs = {}
    sigs["rev1d"] = pd.DataFrame(-rv, index=d.close.index, columns=d.close.columns).astype("float32")
    # rev5d：生产函数（R2-P1-13④：自审 T8 直接绑定）
    cum5v = rev5d_signal(rv)
    sigs["rev5d"] = pd.DataFrame(-cum5v, index=d.close.index, columns=d.close.columns).astype("float32")
    del cum5v; gc.collect()
    with np.errstate(divide="ignore", invalid="ignore"):
        on1 = ov[1:] / cv[:-1] - 1
    on1d = pd.DataFrame(np.nan, index=d.close.index, columns=d.close.columns)
    on1d.iloc[1:] = -on1
    sigs["on1d"] = on1d.astype("float32")
    with np.errstate(divide="ignore", invalid="ignore"):
        intra1 = np.where(ov > 0, cv / ov - 1, np.nan)
    sigs["intra1d"] = pd.DataFrame(intra1, index=d.close.index, columns=d.close.columns).astype("float32")
    # wq40d：逐日截面秩 → 10日滚动相关（负号原公式）
    rh = pd.DataFrame(ah, index=d.close.index).rank(axis=1, pct=True).astype("float32")
    rvol = pd.DataFrame(vv, index=d.close.index, columns=d.close.columns).rank(axis=1, pct=True).astype("float32")
    mh, mv_ = rh.rolling(10).mean(), rvol.rolling(10).mean()
    cov = (rh * rvol).rolling(10).mean() - mh * mv_
    sh, sv_ = rh.rolling(10).std(), rvol.rolling(10).std()
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / (sh * sv_)
    sigs["wq40d_raw"] = (-corr).astype("float32")
    del rh, rvol, mh, mv_, cov, sh, sv_, corr; gc.collect()
    momv = np.full((n, N), np.nan)
    momv[252:] = cv[231:n - 21] / cv[0:n - 252] - 1   # mom[t]=cv[t-21]/cv[t-252]-1
    sigs["mom_d"] = pd.DataFrame(momv, index=d.close.index, columns=d.close.columns).astype("float32")
    hmax = pd.DataFrame(hv, index=d.close.index, columns=d.close.columns).rolling(252, min_periods=120).max()
    with np.errstate(divide="ignore", invalid="ignore"):
        sigs["h52_d"] = (pd.DataFrame(cv, index=d.close.index, columns=d.close.columns) / hmax).astype("float32")
    sigs["lv_d"] = (-pd.DataFrame(rv, index=d.close.index).rolling(126, min_periods=60).std()).astype("float32")
    del on1, on1d, intra1, momv, hmax; gc.collect()

    print("[3/5] wq40d 符号学习（日频IC，训练<2010）...", flush=True)
    # 日频IC：sig[t] vs ret[t+1] 截面spearman（抽样每5日降算力，训练窗均值稳健）
    raw40 = sigs["wq40d_raw"].values
    ics = {}
    for t in range(252, n - 1, 5):
        m = dmask.values[t] & np.isfinite(raw40[t]) & np.isfinite(rv[t + 1])
        if m.sum() < 200:
            continue
        a = pd.Series(raw40[t][m]).rank().values
        b = pd.Series(rv[t + 1][m]).rank().values
        ics[d.close.index[t]] = np.corrcoef(a, b)[0, 1]
    icser = pd.Series(ics)
    train = icser.loc[:"2010-01-01"]
    s40 = int(np.sign(train.mean())) if len(train) >= 60 else -1
    sigs["wq40d"] = sigs["wq40d_raw"] * s40
    print(f"    训练窗 {len(train)} 观测 IC均值 {train.mean():+.4f} → 符号 {s40:+d}", flush=True)

    print("[4/5] 逐信号日频回测 + 月频基准切片 ...", flush=True)
    rows, store = [], {}
    masks = {"rev1d": dmask, "rev5d": dmask, "on1d": bmask, "intra1d": dmask,
             "wq40d": dmask, "mom_d": dmask, "h52_d": dmask, "lv_d": dmask}
    for nm, sg in sigs.items():
        if nm == "wq40d_raw":
            continue
        res = run_daily_signal(d, sg, masks[nm], mk, overlay=True)
        store[nm] = res
        row = dict(信号=nm, 类型="日频调仓", 学到符号=s40 if nm == "wq40d" else np.nan,
                   日均换手=res["to"].mean())
        for wn, ws in WINDOWS.items():
            g = res["net"].loc[ws:]
            row[f"净夏普{wn}"] = sharpe_m(g)
            row[f"日夏普{wn}"] = sharpe_d(g)
            row[f"净夏普{wn}_15bp"] = sharpe_m(res["net15"].loc[ws:])
            row[f"净H夏普{wn}"] = sharpe_m(res["netH"].loc[ws:]) if "netH" in res else np.nan
        rows.append(row)
        print(f"    {nm}: 2011+ {row['净夏普2011+']:.3f} / 2016+ {row['净夏普2016+']:.3f} "
              f"/ 2022+ {row['净夏普2022+']:.3f} (日换手 {res['to'].mean():.3f})", flush=True)
        del res; gc.collect()
    # D3：月频核心信号·日频drift回锚（用月频A4复合的月内目标名，每日回锚只付drift成本）
    fo = pd.read_csv(R / "flagship_opt_series_u3000.csv", index_col=0, parse_dates=True)
    coreA4_m = fo["sig_A4信号逆波动36月"].dropna()
    sleeve_m = fo["sleeve10"].dropna()
    wm_iv = fo["wm_iv"]
    del fo; gc.collect()
    so2 = pd.read_csv(R / "sota_optimize2_series_u3000.csv", index_col=0, parse_dates=True)
    O1m = so2["SOTA基线(A4/24/20)"].dropna()
    O2m = so2["W1 coreB2 ws=0.24 w40=0.2"].dropna()
    del so2; gc.collect()
    for nm, ms in [("月频O1(A4/24/20)", O1m), ("月频O2(B2/24/20)", O2m)]:
        row = dict(信号=nm, 类型="月频基准", 日均换手=np.nan)
        for wn, ws in WINDOWS.items():
            row[f"净夏普{wn}"] = perf(ms.loc[ws:])["sharpe"]
            row[f"日夏普{wn}"] = np.nan
            row[f"净夏普{wn}_15bp"] = np.nan
            row[f"净H夏普{wn}"] = np.nan
        rows.append(row)
    # D3：月频核心信号·日频drift回锚（月内目标权重每日回锚，只付drift+边界成本）
    from portfolio_multifactor import zscore_frame
    from portfolio_multifactor_strategy import build_intra_mom
    from flagship_optimize import dyn_composite
    from factors import raw_momentum
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    comp_m = dyn_composite(zm, zi, wm_iv)
    del zm, zi; gc.collect()
    # 生产函数（审计 P1-K：自审 T7 直接调用同一函数，不再内联复制）
    drift_net, _ = drift_reanchor(d, comp_m, rv)
    row = dict(信号="D3月信号·日drift回锚", 类型="实施频率对照", 日均换手=np.nan)
    for wn, ws in WINDOWS.items():
        row[f"净夏普{wn}"] = sharpe_m(drift_net.loc[ws:])
        row[f"日夏普{wn}"] = sharpe_d(drift_net.loc[ws:])
        row[f"净夏普{wn}_15bp"] = np.nan
        row[f"净H夏普{wn}"] = np.nan
    rows.append(row)
    store["D3月信号·日drift回锚"] = dict(net=drift_net.dropna())
    print(f"    D3 drift回锚: 2011+ {row['净夏普2011+']:.3f} / 2016+ {row['净夏普2016+']:.3f}",
          flush=True)
    # 同构月频基线（审计 P1-L）：同一核心信号·月频调仓·无overlay无腿，
    # 与 D3（日drift回锚）严格同信号同口径，隔离"实施频率"效应。旧版只对比含
    # overlay+腿的 O1/O2，信号/结构不同→不可比。
    # R2-N4-D：build_ls 毛收益=月内【每日等权再平衡】复利（非买入持有），标签如实。
    from momentum_targetvol import build_ls
    _, core_m, core_to = build_ls(d, comp_m)
    core_m_net = core_m - 2 * C10 * core_to.fillna(float(core_to.mean()))
    row = dict(信号="月频核心(无overlay,月内每日等权再平衡)", 类型="实施频率对照", 日均换手=np.nan)
    for wn, ws in WINDOWS.items():
        row[f"净夏普{wn}"] = perf(core_m_net.loc[ws:])["sharpe"]
        row[f"日夏普{wn}"] = np.nan
        row[f"净夏普{wn}_15bp"] = np.nan
        row[f"净H夏普{wn}"] = np.nan
    rows.append(row)
    del comp_m, drift_net, core_m, core_to, core_m_net; gc.collect()
    # IPCA / AP-tree 原生近年OOS（2022+/2023+），同窗对齐；IPCA 取验证集诚实K*
    ips = pd.read_csv(R / "ipca_recent_summary.csv", index_col=0)
    k15 = int(ips.loc["15y", "K星"])
    k10 = int(ips.loc["10y", "K星"])
    ip15 = pd.read_csv(R / "ipca_recent15y_returns_20220101.csv", index_col=0, parse_dates=True)
    ip10 = pd.read_csv(R / "ipca_recent10y_returns_20230101.csv", index_col=0, parse_dates=True)
    apt = pd.read_csv(R / "aptree_series_20220101_s2011.csv", index_col=0, parse_dates=True)
    apt10 = pd.read_csv(R / "aptree_series_20230101_s2016.csv", index_col=0, parse_dates=True)
    ipser = ip15[f"IPCA_K{k15}"].dropna()
    ipser10 = ip10[f"IPCA_K{k10}"].dropna()
    # 审计 P1-B 修复：returns CSV 是【毛】收益；旧版把毛夏普误标"净夏普"。
    # 净 = 毛 − 2·C10·换手（换手取 choice 表该 K 的实际平均月换手，与 choice 净口径一致）。
    ch15 = pd.read_csv(R / "ipca_recent15y_choice_20220101.csv", index_col=0)
    ch10 = pd.read_csv(R / "ipca_recent10y_choice_20230101.csv", index_col=0)
    to15 = float(ch15.loc[f"IPCA_K{k15}", "换手"])
    to10 = float(ch10.loc[f"IPCA_K{k10}", "换手"])
    ipser = ipser - 2 * C10 * to15
    ipser10 = ipser10 - 2 * C10 * to10
    aptser = apt["AP-tree_SDF"].dropna()
    aptser10 = apt10["AP-tree_SDF"].dropna()
    aptnet = aptser - 2 * C10 * APT_TO
    aptnet10 = aptser10 - 2 * C10 * APT_TO
    for nm, ms, ms10 in [("IPCA K*切线(月频OOS,净)", ipser, ipser10),
                         (f"AP-tree SDF(月频OOS,假设to{APT_TO:.2f})", aptnet, aptnet10)]:
        row = dict(信号=nm, 类型="月频模型OOS", 日均换手=np.nan)
        for wn, ws in WINDOWS.items():
            # 审计 P1-B：IPCA/AP-tree 序列自 2022/2023 起，2011+/2016+ 非原生窗→NaN
            # （旧版 .loc[ws:] 不裁剪，把 2022+ 值重复填入 2011+/2016+ 列）。
            if wn in ("2011+", "2016+"):
                row[f"净夏普{wn}"] = np.nan
            else:
                src = ms10 if wn == "2023+" else ms
                seg = src.loc[ws:]
                row[f"净夏普{wn}"] = perf(seg)["sharpe"] if len(seg) >= 12 else np.nan
            row[f"日夏普{wn}"] = np.nan
            row[f"净夏普{wn}_15bp"] = np.nan
            row[f"净H夏普{wn}"] = np.nan
        rows.append(row)
    print("    月频基准/IPCA/AP-tree 切片完成", flush=True)

    print("[5/5] 汇总 + CSV + 图 ...", flush=True)
    stats = pd.DataFrame(rows).set_index("信号")
    print(zh(stats[[c for c in stats.columns if c.startswith("净夏普") or c == "日均换手"]])
          .round(3).to_string(), flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    for nm, color in [("rev1d", "tab:blue"), ("on1d", "tab:green"), ("wq40d", "tab:orange"),
                      ("mom_d", "tab:purple"), ("h52_d", "tab:red")]:
        if nm in store:
            s = to_monthly(store[nm]["net"].loc["2011-01-01":])
            c = (1 + s).cumprod()
            ax[0].plot(c.index.to_timestamp(), c.values, label=f"{nm} 日频", color=color, lw=1)
    for nm, color, ls in [("月频O1(A4/24/20)", "k", "--"), ("月频O2(B2/24/20)", "gray", ":")]:
        s = stats.loc[nm]
        ms = O1m if "O1" in nm else O2m
        c = (1 + ms.loc["2011-01-01":]).cumprod()
        x = c.index.to_timestamp() if hasattr(c.index, "to_timestamp") else c.index
        ax[0].plot(x, c.values, label=nm, color=color, ls=ls, lw=1.4)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=8)
    ax[0].set_title("日频调仓 vs 月频SOTA（净@10bp，2011+，月聚合log）")
    wn = ["2011+", "2016+", "2022+", "2023+"]
    sel = stats.loc[[i for i in stats.index if stats.loc[i, "类型"] == "日频调仓"]]
    x = np.arange(len(wn))
    for nm, color in zip(sel.index[:6], plt.cm.tab10.colors):
        ax[1].plot(x, [sel.loc[nm, f"净夏普{w}"] for w in wn], "o-", label=nm, color=color, lw=1)
    ax[1].axhline(stats.loc["月频O1(A4/24/20)", "净夏普2011+"], color="k", ls="--", lw=1,
                  label="月频O1(2011+)")
    ax[1].set_xticks(x); ax[1].set_xticklabels(wn); ax[1].legend(fontsize=7)
    ax[1].set_title("各窗口净夏普（月聚合口径）")
    fig.tight_layout()
    fig.savefig(R / "daily_rebalance_u3000.png", dpi=110)
    plt.close(fig)
    stats.to_csv(R / "daily_rebalance_stats_u3000.csv")
    meta = pd.Series({"wq40d学到符号": s40, "wq40d训练IC均值": float(train.mean()),
                      "交易日数": n, "APtree假设换手": APT_TO}, name="value")
    meta.to_csv(R / "daily_rebalance_meta_u3000.csv")
    pd.DataFrame({k: v["net"] for k, v in store.items()}).to_csv(
        R / "daily_rebalance_series_u3000.csv", index_label="date")
    print(f"已存 {R}: daily_rebalance_stats/series/meta_u3000.csv + png", flush=True)
    del store, sigs, d, op, ah, vol, dmask, bmask
    gc.collect()


if __name__ == "__main__":
    main()