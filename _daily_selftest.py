"""batch-9 日频引擎数值级自审（替代子智能体审查：credit 限额不可用时的等价验证）。

四维审查（无前视/成本数学/信号忠实/引擎聚合）落地为数值单元测试：
  T1 换手口径等价：等权名替换比例 == 0.5·Σ|Δw|（合成）
  T2 无前视探针：扰动 t0+2 之后的未来收益/价格，net[:t0+2] 逐位不变（合成，含overlay）
  T3 成本时点：net[t+1] == gross[t+1] − 2c·to_t（合成手算对照）
  T4 mom_d 月末对齐：日频 mom 在 rebal 日 == factors.raw_momentum（真实数据）
  T5 h52_d/lv_d 月末对齐：向量化 rolling vs 独立逐月循环参照（真实数据）
  T6 wq40d 秩相关对齐：rolling 公式 vs 逐日 corrcoef(rank) 参照（抽样 rebal，秩等价）
  T7 D3 drift 毛收益对账：drift 策略月毛收益 == build_ls(复合) 月毛收益（成本前，真实数据）
  T8 rev5d 累计乘积比 vs 逐窗 nanprod 参照（合成含NaN）
全部 PASS 才允许跑 daily_rebalance.py。用法：py _daily_selftest.py
"""
from __future__ import annotations

import gc
import sys

import numpy as np
import pandas as pd

from factors import FactorData, prepare, raw_momentum
from momentum_targetvol import build_ls
from daily_rebalance import (decile_weights, leg_turnover, run_daily_signal,
                             to_monthly)

OK = True


def check(name, cond, detail=""):
    global OK
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        OK = False


def synth_d(n=400, N=60, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    cols = range(N)
    rv = rng.normal(0.0005, 0.02, (n, N))
    rv[rng.random((n, N)) < 0.03] = np.nan
    cv = 100 * np.cumprod(1 + np.nan_to_num(rv), axis=0)
    close = pd.DataFrame(cv, index=idx, columns=cols)
    ret = pd.DataFrame(rv, index=idx, columns=cols)
    mcap = pd.DataFrame(rng.lognormal(10, 1, (n, N)), index=idx, columns=cols)
    dv = pd.DataFrame(rng.lognormal(10, 1, (n, N)), index=idx, columns=cols)
    rebal = idx[idx.is_month_end]
    univ = pd.DataFrame(True, index=rebal, columns=cols)
    ff = pd.DataFrame({"mktrf": rng.normal(0.0003, 0.01, n)}, index=idx)
    return FactorData(close, ret, mcap, dv, ff, rebal, univ)


print("T1 换手口径等价（合成）")
pi = np.arange(100)
pw = np.full(100, 0.01)
ci = np.arange(30, 130)
cw = np.full(100, 0.01)
name_frac = 1 - len(set(pi) & set(ci)) / 100
wt = leg_turnover((pi, pw), (ci, cw))
check("T1", abs(wt - name_frac) < 1e-12, f"weight={wt:.4f} name={name_frac:.4f}")

print("T2/T3 无前视探针 + 成本时点（合成）")
d = synth_d()
sig = pd.DataFrame(np.nan, index=d.close.index, columns=d.close.columns)
cvv = d.close.values
sig.iloc[252:] = cvv[231:-21] / cvv[:-252] - 1   # 仅用≤t
mk = d.ff["mktrf"]
res = run_daily_signal(d, sig, d.univ.reindex(d.close.index, method="ffill").fillna(False),
                       mk, overlay=True)
t0 = 300
d2 = synth_d()
rv2 = d2.ret.values.copy()
cv2 = d2.close.values.copy()
rv2[t0 + 2:] = np.random.default_rng(99).normal(0, 0.05, rv2[t0 + 2:].shape)
cv2[t0 + 2:] = cv2[t0 + 1] * np.cumprod(1 + np.nan_to_num(rv2[t0 + 2:]), axis=0)
d2 = FactorData(pd.DataFrame(cv2, index=d2.close.index, columns=d2.close.columns),
                pd.DataFrame(rv2, index=d2.ret.index, columns=d2.ret.columns),
                d2.mcap, d2.dollarvol, d2.ff, d2.rebal, d2.univ)
sig2 = pd.DataFrame(np.nan, index=d2.close.index, columns=d2.close.columns)
sig2.iloc[252:] = cv2[231:-21] / cv2[:-252] - 1
res2 = run_daily_signal(d2, sig2, d2.univ.reindex(d2.close.index, method="ffill").fillna(False),
                        mk, overlay=True)
cut = d.close.index[t0 + 1]   # 按日期切（net为dropna短序列，iloc会误含未来）
a = res["net"].loc[:cut].values
b = res2["net"].loc[:cut].values
m = np.isfinite(a) & np.isfinite(b)
check("T2 无前视", m.sum() > 30 and np.allclose(a[m], b[m], atol=1e-12),
      f"比对{m.sum()}日")
ah = res["netH"].loc[:cut].values
bh = res2["netH"].loc[:cut].values
mh = np.isfinite(ah) & np.isfinite(bh)
check("T2 overlay无前视", mh.sum() > 30 and np.allclose(ah[mh], bh[mh], atol=1e-10))
g = res["gross"].reindex(res["net"].index)
to = res["to"].reindex(res["net"].index)
manual = g - 2 * 0.0010 * to
check("T3 成本时点", np.allclose(manual.values, res["net"].values, atol=1e-12, equal_nan=True))
check("T3b to范围", bool(((to >= 0) & (to <= 1.0001)).all()))

print("T8 rev5d 累计乘积比 vs 逐窗参照（合成含NaN）")
rv = d.ret.values
fin = np.isfinite(rv)
C = np.cumprod(1 + np.where(fin, rv, 0.0), axis=0)
cnt = pd.DataFrame(fin.astype(float)).rolling(5).sum().values
vec = np.full(rv.shape, np.nan)
vec[5:] = C[5:] / C[:-5] - 1
vec[cnt < 5] = np.nan
ref = np.full(rv.shape, np.nan)
for t in range(5, len(rv)):
    w = rv[t - 4:t + 1]
    okc = np.isfinite(w).sum(0) == 5
    pr = np.nanprod(1 + w, axis=0) - 1
    ref[t] = np.where(okc, pr, np.nan)
mm = np.isfinite(vec) & np.isfinite(ref)
check("T8", mm.sum() > 1000 and np.allclose(vec[mm], ref[mm], atol=1e-10),
      f"比对{mm.sum()}点")

print("T4-T7 真实数据月末对齐 ...", flush=True)
dr = prepare(None, None, top_univ=3000)
act = dr.close.columns[dr.univ.any(axis=0).values]
dr = FactorData(dr.close[act], dr.ret[act], dr.mcap[act], dr.dollarvol[act],
                dr.ff, dr.rebal, dr.univ[act])
from data_loader import load_crsp
px = load_crsp(columns=["permno", "date", "adjhigh"], float32=True)
ah = px.pivot(index="date", columns="permno", values="adjhigh").sort_index()
del px; gc.collect()
ah = ah.reindex(index=dr.close.index, columns=dr.close.columns)
cvr, hvr, rvr = dr.close.values, ah.values, dr.ret.values
n, N = cvr.shape
momv = np.full((n, N), np.nan)
momv[252:] = cvr[231:n - 21] / cvr[0:n - 252] - 1
mom_m = raw_momentum(dr)
diffs = []
for t in dr.rebal[::6]:
    i = dr.close.index.get_loc(t)
    a, b = momv[i], mom_m.loc[t].values
    m = np.isfinite(a) & np.isfinite(b)
    diffs.append(np.abs(a[m] - b[m]).max() if m.any() else 0.0)
check("T4 mom月末对齐", max(diffs) < 1e-9, f"maxdiff={max(diffs):.2e}")
hmax = pd.DataFrame(hvr, index=dr.close.index).rolling(252, min_periods=120).max().values
h52v = cvr / hmax
lvv = -pd.DataFrame(rvr, index=dr.close.index).rolling(126, min_periods=60).std().values
dh, dl = [], []
for t in dr.rebal[::6]:
    i = dr.close.index.get_loc(t)
    if i < 252:
        continue
    href = cvr[i] / np.nanmax(hvr[i - 251:i + 1], axis=0)
    lref = -np.nanstd(rvr[i - 125:i + 1], axis=0, ddof=1)
    m = np.isfinite(h52v[i]) & np.isfinite(href)
    dh.append(np.abs(h52v[i][m] - href[m]).max() if m.any() else 0.0)
    m = np.isfinite(lvv[i]) & np.isfinite(lref)
    dl.append(np.abs(lvv[i][m] - lref[m]).max() if m.any() else 0.0)
check("T5 h52月末对齐", max(dh) < 1e-6, f"maxdiff={max(dh):.2e}")
check("T5 lv月末对齐", max(dl) < 1e-6, f"maxdiff={max(dl):.2e}(Welford浮点容差)")
# T6 wq40 秩等价（抽样3个rebal）
vol = load_crsp(columns=["permno", "date", "vol"], float32=True)
vv = vol.pivot(index="date", columns="permno", values="vol").sort_index()
del vol; gc.collect()
vv = vv.reindex(index=dr.close.index, columns=dr.close.columns)
rh = pd.DataFrame(hvr, index=dr.close.index).rank(axis=1, pct=True)
rvol = pd.DataFrame(vv.values, index=dr.close.index).rank(axis=1, pct=True)
mh_, mv_ = rh.rolling(10).mean(), rvol.rolling(10).mean()
cov = (rh * rvol).rolling(10).mean() - mh_ * mv_
corr = cov / (rh.rolling(10).std() * rvol.rolling(10).std())
d6 = []
for t in dr.rebal[100::80]:
    i = dr.close.index.get_loc(t)
    a = corr.iloc[i].values
    R1 = rh.iloc[i - 9:i + 1].values
    R2 = rvol.iloc[i - 9:i + 1].values
    ok = np.isfinite(R1).all(0) & np.isfinite(R2).all(0) & np.isfinite(a)
    if ok.sum() < 50:
        continue
    refc = np.array([np.corrcoef(R1[:, j], R2[:, j])[0, 1] for j in np.where(ok)[0]])
    av = a[ok]
    # 尺度因子 (n-1)/n 常数 → 秩等价检验
    ra = pd.Series(av).rank().values
    rb = pd.Series(refc).rank().values
    d6.append(np.abs(ra - rb).max())
check("T6 wq40秩等价", max(d6) <= 1, f"maxrankdiff={max(d6):.0f}(ties允许1)")
# T7 D3 drift 毛收益对账
from portfolio_multifactor import zscore_frame
from portfolio_multifactor_strategy import build_intra_mom
from flagship_optimize import dyn_composite
fo = pd.read_csv("results/flagship_opt_series_u3000.csv", index_col=0, parse_dates=True)
wm_iv = fo["wm_iv"]
del fo; gc.collect()
opx = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
op = opx.pivot(index="date", columns="permno", values="adjopen").sort_index()
del opx; gc.collect()
op = op.reindex(index=dr.close.index, columns=dr.close.columns)
zm = zscore_frame(raw_momentum(dr), dr.univ)
zi = zscore_frame(build_intra_mom(dr, op, dr.close), dr.univ)
comp = dyn_composite(zm, zi, wm_iv)
_, gross_m, _ = build_ls(dr, comp)
rpos = [dr.close.index.get_loc(t) for t in dr.rebal]
drift_g = pd.Series(np.nan, index=dr.close.index)
for k in range(len(dr.rebal) - 1):
    w = decile_weights(comp.iloc[k].values, dr.univ.iloc[k].values)
    if w is None:
        continue
    li, lw, si, sw = w
    a, b = rpos[k] + 1, rpos[k + 1] + 1
    wl, ws_ = lw.copy(), sw.copy()
    for t in range(a, b):
        r = rvr[t]
        vl, vs = np.isfinite(r[li]), np.isfinite(r[si])
        gl = np.sum(lw[vl] * r[li][vl]) / lw[vl].sum() if vl.any() else 0.0
        gs = np.sum(sw[vs] * r[si][vs]) / sw[vs].sum() if vs.any() else 0.0
        drift_g.iloc[t] = gl - gs
        wl = lw * (1 + np.where(vl, r[li], 0.0)); wl = wl / wl.sum()
        ws_ = sw * (1 + np.where(vs, r[si], 0.0)); ws_ = ws_ / ws_.sum()
dm = to_monthly(drift_g.dropna())
gm = gross_m.copy()
# build_ls 月收益标记在起始月 t_k（持有 t_k→t_{k+1}）；drift 按持有日历月聚合=t_k+1月
gm.index = gm.index.to_period("M") + 1
gm = gm.reindex(dm.index)
m = np.isfinite(dm.values) & np.isfinite(gm.values)
check("T7 drift毛==build_ls毛", m.sum() > 200 and np.allclose(dm.values[m], gm.values[m], atol=1e-6),
      f"比对{m.sum()}月 maxdiff={np.abs(dm.values[m]-gm.values[m]).max():.2e}(浮点舍入容差)")

print("\n==== 自审结论:", "ALL PASS — 允许跑回测" if OK else "存在FAIL — 禁止跑回测", "====")
sys.exit(0 if OK else 1)