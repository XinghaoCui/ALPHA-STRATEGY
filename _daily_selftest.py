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
                             to_monthly, daily_mask, drift_reanchor, rev5d_signal, C10)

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
# 审计 P1-K：用生产 daily_mask（旧版内联复制掩码绕过它）
mask = daily_mask(d.univ, d.close.index)
res = run_daily_signal(d, sig, mask, mk, overlay=True)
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
res2 = run_daily_signal(d2, sig2, daily_mask(d2.univ, d2.close.index), mk, overlay=True)
cut = d.close.index[t0 + 1]   # 按日期切（net为dropna短序列，iloc会误含未来）
# 审计 P1-K：对齐到同一日索引并比较 NaN 模式（旧版只比双方有限值，NaN 模式差被跳过）
ia = res["net"].reindex(d.close.index[:t0 + 2])
ib = res2["net"].reindex(d.close.index[:t0 + 2])
check("T2 NaN模式一致", np.array_equal(ia.notna().values, ib.notna().values))
m = ia.notna().values & ib.notna().values
check("T2 无前视", m.sum() > 30 and np.allclose(ia.values[m], ib.values[m], atol=1e-12),
      f"比对{m.sum()}日")
ha = res["netH"].reindex(d.close.index[:t0 + 2])
hb = res2["netH"].reindex(d.close.index[:t0 + 2])
mh = ha.notna().values & hb.notna().values
check("T2 overlay无前视", mh.sum() > 30 and np.allclose(ha.values[mh], hb.values[mh], atol=1e-10))
# T3 独立手算参照（审计 P1-K：旧版用 res 自身 gross/to 重算 net＝恒真）。
# R2-P1-13④：分组也用独立 pd.qcut（旧版与引擎共享 decile_weights → 多空互换突变体穿透）。
# 不经过 run_daily_signal/decile_weights 的任何中间量 → 成本序号贴回/gross timing/多空互换突变体必失败。
rvv = d.ret.values
svv = sig.values
mvv = mask.values
n = len(d.close.index)
gh = np.full(n, np.nan)
th = np.zeros(n)
pL = pS = None
for t in range(n - 1):
    ok_t = mvv[t] & np.isfinite(svv[t])
    idxs = np.where(ok_t)[0]
    if len(idxs) < 50:
        pL = pS = None
        continue
    sv = pd.Series(svv[t, idxs], index=idxs)
    q = pd.qcut(sv.rank(method="first"), 10, labels=False).values
    li, si = idxs[q == 9], idxs[q == 0]      # 独立分组：顶组做多/底组做空
    rn = rvv[t + 1]
    gl = np.nanmean(rn[li]) if np.isfinite(rn[li]).any() else np.nan
    gs = np.nanmean(rn[si]) if np.isfinite(rn[si]).any() else np.nan
    gh[t + 1] = gl - gs
    if pL is not None:
        tl = 1 - len(set(li) & pL) / len(pL)
        ts = 1 - len(set(si) & pS) / len(pS)
        th[t + 1] = tl + ts
    pL, pS = set(li), set(si)
idx = d.close.index
g_hand = pd.Series(gh, index=idx).dropna()
t_hand = pd.Series(th, index=idx).reindex(g_hand.index).fillna(0.0)
net_hand = g_hand - 2 * C10 * t_hand
common = net_hand.index.intersection(res["net"].index)
check("T3 独立手算net==引擎net", len(common) > 30 and
      np.allclose(net_hand.loc[common].values, res["net"].loc[common].values, atol=1e-12),
      f"比对{len(common)}日")
check("T3 独立手算to==引擎to",
      np.allclose(t_hand.loc[common].values, res["to"].reindex(common).values, atol=1e-12))
# T3b 上界修正（审计 P1-K：to=双腿和，最大2.0；旧版≤1.0001 错界，真实 rev1d to=1.664 必违反）
to = res["to"]
check("T3b to范围[0,2]", bool(((to >= 0) & (to <= 2.0001)).all()))
# T9 beta 直接值断言（审计 P1-K：未来扰动原理上测不出 shift(1)  removal；
# 直接比对独立重算的 past-only beta，同日泄漏突变体必失败）
g = res["gross"]
mka = mk.reindex(g.index)
beta_ref = g.rolling(126, min_periods=60).cov(mka).shift(1) / \
    mka.rolling(126, min_periods=60).var().shift(1)
beta_ref = beta_ref.reindex(g.index).fillna(0.0)
check("T9 beta==past-only独立重算",
      np.allclose(res["beta"].values, beta_ref.values, atol=1e-12, equal_nan=True))
# T3c netH 直接值断言（R2-P1-13④：旧版 netH 只测无前视、无值断言 → 漏对冲项突变体穿透）。
# 独立编码 overlay 公式（w/β 从 gross 独立 rolling 重算，to 用 T3 已验证的引擎值）：
# netH = w·(gross−β·mk) − 2c·(w·to + |Δw| + |Δ(w·β)|/2)。
g_ = res["gross"]
tos_ = res["to"].reindex(g_.index).fillna(0.0)
sd_ref = g_.rolling(126, min_periods=60).std().shift(1) * np.sqrt(252)
w_ref = (0.12 / sd_ref).clip(upper=1.5).where(sd_ref.notna(), 1.0).reindex(g_.index).fillna(1.0)
mka_ = mk.reindex(g_.index)
b_ref = (g_.rolling(126, min_periods=60).cov(mka_).shift(1) /
         mka_.rolling(126, min_periods=60).var().shift(1)).reindex(g_.index).fillna(0.0)
lev_to_ref = w_ref * tos_ + w_ref.diff().abs().fillna(0.0) \
    + 0.5 * (w_ref * b_ref).diff().abs().fillna(0.0)
netH_ref = w_ref * (g_ - b_ref * mka_) - 2 * C10 * lev_to_ref
check("T3c netH==独立手算overlay公式",
      np.allclose(res["netH"].values, netH_ref.values, atol=1e-12))
# 对冲成本探针：|Δ(wβ)|>0 的日子，netH 必须低于「漏对冲成本」突变体
nohedge = w_ref * (g_ - b_ref * mka_) - 2 * C10 * (w_ref * tos_ + w_ref.diff().abs().fillna(0.0))
act_h = (w_ref * b_ref).diff().abs().fillna(0.0) > 1e-8
check("T3c 对冲成本探针（漏项突变体必失败）",
      bool(act_h.any()) and bool((res["netH"][act_h] < nohedge[act_h]).all()))
# T10 时变 universe 无前视（R2-P1-13④：旧版 univ 恒 True → daily_mask bfill 前视穿透）。
# 未来 rebal 的 univ 改变，不得改变此前任何 net（ffill 只用 ≤t 的最近月掩码）。
univ_a = d.univ.copy()
univ_b = d.univ.copy()
late_rebal = d.rebal[-3]
univ_b.loc[late_rebal:, 0] = False        # 仅最后3个调仓月剔除股0（未来信息）
da = FactorData(d.close, d.ret, d.mcap, d.dollarvol, d.ff, d.rebal, univ_a)
db = FactorData(d.close, d.ret, d.mcap, d.dollarvol, d.ff, d.rebal, univ_b)
ra = run_daily_signal(da, sig, daily_mask(univ_a, d.close.index), mk, overlay=False)
rb = run_daily_signal(db, sig, daily_mask(univ_b, d.close.index), mk, overlay=False)
cut_b = d.close.index[d.close.index.get_loc(late_rebal)]   # 该 rebal 日起掩码才变
pa = ra["net"].reindex(d.close.index[d.close.index < cut_b])
pb = rb["net"].reindex(d.close.index[d.close.index < cut_b])
check("T10 时变univ无前视（未来剔除不泄漏）",
      np.array_equal(pa.notna().values, pb.notna().values) and
      np.allclose(pa.values[pa.notna().values], pb.values[pb.notna().values], atol=1e-12))

print("T8 rev5d 生产函数 vs 逐窗参照（合成含NaN；R2-P1-13④ 绑定生产 rev5d_signal）")
rv = d.ret.values
vec = rev5d_signal(rv)                     # 生产函数（旧版内联复制＝测不到生产 bug）
ref = np.full(rv.shape, np.nan)
for t in range(5, len(rv)):
    w = rv[t - 4:t + 1]
    okc = np.isfinite(w).sum(0) == 5
    pr = np.nanprod(1 + w, axis=0) - 1
    ref[t] = np.where(okc, pr, np.nan)
mm = np.isfinite(vec) & np.isfinite(ref)
check("T8", mm.sum() > 1000 and np.allclose(vec[mm], ref[mm], atol=1e-10)
      and np.array_equal(np.isfinite(vec), np.isfinite(ref)),
      f"比对{mm.sum()}点（含NaN模式逐位）")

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
d6deg = []
r6 = []
for t in dr.rebal[100::80]:
    i = dr.close.index.get_loc(t)
    a = corr.iloc[i].values
    R1 = rh.iloc[i - 9:i + 1].values
    R2 = rvol.iloc[i - 9:i + 1].values
    ok = np.isfinite(R1).all(0) & np.isfinite(R2).all(0) & np.isfinite(a)
    if ok.sum() < 50:
        continue
    idxs = np.where(ok)[0]
    refc = np.array([np.corrcoef(R1[:, j], R2[:, j])[0, 1] for j in idxs])
    av = a[ok]
    # 精确数学不变量：滚动公式 cov_pop/(std_samp·std_samp) = (n-1)/n·Pearson（n=10→0.9）。
    # 良态窗口（秩 std>1e-3）须逐元素 1e-9 成立；近常数秩窗口（std~1e-6，截面底部股）
    # 滚动 E[XY]−E[X]E[Y] 有 ~1e-4 数值精度底（在线滑窗累积舍入×小方差放大），
    # 属公式精度限制非逻辑 bug——对十分位排序无影响（诊断证实）。分层断言。
    sx = R1[:, idxs].std(axis=0, ddof=1)
    sy = R2[:, idxs].std(axis=0, ddof=1)
    good = np.minimum(sx, sy) > 1e-3
    dev = np.abs(av - 0.9 * refc)
    if good.any():
        d6.append(dev[good].max())
    d6deg.append(dev.max())
    ra = pd.Series(av).rank().values
    rb = pd.Series(refc).rank().values
    r6.append(np.abs(ra - rb).max())
check("T6 wq40尺度恒等式(良态窗口)", max(d6) < 5e-9, f"max|av-0.9·refc|={max(d6):.2e}")
check("T6 wq40退化窗口精度底", max(d6deg) < 5e-4, f"maxdev={max(d6deg):.2e}(近常数秩滚动精度底)")
check("T6 wq40秩等价(ties容差3)", max(r6) <= 3, f"maxrankdiff={max(r6):.0f}(并列组浮点拆分)")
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
# 审计 P1-K：直接调用生产 drift_reanchor（旧版内联复制＝测不到生产代码的 bug）
_, drift_g = drift_reanchor(dr, comp, rvr)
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