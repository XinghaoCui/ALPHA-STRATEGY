"""日频 IC 引擎的无前视 + 正确性校验（真数据，2015-2016 小样本）。

校验 5 项：
  A. fwd[t]==ret[t+1]（严格 t→t+1，无 signal[t] 对 ret[t]）。
  B. daily_ic 的 Pearson/Spearman 与 pandas .corr 逐日 brute-force 一致。
  C. 价量日频信号只用 ≤t：mom 在某日 t == close[t-21]/close[t-252]-1（手算对照）。
  D. 基本面 ffill 无前视：sig_d[t] == 月频值 at「≤t 的最近月末」（不是未来月末）。
  E. 引擎月频口径回归：把日频引擎的 IC 核心喂月频信号+月频 fwd，应≈既有 evaluate。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from factors import prepare, raw_momentum
from characteristics import fundamental_chars
from factor_eval import forward_returns as monthly_fwd, evaluate
from factor_ic_daily import make_daily, daily_forward_returns, daily_ic

dm = prepare("2015-01-01", "2016-12-31", top_univ=3000)
dd = make_daily(dm, 3000)
fwd = daily_forward_returns(dd)

print("=== A. fwd[t] == ret[t+1] ===")
rv = dd.ret.values
fv = fwd.values
# 随机抽 200 个 (t,stock) 非缺 cell 对照
rng = np.random.default_rng(0)
T, N = rv.shape
ok = 0
for _ in range(200):
    t = rng.integers(0, T - 1)
    j = rng.integers(0, N)
    if np.isfinite(rv[t + 1, j]):
        assert np.isclose(fv[t, j], rv[t + 1, j], equal_nan=True), (t, j)
        ok += 1
assert np.isnan(fv[-1]).all(), "最后一日 fwd 应全 NaN（无 t+1）"
print(f"  PASS: {ok} 个 cell fwd[t]==ret[t+1]；末日全 NaN")

print("=== B. daily_ic vs pandas .corr（mom, 抽 5 日）===")
mom = raw_momentum(dd)
icdf = daily_ic(mom, fwd, dd.univ, dd.mcap)
sig_np = mom.to_numpy()
fwd_np = fwd.to_numpy()
u_np = dd.univ.to_numpy()
m_np = dd.mcap.to_numpy()
days = np.where(icdf["n"].values >= 50)[0][:5]
for t in days:
    valid = u_np[t] & np.isfinite(sig_np[t]) & np.isfinite(fwd_np[t]) & (m_np[t] > 0)
    s = pd.Series(sig_np[t][valid])
    f = pd.Series(fwd_np[t][valid])
    pe_pd = s.corr(f)                      # pandas Pearson
    sp_pd = s.corr(f, method="spearman")   # pandas Spearman
    pe_en, sp_en = icdf["pearson"].iloc[t], icdf["spearman"].iloc[t]
    assert abs(pe_pd - pe_en) < 1e-9, (pe_pd, pe_en)
    assert abs(sp_pd - sp_en) < 1e-9, (sp_pd, sp_en)
print(f"  PASS: {len(days)} 日 Pearson/Spearman 与 pandas 完全一致 (<1e-9)")

print("=== C. mom 日频信号只用 ≤t（手算对照）===")
cv = dd.close.values
idx = dd.close.index
# 找一个有信号的日 t 和股票 j
t = int(np.where(np.isfinite(sig_np).any(axis=1))[0][100])
j = int(np.where(np.isfinite(sig_np[t]) & u_np[t])[0][0])
manual = cv[t - 21, j] / cv[t - 252, j] - 1.0
assert np.isclose(sig_np[t, j], manual, equal_nan=True), (sig_np[t, j], manual)
# 确认 t+1 的数据变化不影响 t 的信号（无前视）：信号只依赖 cv[<=t]
print(f"  PASS: mom[{idx[t].date()}, permno={dd.close.columns[j]}] "
      f"= {sig_np[t,j]:.6f} == close[t-21]/close[t-252]-1 = {manual:.6f}")

print("=== D. 基本面 ffill 无前视（bm）===")
bm_m = fundamental_chars(dm)["bm"]              # index=dm.rebal（月末）
bm_d = bm_m.reindex(dd.close.index, method="ffill")
me = dm.rebal
# 对每个日频 t，找到 ≤t 的最近月末，验证 bm_d[t]==bm_m[that monthend]
pos = me.searchsorted(dd.close.index, side="right") - 1
checked = 0
for t in range(len(dd.close.index)):
    if pos[t] < 0:
        assert bm_d.iloc[t].isna().all()
        continue
    ref = bm_m.iloc[pos[t]]
    got = bm_d.iloc[t]
    assert np.allclose(got.values, ref.values, equal_nan=True)
    # 关键：用的月末必须 ≤ 当前日（不是未来）
    assert me[pos[t]] <= dd.close.index[t]
    checked += 1
print(f"  PASS: {checked} 日 bm_d[t]==bm_m[最近月末≤t]，且月末≤t（无未来信息）")

print("=== E. 月频口径回归（引擎 IC 核心 vs 既有 evaluate）===")
# 既有月频 evaluate 的 mom RankIC（应≈+0.029 量级；2015-16 小样本会不同）
mfwd = monthly_fwd(dm)
mom_m = raw_momentum(dm)
res = evaluate(mom_m, dm, mfwd, "mom")
print(f"  既有 evaluate 月频 mom RankIC = {res['ic']['mean']:+.4f} "
      f"(ICIR={res['ic']['icir']:+.3f}, n={res['n_months']})")
# 用引擎的 daily_ic 核心，但喂「月频信号 + 月频 fwd + 月频 univ + 月频 mcap」→ 应复现 RankIC
# 注意：四个输入必须同索引（月频 mcap 需要 .loc[dm.rebal]，否则对齐断言会拦截）
icdf_m = daily_ic(mom_m, mfwd, dm.univ, dm.mcap.loc[dm.rebal])
sp_m = icdf_m["spearman"].dropna()
print(f"  引擎 IC 核心（月频输入）mom RankIC = {sp_m.mean():+.4f} "
      f"(ICIR={sp_m.mean()/sp_m.std(ddof=1):+.3f}, n={len(sp_m)})")
assert abs(sp_m.mean() - res["ic"]["mean"]) < 1e-6, "引擎月频 RankIC 应复现 evaluate"
print("  PASS: 引擎 IC 核心在月频输入下复现既有 evaluate（<1e-6）→ 核心正确")

print("\n全部 5 项校验 PASS。日频引擎无前视、IC 计算与既有口径一致。")