"""审计修复核验（只读 secinfo + Compustat 年报，不载 CRSP 日频）。

量化 B6（行业前视）/ A2（at<=0 产生 inf）修复的影响幅度，并对 as-of 行业映射做
无前视单元测试：早期月份必须用当时已生效的旧行业，绝不回填全样本最终 SIC。
用法：PYTHONIOENCODING=utf-8 py verify_audit_fixes.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import factor_fundamentals_ext as ffe
from data_loader import load_comp

rebal = pd.date_range("2000-01-01", "2025-12-31", freq="ME")
print(f"核验用调仓日：{len(rebal)} 个月末（{rebal[0].date()}..{rebal[-1].date()}）")

# ===== B6：行业前视量化 =====
si = pd.read_parquet(ffe.SECINFO_PATH,
                     columns=["permno", "siccd", "secinfostartdt", "secinfoenddt"])
si = si[si["siccd"] > 0].copy()
si["sic2"] = si["siccd"] // 100
nun = si.groupby("permno")["sic2"].nunique()
n_reclass = int((nun > 1).sum())
print(f"\n[B6] 有行业重分类(>1 个 2 位 SIC)的 permno：{n_reclass}/{len(nun)}"
      f"（{n_reclass / len(nun) * 100:.1f}%）")

old = si.sort_values(["secinfoenddt", "secinfostartdt"]).drop_duplicates("permno", keep="last")
old_map = pd.Series(old["sic2"].astype(float).values, index=old["permno"].values)
cols = pd.Index(old_map.index)
new_map = ffe.load_industry_map(cols, rebal)
assert new_map.shape == (len(rebal), len(cols)), new_map.shape
old_bc = pd.DataFrame(np.tile(old_map.reindex(cols).values, (len(rebal), 1)),
                      index=rebal, columns=cols)
both = old_bc.notna() & new_map.notna()
mm = (old_bc != new_map) & both
n_mm, n_both = int(mm.values.sum()), int(both.values.sum())
print(f"[B6] as-of vs 旧 final-SIC 不一致股票-月：{n_mm}/{n_both}"
      f"（{n_mm / max(n_both, 1) * 100:.2f}%）")
print(f"[B6] 至少一月被前视污染的 permno：{int(mm.any(axis=0).sum())}")

# 无前视单元测试：取一个样本内重分类的 permno，早期 as-of=旧行业、晚期=新行业
last_start = si.groupby("permno")["secinfostartdt"].max()
rc = None
for p in nun[nun > 1].index:
    sw = pd.Timestamp(last_start.loc[p])
    if rebal[0] < sw <= rebal[-1]:
        rc = p
        break
assert rc is not None, "找不到样本内重分类 permno"
g = si[si["permno"] == rc].sort_values("secinfostartdt")
print(f"\n[B6 单元测试] permno={rc} 行业轨迹（secinfostartdt → 2 位 SIC）：")
for _, r in g.iterrows():
    print(f"    {pd.Timestamp(r['secinfostartdt']).date()} → {int(r['sic2'])}")
sw = pd.Timestamp(g["secinfostartdt"].iloc[-1])
t_before = rebal[rebal < sw][-1]
t_after = rebal[rebal >= sw][0]
b = new_map.loc[t_before, rc]
a = new_map.loc[t_after, rc]
fin = old_map.loc[rc]
print(f"    重分类前 {t_before.date()} as-of={b}（旧 final-SIC={fin}）；"
      f"重分类后 {t_after.date()} as-of={a}")
assert b != fin, "早期 as-of 应不同于最终 SIC（否则无前视修复无效）"
assert a == fin, "晚期 as-of 应等于最终 SIC"
print(f"    ✓ 早期用旧行业({b})、晚期用新行业({a})＝无前视"
      f"（旧版会在早期误用最终 SIC {fin}）")

# industry_neutralize 月内行业零均值 + 无行业剔除校验
sub = cols[:200]
sig = pd.DataFrame(np.random.default_rng(0).standard_normal((len(rebal), len(sub))),
                   index=rebal, columns=sub)
ind = new_map[sub]
neu = ffe.industry_neutralize(sig, ind)
t = rebal[150]
gt, nt = ind.loc[t], neu.loc[t]
ok = gt.notna() & nt.notna()
maxmean = float(nt[ok].groupby(gt[ok]).mean().abs().max())
print(f"\n[B6 单元测试] industry_neutralize 月内各行业去均值后最大|均值|={maxmean:.2e}（应≈0）")
assert maxmean < 1e-9
assert nt[gt.isna()].isna().all(), "无行业股票应置 NaN 剔除"
print("    ✓ 无行业股票当月置 NaN 剔除；月内行业均值≈0")

# ===== A2：at<=0 量化 =====
fa = load_comp("a", columns=["gvkey", "datadate", "at"])
n0 = int((fa["at"] == 0).sum())
nneg = int((fa["at"] < 0).sum())
nna = int(fa["at"].isna().sum())
print(f"\n[A2] Compustat 年报 at==0：{n0}，at<0：{nneg}，at NaN：{nna} / 总 {len(fa)} 行")
print(f"    at<=0（旧版 gp/ag/accr/lev 会产生 inf）：{n0 + nneg} 行 → 修复后置 NaN")
print("\n核验完成。")