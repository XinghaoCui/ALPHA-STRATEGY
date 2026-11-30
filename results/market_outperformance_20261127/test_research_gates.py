# -*- coding: utf-8 -*-
"""研究路径正确性闸门（合成数据，不依赖CRSP）：行业权重守恒/非负/全投资/PIT。
用法：py -3.14 -B results/market_outperformance_20261127/test_research_gates.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from path_b import underweight, two_way, within_ind_z
from index_enhance import tilt_weights, within_group_z

rng = np.random.default_rng(3)
dates = pd.date_range("2010-01-31", periods=6, freq="ME")
cols = list(range(120))
ind = pd.DataFrame(rng.integers(0, 8, size=(6, 120)), index=dates, columns=cols).astype(float)
mcap = pd.DataFrame(rng.uniform(1e3, 1e6, size=(6, 120)), index=dates, columns=cols)
univ = pd.DataFrame(True, index=dates, columns=cols)
b = mcap.div(mcap.sum(axis=1), axis=0)
bad = pd.DataFrame(rng.normal(size=(6, 120)), index=dates, columns=cols)


def industry_total_preserved(w, b, ind, tol=1e-9):
    """每个行业总权重必须＝基准（主动是行业内再分配）。"""
    maxdiff = 0.0
    for t in b.index:
        for g in ind.loc[t].unique():
            mem = ind.loc[t].index[ind.loc[t] == g]
            diff = abs(w.loc[t, mem].sum() - b.loc[t, mem].sum())
            maxdiff = max(maxdiff, diff)
    assert maxdiff < tol, f"行业权重不守恒 maxdiff={maxdiff}"
    return maxdiff


def fully_invested_nonneg(w, tol=1e-9):
    assert (w.values >= -tol).all(), "出现负权重"
    rs = w.sum(axis=1)
    assert np.allclose(rs, 1.0, atol=tol), f"非全投资 行和={rs.values}"


# G1 underweight 守恒/非负/全投资
w1 = underweight(b, bad, ind, 0.2, 0.0)
d1 = industry_total_preserved(w1, b, ind)
fully_invested_nonneg(w1)
print(f"G1 underweight: 行业守恒maxdiff={d1:.2e}, 非负全投资 PASS")

# G2 two_way 守恒/非负/全投资
w2 = two_way(b, bad, ind, 0.2)
d2 = industry_total_preserved(w2, b, ind)
fully_invested_nonneg(w2)
print(f"G2 two_way: 行业守恒maxdiff={d2:.2e}, 非负全投资 PASS")

# G3 tilt_weights 非负全投资（不要求行业守恒，倾斜可跨行业）
score = pd.DataFrame(rng.normal(size=(6, 120)), index=dates, columns=cols)
w3 = tilt_weights(b, score, 0.5)
fully_invested_nonneg(w3)
print("G3 tilt_weights: 非负全投资 PASS")

# G4 PIT：扰动未来坏信号 → 当前权重不变
bad2 = bad.copy(); bad2.iloc[3:] += 100.0
w4 = underweight(b, bad2, ind, 0.2, 0.0)
assert np.allclose(w1.iloc[:3].values, w4.iloc[:3].values), "underweight 含前视！"
w5 = two_way(b, bad2, ind, 0.2)
assert np.allclose(w2.iloc[:3].values, w5.iloc[:3].values), "two_way 含前视！"
print("G4 PIT: 扰动未来信号→前3月权重严格不变 PASS")

# G5 随机低配对照同换手量级（随机应无系统主动收益方向）
wr = underweight(b, bad, ind, 0.2, 0.0, rng=np.random.default_rng(1), random=True)
fully_invested_nonneg(wr)
industry_total_preserved(wr, b, ind)
print("G5 随机低配对照: 非负全投资行业守恒 PASS")

# G6 within_ind_z / within_group_z 仅用当月截面（PIT）：扰动未来→当前z不变
z1 = within_ind_z(bad, ind, univ)
z2 = within_ind_z(bad2, ind, univ)
assert np.allclose(z1.iloc[:3].values, z2.iloc[:3].values, equal_nan=True), "within_ind_z 前视"
print("G6 组内标准化 PIT PASS")

# G7 连续持仓账本：旧仓已建立，第二月首日+10%，无换仓→各lag均应+10%（审查P1反例）
from next_day import ledger_lag
days = pd.bdate_range("1999-12-01", "2000-03-31")
me = pd.DatetimeIndex(days.to_series().groupby([days.year, days.month]).max().values)
rb = me[:4]   # Dec,Jan,Feb,Mar（Dec→Jan热身建立旧仓）
daily = pd.DataFrame(0.0, index=days, columns=[0])
daily.loc[days[days.month == 2][0], 0] = 0.10   # 2月首日+10%
w1 = pd.DataFrame(1.0, index=rb, columns=[0])
jan = rb[1]   # Jan31标签=持有2月
for lag in [0, 1, 2]:
    bk = ledger_lag(w1, daily, rb, cost=0.0, lag=lag)
    g = bk.loc[jan, "gross"]
    assert abs(g - 0.10) < 1e-9, f"连续持仓lag{lag}漏成交日损益: {g} (应0.10)"
print("G7 连续持仓单股票反例: lag0/1/2均+10% PASS（成交日损益归旧仓）")

# G8 两股票换仓：旧仓A成交前上涨，新仓B；验证旧仓漂移+相对漂移库存调仓
daily2 = pd.DataFrame(0.0, index=days, columns=[0, 1])
daily2.loc[days[days.month == 2][0], 0] = 0.10   # 旧仓A 2月首日+10%
w2 = pd.DataFrame({0: [1.0, 0.0, 0.0, 0.0], 1: [0.0, 1.0, 1.0, 1.0]}, index=rb)  # Dec持A(持Jan), Jan31换B(持Feb)
bk0 = ledger_lag(w2, daily2, rb, cost=0.0, lag=0)
bk1 = ledger_lag(w2, daily2, rb, cost=0.0, lag=1)
g0 = bk0.loc[jan, "gross"]; g1 = bk1.loc[jan, "gross"]
assert abs(g0 - 0.0) < 1e-9, f"lag0换仓应0: {g0}"
assert abs(g1 - 0.10) < 1e-9, f"lag1旧仓A成交前+10%应捕获: {g1}"
print(f"G8 两股票换仓旧仓上涨: lag0={g0*100:.1f}% lag1={g1*100:.1f}% PASS（旧仓漂移正确）")

print("\n全部研究闸门 PASS（行业守恒/非负/全投资/PIT/连续持仓）")