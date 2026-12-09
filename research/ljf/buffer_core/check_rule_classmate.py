"""读懂同学的 execution_capacity.ls_names2(banding=True)：用合成数据直接调用他的函数，看它实际选出哪些股票，
并与本文协议的规则（最高 10% ∪（上月持有 ∩ 最高 20%），持仓只数可变）对照。只读调用，不改他的文件。

合成数据：100 只股票、4 个调仓日；每个十分位 10 只。列（permno）编号 0..99。
  月 0：信号 = 列号（多头 90..99，空头 0..9）。
  月 1（情形 A，"已持有的都还在前 20%，又有 10 只新股进入前 10%"）：
        列 80..89 信号最高（新进前 10%），原多头 90..99 落到 80–90 分位（仍在前 20%）。空头对称。
  月 2（情形 B，"一半原持仓掉出前 20%，新进前 10% 的股票按信号强弱与列号顺序相反"）：
        前 10% 是列 60..69，其中列号越小信号越弱；原多头中 5 只留在 80–90 分位，5 只掉到中间。
输出：check_rule_classmate.csv
"""
from __future__ import annotations
from types import SimpleNamespace
import numpy as np
import pandas as pd

import bc_common  # noqa: F401  路径与禁止写 .pyc
from bc_common import OUT
from execution_capacity import ls_names2

N = 100
cols = pd.Index(np.arange(N), name="permno")
days = pd.bdate_range("2020-01-01", periods=80)
rebal = pd.DatetimeIndex([days[0], days[20], days[40], days[60], days[79]])
rng = np.random.default_rng(0)
ret = pd.DataFrame(rng.normal(0, 0.01, (len(days), N)), index=days, columns=cols)
close = (1 + ret).cumprod()
univ = pd.DataFrame(True, index=rebal, columns=cols)

sig = np.zeros((len(rebal), N))
sig[0] = np.arange(N)
# 月 1：80..89 最高；90..99 次高（80–90 分位）；空头端对称：10..19 最低，0..9 次低
s1 = np.arange(N, dtype=float)
s1[80:90] = 200 + np.arange(10); s1[90:100] = 150 + np.arange(10)
s1[10:20] = -200 - np.arange(10); s1[0:10] = -150 - np.arange(10)
sig[1] = s1
# 月 2（上月持仓为月 1 同学选出的名单）：前 10% 为 60..69，列号越小信号越弱（69 最强）；
# 列 80..84 在 80–90 分位，其余掉到中间；于是同学上月多头里只有 80 还在前 20%
s2 = np.arange(N, dtype=float) * 0.0 + 50 + rng.normal(0, 1, N)
s2[60:70] = 300 + np.arange(10)          # 60 最弱、69 最强
s2[80:85] = 250 + np.arange(5)
s2[0:10] = -300 - np.arange(10); s2[10:20] = -250 - np.arange(10)
sig[2] = s2
sig[3] = s2
sigdf = pd.DataFrame(sig[:len(rebal)] if len(sig) == len(rebal) else sig, index=rebal, columns=cols)
d = SimpleNamespace(ret=ret, close=close, rebal=rebal, univ=univ, mcap=close)


def my_rule(prevL, prevS, s):
    r = pd.Series(s).rank(method="first")
    q10 = pd.qcut(r, 10, labels=False).values; q5 = pd.qcut(r, 5, labels=False).values
    L = set(np.where((q10 == 9) | ((q5 == 4) & np.isin(np.arange(N), list(prevL))))[0].tolist())
    S = set(np.where((q10 == 0) | ((q5 == 0) & np.isin(np.arange(N), list(prevS))))[0].tolist())
    return L, S


_, changed = ls_names2(d, sigdf, banding=True)
rows = []
pL = pS = set()
for k, ch in enumerate(changed[:3]):
    newL, prevL, newS, prevS = ch
    mL, mS = my_rule(prevL, prevS, sig[k]) if k > 0 else (set(range(90, 100)), set(range(10)))
    iv = lambda x: sorted(int(v) for v in x)
    rows.append(dict(月=k, 上月多头=iv(prevL), 同学多头=iv(newL), 本文规则多头=iv(mL),
                     同学空头=iv(newS), 本文规则空头=iv(mS),
                     同学多头只数=len(newL), 本文规则多头只数=len(mL), 同学空头只数=len(newS), 本文规则空头只数=len(mS)))
T = pd.DataFrame(rows)
T.to_csv(OUT / "check_rule_classmate.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
for r in rows:
    print(f"--- 月 {r['月']}")
    for k_ in ["上月多头", "同学多头", "本文规则多头", "同学空头", "本文规则空头"]:
        print(f"  {k_:6s}: {r[k_]}")
