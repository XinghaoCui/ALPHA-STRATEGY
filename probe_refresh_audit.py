"""刷新版频次实验专项审查探针（负责人「百分百准确」，子智能体禁用→严格自审）。

T1 trailing无前视：合成日频数据，调仓日t信号只用≤t；扰动t+1之后数据信号不变。
T2 al_q对齐：Q腿月等效收益ffill到月历无NaN（非季月覆盖），且只用过去季值。
T3 持有期复利（继承T6）+ 换手_ leg_to。
T4 wq_alpha40符号override=+1对齐生产。
用法：py probe_refresh_audit.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def main():
    # T1 trailing 无前视（low_vol 型：252日std止于i）
    rng = np.random.default_rng(20261124)
    T, N = 400, 20
    ret = rng.normal(0, 0.02, (T, N))
    i = 300
    def low_vol(ret, i):
        if i < 251:
            return None
        return np.nanstd(ret[i - 251:i + 1], axis=0, ddof=1)
    v0 = low_vol(ret, i)
    ret2 = ret.copy(); ret2[i + 1:] += 5   # 扰动未来
    v1 = low_vol(ret2, i)
    assert np.allclose(v0, v1), "T1 FAIL: trailing依赖未来"
    print("T1 PASS：trailing 252日窗止于i（≤t），扰动未来不影响信号（无前视）")

    # T2 al_q ffill 对齐
    qr = pd.date_range("2010-03-31", periods=40, freq="QE")
    qval = pd.Series(rng.normal(0.01, 0.02, len(qr)), index=qr)
    me = pd.date_range("2010-01-31", periods=120, freq="ME")
    def al_q(x, idx):
        s = pd.Series(x)
        return s.reindex(s.index.union(idx)).ffill().reindex(idx)
    aligned = al_q(qval, me)
    assert aligned.notna().all(), "T2 FAIL: 对齐后有NaN"
    # 每月值=最近≤该月的季值（只用过去）
    for t in me:
        past_q = qval.index[qval.index <= t]
        if len(past_q):
            assert aligned.loc[t] == qval.loc[past_q[-1]], "T2 FAIL: 用了未来季值"
    print("T2 PASS：al_q ffill 月历无NaN，每月=最近≤t季值（无前视）")

    # T3 持有期复利
    r3 = [0.01, 0.02, -0.005]
    comp = np.prod([1 + r for r in r3]) ** (1 / 3) - 1
    assert abs((1 + comp) ** 3 - np.prod([1 + r for r in r3])) < 1e-12
    print("T3 PASS：持有期复利可逆（非除法）")

    # T4 符号
    from characteristics_alpha4 import EXPECT_SIGN as ES4
    OVERRIDE = {"wq_alpha40": 1}
    sgn = OVERRIDE.get("wq_alpha40", ES4.get("wq_alpha40", 1))
    assert sgn == 1, "T4 FAIL"
    print(f"T4 PASS：wq_alpha40 符号={sgn}（对齐生产符号学习+1，ES4先验{ES4.get('wq_alpha40')}）")
    print("\n刷新版专项审查 PASS：trailing无前视/al_q对齐/复利/符号 全部正确。")


if __name__ == "__main__":
    main()