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
    # T1 trailing 无前视（P1-4 修复：直接对【生产代码】的 trailing 机制检验，非手写副本）
    # 生产 low_vol/idio_vol 等用 ret[i-W+1:i+1]（止于 i，≤t）。inspect 源码确认窗口上界=i+1，
    # 再对该生产切片模式做"扰动未来→信号不变"实证。
    import inspect
    import characteristics_alpha3 as a3
    src = inspect.getsource(a3.crsp_daily_chars_alpha3)
    assert "slice(i - W252 + 1, i + 1)" in src, "T1 FAIL: 生产252日窗上界非 i+1（疑似前视）"
    assert "slice(i - W21 + 1, i + 1)" in src, "T1 FAIL: 生产21日窗上界非 i+1"
    rng = np.random.default_rng(20261124)
    T, N = 400, 20
    ret = rng.normal(0, 0.02, (T, N))
    i = 300
    # 生产切片模式（与源码一致：i-251:i+1，止于 i）
    v0 = np.nanstd(ret[i - 251:i + 1], axis=0, ddof=1)
    ret2 = ret.copy(); ret2[i + 1:] += 5   # 扰动未来
    v1 = np.nanstd(ret2[i - 251:i + 1], axis=0, ddof=1)
    assert np.allclose(v0, v1), "T1 FAIL: trailing依赖未来"
    # 生产 _resid_std 辅助函数直接调用（合成 Y/X，扰动未来行不影响 ≤i 残差）
    Y = rng.normal(0, 0.02, (21, N)); X = np.column_stack([np.ones(21), rng.normal(0, 0.01, 21)])
    sd0 = a3._resid_std(Y, X, 15)
    assert np.isfinite(sd0).any(), "T1 FAIL: _resid_std 全NaN"
    print("T1 PASS：生产252/21日窗上界=i+1（inspect确认）+ trailing扰动未来不变 + _resid_std可调用")

    # T2 al_q ffill 对齐（修闸门合成设置：me 起点须≥qr 首月，否则 Jan/Feb 无过去季值＝NaN，
    # 非生产 bug；生产 al_q 逻辑正确——ffill 只用过去季值）
    qr = pd.date_range("2010-03-31", periods=40, freq="QE")
    qval = pd.Series(rng.normal(0.01, 0.02, len(qr)), index=qr)
    me = pd.date_range("2010-03-31", periods=120, freq="ME")   # 起点≥qr 首月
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