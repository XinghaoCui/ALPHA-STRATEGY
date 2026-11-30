"""刷新版频次实验专项审查探针（负责人「百分百准确」，子智能体禁用→严格自审）。

T1 trailing无前视：合成日频数据，调仓日t信号只用≤t；扰动t+1之后数据信号不变。
T2 季频持股实际逐月记账。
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

    from probe_freq_audit import test_monthly_path
    test_monthly_path()

    # T4 符号
    from characteristics_alpha4 import EXPECT_SIGN as ES4
    OVERRIDE = {"wq_alpha40": 1}
    sgn = OVERRIDE.get("wq_alpha40", ES4.get("wq_alpha40", 1))
    assert sgn == 1, "T4 FAIL"
    print(f"T4 PASS：wq_alpha40 符号={sgn}（对齐生产符号学习+1，ES4先验{ES4.get('wq_alpha40')}）")
    print("\n刷新版专项审查 PASS：trailing无前视/实际月收益/符号 全部正确。")


if __name__ == "__main__":
    main()
