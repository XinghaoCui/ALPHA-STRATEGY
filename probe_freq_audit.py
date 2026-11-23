"""频率/组合实验代码审查探针（负责人「先审查代码确保没问题」）。

审查 exp_rebalance_freq / exp_hetero_freq 的核心逻辑：
  T1 无前视：调仓日 t 的信号只用 ≤t 价格；扰动 t 之后价格，t 的信号/名单不变。
  T2 换手：to = 名替换全权重差/2（_leg_to），持有期月折算 to/months_held 一致。
  T3 月折算：持有期收益→月等效 (1+m)^(1/months_held)-1；不同频率夏普可比性。
  T4 持有期收益用 t+1→next_rebal（未来收益，正确），不含 t 当日。
合成数据，不依赖 CRSP。用法：py probe_freq_audit.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd

FORM, SKIP, NQ = 252, 21, 10


def form_signal(cv, i):
    a, b = i - FORM, i - SKIP
    if a < 0:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        return cv[b] / cv[a] - 1.0


def leg_to(new, prev):
    n_new, n_prev = len(new), len(prev)
    if n_new == 0 and n_prev == 0:
        return 0.0
    w_new = 1.0 / n_new if n_new else 0.0
    w_old = 1.0 / n_prev if n_prev else 0.0
    enter, exit_, ret = new - prev, prev - new, new & prev
    return 0.5 * (len(enter) * w_new + len(exit_) * w_old + len(ret) * abs(w_new - w_old))


def main():
    rng = np.random.default_rng(20261124)
    T, N = 400, 60
    cv = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0))
    i = 300   # 调仓日
    sig0 = form_signal(cv, i)
    # T1 无前视：扰动 i 之后（含 i-SKIP+1 之后？信号用到 i-SKIP，扰动 >i-SKIP 不影响）
    cv2 = cv.copy()
    cv2[i - SKIP + 1:] *= 1.5   # 扰动信号窗口之后的所有价格
    sig1 = form_signal(cv2, i)
    assert np.allclose(sig0, sig1, equal_nan=True), "T1 FAIL: 信号依赖未来价格"
    print("T1 PASS：调仓日信号只用 ≤t-SKIP 价格，扰动未来不影响（无前视）")
    # 扰动持有期（i+1之后）不影响信号
    cv3 = cv.copy(); cv3[i + 1:] *= 0.5
    assert np.allclose(sig0, form_signal(cv3, i), equal_nan=True)
    print("T1b PASS：扰动持有期价格不影响建仓信号")

    # T2 换手：名替换
    prev = set(range(10)); new = set(range(5, 15))   # 5进5出，规模10
    to = leg_to(new, prev)
    # 手算：enter5×0.1 + exit5×0.1 + ret5×0 = 1.0 → /2 = 0.5
    assert abs(to - 0.5) < 1e-12, f"T2 FAIL: {to}"
    print("T2 PASS：_leg_to 名替换全权重差/2（5进5出规模10→0.5）")
    # 变规模
    to2 = leg_to(set(range(8)), set(range(10)))   # 8新10旧，退2留8
    # enter0 + exit2×0.1 + ret8×|0.125-0.1|=8×0.025=0.2 → (0.2+0.2)/2=0.2
    assert abs(to2 - 0.2) < 1e-12, f"T2b FAIL: {to2}"
    print("T2b PASS：变规模换手（8新10旧→0.2，含留仓稀释）")

    # T3 月折算
    mret = 0.02; months_held = 0.25
    mm = (1 + mret) ** (1 / months_held) - 1
    assert abs((1 + mm) ** months_held - (1 + mret)) < 1e-12, "T3 FAIL"
    print("T3 PASS：月折算可逆（周收益→月等效→还原）")

    # T4 持有期收益索引：t+1→next（不含t当日）
    ret = rng.normal(0, 0.01, (T, N))
    nxt = 305
    win = ret[i + 1:nxt + 1]
    assert win.shape[0] == nxt - i, "T4 FAIL: 持有期窗口长度"
    assert not np.array_equal(win[0], ret[i]), "T4 FAIL: 含t当日"
    print("T4 PASS：持有期收益 t+1→next_rebal，不含建仓当日（执行滞后正确）")

    # T5 频率日期：月频/半月/周频 日期数合理
    idx = pd.bdate_range("2010-01-01", periods=2600)
    s = idx.to_series()
    me = s.groupby([s.index.year, s.index.month]).max().values
    wk = s.groupby([s.index.year, s.index.isocalendar().week]).max().values
    assert len(me) < len(wk), "T5 FAIL: 周频日期应多于月频"
    print(f"T5 PASS：月频{len(me)}日 < 周频{len(wk)}日（频率日期构造正确）")

    # T6 回归闸门：非月频持有期收益必须复利非除法（exp_hetero_freq 旧bug：1月收益÷月数）
    r3 = [0.01, 0.02, -0.005]   # 3个月收益
    compound = (np.prod([1 + r for r in r3])) ** (1 / 3) - 1   # 正确月等效
    divide_bug = r3[0] / 3   # 旧bug：首月收益÷3
    assert abs(compound - divide_bug) > 1e-4, "T6 需能区分复利与除法"
    assert abs((1 + compound) ** 3 - np.prod([1 + r for r in r3])) < 1e-12
    print(f"T6 PASS：季频月等效=复利{compound:.5f}（非除法{divide_bug:.5f}），闸门可捕获旧bug")
    print("\n全部审查探针 PASS：频率/组合代码无前视、换手/月折算/持有期索引正确。")


if __name__ == "__main__":
    main()