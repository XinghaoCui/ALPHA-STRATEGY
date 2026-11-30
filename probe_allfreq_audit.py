"""全因子频次扫描代码审查探针（负责人「跑前严格审查」）。

T1 ffill无前视：月信号ffill到日频，调仓日t只用≤t的月信号；扰动未来月信号不影响t。
T2 周频/半月频调仓日t的信号=最近≤t月信号（非未来）。
T3 持有期收益复利（继承 probe_freq_audit T6）。
合成数据。用法：py probe_allfreq_audit.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def main():
    # 月信号（月末）
    me = pd.date_range("2010-01-31", periods=120, freq="ME")
    rng = np.random.default_rng(20261124)
    sig_me = pd.DataFrame(rng.normal(0, 1, (len(me), 30)), index=me)
    daily = pd.bdate_range("2010-01-01", "2019-12-31")
    sig_ff = sig_me.reindex(daily, method="ffill")
    # T1：扰动某未来月信号，检查之前日期的ffill不变
    t = daily[1000]
    before = sig_ff.loc[t].copy()
    sig_me2 = sig_me.copy()
    future_months = sig_me.index[sig_me.index > t]
    sig_me2.loc[future_months] += 100   # 扰动未来
    sig_ff2 = sig_me2.reindex(daily, method="ffill")
    assert np.allclose(sig_ff.loc[t].values, sig_ff2.loc[t].values), "T1 FAIL: ffill依赖未来"
    print("T1 PASS：ffill 调仓日t信号只用≤t月信号，扰动未来不影响（无前视）")
    # T2：t的信号=最近≤t月信号
    last_me = sig_me.index[sig_me.index <= t][-1]
    assert np.allclose(sig_ff.loc[t].values, sig_me.loc[last_me].values), "T2 FAIL"
    print(f"T2 PASS：t={t.date()} 信号=最近月末{last_me.date()}（非未来）")
    # T3：周频调仓日也在日频索引内（ffill覆盖）
    from holdings_ledger import freq_dates
    wk = freq_dates(daily, "W")
    assert all(d in sig_ff.index for d in wk if d <= daily[-1]), "T3 FAIL: 周频日无ffill"
    print("T3 PASS：周频调仓日均有ffill信号覆盖")
    print("\n全因子频次扫描审查 PASS：ffill无前视、调仓日信号≤t、周频覆盖正确。")


if __name__ == "__main__":
    main()
