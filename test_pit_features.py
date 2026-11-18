"""数据层 PIT/特征修复回归闸门（审计 P0-2/P1-M/N/O 防复发测试，合成数据）。

运行：PYTHONIOENCODING=utf-8 py test_pit_features.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_loader import add_avail
from factors import _formation_resid
import overnight_smallcap_leg as ocl
from factors import FactorData


def test_add_avail_rdq_pit():
    df = pd.DataFrame({"gvkey": ["1", "2", "3"],
                       "datadate": pd.to_datetime(["2010-03-31"] * 3),
                       "rdq": [pd.Timestamp("2010-05-10"), pd.Timestamp("2010-11-20"), pd.NaT]})
    a = add_avail(df, "q")
    assert a["avail"].iloc[0] == pd.Timestamp("2010-05-31")
    # 慢公告（rdq−datadate=234日>120）：旧 +4mo 会在 2010-07-31 就用上 → 前视；
    # 修复后 avail=2010-11-30 >= rdq。
    assert a["avail"].iloc[1] == pd.Timestamp("2010-11-30")
    assert a["avail"].iloc[1] >= df["rdq"].iloc[1]
    fb = (df["datadate"].iloc[2] + pd.Timedelta(days=250))
    assert a["avail"].iloc[2] == fb.to_period("M").to_timestamp(how="end").normalize()
    try:
        add_avail(df.drop(columns=["rdq"]), "q")
        raise AssertionError("缺 rdq 必须显式报错")
    except ValueError:
        pass
    aa = add_avail(df[["gvkey", "datadate"]], "a")
    assert aa["avail"].iloc[0] == pd.Timestamp("2010-09-30")
    print("  T1 add_avail 季报 rdq PIT（慢公告不前视/回退250日/缺rdq报错）：PASS", flush=True)


def test_formation_resid_min_obs():
    rng = np.random.default_rng(1)
    T, N, K = 60, 3, 4
    Xf = np.column_stack([np.ones(T), rng.normal(size=(T, K - 1))])
    beta = rng.normal(size=(N, K))
    Yf = Xf @ beta.T + rng.normal(0, 0.01, (T, N))
    Yf[:55, 0] = np.nan          # 股0 形成期仅 5 个有效观测 < min_obs=8
    r = _formation_resid(Yf, Xf, beta, min_obs=8)
    assert np.isnan(r[0]), "形成期观测不足必须 NaN（旧版 min_obs 死参数）"
    assert np.isfinite(r[1]) and np.isfinite(r[2])
    print("  T2 _formation_resid min_obs 生效（稀疏股 NaN）：PASS", flush=True)


def test_rank_band_raw_price():
    dates = pd.DatetimeIndex(["2020-01-31", "2020-02-28"])
    cols = pd.Index([1, 2, 3], name="permno")
    close = pd.DataFrame([[10.0, 10.0, 10.0]] * 2, index=dates, columns=cols)  # adjclose 全≥5
    mcap = pd.DataFrame([[3e6, 2e6, 1e6]] * 2, index=dates, columns=cols)
    univ = pd.DataFrame(True, index=dates, columns=cols)
    d = FactorData(close, close * 0, mcap, close * 0,
                   pd.DataFrame({"mktrf": 0.0, "smb": 0.0, "hml": 0.0, "rf": 0.0}, index=dates),
                   dates, univ)
    # 原始价：股3 仅 $3（<5），但 adjclose=$10（含未来拆股调整）→ 旧版会误纳入
    raw = pd.DataFrame([[10.0, 8.0, 3.0]] * 2, index=dates, columns=cols)
    key = (d.close.index[0], d.close.index[-1], tuple(d.close.columns))
    ocl._PRC_CACHE[key] = raw
    band = ocl.rank_band(d, dates, 0, 3, top=3, min_price=5.0)
    assert band[3].eq(False).all(), "原始价<5 的股票必须被剔除（adjclose 门槛=前视）"
    assert band[1].all() and band[2].all()
    del ocl._PRC_CACHE[key]
    print("  T3 rank_band 原始价门槛（adjclose 未来因子不入门槛）：PASS", flush=True)


if __name__ == "__main__":
    print("[数据层 PIT/特征回归闸门]", flush=True)
    test_add_avail_rdq_pit()
    test_formation_resid_min_obs()
    test_rank_band_raw_price()
    print("全部 PASS ✓", flush=True)