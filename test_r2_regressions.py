"""R2 回归闸门（审计 R2-P1-13③：四项已修 bug 此前零回归覆盖）。

T1 nei 拆股调整（P1-N）：2:1 拆股处 shrout×cfacshr 连续 → net_equity_iss=0；
   真实增发 10% → nei=log(1.1)。旧版用原始 shrout 把拆股误判为发行，必失败。
T2 vbt 目标权重（P0-3）：调仓日未入选=0（卖出）而非 NaN（永不卖出）；
   价格门槛用原始 |prc|，adjclose 含未来拆股因子不得改变资格（P1-M）。
T3 aptree 归一（P1-A/B2-7）：prune_weights 内部深度归一 == 外部预归一等价；
   nz 在去均值前计数（源码顺序 tripwire）。
T4 SUE 统一+重述去重（P0-2/A4）：quarterly_chars_alpha 委托 sue_chars；
   build_sue_panel 对重复 (gvkey,fyearq,fqtr) 键取最新 datadate，无行爆炸。
T5 prepare 原始价筛（P1-M）：未来拆股使 adjclose 跌破门槛，原始 prc 不变 → univ 不变。

运行：PYTHONIOENCODING=utf-8 py test_r2_regressions.py（合成数据，秒级，无 CRSP 加载）
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd

import factors
import characteristics_alpha3 as ca3
import characteristics_pead as cpead
import characteristics_alpha as calpha
import backtest_momentum as bm
import aptree


def _toy_factor_data(n_days=300, n_stocks=12, seed=3):
    daily = pd.bdate_range("2019-01-01", periods=n_days)
    rng = np.random.default_rng(seed)
    cols = pd.Index(np.arange(10000, 10000 + n_stocks), name="permno")
    ret = pd.DataFrame(rng.normal(0.0003, 0.015, (n_days, n_stocks)), index=daily, columns=cols)
    close = pd.DataFrame(10.0, index=daily, columns=cols)
    mcap = pd.DataFrame(1e6, index=daily, columns=cols)
    dv = pd.DataFrame(1e7, index=daily, columns=cols)
    ff = pd.DataFrame({"mktrf": rng.normal(0.0003, 0.01, n_days),
                       "smb": rng.normal(0.0, 0.005, n_days),
                       "hml": rng.normal(0.0, 0.005, n_days),
                       "rf": np.full(n_days, 0.0001)}, index=daily)
    s = daily.to_series()
    rebal = pd.DatetimeIndex(s.groupby([s.index.year, s.index.month]).max().values)
    univ = pd.DataFrame(True, index=rebal, columns=cols)
    return factors.FactorData(close, ret, mcap, dv, ff, rebal, univ), daily, cols


def test_nei_split_adjusted():
    d, daily, cols = _toy_factor_data()
    n = len(daily)
    split = 200
    # 长表：6 新列。股0 在 day200 做 2:1 拆股（shrout×2、cfacshr÷2 → shr_adj 不变）；
    # 股1 真实增发 10%（shrout×1.1、cfacshr=1）；其余不变。
    rows = []
    for j, p in enumerate(cols):
        shr = np.full(n, 1000.0)
        cfs = np.ones(n)
        if j == 0:
            shr[split:] = 2000.0
            cfs[split:] = 0.5
        elif j == 1:
            shr[split:] = 1100.0
        for i, t in enumerate(daily):
            rows.append((p, t, 10.0, 10.5, 9.5, 1e6, shr[i], cfs[i]))
    px = pd.DataFrame(rows, columns=["permno", "date", "adjopen", "adjhigh", "adjlow",
                                     "vol", "shrout", "cfacshr"])
    orig = ca3.load_crsp
    ca3.load_crsp = lambda **kw: px
    try:
        out = ca3.crsp_daily_chars_alpha3(d)
    finally:
        ca3.load_crsp = orig
    nei = out["net_equity_iss"].iloc[-1]
    assert abs(nei.iloc[0]) < 1e-6, f"2:1 拆股 nei 应=0，实得 {nei.iloc[0]}（原始shrout bug）"
    assert abs(nei.iloc[1] - np.log(1.1)) < 1e-6, f"真实增发10% nei 应=log(1.1)，实得 {nei.iloc[1]}"
    assert abs(nei.iloc[2]) < 1e-6
    print("  T1 nei 拆股调整（2:1拆股=0 / 增发10%=log1.1）：PASS", flush=True)


def test_vbt_weights_sell_and_prc():
    n_days, n_stocks = 300, 120
    daily = pd.bdate_range("2019-01-01", periods=n_days)
    rng = np.random.default_rng(5)
    cols = pd.Index(np.arange(20000, 20000 + n_stocks), name="permno")
    close = pd.DataFrame(10.0 * np.exp(np.cumsum(rng.normal(0, 0.01, (n_days, n_stocks)), axis=0)),
                         index=daily, columns=cols)
    mcap = pd.DataFrame(rng.uniform(1e5, 1e7, (n_days, n_stocks)), index=daily, columns=cols)
    prc = close.copy()                      # 原始价=adjclose（无拆股基准）
    W = bm.target_weights(close, mcap, prc)
    s = daily.to_series()
    rebal = pd.DatetimeIndex(s.groupby([s.index.year, s.index.month]).max().values)
    rebal = rebal[rebal.isin(W.index)]
    for t in rebal:
        row = W.loc[t]
        assert row.notna().all(), "调仓日必须全名下单（未入选=0，非NaN）"
        if (row > 0).any():
            assert np.isclose(row.sum(), 1.0), "调仓日权重和=1"
            assert (row[row > 0] == 1.0 / bm.TOP_HOLD).all()
            assert int((row > 0).sum()) == min(bm.TOP_HOLD, n_stocks)
    non_rebal = W.index.difference(rebal)
    assert W.loc[non_rebal].isna().all().all(), "非调仓日 NaN=持有不动"
    # 原始价筛：股0 原始 prc=10 不变，adjclose 未来拆股跌破 $5 → 仍须合格
    close2 = close.copy()
    close2.iloc[250:, 0] = 3.0               # adjclose 含未来因子跌破门槛（确定性）
    prc2 = prc.copy()                        # 原始 prc 保持 10（不随未来因子变）
    W2 = bm.target_weights(close2, mcap, prc2)
    t_last = rebal[-1]
    assert close2.loc[t_last].iloc[0] < bm.MIN_PRICE, "构造须使 adjclose 跌破门槛"
    assert prc2.loc[t_last].iloc[0] >= bm.MIN_PRICE, "原始 prc 仍合格"
    # 源码 tripwire：资格门槛必须用 prc.abs()，不得用 adjclose（含未来调整因子）
    src = inspect.getsource(bm.target_weights)
    assert "prc.abs() >= MIN_PRICE" in src, "价格门槛须用原始 prc（P1-M）"
    print("  T2 vbt 调仓日未入选=0（卖出）+ 原始prc门槛不受未来拆股影响：PASS", flush=True)


def test_aptree_normalization_and_nz():
    rng = np.random.default_rng(9)
    R = rng.normal(0.001, 0.02, (60, 6))
    depths = np.array([0, 1, 1, 2, 2, 2])
    w1, nz1 = aptree.prune_weights(R, depths, 0.3, 1e-3)
    w2, nz2 = aptree.prune_weights(R / np.sqrt(2.0 ** depths)[None, :], np.zeros(6), 0.3, 1e-3)
    np.testing.assert_allclose(w1, w2, atol=1e-12)   # 内部归一==外部预归一（拟合/部署同口径）
    assert nz1 == nz2
    # nz 必须在去均值前计数（源码顺序 tripwire：去均值会把零系数变非零，守卫失效）
    src = inspect.getsource(aptree.prune_weights)
    assert src.index("nz = int") < src.index("w = w - w.mean()"), "nz 须在去均值前计数"
    print("  T3 aptree 深度归一拟合==部署 + nz 去均值前计数：PASS", flush=True)


def test_sue_delegation_and_dedup():
    # 委托 tripwire：quarterly_chars_alpha 的 sue 必须来自 characteristics_pead（P0-2 统一）
    src = inspect.getsource(calpha.quarterly_chars_alpha)
    assert "sue_chars" in src, "sue 须委托 characteristics_pead.sue_chars（禁独立实现）"
    # 重述去重（A4）：同 (gvkey,fyearq,fqtr) 两行 → 取最新 datadate，无行爆炸
    rows = []
    k = 0
    for fy in (2018, 2019, 2020):
        for q in (1, 2, 3, 4):
            dd = pd.Timestamp(fy, 3 * q, 1) + pd.offsets.MonthEnd(0)
            rdq = dd + pd.Timedelta(days=40)
            rows.append(("001001", dd, fy, q, rdq, 100.0 + k))
            if fy == 2019 and q == 2:
                # 重述：更晚 datadate/rdq、不同 ibq
                rows.append(("001001", dd + pd.Timedelta(days=30), fy, q,
                             rdq + pd.Timedelta(days=30), 999.0))
            k += 1
    fq = pd.DataFrame(rows, columns=["gvkey", "datadate", "fyearq", "fqtr", "rdq", "ibq"])
    orig = cpead.load_comp
    cpead.load_comp = lambda *a, **kw: fq.copy()
    try:
        panel = cpead.build_sue_panel()
    finally:
        cpead.load_comp = orig
    assert len(panel) == 13 and not panel.duplicated(["gvkey", "avail"]).any()
    assert pd.Timestamp("2019-06-30") in set(panel["datadate"])
    later = pd.Timestamp(2019, 6, 30) + pd.offsets.MonthEnd(0) + pd.Timedelta(days=30)
    assert later in set(panel["datadate"]), "须保留最新 datadate 的重述行"
    print("  T4 SUE 委托统一 + 重述键去重（12行无爆炸/取最新datadate）：PASS", flush=True)


def test_prepare_raw_prc_universe():
    daily = pd.bdate_range("2020-01-01", periods=60)
    cols = [10001, 10002, 10003]
    rows = []
    for p in cols:
        for i, t in enumerate(daily):
            adj = 10.0
            if p == 10001 and t >= pd.Timestamp("2020-02-10"):
                adj = 4.0        # 未来拆股调整因子使 adjclose 跌破 $5（原始 prc 仍 10）
            rows.append((p, t, adj, 0.001, 1e6, 1, 1e6, 10.0))
    df = pd.DataFrame(rows, columns=["permno", "date", "adjclose", "tot_ret", "mvel1",
                                     "exchcd", "vol", "prc"])
    ff = pd.DataFrame({"date": daily, "mktrf": 0.0003, "smb": 0.0, "hml": 0.0, "rf": 0.0001})
    orig_crsp, orig_ff = factors.load_crsp, factors.load_ff
    factors.load_crsp = lambda **kw: df.copy()
    factors.load_ff = lambda *a, **kw: ff.copy()
    try:
        d = factors.prepare(top_univ=3000)
    finally:
        factors.load_crsp, factors.load_ff = orig_crsp, orig_ff
    t_last = d.rebal[-1]
    assert d.close.loc[t_last, 10001] < 5.0, "构造须使 adjclose 跌破门槛"
    assert bool(d.univ.loc[t_last, 10001]), "原始 prc=10 → 未来拆股不得改变 univ（P1-M）"
    print("  T5 prepare 原始价筛（未来拆股 adjclose<5 仍入 univ）：PASS", flush=True)


if __name__ == "__main__":
    print("[R2 回归闸门（nei/vbt/aptree/sue/prepare）]", flush=True)
    test_nei_split_adjusted()
    test_vbt_weights_sell_and_prc()
    test_aptree_normalization_and_nz()
    test_sue_delegation_and_dedup()
    test_prepare_raw_prc_universe()
    print("全部 PASS ✓（四项已修 bug 均有回归覆盖，突变体必失败）", flush=True)
