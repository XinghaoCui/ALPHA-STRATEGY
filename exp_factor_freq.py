"""各因子最佳频次实验（负责人「多路并行找各因子+IPCA最佳频次」）。

机制：价量信号(动量/隔夜反转)可按任意频率刷新→测M/SM/W；
      基本面信号(WQ40/净股权融资)月/季更→提频纯增成本→测M/Q(更慢省成本)。
各因子独立 LS 净夏普（含换手成本），全样本/近年/弱段。找各因子最优频次。
IPCA 为慢风险模型（月频组合），频次实验以信号因子为主。
用法：py exp_factor_freq.py
"""
from __future__ import annotations
import gc
from pathlib import Path
import numpy as np
import pandas as pd

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import _leg_to
from characteristics_alpha import _monthly_from_daily
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4
from overnight_smallcap_leg import frozen_signal_at_decisions
from exp_rebalance_freq import freq_dates, sh

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010
NQ = 10
FORM, SKIP = 252, 21


from holdings_ledger import book_series, monthly_book


def leg_from_signal(d, sig_at, rebal, open_prices=None):
    book = monthly_book(d, sig_at, rebal, C10, open_prices)
    return book_series(book, C10)["net"]


def main():
    print("[1/2] 数据 + 信号 ...", flush=True)
    from overnight_smallcap_leg import decision_pools
    d = prepare(None, None, top_univ=3000)
    dated_univ, dated_band = decision_pools(d, d.rebal.union(freq_dates(d.close.index, "SM")).union(freq_dates(d.close.index, "W")))
    act = dated_univ.columns
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    cv = d.close.values
    # 动量信号（任意日刷新）
    def sig_mom(t, i):
        a, b = i - FORM, i - SKIP
        if a < 0:
            return None
        with np.errstate(invalid="ignore", divide="ignore"):
            return cv[b] / cv[a] - 1.0
    # 小盘隔夜反转（月信号，周频用最近月值）
    with np.errstate(divide="ignore", invalid="ignore"):
        on = op / d.close.shift(1) - 1.0
    on_m = _monthly_from_daily(d, on); onv = on_m.values
    on_mom = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        if j < 13:
            continue
        block = onv[j - 12:j]; cnt = (~np.isnan(block)).sum(0)
        cum = np.nanprod(1.0 + block, axis=0) - 1.0; cum[cnt < 8] = np.nan
        on_mom.iloc[j] = cum
    sigS_ff = frozen_signal_at_decisions(-on_mom, dated_band.index, dated_band)
    def sig_small(t, i):
        return sigS_ff.loc[t].values if t in sigS_ff.index else None
    # WQ40 / 净股权融资（月/季信号）
    g4 = all_chars_alpha4(d); w40 = g4["wq_alpha40"].where(d.univ)
    g3 = all_chars_alpha3(d)
    neiss = (ES3["net_equity_iss"] * g3["net_equity_iss"]).where(d.univ)
    del g4, g3, on, on_m, onv; gc.collect()
    w40_ff = w40.reindex(d.close.index, method="ffill")
    neiss_ff = neiss.reindex(d.close.index, method="ffill")
    def sig_w40(t, i):
        return w40_ff.loc[t].values if t in w40_ff.index else None
    def sig_neiss(t, i):
        return neiss_ff.loc[t].values if t in neiss_ff.index else None

    me = d.rebal
    sm = freq_dates(d.close.index, "SM")
    wk = freq_dates(d.close.index, "W")
    qr = me[me.month % 3 == 0]
    factors = {
        "动量": (sig_mom, [("M", me), ("SM", sm), ("W", wk)]),
        "小盘隔夜": (sig_small, [("M", me), ("SM", sm), ("W", wk)]),
        "WQ40": (sig_w40, [("M", me), ("Q", qr)]),
        "净股权融资": (sig_neiss, [("M", me), ("Q", qr)]),
    }
    d.univ = dated_univ
    rows = []
    for fname, (sf, freqs) in factors.items():
        for flab, rebal in freqs:
            net = leg_from_signal(d, sf, rebal, open_prices=op if fname == "小盘隔夜" else None)
            for win, a, b in [("全样本", "2000-01-01", "2025-12-31"), ("近年2021+", "2021-01-01", "2025-12-31"),
                              ("弱段2016-20", "2016-01-01", "2020-12-31")]:
                rows.append(dict(因子=fname, 频率=flab, 窗=win, 净夏普=sh(net.loc[a:b])))
            print(f"  {fname} {flab} 完成", flush=True)
    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / "exp_factor_freq.csv", index=False)
    print("[2/2] 各因子×频率 净夏普：", flush=True)
    piv = tbl.pivot_table(index=["因子", "频率"], columns="窗", values="净夏普")
    print(piv.round(4).to_string(), flush=True)
    print("已存 results/exp_factor_freq.csv", flush=True)


if __name__ == "__main__":
    main()
