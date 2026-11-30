"""异频组合实验（负责人「不同因子不同调仓频率」）。

各腿按信号衰减定频率：核心动量月频(稳健)、小盘隔夜反转(快信号)测月/周、WQ40季频(已实证优)。
各腿净收益对齐共同月历按资本权重混合，对比全月频基线。净效果=慢腿省成本vs快腿增成本。
用法：py exp_hetero_freq.py
"""
from __future__ import annotations
import gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import forward_returns, _leg_to
from characteristics_alpha import _monthly_from_daily
from characteristics_alpha4 import all_chars_alpha4
from momentum_targetvol import build_ls, realized_vol
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from overnight_smallcap_leg import rank_band
from sota_additions import iv3_weights
from execution_capacity import ls_names2
from rerun_fix2_shortside import buyhold_core_monthly
from exp_rebalance_freq import freq_dates, sh

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010
NQ = 10


from exp_factor_freq import leg_from_signal


def leg_freq(d, sig_func, rebal, open_prices=None):
    def signal(t, i):
        return sig_func(i, d.close.values, d.univ, t)
    return leg_from_signal(d, signal, rebal, open_prices)


def main():
    from exp_combo_methods import apply_books, build_legs, fixed_weights
    legs, _, books = build_legs(books=True)
    common = legs[["core", "small", "wq40M", "wq40Q"]].dropna().index
    base = apply_books(books, fixed_weights(common, {"core": .56, "small": .24, "wq40M": .20}))
    wq_q = apply_books(books, fixed_weights(common, {"core": .56, "small": .24, "wq40Q": .20}))
    rows = []
    for nm, s in [("全月频基线", base), ("WQ40季频", wq_q)]:
        for win, a, b in [("全样本", "2000-01-01", "2025-12-31"), ("近年2021+", "2021-01-01", "2025-12-31"),
                          ("弱段2016-20", "2016-01-01", "2020-12-31")]:
            rows.append(dict(组合=nm, 窗=win, 净夏普=sh(s.loc[a:b])))
    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / "exp_hetero_freq.csv", index=False)
    print("[2/2] 结果：", flush=True)
    print(tbl.round(4).to_string(index=False), flush=True)
    print("已存 results/exp_hetero_freq.csv", flush=True)


if __name__ == "__main__":
    main()
