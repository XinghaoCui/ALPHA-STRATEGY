"""全因子周频/半月频扫描（负责人「所有有价值因子按周频半月频跑一遍」）。

所有有价值因子（动量族+alpha3/4★候选+关键基本面+小盘隔夜）× {月M/半月SM/周W}。
统一月信号 ffill 到调仓日（隔离纯调仓频率/换手效应，信号本身月更）。
各因子独立 LS 净夏普（含换手成本），全样本/近年/弱段。用法：py exp_allfactor_freq.py
"""
from __future__ import annotations
import gc
from pathlib import Path
import numpy as np
import pandas as pd

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from characteristics_alpha import _monthly_from_daily
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4, EXPECT_SIGN as ES4
from overnight_smallcap_leg import frozen_signal_at_decisions
from exp_factor_freq import leg_from_signal
from exp_rebalance_freq import freq_dates, sh

R = Path(__file__).resolve().parent / "results"


def main():
    print("[1/2] 数据 + 全因子信号 ...", flush=True)
    from overnight_smallcap_leg import decision_pools
    d = prepare(None, None, top_univ=3000)
    dated_univ, dated_band = decision_pools(d, d.rebal.union(freq_dates(d.close.index, "SM")).union(freq_dates(d.close.index, "W")))
    act = dated_univ.columns
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    g3 = all_chars_alpha3(d)
    g4 = all_chars_alpha4(d)
    sigs = {}
    # 动量族
    sigs["raw_momentum"] = raw_momentum(d).where(d.univ)
    # alpha3 有价值因子（定向）
    for nm in ["net_equity_iss", "idio_vol", "max_ret", "low_vol", "range_vol", "high52w",
               "realized_skew", "amihud", "f_score", "asset_growth", "wq_alpha12"]:
        if nm in g3:
            sigs[nm] = (ES3[nm] * g3[nm]).where(d.univ)
    # alpha4 有价值因子
    for nm in ["quiet_mom", "intra_mom", "pv_diverge", "to_split_rev", "wq_alpha40"]:
        if nm in g4:
            sigs[nm] = (ES4.get(nm, 1) * g4[nm]).where(d.univ)
    del g3, g4; gc.collect()
    # 小盘隔夜反转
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
    sigs["小盘隔夜反转"] = -on_mom
    del on, on_m, onv; gc.collect()

    me = d.rebal
    sm = freq_dates(d.close.index, "SM")
    wk = freq_dates(d.close.index, "W")
    # 多路并行：argv[1]=组号(0/1/2)，把因子分3组；缺省跑全部
    import sys
    items = list(sigs.items())
    if len(sys.argv) > 1:
        g = int(sys.argv[1]); ng = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        items = [it for k, it in enumerate(items) if k % ng == g]
    d.univ = dated_univ
    rows = []
    for fname, sig in items:
        eligible = dated_band if fname == "小盘隔夜反转" else dated_univ
        sig_ff = frozen_signal_at_decisions(sig, eligible.index, eligible)
        def sig_at(t, i, _ff=sig_ff):
            return _ff.loc[t].values if t in _ff.index else None
        for flab, rebal in [("M", me), ("SM", sm), ("W", wk)]:
            net = leg_from_signal(d, sig_at, rebal, open_prices=op if fname == "小盘隔夜反转" else None)
            rows.append(dict(因子=fname, 频率=flab,
                             全样本=sh(net), 近年=sh(net.loc["2021-01-01":]),
                             弱段=sh(net.loc["2016-01-01":"2020-12-31"])))
        print(f"  {fname} M/SM/W 完成", flush=True)
    tbl = pd.DataFrame(rows)
    _suf = f"_g{sys.argv[1]}" if len(sys.argv) > 1 else ""
    tbl.to_csv(R / f"exp_allfactor_freq{_suf}.csv", index=False)
    print(f"[2/2] 组{_suf or '全'} 因子×频率 净夏普（全样本）：", flush=True)
    piv = tbl.pivot(index="因子", columns="频率", values="全样本")
    print(piv.round(4).to_string(), flush=True)
    print(f"\n近年2021+：", flush=True)
    print(tbl.pivot(index="因子", columns="频率", values="近年").round(4).to_string(), flush=True)
    print(f"已存 results/exp_allfactor_freq{_suf}.csv", flush=True)


if __name__ == "__main__":
    main()
