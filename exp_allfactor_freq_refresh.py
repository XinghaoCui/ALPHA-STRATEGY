"""全因子频次扫描·刷新版（负责人「每个调仓日都要用日频信号刷新」）。

修正 ffill 版方法学错误：价量因子在每个调仓日用最新日频数据重算信号（非只调仓不刷新）。
按频次重建 d_freq.rebal，all_chars_alpha3/alpha4 在那些日子重新计算→信号刷新。
基本面因子（净股权融资/资产增长/F分数）数据月/季更，刷新仍受数据可得性限制（标注）。
argv[1]=freq(M/SM/W)。3路并行。用法：py exp_allfactor_freq_refresh.py W
"""
from __future__ import annotations
import gc
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4, EXPECT_SIGN as ES4
from overnight_smallcap_leg import rank_band
from exp_factor_freq import leg_from_signal
from exp_rebalance_freq import freq_dates, sh

R = Path(__file__).resolve().parent / "results"
# wq_alpha40 生产用符号学习+1（ES4先验-1反向），此处用+1对齐生产
SIGN_OVERRIDE = {"wq_alpha40": 1}


def main():
    freq = sys.argv[1] if len(sys.argv) > 1 else "M"
    print(f"[1/2] 数据 + {freq} 频次刷新信号 ...", flush=True)
    from overnight_smallcap_leg import decision_pools
    d = prepare(None, None, top_univ=3000)
    dated_univ, dated_band = decision_pools(d, d.rebal.union(freq_dates(d.close.index, freq)))
    act = dated_univ.columns
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    px = load_crsp(columns=["permno", "date", "adjopen", "adjhigh", "adjlow"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index().reindex(index=d.close.index, columns=d.close.columns)
    del px; gc.collect()
    # 频次 rebal
    if freq == "M":
        rebal = d.rebal
    else:
        rebal = freq_dates(d.close.index, freq)
    rebal = pd.DatetimeIndex([t for t in rebal if t in d.close.index])
    # 根因修复：bool univ 经 reindex(日频)引入 NaN→dtype 退化为 object，ffill/fillna 不恢复，
    # 致下游 qmj_safety 的 (u & isfinite) 成 object 数组、b[ok] IndexError。显式 astype(bool)。
    univ_ff = dated_univ.loc[rebal]
    assert univ_ff.dtypes.eq(bool).all(), "univ_ff 必须全 bool（防 object 索引崩溃）"
    d_freq = FactorData(d.close, d.ret, d.mcap, d.dollarvol, d.ff, rebal, univ_ff)
    # 刷新特征（在 rebal 日子重算）
    g3 = all_chars_alpha3(d_freq)
    g4 = all_chars_alpha4(d_freq)
    sigs = {}
    sigs["raw_momentum"] = raw_momentum(d_freq).where(univ_ff)
    for nm in ["net_equity_iss", "idio_vol", "max_ret", "low_vol", "range_vol", "high52w",
               "realized_skew", "amihud", "f_score", "asset_growth", "wq_alpha12"]:
        if nm in g3:
            sigs[nm] = (ES3[nm] * g3[nm]).where(univ_ff)
    for nm in ["quiet_mom", "intra_mom", "pv_diverge", "to_split_rev", "wq_alpha40"]:
        if nm in g4:
            sgn = SIGN_OVERRIDE.get(nm, ES4.get(nm, 1))
            sigs[nm] = (sgn * g4[nm]).where(univ_ff)
    del g3, g4; gc.collect()
    # 小盘隔夜反转（P1-1 修复：固定 252 日回看，跨频可比 + 逐调仓日刷新）
    # 旧版 onv[j-12:j] 按 rebal 期数回看：W 档 12 周≈3 月、SM 档 12 半月≈6 月，与 M 档 12 月
    # 不是同一因子（定义随频率缩水）。改用固定 252 交易日隔夜收益复利，止于 t（≤t 无前视）。
    with np.errstate(divide="ignore", invalid="ignore"):
        on = op / d.close.shift(1) - 1.0
    onv_d = on.values
    cnt_d = (~np.isnan(onv_d)).astype(float)
    log1p_on = np.log1p(np.where(np.isnan(onv_d), 0.0, onv_d))
    roll_sum = pd.DataFrame(log1p_on, index=d.close.index).rolling(252, min_periods=120).sum().values
    roll_cnt = pd.DataFrame(cnt_d, index=d.close.index).rolling(252, min_periods=120).sum().values
    on_mom = pd.DataFrame(np.nan, index=rebal, columns=d.close.columns)
    for j in range(len(rebal)):
        i = d.close.index.get_loc(rebal[j])
        cum = np.expm1(roll_sum[i])
        cum[roll_cnt[i] < 120] = np.nan
        on_mom.iloc[j] = np.where(univ_ff.iloc[j].values, cum, np.nan)
    band = dated_band.loc[rebal]
    sigs["小盘隔夜反转"] = (-on_mom).where(band)
    del on, onv_d, log1p_on, roll_sum, roll_cnt; gc.collect()

    rows = []
    for fname, sig in sigs.items():
        def sig_at(t, i, _s=sig):
            return _s.loc[t].values if t in _s.index else None
        net = leg_from_signal(d_freq, sig_at, rebal, open_prices=op if fname == "小盘隔夜反转" else None)
        rows.append(dict(因子=fname, 频率=freq,
                         全样本=sh(net), 近年=sh(net.loc["2021-01-01":]),
                         弱段=sh(net.loc["2016-01-01":"2020-12-31"])))
        print(f"  {fname} {freq} 完成", flush=True)
    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / f"exp_allfreq_refresh_{freq}.csv", index=False)
    print(f"[2/2] {freq} 刷新版净夏普：", flush=True)
    print(tbl.round(4).to_string(index=False), flush=True)
    print(f"已存 results/exp_allfreq_refresh_{freq}.csv", flush=True)


if __name__ == "__main__":
    main()
