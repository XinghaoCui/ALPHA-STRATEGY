"""OLS+IPCA协方差分散腿 独立/滚动验证（采纳前最后关）。

cand_ipca_krobust 显示 OLS期望+IPCA协方差 20%稀释 Δ+0.175 CI排除0、弱段1.053。
本实验检验增量跨时段稳健性（非靠某一段）：
  ① 滚动60月窗：每窗 旗舰+20%OLS_IPCA vs 基线 夏普差，看一致性。
  ② 子时段：2010-15/2016-20/2021-25 分段增量。
  ③ 扩展窗：前半选权重→后半测试（简化：固定20%权重看后半OOS）。
IPCA本身2010+已是OOS（训练pre-2010）；此处验组合增量时段稳健。
用法：py rerun_ipca_validation.py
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
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4
from momentum_targetvol import build_ls, realized_vol
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom
from overnight_smallcap_leg import rank_band
from sota_additions import iv3_weights
from execution_capacity import ls_names2
from rerun_fix2_shortside import buyhold_core_monthly
from rerun_ipca_leg import sh

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010


def main():
    print("[1/2] 旗舰 + OLS+IPCA ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    fos = pd.read_csv(R / "flagship_opt_series_u3000.csv", index_col=0, parse_dates=True)
    wm_iv = fos["wm_iv"]; del fos; gc.collect()
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    del g3; gc.collect()
    _, ls_m, _ = build_ls(d, zm); _, ls_i, _ = build_ls(d, zi); _, ls_h, _ = build_ls(d, zh52)
    w3 = iv3_weights({"m": ls_m, "i": ls_i, "h": ls_h}, 36, 0.6)
    compB2 = zm.mul(w3["m"], axis=0) + zi.fillna(0).mul(w3["i"], axis=0) + zh52.fillna(0).mul(w3["h"], axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        on = op / d.close.shift(1) - 1.0
    on_m = _monthly_from_daily(d, on); onv = on_m.values
    on_mom = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        if j < 13:
            continue
        block = onv[j - 12:j]; cnt = (~np.isnan(block)).sum(0)
        cum = np.nanprod(1.0 + block, axis=0) - 1.0; cum[cnt < 8] = np.nan
        on_mom.iloc[j] = np.where(d.univ.iloc[j].values, cum, np.nan)
    band = rank_band(d, d.rebal, 1000, 3000, top=3000)
    sigS = (-on_mom).where(band)
    rpos = [d.close.index.get_loc(t) for t in d.rebal]; opv = op.values
    fo_arr = np.full((len(d.rebal), opv.shape[1]), np.nan, dtype=np.float32)
    for k in range(len(d.rebal) - 1):
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        if b >= opv.shape[0]:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            fo_arr[k] = opv[b] / opv[a] - 1.0
    fwd_open = pd.DataFrame(fo_arr, index=d.rebal, columns=d.close.columns)
    g4 = all_chars_alpha4(d); w40 = g4["wq_alpha40"].where(d.univ)
    fwd40 = forward_returns(d)
    del g4, on, on_m, on_mom, onv, opv, fo_arr, ls_m, ls_i, ls_h; gc.collect()
    bh_monthly, bh_to = buyhold_core_monthly(d, compB2)
    mk, beta = hedge_series(bh_monthly, d, args.beta_win)
    _, _, dailyB = ls_names2(d, compB2, with_daily=True)
    sigma = realized_vol(dailyB, bh_monthly.index, args.window)
    lev = (args.target / sigma).clip(upper=args.cap).where(sigma.notna(), 1.0)
    core_net = (bh_monthly - beta * mk) * lev - 2 * C10 * bh_to.reindex(bh_monthly.index).fillna(0) * lev
    def leg_net(sig, fwdm):
        res = ls_names2(d, sig, stock_monthly=fwdm, pit_selection=True, fallback_monthly=fwd40)
        g = res[0]
        t = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in res[1]], index=g.index)
        return g - 2 * C10 * t
    gS = leg_net(sigS, fwd_open); gW = leg_net(w40, fwd40)
    idx = core_net.dropna().index
    def al(x):
        return pd.Series(x).reindex(idx)
    cb = al(core_net); gS = al(gS); gW = al(gW)
    base = 0.56 * cb + 0.24 * gS + 0.20 * gW
    r10 = pd.read_csv(R / "ipca_full_returns_20100101.csv", index_col=0, parse_dates=True)
    ch10 = pd.read_csv(R / "ipca_full_choice_20100101.csv", index_col=0)
    olscov = r10["OLS期望+IPCA协方差"]
    to = float(ch10.loc["OLS期望+IPCA协方差", "换手"])
    ip = al(olscov - 2 * C10 * to)
    combo = 0.80 * base + 0.20 * ip
    common = base.dropna().index.intersection(combo.dropna().index)
    base, combo, ip = base.loc[common], combo.loc[common], ip.loc[common]

    print("[2/2] 滚动 + 子时段 + 扩展 ...", flush=True)
    # 子时段
    rows = []
    for lab, a, b in [("2010-15", "2010-01-01", "2015-12-31"), ("2016-20", "2016-01-01", "2020-12-31"),
                      ("2021-25", "2021-01-01", "2025-12-31"), ("全2010+", "2010-01-01", "2025-12-31")]:
        bb = base.loc[a:b]; cc = combo.loc[a:b]
        rows.append(dict(窗=lab, 月数=len(bb.dropna()), 基线夏普=sh(bb), 组合夏普=sh(cc), Δ=sh(cc) - sh(bb)))
    seg = pd.DataFrame(rows)
    print(seg.round(4).to_string(index=False), flush=True)
    # 滚动60月
    roll = []
    for i in range(60, len(common), 12):
        win = common[i - 60:i]
        bb = base.loc[win]; cc = combo.loc[win]
        roll.append(dict(止=str(win[-1].date()), 基线=sh(bb), 组合=sh(cc), Δ=sh(cc) - sh(bb)))
    roll = pd.DataFrame(roll)
    n_pos = int((roll["Δ"] > 0).sum())
    print(f"\n滚动60月窗 {len(roll)}个，Δ>0 占 {n_pos}/{len(roll)}；Δ均值 {roll['Δ'].mean():+.4f}，范围[{roll['Δ'].min():+.3f},{roll['Δ'].max():+.3f}]", flush=True)
    # 扩展：前半vs后半
    mid = common[len(common) // 2]
    h1b, h1c = base.loc[:mid], combo.loc[:mid]
    h2b, h2c = base.loc[mid:], combo.loc[mid:]
    print(f"前半(≤{mid.date()}) Δ{sh(h1c)-sh(h1b):+.4f}；后半 Δ{sh(h2c)-sh(h2b):+.4f}（两段都正→稳健）", flush=True)
    seg.to_csv(R / "ipca_validation_subperiod.csv", index=False)
    roll.to_csv(R / "ipca_validation_rolling.csv", index=False)
    print("已存 results/ipca_validation_subperiod.csv / ipca_validation_rolling.csv", flush=True)


if __name__ == "__main__":
    main()