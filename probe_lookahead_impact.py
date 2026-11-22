"""真实数据量化建仓前视影响（提示词 Section 二·1）。

对旗舰两条辅助腿（小盘隔夜 fwd_open / WQ40 fwd40）：
  旧口径：选股宇宙 = valid(信号, 未来月收益, 市值)（未来收益可得性筛股，前视）。
  修正口径：选股宇宙 = valid(信号, 市值)（仅≤t）；缺失未来收益按明文规则回退：
    缺失退出价 → 用 tot_ret 含退市现金流的 close→close 月收益；再缺失 → 0（现金回收）。
  按年×多空侧数受影响股月；报旧/修正毛夏普差（隔离选股效应）。
用法：py probe_lookahead_impact.py  （加载 CRSP，重活）
"""
from __future__ import annotations
import gc
from pathlib import Path
import numpy as np
import pandas as pd

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import forward_returns
from characteristics_alpha import _monthly_from_daily
from characteristics_alpha4 import all_chars_alpha4
from overnight_smallcap_leg import rank_band

R = Path(__file__).resolve().parent / "results"
NQ = 10


def leg_old_fixed(sig, fwd, mcap, fallback):
    """返回 (旧毛月收益, 修正毛月收益, 受影响股月计数 DataFrame[year,side,n])。"""
    old_ls, fix_ls, dates = [], [], []
    affected = []
    for t in sig.index:
        s = sig.loc[t]
        f = fwd.loc[t]
        m = mcap.loc[t]
        fb = fallback.loc[t] if fallback is not None else pd.Series(np.nan, index=s.index)
        # 旧宇宙
        old_mask = s.notna() & f.notna() & m.notna() & (m > 0)
        # 修正宇宙（仅≤t）
        fix_mask = s.notna() & m.notna() & (m > 0)
        if old_mask.sum() < NQ * 5 or fix_mask.sum() < NQ * 5:
            continue
        # 旧分组
        so = s[old_mask]
        qo = pd.qcut(so.rank(method="first"), NQ, labels=False)
        old_ls.append(float(f[old_mask][qo == NQ - 1].mean() - f[old_mask][qo == 0].mean()))
        # 修正分组
        sf = s[fix_mask]
        qf = pd.qcut(sf.rank(method="first"), NQ, labels=False)
        # 修正收益：缺失 f → fallback(tot_ret) → 0
        f_filled = f.where(f.notna(), fb).fillna(0.0)
        fix_ls.append(float(f_filled[fix_mask][qf == NQ - 1].mean()
                            - f_filled[fix_mask][qf == 0].mean()))
        dates.append(t)
        # 受影响股：修正宇宙内但旧宇宙外（即 f 缺失者），按修正分组判多空侧
        aff = fix_mask & ~old_mask
        if aff.any():
            for side, qq in [("long", NQ - 1), ("short", 0), ("mid", None)]:
                if qq is None:
                    sel = aff & (qf > 0) & (qf < NQ - 1)
                else:
                    sel = aff & (qf == qq)
                n = int(sel.sum())
                if n:
                    affected.append(dict(year=t.year, side=side, n=n))
    idx = pd.DatetimeIndex(dates)
    return (pd.Series(old_ls, index=idx), pd.Series(fix_ls, index=idx),
            pd.DataFrame(affected))


def sharpe(x):
    x = x.dropna()
    return float(x.mean() / x.std() * np.sqrt(12)) if x.std() > 0 else float("nan")


def main():
    print("[1/3] 数据 + 两腿信号 ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act],
                   d.ff, d.rebal, d.univ[act])
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    fwd_close = forward_returns(d)   # tot_ret 含退市，作缺失退出价回退
    # 小盘隔夜信号
    with np.errstate(divide="ignore", invalid="ignore"):
        on = op / d.close.shift(1) - 1.0
    on_m = _monthly_from_daily(d, on)
    onv = on_m.values
    on_mom = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        if j < 13:
            continue
        block = onv[j - 12:j]
        cnt = (~np.isnan(block)).sum(0)
        cum = np.nanprod(1.0 + block, axis=0) - 1.0
        cum[cnt < 8] = np.nan
        on_mom.iloc[j] = np.where(d.univ.iloc[j].values, cum, np.nan)
    band = rank_band(d, d.rebal, 1000, 3000, top=3000)
    sigS = (-on_mom).where(band)
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    opv = op.values
    fo_arr = np.full((len(d.rebal), opv.shape[1]), np.nan, dtype=np.float32)
    for k in range(len(d.rebal) - 1):
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        if b >= opv.shape[0]:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            fo_arr[k] = opv[b] / opv[a] - 1.0
    fwd_open = pd.DataFrame(fo_arr, index=d.rebal, columns=d.close.columns)
    # WQ40
    g4 = all_chars_alpha4(d)
    sigW = g4["wq_alpha40"].where(d.univ)
    del g4, on, on_m, on_mom, onv, opv, fo_arr; gc.collect()

    print("[2/3] 旧/修正选股对照 ...", flush=True)
    rows = []
    for nm, sig, fwd in [("小盘隔夜腿", sigS, fwd_open), ("WQ40腿", sigW, fwd_close)]:
        old, fix, aff = leg_old_fixed(sig, fwd, d.mcap, fwd_close)
        common = old.index.intersection(fix.index)
        o, f = old.loc[common], fix.loc[common]
        diff = f - o
        rows.append(dict(腿=nm, 月数=len(common), 旧毛夏普=sharpe(o), 修正毛夏普=sharpe(f),
                         毛夏普差=sharpe(f) - sharpe(o), 月均收益差=float(diff.mean()),
                         受影响股月=int(aff['n'].sum()) if len(aff) else 0))
        print(f"\n=== {nm} ===")
        print(f"  旧毛夏普 {sharpe(o):.4f} → 修正 {sharpe(f):.4f} (Δ{sharpe(f)-sharpe(o):+.4f})")
        print(f"  月均毛收益差 {diff.mean():+.5f}；受影响股月 {int(aff['n'].sum()) if len(aff) else 0}")
        if len(aff):
            piv = aff.pivot_table(index='year', columns='side', values='n', aggfunc='sum', fill_value=0)
            print("  按年×侧受影响股月：")
            print(piv.to_string())
            aff.to_csv(R / f"lookahead_affected_{'smallcap' if nm=='小盘隔夜腿' else 'wq40'}.csv", index=False)
    pd.DataFrame(rows).to_csv(R / "lookahead_impact_summary.csv", index=False)
    print("\n[3/3] 已存 results/lookahead_impact_summary.csv + affected CSV", flush=True)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()