"""第 1 步：构建 IPCA 输入面板并缓存（个股级、授权数据派生，只存本机 scratch 缓存目录）。

复用同学代码（只读导入，不改 work_legacy）：
  factors.prepare(None, None, top_univ=3000)  -> 日频面板 + 月末调仓日 rebal + 股票池
  factor_eval.forward_returns(d)               -> t -> t+1 个股收益（tot_ret 复利，含退市）
  characteristics.all_chars_ext(d)             -> 18 个特征（年报滞后 6 个月）
  characteristics.build_panel(..., impute_fund=True) -> 长表，基本面缺失按当月截面中位数插补

额外特征（可选第 4 步用）：
  intra_mom  portfolio_multifactor_strategy.build_intra_mom（同学函数原样调用）
  high52w    adjclose_t / max(adjhigh, 过去 252 个交易日)，逐字复刻 characteristics_alpha3 的公式
             （那个模块一次算 15 个特征，太重，这里只算这一个）

rf：ff_fivefactors.parquet 日度 rf 在 (t, t+1] 区间复利（与 ff6_alpha.py 同区间），
    并与同学 factor_eval.monthly_rf(d) 交叉核对。

输出（CACHE 目录）：panel18.parquet（18 特征 complete-case，未标准化）、
                     extra.parquet（同一批 (permno,t) 的 intra_mom/high52w 原值）、rf.csv
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, "/path/to/quant_lab/class/work_legacy")

from data_loader import load_crsp                                   # noqa: E402
from factors import prepare, FactorData                             # noqa: E402
from factor_eval import forward_returns, monthly_rf                 # noqa: E402
from characteristics import all_chars_ext, build_panel              # noqa: E402
from portfolio_multifactor_strategy import build_intra_mom          # noqa: E402

CACHE = Path(os.environ.get("IPCA_CACHE",
             "/tmp/ljf/scratchpad/ipca_cache"))
FF5 = Path("/path/to/quant_lab/class/data_views/full/Compustat/raw/ff_fivefactors.parquet")


def high52w(d: FactorData, ah: np.ndarray) -> pd.DataFrame:
    """与 characteristics_alpha3.crsp_daily_chars_alpha3 中 high52w 相同：
    cv[i]/nanmax(adjhigh[i-251..i])，非有限置 NaN，股票池外 NaN。"""
    cv = d.close.values
    out = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        cidx = np.where(d.univ.iloc[j].values)[0]
        if len(cidx) < 10 or i < 251:
            continue
        s = slice(i - 251, i + 1)
        with np.errstate(all="ignore"):
            hmax = np.nanmax(ah[s][:, cidx], axis=0)
            h = cv[i, cidx] / hmax
        h[~np.isfinite(h)] = np.nan
        out.iloc[j, cidx] = h
    return out


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]          # 只保留进过股票池的股票（省内存，不改特征）
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    gc.collect()
    print(f"prepare 完成 {time.time()-t0:.0f}s：{d.close.shape}，rebal {d.rebal[0].date()}..{d.rebal[-1].date()}",
          flush=True)

    # --- rf：(t, t+1] 复利 ---
    ff = pd.read_parquet(FF5).set_index("date").sort_index()
    rows = {}
    for a, b in zip(d.rebal[:-1], d.rebal[1:]):
        w = ff.loc[(ff.index > a) & (ff.index <= b), "rf"]
        rows[a] = float((1 + w).prod() - 1)
    rf = pd.Series(rows, name="rf")
    rf_s = monthly_rf(d)
    diff = (rf - rf_s.reindex(rf.index)).abs().max()
    print(f"rf 与同学 monthly_rf 最大差 {diff:.2e}", flush=True)
    rf.to_csv(CACHE / "rf.csv")

    fwd = forward_returns(d)
    chars = all_chars_ext(d)
    print(f"特征完成 {time.time()-t0:.0f}s：{list(chars)}", flush=True)
    panel, complete, names, cov = build_panel(d, fwd, chars, impute_fund=True)
    print(f"panel {len(panel)} 股-月 -> complete {len(complete)}；ret 覆盖 {cov['ret']:.4f}", flush=True)
    print("覆盖率（插补前）:", {k: round(v, 3) for k, v in cov.items()}, flush=True)
    del chars, panel; gc.collect()
    complete["t"] = pd.to_datetime(complete["t"])
    complete.to_parquet(CACHE / "panel18.parquet")

    # --- 额外信号 ---
    px = load_crsp(columns=["permno", "date", "adjopen", "adjhigh"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index() \
        .reindex(index=d.close.index, columns=d.close.columns)
    ah = px.pivot(index="date", columns="permno", values="adjhigh").sort_index() \
        .reindex(index=d.close.index, columns=d.close.columns).values
    del px; gc.collect()
    im = build_intra_mom(d, op, d.close)
    del op; gc.collect()
    h52 = high52w(d, ah)
    del ah; gc.collect()
    ex = complete[["permno", "t"]].copy()
    tpos = {t: i for i, t in enumerate(d.rebal)}
    cpos = {p: i for i, p in enumerate(d.close.columns)}
    ri = ex["t"].map(tpos).to_numpy()
    ci = ex["permno"].map(cpos).to_numpy()
    ex["intra_mom"] = im.values[ri, ci]
    ex["high52w"] = h52.values[ri, ci]
    print("额外信号覆盖（complete 行内）:", ex[["intra_mom", "high52w"]].notna().mean().round(4).to_dict(),
          flush=True)
    ex.to_parquet(CACHE / "extra.parquet")
    import resource
    print(f"全部完成 {time.time()-t0:.0f}s -> {CACHE}；峰值内存 {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
