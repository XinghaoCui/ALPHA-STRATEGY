"""第 1 步：构建本目录两个实验共用的个股特征面板（只读复用同学代码与已有缓存）。

和 ipca_alpha/build_cache.py 的区别：
  1. 面板行 = 每月股票池内、12-1 动量不缺失的全部股票（不再要求 t+1 收益存在）。
     标准化在这批行上做，所以 Z_t 只用 t 时点可得的信息；估计 Γ 时再去掉 t+1 收益缺失的行。
     （旧面板要求 t+1 收益存在才进入标准化，对“可执行的对冲”而言是轻微前视。）
  2. 新增特征（原始值，未标准化）：
       int_mom   7–12 月中期动量  close[i-126]/close[i-252]-1            （KMP 表 A.1 Intermed. mom.）
       lt_rev    13–36 月长期反转 close[i-252]/close[i-756]-1            （KMP 表 A.1 Long-term reversal）
                 需要 2000 年以前 3 年价格：用 data_views/full 的同一份 CRSP（只取 1996-06 起的回看价）。
       high52w   adjclose_t / 过去 252 日 adjhigh 最大值（同学 characteristics_alpha3 公式；KMP 的 Price rel. 52wk high）
       intra_mom 同学 build_intra_mom（105 日日内收益和）
       on_mom    过去 12 个月隔夜收益复利（同学 rerun_new_baseline 的小盘隔夜信号原式，未取负号）
       mkt_beta  过去 252 个交易日日超额收益对 FF mktrf 的 OLS beta，至少 120 个观测
                 （KMP 表 A.1 Market beta 的简化版；原文是 1 年相关系数 × 5 年三日收益波动比）
  3. 缺失处理：基本面沿用 build_panel 的当月截面中位数插补；rev 和全部新特征缺失时同样用当月截面中位数插补
     （标准化后约为 0）。这样 (a)(b)(c) 等所有设定用完全相同的股票-月。

输出（授权数据派生，只放 scratch 缓存目录 CACHE）：
  zpanel.parquet   permno, t, ret, exret, rf, has_ret, 原始特征缺失标记, 全部 26 个特征的 z 值
  rawpanel.parquet 同一批行的原始特征值（核对用）
  coverage.csv     各特征插补前覆盖率（按年）
"""
from __future__ import annotations

import gc
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, "/path/to/quant_lab/class/analysis/mechanism")
from common import load_d, load_panel          # noqa: E402  (同时把 work_legacy 加入 sys.path)
from data_loader import load_crsp               # noqa: E402
from factor_eval import forward_returns        # noqa: E402
from characteristics import all_chars_ext, build_panel, standardize   # noqa: E402
from portfolio_multifactor_strategy import build_intra_mom             # noqa: E402
from characteristics_alpha import _monthly_from_daily                  # noqa: E402

CACHE = Path(os.environ.get("INNOV_CACHE",
             "/tmp/ljf/scratchpad/ipca_innov_cache"))
FULL_CRSP = Path("/path/to/quant_lab/class/data_views/full/crsp_clean_daily.parquet")
FF5 = Path("/path/to/quant_lab/class/data_views/full/Compustat/raw/ff_fivefactors.parquet")
OUT = Path(__file__).resolve().parent

CHARS18 = ["size", "mom", "rev", "bm", "gp", "ag", "accr", "lev", "ep", "roe", "roa",
           "cfo_at", "ato", "pm", "capx_at", "issuance", "accr_bs", "rd_at"]
NEW = ["int_mom", "lt_rev", "high52w", "intra_mom", "on_mom", "mkt_beta"]
T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:6.0f}s | peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:5.1f} GB] {m}",
          flush=True)


def ratio_lag(cv, d, a_lag, b_lag):
    """每个调仓日 t（行 i）：cv[i-a_lag]/cv[i-b_lag]-1，限股票池内。"""
    out = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        if i < b_lag:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            out.iloc[j] = np.where(d.univ.iloc[j].values, cv[i - a_lag] / cv[i - b_lag] - 1.0, np.nan)
    return out


def lt_rev_full(d):
    """13–36 月收益：用 full 数据（同一份 CRSP 的更长版本）的 adjclose 与交易日历。"""
    import pyarrow.dataset as ds
    tbl = ds.dataset(FULL_CRSP).to_table(
        columns=["permno", "date", "adjclose", "exchcd"],
        filter=(ds.field("date") >= pd.Timestamp("1996-06-01").to_pydatetime())
        & ds.field("permno").isin(list(map(int, d.close.columns))))
    px = tbl.to_pandas()
    px = px[px["exchcd"].isin([1, 2, 3])]
    cf = px.pivot(index="date", columns="permno", values="adjclose").sort_index().reindex(columns=d.close.columns)
    del px, tbl; gc.collect()
    # 核对：2000 年以后 full 与 legacy 的 adjclose 比值（同一只股票前后两天之比）应一致
    common = d.close.index.intersection(cf.index)
    a = d.close.loc[common].to_numpy(float); b = cf.loc[common].to_numpy(float)
    ra = a[252:] / a[:-252]; rb = b[252:] / b[:-252]
    ok = np.isfinite(ra) & np.isfinite(rb)
    gap = float(np.nanmax(np.abs(ra[ok] - rb[ok]))) if ok.any() else np.nan
    log(f"full vs legacy 252 日价格比最大差 {gap:.2e}（{ok.sum()} 个比较）；full 日历 {cf.index[0].date()} 起")
    cv = cf.to_numpy(np.float32)
    out = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j, t in enumerate(d.rebal):
        i = cf.index.get_loc(t)
        if i < 756:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            out.iloc[j] = np.where(d.univ.iloc[j].values, cv[i - 252] / cv[i - 756] - 1.0, np.nan)
    return out, gap


def high52w(d, ah):
    cv = d.close.values
    out = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        cidx = np.where(d.univ.iloc[j].values)[0]
        if len(cidx) < 10 or i < 251:
            continue
        with np.errstate(all="ignore"):
            h = cv[i, cidx] / np.nanmax(ah[i - 251:i + 1][:, cidx], axis=0)
        h[~np.isfinite(h)] = np.nan
        out.iloc[j, cidx] = h
    return out


def on_mom(d, op):
    with np.errstate(divide="ignore", invalid="ignore"):
        on = op / d.close.shift(1) - 1.0
    onv = _monthly_from_daily(d, on).values
    out = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        if j < 13:
            continue
        block = onv[j - 12:j]; cnt = (~np.isnan(block)).sum(0)
        cum = np.nanprod(1.0 + block, axis=0) - 1.0; cum[cnt < 8] = np.nan
        out.iloc[j] = np.where(d.univ.iloc[j].values, cum, np.nan)
    return out


def mkt_beta(d, win=252, min_obs=120):
    ex = (d.ret.sub(d.ff["rf"], axis=0)).to_numpy(np.float64)
    mk = d.ff["mktrf"].to_numpy(np.float64)
    out = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        if i < win - 1:
            continue
        cidx = np.where(d.univ.iloc[j].values)[0]
        Y = ex[i - win + 1:i + 1][:, cidx]; x = mk[i - win + 1:i + 1]
        M = np.isfinite(Y) & np.isfinite(x)[:, None]
        n = M.sum(0)
        X = np.where(M, x[:, None], 0.0); Y0 = np.where(M, Y, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mx = X.sum(0) / n; my = Y0.sum(0) / n
            cov = (X * Y0).sum(0) / n - mx * my
            var = (X * X).sum(0) / n - mx * mx
            b = cov / var
        b[n < min_obs] = np.nan
        out.iloc[j, cidx] = b
    return out


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    d = load_d()
    log(f"FactorData（mech_cache）：{d.close.shape}，rebal {d.rebal[0].date()}..{d.rebal[-1].date()}")
    fwd = forward_returns(d)
    chars = all_chars_ext(d)
    log("18 特征完成")
    panel, _, names, cov = build_panel(d, fwd, chars, impute_fund=True)
    assert names == CHARS18, names
    del chars; gc.collect()
    log(f"build_panel：{len(panel)} 股-月（股票池内全部）")

    new = {}
    cv = d.close.values
    new["int_mom"] = ratio_lag(cv, d, 126, 252)
    new["lt_rev"], gap = lt_rev_full(d)
    gc.collect()
    px = load_crsp(columns=["permno", "date", "adjopen", "adjhigh"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index() \
        .reindex(index=d.close.index, columns=d.close.columns)
    ah = px.pivot(index="date", columns="permno", values="adjhigh").sort_index() \
        .reindex(index=d.close.index, columns=d.close.columns).values
    del px; gc.collect()
    new["high52w"] = high52w(d, ah); del ah; gc.collect()
    new["intra_mom"] = build_intra_mom(d, op, d.close)
    new["on_mom"] = on_mom(d, op); del op; gc.collect()
    new["mkt_beta"] = mkt_beta(d)
    log("新特征完成")

    # 映射到面板行
    tpos = {t: i for i, t in enumerate(d.rebal)}
    cpos = {p: i for i, p in enumerate(d.close.columns)}
    ri = panel["t"].map(tpos).to_numpy(); ci = panel["permno"].map(cpos).to_numpy()
    for nm, fr in new.items():
        panel[nm] = fr.values[ri, ci]
    # 与 ipca_alpha 缓存核对 intra_mom / high52w（同一批 (permno,t)）
    old = pd.read_parquet("/tmp/ljf/"
                          "scratchpad/ipca_cache/extra.parquet")
    chk = old.merge(panel[["permno", "t", "intra_mom", "high52w"]], on=["permno", "t"], suffixes=("_old", ""))
    chk_gap = {c: float((chk[c] - chk[c + "_old"]).abs().max()) for c in ["intra_mom", "high52w"]}
    log(f"与 ipca_alpha 缓存核对：{len(chk)} 行，最大差 {chk_gap}")

    # 面板行：动量不缺失（动量组合持仓都满足）
    panel = panel[panel["mom"].notna() & panel["size"].notna()].reset_index(drop=True)
    panel["t"] = pd.to_datetime(panel["t"])
    allc = CHARS18 + NEW
    # 覆盖率（插补前；基本面已被 build_panel 插补，故用 cov 字典里的值另记）
    covrows = []
    for nm in ["rev"] + NEW:
        s = panel.groupby(panel["t"].dt.year)[nm].apply(lambda x: x.notna().mean())
        for y, v in s.items():
            covrows.append(dict(特征=nm, 年=y, 覆盖率=v))
    for nm, v in cov.items():
        covrows.append(dict(特征=nm, 年="全部(插补前,build_panel)", 覆盖率=v))
    pd.DataFrame(covrows).to_csv(OUT / "feature_coverage.csv", index=False)
    bad = panel.groupby("t")[allc].apply(lambda g: g.isna().all().any())
    log(f"整月某特征全缺（无法插补）的月份，整体去掉：{[str(x.date()) for x in bad[bad].index]}")
    panel = panel[~panel["t"].isin(bad[bad].index)].reset_index(drop=True)
    miss = {nm: panel[nm].isna().to_numpy() for nm in ["rev"] + NEW}
    for nm in ["rev"] + NEW:
        panel[nm] = panel[nm].fillna(panel.groupby("t")[nm].transform("median"))
    assert not panel[allc].isna().any().any(), panel[allc].isna().sum()
    panel.to_parquet(CACHE / "rawpanel.parquet")
    z = standardize(panel.reset_index(drop=True), allc)
    for nm, m in miss.items():
        z[f"miss_{nm}"] = m
    ff = pd.read_parquet(FF5).set_index("date").sort_index()
    rf = {}
    for a, b in zip(d.rebal[:-1], d.rebal[1:]):
        rf[a] = float((1 + ff.loc[(ff.index > a) & (ff.index <= b), "rf"]).prod() - 1)
    z["rf"] = z["t"].map(pd.Series(rf)).to_numpy()
    z["has_ret"] = z["ret"].notna()
    z["exret"] = z["ret"] - z["rf"]
    z = z.sort_values(["t", "permno"]).reset_index(drop=True)
    z.to_parquet(CACHE / "zpanel.parquet")
    log(f"zpanel：{len(z)} 行，其中有 t+1 收益 {int(z['has_ret'].sum())}；"
        f"{z['t'].min().date()}..{z['t'].max().date()}；lt_rev 价格比核对差 {gap:.1e}")
    (CACHE / "BUILD_OK").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
