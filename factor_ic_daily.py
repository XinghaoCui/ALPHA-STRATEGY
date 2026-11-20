"""统一日频 IC 引擎：为项目现有**每个唯一因子**重算 Pearson IC + Spearman RankIC + ICIR。

负责人 2026-11-15：「把我们现在有的每个因子的 IC RankIC ICIR 计算之后整理一个表格」，
确认口径 = 统一重算·三指标齐全·全部改日频·top3000。

与既有月频流水线（factor_eval.evaluate）的三点关键区别：
  1. 既有 CSV 的「IC」列其实是 **Spearman**（=RankIC），从未算过 Pearson。本引擎
     两个都算：IC=Pearson（线性相关），RankIC=Spearman（秩相关，抗异常值）。
  2. 频率改 **日频**：前向收益 fwd[t]=tot_ret[t+1]（t 收盘信号→次日收益，含退市），
     每个交易日做一次截面相关；ICIR=mean(IC 序列)/std(IC 序列)（与项目口径一致，
     基于 RankIC 序列；另附 Pearson 版 ICIR）。
  3. 股票池统一 **top3000**（滞后市值 mvel1 排名，【原始价 |prc|】≥$5——与 prepare
     同口径，R2-P1-14：adjclose 含未来调整因子会前视；exchcd∈{1,2,3}），逐日重建。

无前视（零容忍）：
  * 价量因子：直接复用 factors.py / characteristics_alpha3.py 里**已验证**的日频函数
    （它们按 d.rebal 循环、切片 [i-form:i] 只用 ≤t 数据）。把 rebal 换成「全部交易日」、
    univ 换成「逐日 top3000」即得日频信号，零新增因子逻辑。
  * 基本面因子：Compustat PIT（年报+6mo；季报 rdq 真 PIT，审计 P0-2 修复——旧固定+4mo
    对慢公告者前视，现统一 characteristics_pead 口径，空 rdq 回退+250日；月末 as-of，stale→NaN）。
    先在**月频** FactorData 上算（_to_rebal_frame / _monthly 只在月频正确，日频会前视/
    污染），再 .reindex(日频, method='ffill') 把「上月末已知值」持有到月内每天——
    日 t 用的仍是 ≤t 的最近月末值，严格无前视。
  * 显著性：IC_t/RankIC_t 为 naive iid t（对照）；IC_t_NW/RankIC_t_NW 为 Newey-West HAC
    （M类lags=21/D类lags=5，审计 P1-G），显著性判定以 NW-t 为准。
  * fwd=ret.shift(-1)：signal[t] 对 ret[t+1]，绝不 signal[t] 对 ret[t]。

内存：日频信号 (≈6500×N) 很大，逐因子「构造→算 IC→立即 del+gc」，峰值可控。
输出：results/factor_ic_daily.csv（新文件，不覆盖任何既有结果）。

用法：
  py factor_ic_daily.py                                  # 全量 2000-2025, top3000, 全 57 因子
  py factor_ic_daily.py --start 2015-01-01 --end 2016-12-31 \
      --factors mom,rev,size,bm,gp,f_on                  # 小样本 sanity（跳过重算子）
"""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from data_loader import load_crsp
from factors import (FactorData, prepare, raw_momentum, short_term_reversal,
                     residual_momentum, residual_momentum_monthly, ps_liquidity_beta)
from characteristics import fundamental_chars, fundamental_chars_ext
from characteristics_alpha import (fundamental_chars_alpha, quarterly_chars_alpha,
                                   price_chars_alpha)
from characteristics_alpha2 import (quarterly_chars_alpha2, annual_chars_alpha2,
                                    price_chars_alpha2)
from characteristics_alpha3 import (fundamental_chars_alpha3, crsp_daily_chars_alpha3,
                                    qmj_safety, EXPECT_SIGN, SOURCE)
from backtest_behavioral import _cum_on

RESULTS = Path(__file__).resolve().parent / "results"
TOP_UNIV = 3000
MIN_PRICE = 5.0
WIN_BEHAV = 21

# --- 唯一因子清单（57）：name -> (freq, source, expect_sign) ---
# freq: D=逐日更新价量；M=月频 PIT/月频价量，ffill 到日频。
# 已去重：ag=asset_growth, capx_at=capital_inv, mom=raw_momentum, rev=short_term_reversal,
#         周频 behavioral 与日频同源（合并），comomentum 为市场级择时（非横截面，剔除）。
FUND_BASE = ["bm", "gp", "ag", "accr", "lev"]
FUND_EXT = ["ep", "roe", "roa", "cfo_at", "ato", "pm", "capx_at", "issuance", "accr_bs", "rd_at"]
B1_FUND = ["op", "cash_op", "rd_op", "debt_iss", "dgp", "droa"]
B1_Q = ["sue"]
B1_PRICE = ["seas_mom", "on_mom", "oi_tug"]
B2_Q = ["roe_q", "roa_q", "op_q", "cash_op_q", "rd_q", "accr_bs_q"]
B2_A = ["bm_p"]
B2_PRICE = ["seas_mom_hs"]
B3_FUND = ["f_score", "qmj_safety"]          # asset_growth=ag, capital_inv=capx_at 已去重
B3_DAILY = ["net_equity_iss", "idio_vol", "max_ret", "amihud", "high52w", "bab",
            "realized_skew", "low_vol", "range_vol", "wq_alpha101", "wq_alpha12"]
T0_DAILY = ["mom", "rev", "residual_momentum", "size"]
T0_MONTHLY = ["residual_momentum_monthly", "ps_liquidity_beta"]
BEHAV = ["f_on", "f_gapw", "f_lg", "f_it", "f_oni"]

MONTHLY_NAMES = (FUND_BASE + FUND_EXT + B1_FUND + B1_Q + B1_PRICE + B2_Q + B2_A
                 + B2_PRICE + B3_FUND + T0_MONTHLY)
DAILY_NAMES = T0_DAILY + B3_DAILY + BEHAV
ALL_NAMES = MONTHLY_NAMES + DAILY_NAMES

# 来源标签（用于表格分组；价量/基本面既有批次）
SRC = {}
for _n in FUND_BASE + FUND_EXT:
    SRC[_n] = "基本面(characteristics)"
for _n in B1_FUND + B1_Q + B1_PRICE:
    SRC[_n] = "batch-1 alpha"
for _n in B2_Q + B2_A + B2_PRICE:
    SRC[_n] = "batch-2 alpha"
for _n in B3_FUND + B3_DAILY:
    SRC[_n] = SOURCE.get(_n, "batch-3 alpha")
for _n in T0_DAILY + T0_MONTHLY:
    SRC[_n] = "T0 量价"
for _n in BEHAV:
    SRC[_n] = "behavioral 隔夜"
SRC["mom"] = SRC["rev"] = "T0 量价"
FREQ = {**{n: "M" for n in MONTHLY_NAMES}, **{n: "D" for n in DAILY_NAMES}}


def daily_universe(prc: pd.DataFrame, close: pd.DataFrame, mcap: pd.DataFrame,
                   top_univ: int = TOP_UNIV, min_price: float = MIN_PRICE) -> pd.DataFrame:
    """逐日 top-N 股票池：滞后市值 mvel1 排名，【原始价 |prc|】≥min_price。

    与 factors.prepare 的月频 univ 完全同定义（elig=|prc|≥min_price & close.notna
    & mcap.notna；m.where(elig).rank(desc,'first')<=N），只是把「月末」换成「每个交易日」。
    R2-P1-14 修复：旧版用 adjclose 做价格门槛——adjclose 含未来拆股/分红调整因子，
    构成 universe 选择前视（与 prepare 的 P1-M 修复同根因）；现改原始 prc（负值=买卖
    中点取绝对值），月频/日频 universe 定义逐字一致。向量化 axis=1 rank。
    """
    p = prc.abs()
    elig = (p >= min_price) & close.notna() & mcap.notna()
    ranks = mcap.where(elig).rank(axis=1, ascending=False, method="first")
    univ = elig & (ranks <= top_univ)
    del ranks, p
    gc.collect()
    return univ


def make_daily(dm: FactorData, top_univ: int) -> FactorData:
    """由月频 dm 复用同一批日频面板，构造「rebal=全部交易日、univ=逐日 top-N」的 dd。
    价格筛用原始 prc（与 prepare 同口径，R2-P1-14）；FactorData 不携带 prc，此处单独载入。"""
    px = load_crsp(columns=["permno", "date", "prc"], float32=True)
    px = px[px["permno"].isin(dm.close.columns)]
    prc = px.pivot(index="date", columns="permno", values="prc").sort_index()
    prc = prc.reindex(index=dm.close.index, columns=dm.close.columns)
    del px
    gc.collect()
    univ = daily_universe(prc, dm.close, dm.mcap, top_univ)
    del prc
    gc.collect()
    return FactorData(dm.close, dm.ret, dm.mcap, dm.dollarvol, dm.ff,
                      rebal=dm.close.index, univ=univ)


def daily_forward_returns(dd: FactorData) -> pd.DataFrame:
    """fwd[t]=tot_ret[t+1]：t 收盘信号预测次日收益（含退市）。严格 t→t+1，无前视。"""
    return dd.ret.shift(-1)


def daily_ic(sig: pd.DataFrame, fwd: pd.DataFrame, univ: pd.DataFrame,
             mcap: pd.DataFrame, min_obs: int = 50) -> pd.DataFrame:
    """逐日截面 Pearson IC + Spearman RankIC（universe∩信号非缺∩fwd 非缺∩mcap>0）。

    与 factor_eval.evaluate 同法：Spearman=平均秩的 Pearson（rankdata 默认 average ties，
    与 pandas .corr(method='spearman') 一致）。返回 index=日期, columns=[pearson,spearman,n]。

    四个输入必须**同日期索引、同形状**（否则 mcap>0 掩码会读到错误日期的市值，
    静默改变截面集合 → IC 偏差）。硬断言防这类对齐 bug。
    """
    if not (sig.index.equals(fwd.index) and sig.index.equals(univ.index)
            and sig.index.equals(mcap.index)):
        raise ValueError("daily_ic: sig/fwd/univ/mcap 日期索引必须一致（对齐防前视/防错掩码）")
    if not (sig.shape == fwd.shape == univ.shape == mcap.shape):
        raise ValueError(f"daily_ic: 形状不一致 sig{sig.shape} fwd{fwd.shape} "
                         f"univ{univ.shape} mcap{mcap.shape}")
    S = sig.to_numpy(dtype=np.float64, copy=False)
    F = fwd.to_numpy(dtype=np.float64, copy=False)
    U = univ.to_numpy(copy=False)
    M = mcap.to_numpy(dtype=np.float64, copy=False)
    T = S.shape[0]
    pe = np.full(T, np.nan)
    sp = np.full(T, np.nan)
    ns = np.zeros(T, dtype=np.int32)
    with np.errstate(invalid="ignore", divide="ignore"):
        for t in range(T):
            s, f, m = S[t], F[t], M[t]
            valid = U[t] & np.isfinite(s) & np.isfinite(f) & (m > 0)
            n = int(valid.sum())
            ns[t] = n
            if n < min_obs:
                continue
            sv, fv = s[valid], f[valid]
            pe[t] = np.corrcoef(sv, fv)[0, 1]
            sp[t] = np.corrcoef(rankdata(sv), rankdata(fv))[0, 1]
    return pd.DataFrame({"pearson": pe, "spearman": sp, "n": ns}, index=sig.index)


def _icstat(x: pd.Series) -> dict:
    mu, sd = float(x.mean()), float(x.std(ddof=1))
    n = len(x)
    return dict(mean=mu, std=sd,
                icir=mu / sd if sd > 0 else np.nan,
                tstat=mu / sd * np.sqrt(n) if sd > 0 else np.nan,
                pos=float((x > 0).mean()))


def _nw_t(x: pd.Series, lags: int) -> float:
    """Newey-West HAC t（Bartlett 核）。审计 P1-G：日频 IC 序列强自相关——
    M 类因子月内 ffill 同一值≈21天 → IC≈MA(21)，naive √n t 高估有效样本约 √21≈4.6×；
    D 类因子也有数日持续。naive t 保留作对照，显著性判定以 NW-t 为准。"""
    e = x.dropna().to_numpy(float)
    n = len(e)
    if n < 10:
        return np.nan
    mu = float(e.mean())
    e0 = e - mu
    s = float(e0 @ e0) / n
    for l in range(1, lags + 1):
        w = 1.0 - l / (lags + 1.0)
        s += 2.0 * w * float(e0[l:] @ e0[:-l]) / n
    se = np.sqrt(max(s, 1e-18) / n)
    return mu / se if se > 0 else np.nan


def summarize(icdf: pd.DataFrame, name: str) -> dict:
    pe = icdf["pearson"].dropna()
    sp = icdf["spearman"].dropna()
    p, s = _icstat(pe), _icstat(sp)
    # M 类（月频信号 ffill 到日）lags=21；D 类（真日频）lags=5
    lags = 21 if FREQ[name] == "M" else 5
    return dict(
        factor=name, freq=FREQ[name], source=SRC.get(name, ""),
        expect_sign=EXPECT_SIGN.get(name, np.nan),
        n_days=int(len(sp)),
        IC=p["mean"], RankIC=s["mean"],
        ICIR=s["icir"],                 # 项目口径：RankIC 序列的 mean/std
        ICIR_pearson=p["icir"],
        IC_t=p["tstat"], RankIC_t=s["tstat"],          # naive iid t（对照，高估）
        IC_t_NW=_nw_t(pe, lags), RankIC_t_NW=_nw_t(sp, lags),  # HAC（显著性判据）
        NW_lags=lags,
        IC_pos=p["pos"], RankIC_pos=s["pos"],
        IC_std=p["std"], RankIC_std=s["std"],
    )


class Runner:
    """逐因子「构造→IC→立即释放」，收集汇总行。"""

    def __init__(self, dd: FactorData, fwd: pd.DataFrame, want: set[str]):
        self.dd = dd
        self.fwd = fwd
        self.want = want
        self.rows: list[dict] = []
        self.dates = dd.close.index

    def emit(self, sig: pd.DataFrame, name: str) -> None:
        if name not in self.want:
            return
        t0 = time.perf_counter()
        icdf = daily_ic(sig, self.fwd, self.dd.univ, self.dd.mcap)
        row = summarize(icdf, name)
        self.rows.append(row)
        print(f"    [IC] {name:24s} n={row['n_days']:5d} "
              f"IC={row['IC']:+.4f} RankIC={row['RankIC']:+.4f} "
              f"ICIR={row['ICIR']:+.3f}  ({time.perf_counter()-t0:.1f}s)", flush=True)

    def emit_daily(self, sig: pd.DataFrame, name: str) -> None:
        self.emit(sig, name)

    def emit_monthly(self, sig_m: pd.DataFrame, name: str) -> None:
        """月频信号 ffill 到日频（用 ≤t 的最近月末值），再算日频 IC。"""
        if name not in self.want:
            return
        sig_d = sig_m.reindex(self.dates, method="ffill")
        self.emit(sig_d, name)
        del sig_d
        gc.collect()

    def emit_group(self, group: dict[str, pd.DataFrame], monthly: bool) -> None:
        for nm in list(group):
            sig = group.pop(nm)
            if monthly:
                self.emit_monthly(sig, nm)
            else:
                self.emit_daily(sig, nm)
            del sig
            gc.collect()


def build_monthly(dm: FactorData, dd: FactorData, run: Runner) -> None:
    """月频 PIT 基本面 + 月频价量：在 dm 上算，ffill 到日频。"""
    want = run.want
    print("[monthly] 基本面 + 月频价量（PIT，ffill 到日频）...", flush=True)

    def need(names):
        return any(n in want for n in names)

    if need(FUND_BASE):
        g = fundamental_chars(dm)
        run.emit_group({k: g[k] for k in FUND_BASE}, monthly=True)
        del g; gc.collect()
    if need(FUND_EXT):
        g = fundamental_chars_ext(dm)
        run.emit_group(g, monthly=True)
        del g; gc.collect()
    if need(B1_FUND):
        g = fundamental_chars_alpha(dm)
        run.emit_group(g, monthly=True)
        del g; gc.collect()
    if need(B1_Q):
        g = quarterly_chars_alpha(dm)
        run.emit_group(g, monthly=True)
        del g; gc.collect()
    if need(B1_PRICE):
        g = price_chars_alpha(dm)
        run.emit_group({k: g[k] for k in B1_PRICE}, monthly=True)
        del g; gc.collect()
    if need(B2_Q):
        g = quarterly_chars_alpha2(dm)
        run.emit_group(g, monthly=True)
        del g; gc.collect()
    if need(B2_A):
        g = annual_chars_alpha2(dm)
        run.emit_group(g, monthly=True)
        del g; gc.collect()
    if need(B2_PRICE):
        g = price_chars_alpha2(dm)
        run.emit_group({"seas_mom_hs": g["seas_mom_hs"]}, monthly=True)
        del g; gc.collect()
    if need(B3_FUND):
        f3 = fundamental_chars_alpha3(dm)                 # f_score, _lev, (ag/capx 去重)
        d3m = crsp_daily_chars_alpha3(dm)                 # 月频 rebal→快；取 _beta
        if "qmj_safety" in want:
            qmj = qmj_safety(dm, d3m["_beta"], f3["_lev"])
            run.emit_monthly(qmj, "qmj_safety"); del qmj
        if "f_score" in want:
            run.emit_monthly(f3["f_score"], "f_score")
        del f3, d3m; gc.collect()
    if "residual_momentum_monthly" in want:
        run.emit_monthly(residual_momentum_monthly(dm), "residual_momentum_monthly")
    if "ps_liquidity_beta" in want:
        run.emit_monthly(ps_liquidity_beta(dm), "ps_liquidity_beta")


def build_daily(dd: FactorData, run: Runner) -> None:
    """逐日更新价量：复用已验证日频函数（喂 dd=日频 rebal+日频 univ）。"""
    want = run.want
    print("[daily] 逐日更新价量因子...", flush=True)

    if "mom" in want:
        run.emit_daily(raw_momentum(dd), "mom")
    if "rev" in want:
        run.emit_daily(short_term_reversal(dd), "rev")
    if "size" in want:
        size = np.log(dd.mcap.where(dd.mcap > 0)).where(dd.univ)
        run.emit_daily(size, "size"); del size; gc.collect()
    if "residual_momentum" in want:
        run.emit_daily(residual_momentum(dd), "residual_momentum")

    if any(n in want for n in B3_DAILY):
        g = crsp_daily_chars_alpha3(dd)                   # 11 日频 + _beta
        g.pop("_beta", None)
        run.emit_group({k: g[k] for k in B3_DAILY if k in g}, monthly=False)
        del g; gc.collect()

    if any(n in want for n in BEHAV):
        op = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
        op = op[op["permno"].isin(dd.close.columns)]
        open_ = op.pivot(index="date", columns="permno", values="adjopen").sort_index()
        open_ = open_.reindex(index=dd.close.index, columns=dd.close.columns)
        del op; gc.collect()
        raw, _, _, _ = _cum_on(dd.close, open_, dd.rebal, dd.univ, WIN_BEHAV)
        del open_; gc.collect()
        behav = {"f_on": -raw["ov"], "f_gapw": -raw["gapw"], "f_lg": -raw["lg"],
                 "f_it": -raw["it"], "f_oni": -(raw["ov"] - raw["it"])}
        run.emit_group({k: behav[k] for k in BEHAV}, monthly=False)
        del raw, behav; gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--univ", type=int, default=TOP_UNIV)
    ap.add_argument("--factors", default=None, help="逗号分隔子集；默认全部 57")
    ap.add_argument("--out", default="factor_ic_daily.csv")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    want = set(args.factors.split(",")) if args.factors else set(ALL_NAMES)
    unknown = want - set(ALL_NAMES)
    if unknown:
        raise SystemExit(f"未知因子: {sorted(unknown)}")

    t0 = time.perf_counter()
    print(f"[1/3] prepare top{args.univ} {args.start or '2000'}..{args.end or '2025'} ...", flush=True)
    dm = prepare(args.start, args.end, top_univ=args.univ)
    print(f"    面板 {dm.close.shape[0]} 日 × {dm.close.shape[1]} 股；"
          f"月频调仓 {len(dm.rebal)}", flush=True)
    dd = make_daily(dm, args.univ)
    fwd = daily_forward_returns(dd)
    print(f"    日频 universe 平均 {dd.univ.sum(axis=1).mean():.0f} 只/日", flush=True)

    run = Runner(dd, fwd, want)
    print(f"[2/3] 构造 + 日频 IC（{len(want)} 因子）...", flush=True)
    build_monthly(dm, dd, run)
    build_daily(dd, run)

    print("[3/3] 汇总成表 ...", flush=True)
    summary = pd.DataFrame(run.rows)
    # 稳定排序：先来源后因子名，便于阅读
    summary = summary.sort_values(["source", "factor"]).reset_index(drop=True)
    out_path = RESULTS / args.out
    summary.to_csv(out_path, index=False)
    cols = ["factor", "freq", "source", "n_days", "IC", "RankIC", "ICIR", "ICIR_pearson",
            "IC_t", "RankIC_t", "expect_sign"]
    print("\n===== 日频 IC / RankIC / ICIR（top%d, %s..%s）=====" %
          (args.univ, args.start or "2000", args.end or "2025"))
    print(summary[cols].round(4).to_string(index=False))
    print(f"\nsaved -> {out_path}  ({len(summary)} 因子, {time.perf_counter()-t0:.0f}s)")


if __name__ == "__main__":
    main()