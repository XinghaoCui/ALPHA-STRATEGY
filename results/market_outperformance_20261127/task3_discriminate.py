# -*- coding: utf-8 -*-
"""任务3：候选区分力检验。修正连续持仓账本，统一次日成交(lag1)。
成本10/20/30bp(流动性代理)。拆分：年份/涨跌市/剔除mega-cap(top10)。
同窗扣费CAGR差/夏普差/最长连续跑输/区块CI。已有年份均开发历史，无真正新样本(诚实标注)。
候选＝盈利6因子复合。重点：剔mega-cap后alpha是否存活（任务1集中诊断）。
用法：py -3.14 -B results/market_outperformance_20261127/task3_discriminate.py
"""
from __future__ import annotations
import sys
import gc
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from factors import prepare
from factor_eval import forward_returns
from characteristics import fundamental_chars, fundamental_chars_ext
from factor_fundamentals_ext import load_industry_map
from benchmark import ff_monthly, cagr, sharpe_excess, COST, WIN_A, WIN_B
from index_enhance import within_group_z, tilt_weights
from path_b import within_ind_z
from next_day import ledger_lag

MEGA = [84788, 86580, 14593, 13407, 92655, 13856, 59328, 15579, 50876, 55976]  # 任务1 top贡献


def longest_under(active):
    under = (active < 0).astype(int); longest = cur = 0
    for v in under:
        cur = cur + 1 if v else 0
        longest = max(longest, cur)
    return longest


def block_ci(s, m, B=10000, block=6, seed=7):
    s = np.asarray(s); m = np.asarray(m); n = len(s)
    rng = np.random.default_rng(seed); diffs = []
    def cd(x, y):
        return (1 + x).prod() ** (12 / n) - (1 + y).prod() ** (12 / n)
    for _ in range(B):
        idx = []
        while len(idx) < n:
            st = rng.integers(0, n); idx.extend([(st + j) % n for j in range(block)])
        idx = np.array(idx[:n]); diffs.append(cd(s[idx], m[idx]))
    return np.percentile(diffs, [2.5, 97.5])


def main():
    print("[1/3] 建面板+盈利6因子 ...", flush=True)
    d = prepare(None, None, top_univ=100000, min_price=5.0)
    rebal = d.rebal; univ = d.univ
    ind = load_industry_map(d.close.columns, rebal)
    mc = d.mcap.loc[rebal].where(univ)
    b = mc.div(mc.sum(axis=1), axis=0)
    fwd = forward_returns(d)
    fund = fundamental_chars(d); fext = fundamental_chars_ext(d)
    gp = fund["gp"].where(univ); accr = -fund["accr"].where(univ)
    cfo = fext["cfo_at"].where(univ); pm = fext["pm"].where(univ); roa = fext["roa"].where(univ); rd = fext["rd_at"].where(univ)
    del fund, fext; gc.collect()
    ret = d.ret; del d; gc.collect()
    z = {nm: within_group_z(s, ind, mc, univ) for nm, s in [("cfo", cfo), ("pm", pm), ("gp", gp), ("accr", accr), ("roa", roa), ("rd", rd)]}
    comp = sum(z[k].fillna(0) for k in z) / 6
    w = tilt_weights(b, comp, 1.0)
    # 剔mega-cap版本：把mega-cap主动权重置0（只保留基准权重）
    w_ex = w.copy().astype("float64")
    for t in rebal:
        for p in MEGA:
            if p in w_ex.columns:
                w_ex.loc[t, p] = b.loc[t, p]
        w_ex.loc[t] = w_ex.loc[t] / w_ex.loc[t].sum()
    mkt, rf = ff_monthly()

    def to_real(s):
        out = s.copy(); out.index = out.index.to_period("M") + 1
        out.index = out.index.to_timestamp(how="end"); return out

    print("[2/3] 成本敏感性+剔除mega-cap（次日成交）...", flush=True)
    rows = []
    bench_cache = {}
    for cost in [0.001, 0.002, 0.003]:
        bn = to_real(ledger_lag(b, ret, rebal, cost, lag=1)["net"]); bench_cache[cost] = bn
        for nm, ww in [("盈利6因子", w), ("剔mega-cap", w_ex)]:
            net = to_real(ledger_lag(ww, ret, rebal, cost, lag=1)["net"])
            df = pd.concat([net.rename("s"), mkt, rf, bn.rename("bn")], axis=1).loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "s"])
            active = df["s"] - df["bn"]
            lo, hi = block_ci(df["s"].values, df["mkt"].values)
            rows.append(dict(候选=nm, 成本bp=cost * 1e4, CAGR差vs市场=cagr(df["s"]) - cagr(df["mkt"]),
                             夏普差vs市场=sharpe_excess(df["s"], df["rf"]) - sharpe_excess(df["mkt"], df["rf"]),
                             CI_lo=lo, CI_hi=hi, 最长跑输月=longest_under(active)))
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "task3_cost_mega.csv", index=False)
    print(stats.round(4).to_string(index=False), flush=True)

    print("[3/3] 年份/涨跌市拆分（10bp，盈利6因子）...", flush=True)
    net = to_real(ledger_lag(w, ret, rebal, 0.001, lag=1)["net"])
    df = pd.concat([net.rename("s"), mkt, rf], axis=1).dropna(subset=["mkt", "rf", "s"])
    df["active"] = df["s"] - df["mkt"]
    yr = df.groupby(df.index.year)["active"].mean() * 12
    up = df[df["mkt"] > 0]["active"].mean() * 12
    dn = df[df["mkt"] < 0]["active"].mean() * 12
    split = pd.DataFrame({"年份主动年化": yr})
    split.to_csv(HERE / "task3_yearly.csv")
    print(f"上涨月主动年化={up*100:+.2f}% 下跌月={dn*100:+.2f}%", flush=True)
    print(f"逐年跑赢年数={int((yr>0).sum())}/{len(yr)}", flush=True)
    print("注：2000-2025全部参与过选择＝开发历史，无真正未见过新样本；需2026+或他市数据做真OOS。", flush=True)
    print("已存 task3_cost_mega/yearly.csv", flush=True)


if __name__ == "__main__":
    main()