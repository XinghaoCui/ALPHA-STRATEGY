# -*- coding: utf-8 -*-
"""任务1：拆解1pp超额。冻结规则，同股票池/交易日/成本，4组合归因。
组合：市值加权复制(b) / 只用毛利(gp) / 只用负面(neg) / 两者合成(comb)。
逐月分解：超配好公司(多侧) / 低配弱公司(空侧) / 行业偏离 / 交易成本。
top10贡献股 + 剔除后剩余超额。重点测行业权重偏离（组内打分但全局归一化可能漂移）。
用修正连续持仓账本(次日成交lag1)。
用法：py -3.14 -B results/market_outperformance_20261127/attribution.py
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


def main():
    print("[1/4] 建面板+信号 ...", flush=True)
    d = prepare(None, None, top_univ=100000, min_price=5.0)
    rebal = d.rebal; univ = d.univ
    ind = load_industry_map(d.close.columns, rebal)
    mc = d.mcap.loc[rebal].where(univ)
    b = mc.div(mc.sum(axis=1), axis=0)
    fwd = forward_returns(d)
    fund = fundamental_chars(d); fext = fundamental_chars_ext(d)
    gp = fund["gp"].where(univ)
    cfo = fext["cfo_at"].where(univ); accr = fext["accr_bs"].where(univ); iss = fext["issuance"].where(univ)
    del fund, fext; gc.collect()
    ret = d.ret; del d; gc.collect()
    z_gp = within_group_z(gp, ind, mc, univ)
    z_iss = within_ind_z(iss, ind, univ); z_accr = within_ind_z(accr, ind, univ); z_cfo = within_ind_z(cfo, ind, univ)
    bad = z_iss.fillna(0) + (z_accr.fillna(0) - z_cfo.fillna(0))
    neg = -bad   # 负面信号取负=好
    comb = (0.5 * z_gp.fillna(0) + 0.5 * neg.fillna(0)).where(z_gp.notna() | z_iss.notna() | z_accr.notna())
    mkt, rf = ff_monthly()

    ports = {"复制b": b, "毛利gp": tilt_weights(b, z_gp, 1.0),
             "负面neg": tilt_weights(b, neg, 1.0), "合成comb": tilt_weights(b, comb, 1.0)}

    def to_real(s):
        out = s.copy(); out.index = out.index.to_period("M") + 1
        out.index = out.index.to_timestamp(how="end"); return out

    print("[2/4] 行业偏离测量 ...", flush=True)
    # 行业权重：w vs b
    ind_rows = []
    for nm, w in ports.items():
        dev_max = 0.0; dev_l2 = []
        for t in rebal:
            gt = ind.loc[t]
            bw = b.loc[t]; ww = w.loc[t]
            for g in gt.dropna().unique():
                mem = gt.index[gt == g]
                bi = bw.reindex(mem).sum(); wi = ww.reindex(mem).sum()
                dev_max = max(dev_max, abs(wi - bi))
                dev_l2.append((wi - bi) ** 2)
            # 行业权重TE（年化）
        ind_rows.append(dict(组合=nm, 行业权重最大偏离=dev_max, 行业偏离RMS=float(np.sqrt(np.mean(dev_l2)))))
    ind_dev = pd.DataFrame(ind_rows)
    print(ind_dev.round(5).to_string(index=False), flush=True)
    ind_dev.to_csv(HERE / "attribution_industry_dev.csv", index=False)

    print("[3/4] 逐月归因（多侧/空侧/行业配置/选股/成本）...", flush=True)
    bench_net = to_real(ledger_lag(b, ret, rebal, COST, lag=1)["net"])
    attr_rows = []; top_stocks = {}
    for nm, w in ports.items():
        if nm == "复制b":
            continue
        a = (w - b).loc[rebal]   # 主动权重（形成月）
        f = fwd.reindex(a.index)
        contrib = a * f   # 逐股逐月贡献
        long_side = contrib.clip(lower=0).sum(axis=1)   # 超配好公司
        short_side = contrib.clip(upper=0).sum(axis=1)  # 低配弱公司
        # 行业配置 vs 行业内选股分解
        alloc_contrib = pd.Series(0.0, index=a.index)
        sel_contrib = pd.Series(0.0, index=a.index)
        for t in a.index:
            gt = ind.loc[t]; at = a.loc[t]; ft = f.loc[t]; bt = b.loc[t]
            for g in gt.dropna().unique():
                mem = gt.index[gt == g]
                am = at.reindex(mem); bm = bt.reindex(mem); fm = ft.reindex(mem)
                ind_active = am.sum(); b_ind = bm.sum()
                if b_ind > 0:
                    a_alloc = ind_active * bm / b_ind   # 行业配置部分
                    a_sel = am - a_alloc                # 行业内选股部分
                    alloc_contrib.loc[t] += float((a_alloc * fm).sum())
                    sel_contrib.loc[t] += float((a_sel * fm).sum())
        book = ledger_lag(w, ret, rebal, COST, lag=1)
        net = to_real(book["net"])
        active_net = net - bench_net.reindex(net.index)
        # 成本拖累（组合成本 - 基准成本）
        cost_drag = to_real(book["turnover"]) * 2 * COST   # 近似
        # top10股（累计贡献）
        cum = contrib.sum(axis=0).sort_values(ascending=False)
        top10 = cum.head(10)
        total_gross = float(contrib.sum().sum())
        top10_sum = float(top10.sum())
        top_stocks[nm] = top10
        w_win = pd.concat([net.rename("s"), mkt, rf, bench_net.rename("bn")], axis=1).loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "s"])
        attr_rows.append(dict(组合=nm, 开发CAGR差vs市场=cagr(w_win["s"]) - cagr(w_win["mkt"]),
                              多侧年化=float(long_side.mean() * 12), 空侧年化=float(short_side.mean() * 12),
                              行业配置年化=float(alloc_contrib.mean() * 12), 行业内选股年化=float(sel_contrib.mean() * 12),
                              成本拖累年化=float(cost_drag.mean() * 12),
                              top10股贡献占比=top10_sum / total_gross if total_gross != 0 else np.nan,
                              剔top10后gross年化=(total_gross - top10_sum) / len(a.index) * 12))
    attr = pd.DataFrame(attr_rows)
    attr.to_csv(HERE / "attribution_decomp.csv", index=False)
    print(attr.round(4).to_string(index=False), flush=True)
    pd.DataFrame(top_stocks).to_csv(HERE / "attribution_top10.csv")
    print("[4/4] top10贡献股见 attribution_top10.csv", flush=True)
    print("已存 attribution_industry_dev/decomp/top10.csv", flush=True)


if __name__ == "__main__":
    main()