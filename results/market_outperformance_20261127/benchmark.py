# -*- coding: utf-8 -*-
"""地基：主基准 + 可交易市值加权复制 + 零主动权重对账 + 起跑线同窗表。

主基准 = FF mkt（日度 mkt=mktrf+rf 已验证），按日复利到自然月。
可交易复制 = CRSP 当期可投股票、事前滞后市值(mvel1)市值加权长仓，月度调仓，
tot_ret 含股息/退市，成本从漂移后库存算到新目标。上市地 exchcd∈{1,2,3}，原始价≥$5
（数据无 shrcd，普通股口径为近似，见 PRE_REGISTRATION §2）。
策略按收益实现月匹配（形成月 t 的持有收益记到 t+1 自然月）。

用法：py -3.14 -B results/market_outperformance_20261127/benchmark.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from data_loader import load_ff
from factors import prepare
from factor_eval import forward_returns

COST = 0.0010
WIN_A, WIN_B = "2015-02-01", "2025-12-31"   # 131 实现月主对比窗


def ff_monthly():
    ff = load_ff()
    ff["date"] = pd.to_datetime(ff["date"])
    ff = ff.set_index("date").sort_index()
    per = ff.index.to_period("M")
    mkt = (1 + ff["mkt"]).groupby(per).prod() - 1
    rf = (1 + ff["rf"]).groupby(per).prod() - 1
    idx = mkt.index.to_timestamp(how="end")
    return pd.Series(mkt.values, index=idx, name="mkt"), pd.Series(rf.values, index=idx, name="rf")


def long_only_ledger(weights, daily, rebal, cost=COST):
    """长仓市值加权账本：形成月 t 定目标权重，持有 t→次月末，日内漂移，月初按新目标计订单成本。
    返回 (gross, net, turnover) 按形成月标签。gross=Σw·fwd（与简单月调仓精确一致）。"""
    days = daily.index
    cols = daily.columns
    recs = []
    prev = None
    for k in range(len(rebal) - 1):
        t = rebal[k]; nxt = rebal[k + 1]
        i0 = days.get_loc(t); i1 = days.get_loc(nxt)
        target = weights.loc[t].reindex(cols).fillna(0.0).clip(lower=0.0)
        s = float(target.sum())
        if s <= 0:
            continue
        target = target / s
        trade = float(target.subtract(prev, fill_value=0.0).abs().sum()) if prev is not None else float(target.sum())
        nav = 1.0 - cost * trade
        win = daily.iloc[i0 + 1:i1 + 1].reindex(columns=cols).fillna(0.0).values
        cum = np.prod(1.0 + win, axis=0)
        gross = float((target.values * cum).sum() - 1.0)
        end = target.values * nav * cum
        end_nav = float(end.sum())
        net = end_nav - 1.0
        recs.append((t, gross, net, trade / 2.0))
        prev = pd.Series(end / end_nav, index=cols) if end_nav > 0 else target
    return pd.DataFrame(recs, columns=["date", "gross", "net", "turnover"]).set_index("date")


def cagr(r):
    r = pd.Series(r).dropna()
    return float((1 + r).prod() ** (12 / len(r)) - 1)


def sharpe_excess(r, rf):
    e = (pd.Series(r) - pd.Series(rf)).dropna()
    return float(e.mean() / e.std() * np.sqrt(12)) if e.std() > 0 else np.nan


def mdd(r):
    c = (1 + pd.Series(r).dropna()).cumprod()
    return float((c / c.cummax().clip(lower=1.0) - 1).min())


def main():
    print("[1/4] FF 主基准月复利 ...", flush=True)
    mkt, rf = ff_monthly()

    print("[2/4] 构建可投面板（broad universe）+ 滞后市值权重 ...", flush=True)
    d = prepare(None, None, top_univ=100000, min_price=5.0)
    fwd = forward_returns(d)
    # 事前市值权重：mvel1 滞后市值，掩当期可投
    mc = d.mcap.where(d.univ)
    weights = mc.div(mc.sum(axis=1), axis=0)
    weights = weights.loc[d.rebal]
    print(f"    面板 {d.close.shape[0]} 日 × {d.close.shape[1]} 股；调仓月 {len(d.rebal)}", flush=True)

    print("[3/4] 可交易复制账本 + 零主动对账 ...", flush=True)
    book = long_only_ledger(weights, d.ret, d.rebal, COST)
    # 零主动对账：账本 gross 应精确等于 Σ w·fwd（简单月调仓）
    simple = (weights * fwd.reindex(weights.index)).sum(axis=1)
    common = book.index.intersection(simple.dropna().index)
    recon = float((book.loc[common, "gross"] - simple.loc[common]).abs().max())
    print(f"    零主动对账：账本gross vs Σw·fwd 最大绝对差 = {recon:.3e}（应≈0）", flush=True)

    # 实现月对齐
    def to_real(s):
        out = s.copy()
        out.index = out.index.to_period("M") + 1
        out.index = out.index.to_timestamp(how="end")
        return out

    rep_g = to_real(book["gross"]); rep_n = to_real(book["net"])
    flag = pd.read_csv(ROOT / "results/riskparity_baseline_series.csv", index_col=0, parse_dates=True)["风险平价iv"]
    flag = to_real(flag)

    print("[4/4] 同窗起跑线表 ...", flush=True)
    df = pd.concat([rep_n.rename("复制净"), rep_g.rename("复制毛"), mkt, rf, flag.rename("旗舰")], axis=1)
    df.to_csv(HERE / "benchmark_monthly.csv")

    rows = []
    for lab, a, b in [("主窗131月", WIN_A, WIN_B), ("全样本2000+", "2000-01-01", "2025-12-31")]:
        w = df.loc[a:b].dropna(subset=["mkt", "rf"])
        n = len(w)
        for nm in ["复制净", "复制毛", "mkt", "旗舰"]:
            if nm not in w:
                continue
            s = w[nm].dropna()
            ww = w.loc[s.index]
            beta = float(np.cov(s, ww["mkt"], ddof=0)[0, 1] / np.var(ww["mkt"])) if np.var(ww["mkt"]) > 0 else np.nan
            te = float((s - ww["mkt"]).std() * np.sqrt(12))
            rows.append(dict(窗=lab, 序列=nm, 月数=len(s), CAGR=cagr(s),
                             超额夏普=sharpe_excess(s, ww["rf"]), 市场β=beta,
                             MDD=mdd(s), 跟踪误差=te,
                             CAGR差vs市场=cagr(s) - cagr(ww["mkt"])))
        # 现金单列
        rows.append(dict(窗=lab, 序列="现金rf", 月数=n, CAGR=cagr(w["rf"]),
                         超额夏普=0.0, 市场β=0.0, MDD=0.0, 跟踪误差=np.nan,
                         CAGR差vs市场=cagr(w["rf"]) - cagr(w["mkt"])))
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "benchmark_stats.csv", index=False)
    print(stats.round(4).to_string(index=False), flush=True)

    # 复制差专项（主窗）
    w = df.loc[WIN_A:WIN_B].dropna(subset=["mkt", "复制毛"])
    print(f"\n[复制差] 可交易复制(毛) vs FF主基准 主窗：CAGR差={cagr(w['复制毛'])-cagr(w['mkt']):+.4f}, "
          f"跟踪误差={float((w['复制毛']-w['mkt']).std()*np.sqrt(12)):.4f}, "
          f"β={np.cov(w['复制毛'],w['mkt'],ddof=0)[0,1]/np.var(w['mkt']):.4f}, "
          f"相关={w['复制毛'].corr(w['mkt']):.4f}", flush=True)
    print(f"[对账] 零主动最大绝对差={recon:.3e}", flush=True)
    print("已存 benchmark_monthly.csv / benchmark_stats.csv", flush=True)


if __name__ == "__main__":
    main()