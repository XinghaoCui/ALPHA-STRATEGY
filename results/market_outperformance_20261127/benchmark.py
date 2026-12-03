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


def long_only_ledger(weights, daily, rebal, cost=COST, execution_lag=1,
                     return_details=False, missing_policy="bridge",
                     zero_target_policy="cash"):
    """长仓连续持仓账本（默认 next-close，X0 修复）。

    形成日 t 收盘后定目标，下一交易日收盘成交（execution_lag=1）：旧仓先按实际
    收益漂移到成交日收盘，成交日损益归旧库存；再相对漂移库存调仓并扣费，新仓
    从成交日下一交易日开始获益至下月末。returns 按形成月标签，carry 不遗漏。
    execution_lag=0 仅保留为形成日收盘成交的历史诊断，不得用于正式绩效。

    zero_target_policy="cash"：目标全零时在成交日清仓并持有现金；"hold"：保持
    漂移后的旧仓。missing_policy="bridge"：全 NaN 持有窗按退市/停牌现金桥接
    （不再额外计价）并在 n_bridge/逐股明细计数；"raise" 严格报错；"zero" 仅作
    明确诊断。return_details=True 额外返回逐股旧仓carry/新仓持仓/成本归因。
    """
    if int(execution_lag) != execution_lag or execution_lag < 0:
        raise ValueError("execution_lag must be a non-negative integer")
    execution_lag = int(execution_lag)
    if not np.isfinite(cost) or not (0.0 <= cost < 1.0):
        raise ValueError("cost must be in [0,1)")
    if missing_policy not in ("raise", "zero", "bridge"):
        raise ValueError("missing_policy must be 'raise', 'zero' or 'bridge'")
    if zero_target_policy not in ("cash", "hold"):
        raise ValueError("zero_target_policy must be 'cash' or 'hold'")
    days = pd.DatetimeIndex(daily.index)
    rebal = pd.DatetimeIndex(rebal)
    if not days.is_monotonic_increasing or not days.is_unique:
        raise ValueError("daily index must be strictly increasing")
    if not rebal.is_monotonic_increasing or not rebal.is_unique:
        raise ValueError("rebal must be strictly increasing")
    if not rebal.isin(days).all():
        raise ValueError("rebal dates must exist in daily index")
    if not weights.index.is_unique or not rebal.isin(weights.index).all():
        raise ValueError("weights index must be unique and cover rebal")
    cols = daily.columns
    if not cols.is_unique:
        raise ValueError("daily columns must be unique")
    if np.isinf(daily.values).any() or (daily.values < -1.0).any():
        raise ValueError("daily total returns must be finite or NaN, and >= -1")
    recs = []
    detail_recs = []
    prev = None          # 上月末股票权重（None=无股票）
    prev_cash = 1.0      # 上月末现金权重
    alive = True         # 总损失后资本归零，后续月记零收益
    for k in range(len(rebal) - 1):
        t = rebal[k]
        nxt = rebal[k + 1]
        if not alive:
            recs.append((t, 0.0, 0.0, 0.0, 0))
            continue
        i0 = days.get_loc(t)
        i1 = days.get_loc(nxt)
        if i0 + execution_lag >= i1:
            raise ValueError(f"execution day reaches next formation at {t} (lag={execution_lag})")
        exec_i = i0 + execution_lag
        raw = weights.loc[t].reindex(cols).astype(float)
        if np.isinf(raw.values).any() or (raw.values < -1e-12).any():
            raise ValueError(f"target weights must be finite and non-negative at {t}")
        target = raw.fillna(0.0).clip(lower=0.0)
        ts = float(target.sum())
        if ts > 0:
            target = target / ts
        else:
            target = pd.Series(0.0, index=cols)

        bridge_old = np.zeros(len(cols), dtype=bool)
        if prev is None:
            old_drift = np.zeros(len(cols))
            cash_exec = prev_cash
            nav_exec = prev_cash
            old_norm = np.zeros(len(cols))
        else:
            win1 = daily.iloc[i0 + 1:exec_i + 1].reindex(columns=cols).values
            held = prev.values > 0
            if held.any() and win1.shape[0] > 0:
                bad = np.isnan(win1[:, held]).all(axis=0)
                if missing_policy == "raise" and bad.any():
                    names = np.asarray(cols)[held][bad][:5]
                    raise ValueError(f"old holding all-NaN drift window at {t}: {names}")
                if missing_policy in ("bridge", "zero"):
                    bridge_old[np.flatnonzero(held)[bad]] = True
            cum1 = np.prod(1.0 + np.nan_to_num(win1, nan=0.0), axis=0)
            old_drift = prev.values * cum1
            old_drift[bridge_old] = 0.0
            cash_exec = prev_cash + float(prev.values[bridge_old].sum())
            nav_exec = float(old_drift.sum()) + cash_exec
            old_norm = old_drift / nav_exec if nav_exec > 0 else np.zeros(len(cols))

        if ts <= 0:
            if zero_target_policy == "hold":
                target = pd.Series(old_norm, index=cols)
            else:
                target = pd.Series(0.0, index=cols)

        trade_by_stock = np.abs(target.values - old_norm)
        trade = float(trade_by_stock.sum())
        if 1.0 - cost * trade <= 0:
            raise ValueError(f"cost eliminates NAV at {t}: trade={trade}, cost={cost}")
        nav_after = nav_exec * (1.0 - cost * trade)
        new_pos = target.values * nav_after
        cash_after = nav_after - float(new_pos.sum())
        if cash_after < -1e-12:
            raise RuntimeError(f"negative cash after rebalance at {t}: {cash_after}")
        cash_after = max(0.0, cash_after)

        win2 = daily.iloc[exec_i + 1:i1 + 1].reindex(columns=cols).values
        held_new = target.values > 0
        bridge_new = np.zeros(len(cols), dtype=bool)
        if held_new.any() and win2.shape[0] > 0:
            bad = np.isnan(win2[:, held_new]).all(axis=0)
            if missing_policy == "raise" and bad.any():
                names = np.asarray(cols)[held_new][bad][:5]
                raise ValueError(f"new holding all-NaN return window at {t}: {names}")
            if missing_policy in ("bridge", "zero"):
                bridge_new[np.flatnonzero(held_new)[bad]] = True
        cum2 = np.prod(1.0 + np.nan_to_num(win2, nan=0.0), axis=0)
        end = new_pos * cum2
        end[bridge_new] = 0.0
        cash_end = cash_after + float(new_pos[bridge_new].sum())
        end_nav = float(end.sum()) + cash_end
        net = end_nav - 1.0
        gross = end_nav / (1.0 - cost * trade) - 1.0

        prev_dollars = prev.values if prev is not None else np.zeros(len(cols))
        old_carry = old_drift - prev_dollars
        old_carry[bridge_old] = 0.0
        new_holding = end - new_pos
        new_holding[bridge_new] = 0.0
        cost_dollar = -nav_exec * cost * trade_by_stock
        total = old_carry + new_holding + cost_dollar
        if abs(float(total.sum()) - net) > 1e-10:
            raise RuntimeError(f"per-stock attribution does not reconcile at {t}")
        bridge = bridge_old | bridge_new
        if return_details:
            nz = (np.abs(old_carry) + np.abs(new_holding) + np.abs(cost_dollar)) > 0
            nz |= bridge
            for j in np.flatnonzero(nz):
                detail_recs.append({"date": t, "permno": cols[j],
                                    "old_carry": float(old_carry[j]),
                                    "new_holding": float(new_holding[j]),
                                    "cost": float(cost_dollar[j]),
                                    "total": float(total[j]),
                                    "bridge": bool(bridge[j])})
        recs.append((t, gross, net, trade / 2.0, int(bridge.sum())))
        if end_nav > 0:
            prev = pd.Series(end / end_nav, index=cols) if float(end.sum()) > 0 else None
            prev_cash = float(cash_end / end_nav)
        else:
            prev = None
            prev_cash = 0.0
            alive = False
    book = pd.DataFrame(recs, columns=["date", "gross", "net", "turnover", "n_bridge"]).set_index("date")
    if return_details:
        details = pd.DataFrame(detail_recs, columns=["date", "permno", "old_carry",
                                                     "new_holding", "cost", "total", "bridge"])
        return book, details
    return book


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
    fwd0 = forward_returns(d)   # lag0 历史诊断标签
    # 事前市值权重：mvel1 滞后市值，掩当期可投
    mc = d.mcap.where(d.univ)
    weights = mc.div(mc.sum(axis=1), axis=0)
    weights = weights.loc[d.rebal]
    print(f"    面板 {d.close.shape[0]} 日 × {d.close.shape[1]} 股；调仓月 {len(d.rebal)}", flush=True)

    print("[3/4] 可交易复制账本：lag0诊断对账 + lag1正式执行 ...", flush=True)
    book0 = long_only_ledger(weights, d.ret, d.rebal, COST, execution_lag=0)
    simple0 = (weights * fwd0.reindex(weights.index)).sum(axis=1)
    common0 = book0.index.intersection(simple0.dropna().index)
    recon0 = float((book0.loc[common0, "gross"] - simple0.loc[common0]).abs().max())
    print(f"    lag0零主动对账：gross vs Σw·fwd0 max diff={recon0:.3e}（应≈0）", flush=True)
    book = long_only_ledger(weights, d.ret, d.rebal, COST, execution_lag=1)
    print(f"    lag1正式账本：n={len(book)}，首期新仓从形成日+2开始获益", flush=True)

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
    print(f"[对账] lag0零主动最大绝对差={recon0:.3e}（历史诊断；正式为lag1）", flush=True)
    print("已存 benchmark_monthly.csv / benchmark_stats.csv", flush=True)


if __name__ == "__main__":
    main()