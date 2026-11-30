"""隔夜反转「小盘分散腿」：与方向A核心（动量+目标波动+对冲）组合的可投性检验。

负责人 2026-11-14 拍板「作小盘分散腿试试」。背景（已验证，results/on_mom_verify_*）：
隔夜反转 on_mom（过去12-1月隔夜收益复利，修复后 IC≈−0.010/NW-t≈−2.40）定向后净夏普≈0.34
（旧≈0.57 为修复前 universe/成本口径，作废；见 on_mom_verify_summary.csv），
但【容量受限】——top3000 有效、top1000≈−0.05、top500≈0.07（大盘几乎消失）。故阿尔法
集中在 top3000 的【小盘段】（市值秩 ~1000–3000）。正式关4 的 50/50 信号级复合给 Δ净夏普
≈+0.57（修复后；旧+0.49 作废），但那是把隔夜反转塞进同一 top3000 universe、且未计小盘容量/真实开盘执行成本。

本脚本回答 AGENT.md §7 下一步⑨ 的三轴 + 组合腿：
  ① 更小盘池：把隔夜反转限制到小盘段（500-3000 / 1000-3000 / 1500-3000）， standalone
     净夏普是否更强？（先验选 1000-3000 为主腿：on_mom_verify 已证 top1000 消失→阿尔法
     在 1000-3000，避免事后挑最优 band 的选择偏差。）
  ② 执行成本敏感性：小盘价差更宽，单边成本 5/15/25/50/75bp 扫描，找盈亏平衡与「仍增益
     核心」的成本上限。真实开盘执行（t+1 open→open，建仓价在信号之后）。
  ③ 日频化：同一隔夜反转经济信号，月频(12-1)→周频(过去21日)→日频(过去5日)，换手飙升
     后含成本净夏普是否被杀？（探索性，诚实记录负结果。）
  ④ 分散腿组合：方向A核心（top3000 动量+目标波动+对冲，修复后净夏普≈0.73）+ 小盘隔夜腿
     （1000-3000，开盘执行）按资本权重 w∈{0,0.1,0.2,0.3} 混合（容量受限→小权重），
     测 Δ净夏普/回撤/相关。与正式关4 的 50/50 信号复合 +0.49 对照，给出【可投】的现实增量。

严格无前视：信号≤t（隔夜收益用到 t 日开盘，t 日收盘决策）；建仓在 t+1 开盘；市值用滞后
mvel1；band 按 t 日滞后市值秩；σ̂ 仅≤t 过去126日；beta=rolling.shift(1) 仅≤t-1；前向 t→t+1。
定向口径：翻【原始信号】(−on_mom) 再进 evaluate（IC 转正、net 即定向净），绝不翻 net 序列。
tot_ret 含退市。成本从简（负责人 2026-11-14）：比例单边 bp，净=毛−2·c·换手；不建冲击/融券/
容量重模型——容量以「成本敏感性 + 小权重 + 成交额代理」定性刻画。
内存卫生：prepare 后裁到「曾入 top3000」的活跃列（~5-8k vs 全 ~28k），日频只加载一次复用，
重中间框 del+gc.collect()，单进程串行。结果（派生聚合，无原始授权数据）-> results/overnight_smallcap_*。
用法：PYTHONIOENCODING=utf-8 py overnight_smallcap_leg.py [--start 2018-01-01] [--univ 3000]
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import forward_returns, evaluate, COST
from characteristics_alpha import _monthly_from_daily
from momentum_targetvol import build_ls, realized_vol, perf
from portfolio_multifactor import hedge_series
from factor_fundamentals import nw_t, subperiod_ic
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
# 先验主腿 band（市值秩区间，左开右闭）：on_mom_verify 证 top1000 消失→阿尔法在 1000-3000
PRIMARY_BAND = (1000, 3000)
BANDS = {"全top3000": (0, 3000), "中盘500-3000": (500, 3000),
         "小盘1000-3000": (1000, 3000), "小盘1500-3000": (1500, 3000)}
COSTS_BP = [5, 15, 25, 50, 75]          # 单边 bp 扫描
LEG_WEIGHTS = [0.0, 0.1, 0.2, 0.3]      # 小盘腿资本权重（容量受限→小权重）


_PRC_CACHE: dict = {}


def raw_price_panel(d: FactorData) -> pd.DataFrame:
    """原始收盘价面板（prc，负值=买卖中点）。价格门槛必须用原始价：adjclose 含
    未来拆股/分红调整因子，用其做资格过滤会引入前视（审计 P1-M 修复）。
    按 (起止日, 列名) 进程内缓存，只加载一次。"""
    key = (d.close.index[0], d.close.index[-1], tuple(d.close.columns))
    if key not in _PRC_CACHE:
        px = load_crsp(columns=["permno", "date", "prc"],
                       start=d.close.index.min(), end=d.close.index.max(), float32=True)
        p = px.pivot(index="date", columns="permno", values="prc").sort_index()
        _PRC_CACHE[key] = p.reindex(index=d.close.index, columns=d.close.columns)
        del px
        gc.collect()
    return _PRC_CACHE[key]


def rank_band(d: FactorData, dates, lo: int, hi: int,
              top: int = 3000, min_price: float = 5.0) -> pd.DataFrame:
    """在 top-universe 内按【滞后市值秩】取 band (lo, hi]（逐日，无前视）。
    lo=0,hi=top 时复现 prepare 的 univ（用于 sanity）。价格门槛用原始 |prc|。"""
    mask = pd.DataFrame(False, index=dates, columns=d.close.columns)
    if d.close.shape[1] <= lo:
        return mask                    # 空 band（合成 toy 安全短路，不加载原始价）
    raw = raw_price_panel(d)
    for t in dates:
        c = d.close.loc[t]
        p = raw.loc[t].abs()           # 原始价门槛（无前视；旧版 adjclose 含未来因子）
        m = d.mcap.loc[t]
        elig = (p >= min_price) & c.notna() & m.notna()
        ranks = m.where(elig).rank(ascending=False, method="first")
        mask.loc[t] = elig & (ranks > lo) & (ranks <= hi)
    return mask


def decision_pools(d, dates, lo=1000, top=3000, min_price=5.0):
    """Rank the full cross-section at each actual decision; slice columns afterwards."""
    dates = pd.DatetimeIndex(dates).unique().sort_values()
    raw = raw_price_panel(d)
    universe = pd.DataFrame(False, index=dates, columns=d.close.columns)
    band = universe.copy()
    for t in dates:
        cap = d.mcap.loc[t]
        valid = raw.loc[t].abs().ge(min_price) & d.close.loc[t].notna() & cap.notna()
        ranks = cap.where(valid).rank(ascending=False, method="first")
        universe.loc[t] = ranks.le(top)
        band.loc[t] = ranks.gt(lo) & ranks.le(top)
    cols = universe.columns[universe.any(axis=0)]
    return universe[cols], band[cols]


def frozen_signal_at_decisions(signal, dates, eligible):
    """Carry the last published signal row, including its NaNs, then apply today's eligibility."""
    dates = pd.DatetimeIndex(dates)
    return signal.reindex(dates, method="ffill").where(eligible.loc[dates, signal.columns])


def open_forward(opv: np.ndarray, positions: list[int], hold: int) -> np.ndarray:
    """真实开盘执行前向收益：t 之后第一个交易日开盘建仓，持有 hold 个交易日后开盘平。
    positions=rebal 日在日频索引中的位置；建仓价 op[i+1] 在信号(≤i)之后→无前视。"""
    n = opv.shape[0]
    fwd = np.full((len(positions), opv.shape[1]), np.nan, dtype=np.float32)
    for k, i in enumerate(positions):
        a, b = i + 1, i + 1 + hold
        if b >= n:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            fwd[k] = opv[b] / opv[a] - 1.0
    return fwd


def overnight_signal(onv: np.ndarray, positions: list[int], lookback: int,
                     band: np.ndarray) -> np.ndarray:
    """过去 lookback 个交易日隔夜收益复利，翻原始信号定向（反转），掩码到 band。
    用到 t 日（含）隔夜收益（t 日开盘已知），t 日收盘决策→无前视。"""
    sig = np.full((len(positions), onv.shape[1]), np.nan, dtype=np.float32)
    minobs = max(2, lookback // 2)
    for k, i in enumerate(positions):
        if i - lookback + 1 < 0:
            continue
        block = onv[i - lookback + 1:i + 1]
        cnt = (~np.isnan(block)).sum(0)
        cum = np.nanprod(1.0 + block, axis=0) - 1.0
        cum[cnt < minobs] = np.nan
        sig[k] = np.where(band[k], -cum, np.nan)     # 翻原始信号（反转定向）
    return sig


def net_sharpe(ls: pd.Series, to: float, cost: float, ppy: int = 12) -> float:
    """定向净夏普：ls 已是定向 gross（信号翻过），照扣成本 2·c·换手。"""
    net = ls - 2 * cost * to
    sd = net.std()
    return float(net.mean() / sd * np.sqrt(ppy)) if sd else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--window", type=int, default=126)
    ap.add_argument("--cap", type=float, default=1.5)
    ap.add_argument("--target", type=float, default=0.12)
    ap.add_argument("--beta-win", type=int, default=36)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- 数据
    print("[1/7] 准备数据（日频只加载一次）+ 裁活跃列 ...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    active = d.close.columns[d.univ.any(axis=0).values]      # 曾入 top3000 的列
    d = FactorData(d.close[active], d.ret[active], d.mcap[active],
                   d.dollarvol[active], d.ff, d.rebal, d.univ[active])
    print(f"    {len(d.rebal)} 月, top{args.univ}; 活跃列 {len(active)} "
          f"(裁掉非 universe 列省内存)", flush=True)
    fwd_cc = forward_returns(d)                              # close→close tot_ret 含退市
    px = load_crsp(columns=["permno", "date", "adjopen", "adjclose"],
                   start=args.start, end=args.end, float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    cl = px.pivot(index="date", columns="permno", values="adjclose").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    cl = cl.reindex(index=d.close.index, columns=d.close.columns)
    with np.errstate(divide="ignore", invalid="ignore"):
        on = op / cl.shift(1) - 1.0                          # 隔夜=今开/昨收−1
    del cl; gc.collect()
    on_m = _monthly_from_daily(d, on)                        # 月复利隔夜

    # on_mom 12-1 月隔夜复利（跳当月，≥8有效月），与 characteristics_alpha 同口径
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
    oriented = -on_mom                                       # 翻原始信号→反转定向
    del on_m; gc.collect()

    # 真实开盘执行月频前向：t 之后第一个开盘建仓，持有到下一调仓月之后第一个开盘
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    opv = op.values
    fo = np.full((len(d.rebal), opv.shape[1]), np.nan, dtype=np.float32)
    for k in range(len(d.rebal) - 1):
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        if b >= opv.shape[0]:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            fo[k] = opv[b] / opv[a] - 1.0
    fwd_open = pd.DataFrame(fo, index=d.rebal, columns=d.close.columns)
    del fo; gc.collect()

    # band 掩码（月频）+ sanity：rank_band(0,3000)==univ
    bands = {nm: rank_band(d, d.rebal, lo, hi, top=args.univ)
             for nm, (lo, hi) in BANDS.items()}
    same = bool((bands["全top3000"] == d.univ).all().all())
    print(f"    band sanity: rank_band(0,{args.univ})==univ → {same}", flush=True)

    # ---------------------------------------------------------------- ① 更小盘池
    print(f"\n[2/7] ① 更小盘池：隔夜反转 standalone（定向，月频，含成本{COST*1e4:.0f}bp）...", flush=True)
    pool_rows = []
    pool_store = {}
    for nm, band in bands.items():
        sig = oriented.where(band)
        for fw_name, fw in [("收盘tot_ret", fwd_cc), ("开盘open→open", fwd_open)]:
            r = evaluate(sig, d, fw, f"{nm}|{fw_name}")
            sp = subperiod_ic(r["ic_series"])
            # 容量代理：band 内成交额中位（$百万/日）与名数
            dv = d.dollarvol.loc[d.rebal].where(band)
            cap_med = float(dv.median().median()) / 1e6
            n_names = float(band.sum(axis=1).mean())
            row = dict(池=nm, 前向=fw_name, IC=r["ic"]["mean"],
                       NW_t=nw_t(r["ic_series"].values),
                       净夏普=r["net_sharpe"], 毛夏普=r["ls_sharpe"],
                       净年化=r["net_ann"], 换手=r["turnover"], 月数=r["n_months"],
                       成交额中位百万=cap_med, 名数=n_names,
                       IC_00_07=sp["IC_00_07"], IC_08_15=sp["IC_08_15"],
                       IC_16_25=sp["IC_16_25"])
            pool_rows.append(row)
            pool_store[(nm, fw_name)] = r
            print(f"    {nm:14s} {fw_name:14s} IC={row['IC']:+.4f} NW={row['NW_t']:+.2f} "
                  f"净夏普={row['净夏普']:+.3f} 换手={row['换手']:.3f} "
                  f"成交额中位=${cap_med:.1f}M 名数={n_names:.0f}", flush=True)
    pool_tab = pd.DataFrame(pool_rows).set_index(["池", "前向"])

    # sanity 锚：top3000 定向净夏普对 on_mom_verify 同批 CSV（R2-P1-10：旧硬编码
    # ≈0.566/0.538 是修复前 universe/成本口径的陈旧锚，现动态引用；并列秩处理差异
    # 允许 ~0.003 Sharpe 有界差，N6-B1）。
    anchor = pool_tab.loc[("全top3000", "收盘tot_ret"), "净夏普"]
    anchor_open = pool_tab.loc[("全top3000", "开盘open→open"), "净夏普"]
    try:
        omv = pd.read_csv(RESULTS / "on_mom_verify_summary.csv", index_col=0)
        ref_cc = float(omv.loc["基线top3000", "定向净夏普"])
        ref_op = float(omv.loc["开盘执行open→open", "定向净夏普"])
        print(f"\n    [sanity] top3000 收盘定向净夏普={anchor:.3f}（on_mom_verify={ref_cc:.3f}，"
              f"Δ={anchor-ref_cc:+.4f}） / 开盘={anchor_open:.3f}（={ref_op:.3f}，"
              f"Δ={anchor_open-ref_op:+.4f}）", flush=True)
    except (FileNotFoundError, KeyError):
        print(f"\n    [sanity] top3000 收盘定向净夏普={anchor:.3f} / 开盘={anchor_open:.3f}"
              f"（on_mom_verify_summary.csv 不在，跳过对照）", flush=True)

    # ---------------------------------------------------------------- ② 成本敏感性
    print("\n[3/7] ② 执行成本敏感性（开盘执行，定向净夏普 vs 单边bp）...", flush=True)
    cost_rows = []
    for nm in ["全top3000", "小盘1000-3000", "小盘1500-3000"]:
        r = pool_store[(nm, "开盘open→open")]
        ls, to = r["ls_series"], r["turnover"]
        for bp in COSTS_BP:
            c = bp / 1e4
            ns = net_sharpe(ls, to, c)
            na = float((ls - 2 * c * to).mean() * 12)
            cost_rows.append(dict(池=nm, 单边bp=bp, 净夏普=ns, 净年化=na))
        # 盈亏平衡成本（净夏普=0）：gross_mean = 2·c·to → c = gross_mean/(2·to)
        be = float(ls.mean() / (2 * to)) * 1e4 if to else np.nan
        print(f"    {nm:14s} 毛夏普={r['ls_sharpe']:+.3f} 盈亏平衡≈{be:.0f}bp "
              f"| 净夏普@15bp={net_sharpe(ls,to,0.0015):+.3f} "
              f"@50bp={net_sharpe(ls,to,0.005):+.3f}", flush=True)
    cost_tab = pd.DataFrame(cost_rows).set_index(["池", "单边bp"])

    # ---------------------------------------------------------------- ④ 分散腿组合
    print("\n[4/7] ④ 方向A核心 + 小盘隔夜腿（资本权重混合，月频净收益）...", flush=True)
    # 核心：top3000 动量 + 目标波动 + 对冲（复现方向A，修复后净夏普≈0.73；旧≈1.04 作废）
    mom = raw_momentum(d)
    mom_daily, mom_monthly, mom_to = build_ls(d, mom.where(d.univ))
    sigma = realized_vol(mom_daily, mom_monthly.index, args.window)
    w = (args.target / sigma).clip(upper=args.cap)
    w = w.where(sigma.notna(), 1.0)
    mk, beta = hedge_series(mom_monthly, d, args.beta_win)
    to_base = mom_to.fillna(float(mom_to.mean()))
    dw = w.diff().abs().fillna(0.0)
    dwbeta = (w * beta).diff().abs().fillna(0.0)
    core_gross = w * (mom_monthly - beta * mk)
    # 期货对冲=单腿名义 w·beta，成交|Δ(w·beta)|→to项÷2（统一口径）
    core_to = w * to_base + dw + 0.5 * dwbeta
    core_net = core_gross - 2 * COST * core_to.where(core_gross.notna())
    core_ps = perf(core_net)
    print(f"    [sanity] 方向A核心 净夏普={core_ps['sharpe']:.3f}（对照 portfolio_momentum_stats 同口径值）"
          f" 净MDD={core_ps['mdd']*100:.1f}% 净年化={core_ps['ann']*100:.1f}%", flush=True)
    del mom, mom_daily, sigma, w, mk, beta, core_gross, core_to; gc.collect()

    # 小盘腿：主 band 1000-3000，开盘执行，净收益@15bp & @50bp
    sl = pool_store[("小盘1000-3000", "开盘open→open")]
    sleeve_ls, sleeve_to = sl["ls_series"], sl["turnover"]
    sleeve_net = {bp: sleeve_ls - 2 * (bp / 1e4) * sleeve_to for bp in [15, 50]}
    idx = core_net.index.intersection(sleeve_ls.index)
    core_a = core_net.reindex(idx)
    core_base = perf(core_a)        # Δ基线=对齐窗口上的纯核心（w=0 时 Δ严格=0）
    corr_cs = float(core_a.corr(sleeve_ls.reindex(idx)))
    print(f"    核心 vs 小盘腿 月净收益相关={corr_cs:+.3f}（低相关=分散证据）", flush=True)
    print(f"    小盘腿 standalone 净夏普@15bp={net_sharpe(sleeve_ls,sleeve_to,0.0015):+.3f}"
          f" @50bp={net_sharpe(sleeve_ls,sleeve_to,0.005):+.3f}", flush=True)

    leg_rows = []
    leg_series = {"核心": core_a}
    for bp in [15, 50]:
        slv = sleeve_net[bp].reindex(idx)
        leg_series[f"小盘腿@{bp}bp"] = slv
        for ws in LEG_WEIGHTS:
            comb = (1 - ws) * core_a + ws * slv
            ps = perf(comb)
            leg_rows.append(dict(成本bp=bp, 小盘权重=ws, 净夏普=ps["sharpe"],
                                 净年化=ps["ann"], 净MDD=ps["mdd"],
                                 净Calmar=ps["calmar"], 净CVaR95=ps["cvar95"],
                                 Δ净夏普=ps["sharpe"] - core_base["sharpe"]))
            if abs(ws - 0.2) < 1e-9:
                leg_series[f"核心+20%腿@{bp}bp"] = comb
    leg_tab = pd.DataFrame(leg_rows).set_index(["成本bp", "小盘权重"])
    print("\n    组合净夏普（行=小盘腿资本权重；核心腿恒@10bp，成本bp档仅作用于小盘腿；"
          "ws=0行=纯核心@10bp，不随档变）：", flush=True)
    piv = leg_tab.reset_index().pivot(index="小盘权重", columns="成本bp", values="净夏普")
    print(zh(piv).round(3).to_string(), flush=True)
    print("\n    Δ净夏普 vs 纯核心：", flush=True)
    pivd = leg_tab.reset_index().pivot(index="小盘权重", columns="成本bp", values="Δ净夏普")
    print(zh(pivd).round(3).to_string(), flush=True)

    # ---------------------------------------------------------------- ③ 日频化
    print("\n[5/7] ③ 日频化（小盘1000-3000，开盘执行，短窗隔夜反转）...", flush=True)
    # 周频：每周末交易日；日频：每交易日。信号=过去L日隔夜复利（定向），持有H日open→open。
    week_dates = pd.DatetimeIndex(
        pd.Series(d.close.index, index=d.close.index)
        .groupby([d.close.index.isocalendar().year, d.close.index.isocalendar().week])
        .max().values)
    freq_specs = [("月频(12-1月)", d.rebal, None, None, 12),
                  ("周频(过去21日)", week_dates, 21, 5, 52),
                  ("日频(过去5日)", d.close.index, 5, 1, 252)]
    freq_rows = []
    onv_full = on.values
    for label, dates, L, H, ppy in freq_specs:
        if L is None:                       # 月频：复用已验证 12-1 信号 + 月频开盘前向
            band = bands["小盘1000-3000"]
            sig = oriented.where(band)
            r15 = evaluate(sig, d, fwd_open, label, ppy=ppy)
            ls, to = r15["ls_series"], r15["turnover"]
            nper = r15["n_months"]
        else:
            pos = [d.close.index.get_loc(t) for t in dates]
            band = rank_band(d, dates, *PRIMARY_BAND, top=args.univ).values
            sigv = overnight_signal(onv_full, pos, L, band)
            fwdv = open_forward(opv, pos, H)
            sig = pd.DataFrame(sigv, index=dates, columns=d.close.columns)
            fw = pd.DataFrame(fwdv, index=dates, columns=d.close.columns)
            r15 = evaluate(sig, d, fw, label, ppy=ppy)
            ls, to = r15["ls_series"], r15["turnover"]
            nper = r15["n_months"]
            del sigv, fwdv, sig, fw, band; gc.collect()
        ns15 = net_sharpe(ls, to, 0.0015, ppy)
        ns50 = net_sharpe(ls, to, 0.005, ppy)
        gross_sh = float(ls.mean() / ls.std() * np.sqrt(ppy)) if ls.std() else np.nan
        freq_rows.append(dict(频率=label, 期数=nper, 毛夏普=gross_sh,
                              净夏普15bp=ns15, 净夏普50bp=ns50, 换手=to,
                              年化换手=to * ppy))
        print(f"    {label:16s} 期数={nper:5d} 毛夏普={gross_sh:+.3f} "
              f"净@15bp={ns15:+.3f} 净@50bp={ns50:+.3f} "
              f"换手/期={to:.3f} 年化换手={to*ppy:.1f}", flush=True)
    freq_tab = pd.DataFrame(freq_rows).set_index("频率")
    del onv_full, on, op, opv; gc.collect()

    # ---------------------------------------------------------------- 判决
    print("\n[6/7] 判决逻辑 ...", flush=True)
    prim_open = pool_tab.loc[("小盘1000-3000", "开盘open→open"), "净夏普"]
    base_open = pool_tab.loc[("全top3000", "开盘open→open"), "净夏普"]
    d15 = leg_tab.loc[(15, 0.2), "Δ净夏普"]
    d50 = leg_tab.loc[(50, 0.2), "Δ净夏普"]
    verdict = [
        f"小盘集中：1000-3000 开盘净夏普={prim_open:+.3f} vs 全top3000={base_open:+.3f}"
        f"（{prim_open/base_open*100:.0f}%）→ 小盘段{'更强' if prim_open>base_open else '未更强'}",
        f"分散腿@20%权重：Δ净夏普 15bp={d15:+.3f} / 50bp={d50:+.3f}"
        f"（正式关4 50/50信号复合=+0.49，本腿容量受限+真实开盘→现实增量更小）",
        f"核心 vs 小盘腿相关={corr_cs:+.3f}（低相关→分散崩溃风险）",
        f"日频化：日频净@50bp={freq_tab.loc['日频(过去5日)','净夏普50bp']:+.3f}"
        f" vs 月频={freq_tab.loc['月频(12-1月)','净夏普50bp']:+.3f}"
        f"（年化换手 {freq_tab.loc['日频(过去5日)','年化换手']:.0f} vs "
        f"{freq_tab.loc['月频(12-1月)','年化换手']:.0f}）→ 高频被换手/成本{'杀掉' if freq_tab.loc['日频(过去5日)','净夏普50bp']<0 else '侵蚀'}",
    ]
    print("    " + "\n    ".join(verdict), flush=True)

    # ---------------------------------------------------------------- 图 + CSV
    print("\n[7/7] 图 + CSV ...", flush=True)
    fig, ax = plt.subplots(2, 2, figsize=(16, 11))
    # (a) 池 band 净夏普（收盘 vs 开盘）
    bnames = list(BANDS)
    cc = [pool_tab.loc[(b, "收盘tot_ret"), "净夏普"] for b in bnames]
    oo = [pool_tab.loc[(b, "开盘open→open"), "净夏普"] for b in bnames]
    x = np.arange(len(bnames))
    ax[0, 0].bar(x - 0.2, cc, 0.4, label="收盘tot_ret", color="tab:red")
    ax[0, 0].bar(x + 0.2, oo, 0.4, label="开盘open→open", color="tab:blue")
    ax[0, 0].set_xticks(x); ax[0, 0].set_xticklabels(bnames, fontsize=9)
    ax[0, 0].axhline(0, color="k", lw=0.6); ax[0, 0].legend(fontsize=9)
    ax[0, 0].set_ylabel(f"定向净夏普（含成本{COST*1e4:.0f}bp）")   # R2-P1-10：标签随 COST，旧硬编码15bp误标
    ax[0, 0].set_title("① 更小盘池：隔夜反转 standalone 净夏普")
    # (b) 成本敏感性
    for nm, color in [("全top3000", "tab:red"), ("小盘1000-3000", "tab:blue"),
                      ("小盘1500-3000", "tab:green")]:
        ys = [cost_tab.loc[(nm, bp), "净夏普"] for bp in COSTS_BP]
        ax[0, 1].plot(COSTS_BP, ys, "o-", label=nm, color=color)
    ax[0, 1].axhline(0, color="k", lw=0.6)
    ax[0, 1].set_xlabel("单边成本（bp）"); ax[0, 1].set_ylabel("定向净夏普")
    ax[0, 1].legend(fontsize=9); ax[0, 1].set_title("② 执行成本敏感性（开盘执行）")
    # (c) 频率阶梯：净夏普 vs 年化换手
    fl = list(freq_tab.index)
    ax2 = ax[1, 0]
    ax2.bar(range(len(fl)), [freq_tab.loc[f, "净夏普15bp"] for f in fl],
            0.4, label="净@15bp", color="tab:blue")
    ax2.bar(np.arange(len(fl)) + 0.4, [freq_tab.loc[f, "净夏普50bp"] for f in fl],
            0.4, label="净@50bp", color="tab:orange")
    ax2.set_xticks(np.arange(len(fl)) + 0.2); ax2.set_xticklabels(fl, fontsize=8)
    ax2.axhline(0, color="k", lw=0.6); ax2.legend(fontsize=9)
    ax2.set_ylabel("定向净夏普"); ax2.set_title("③ 日频化：月→周→日（小盘1000-3000）")
    ax3 = ax2.twinx()
    ax3.plot(np.arange(len(fl)) + 0.2, [freq_tab.loc[f, "年化换手"] for f in fl],
             "s--", color="tab:green", label="年化换手")
    ax3.set_ylabel("年化换手", color="tab:green"); ax3.legend(fontsize=8, loc="upper left")
    # (d) 组合累计净值
    for nm, color in [("核心", "tab:red"), ("核心+20%腿@15bp", "tab:blue"),
                      ("核心+20%腿@50bp", "tab:green")]:
        s = leg_series[nm].dropna()
        c = (1 + s).cumprod()
        ax[1, 1].plot(c.index, c.values, label=nm, color=color, lw=1.1)
    ax[1, 1].set_yscale("log"); ax[1, 1].legend(fontsize=9)
    ax[1, 1].set_title("④ 方向A核心 + 20%小盘隔夜腿（含成本，log）")
    ax[1, 1].set_ylabel("净值（起始=1）")
    fig.tight_layout()
    fig.savefig(RESULTS / "overnight_smallcap.png", dpi=110)
    plt.close(fig)

    pool_tab.to_csv(RESULTS / "overnight_smallcap_pool.csv")
    cost_tab.to_csv(RESULTS / "overnight_smallcap_cost.csv")
    freq_tab.to_csv(RESULTS / "overnight_smallcap_freq.csv")
    leg_tab.to_csv(RESULTS / "overnight_smallcap_leg.csv")
    out = pd.DataFrame(leg_series)
    out.index.name = "date"
    out.to_csv(RESULTS / "overnight_smallcap_series.csv")
    meta = pd.Series({
        "核心净夏普": core_ps["sharpe"], "核心净MDD": core_ps["mdd"],
        "核心净年化": core_ps["ann"], "核心vs小盘腿相关": corr_cs,
        "top3000收盘定向净夏普_sanity": anchor,
        "top3000开盘定向净夏普_sanity": anchor_open,
        "band_sanity_univ一致": same,
        "小盘腿成交额中位百万": pool_tab.loc[("小盘1000-3000", "开盘open→open"), "成交额中位百万"],
        "小盘腿名数": pool_tab.loc[("小盘1000-3000", "开盘open→open"), "名数"],
        "Δ净夏普_20%腿_15bp": d15, "Δ净夏普_20%腿_50bp": d50,
    }, name="value")
    meta.to_csv(RESULTS / "overnight_smallcap_meta.csv")
    print(f"\n已存到 {RESULTS}: overnight_smallcap_pool/cost/freq/leg/series/meta.csv + .png",
          flush=True)
    del d, fwd_cc, fwd_open, on_mom, oriented, bands, pool_store, leg_series
    gc.collect()


if __name__ == "__main__":
    main()
