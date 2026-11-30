"""多因子交易策略整合（终极目标，AGENT.md §1）：把已验证的腿合成一个可投组合。

负责人 2026-11-16：「你认为可能有价值的因子或研究方向都研究，终极目标是做一个多因子
交易策略，尽可能的实现这一目标！」本脚本把项目至今【已验证】的成分整合成单一策略，
在新默认成本（单边 10bp）下评估，并与纯动量核心（方向A）对照给出总增量。

已验证成分（来源见 results/ 与 AGENT.md）：
  * 核心引擎＝12-1 动量（唯一稳健选股 alpha）+ target-vol(σ12%/帽1.5/126日) + 合成对冲。
  * 动量族精炼＝日内动量 intra_mom（batch-4 最佳，正式关4 Δ+0.154@15bp/+0.159@10bp，
    beta 核验健康 27.3%＝真选股；与动量 corr 0.80＝族内精炼非独立腿）。
  * 降尾部 tilt＝季度现金经营盈利 cash_op_q（batch-2，正式关4 Δ−0.12 稀释夏普但 MDD
    −28.8% 优于纯动量 −35.2%＝只作降尾部 tilt，小权重）。
  * 独立分散腿＝隔夜反转小盘腿（band 1000-3000、月频、真实开盘执行；与核心 corr −0.036
    ＝真分散；容量受限→小资本权重；§19 已落地 @20% Δ+0.145@15bp）。

合成口径（两层，诚实区分）：
  ① 信号级复合（核心内部）：mom + intra_mom (+ cash_op_q tilt) 逐月截面 z 加权 →
     build_ls 十分位等权多空 → target-vol + 对冲。这是【核心引擎】的多因子化。
  ② 资本级混合（核心 + 独立腿）：comb=(1−w)·核心净 + w·小盘腿净。小盘腿容量受限、
     无 overlay，故按资本权重小比例混入（≠信号级 50/50，后者高估）。

成本：新默认单边 10bp（COST=0.0010，负责人 2026-11-16）；另列 15bp 参照对齐历史。
严格无前视：信号≤t；intra_mom formation 止于 i−21；隔夜用到 t 日开盘、t 收盘决策、
t+1 开盘建仓；σ̂≤t 过去126日；beta=rolling.shift(1)≤t−1；市值滞后 mvel1；tot_ret 含退市。
内存卫生：prepare 后裁活跃列；日频 open/close 只载一次（intra_mom 与隔夜腿共用）；
重中间框 del+gc.collect()；单进程串行。结果（派生聚合，无原始授权数据）->
results/portfolio_mf_strategy_*。中文标签。
用法：PYTHONIOENCODING=utf-8 py portfolio_multifactor_strategy.py [--univ 3000]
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
from characteristics_alpha2 import quarterly_chars_alpha2
from momentum_targetvol import build_ls, realized_vol, perf
from portfolio_multifactor import zscore_frame, hedge_series
from overnight_smallcap_leg import rank_band, net_sharpe
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
OVERLAY = "+目标波动+对冲"          # 核心引擎 overlay（方向A 已验证）
COST_GRID = [(0.0010, "10bp默认"), (0.0015, "15bp参照")]
PRIMARY_BAND = (1000, 3000)         # 先验主腿 band（§19，避免事后挑带）
LEG_WEIGHTS = [0.0, 0.1, 0.2, 0.3]  # 小盘腿资本权重（容量受限→小权重）
# 核心引擎变体（信号级复合权重；mom 保留 NaN，其余 NaN→0）
CORE_VARIANTS = {
    "C0纯动量核心": {"mom": 1.0},
    "C1动量+日内": {"mom": 0.5, "intra": 0.5},
    "C2动量+日内+盈利tilt": {"mom": 0.5, "intra": 0.4, "cashop": 0.1},
}


def make_composite(zs: dict, weights: dict) -> pd.DataFrame:
    comp = weights["mom"] * zs["mom"]
    for nm, w in weights.items():
        if nm == "mom" or w == 0:
            continue
        comp = comp + w * zs[nm].fillna(0.0)
    return comp


def build_intra_mom(d: FactorData, op: pd.DataFrame, cl: pd.DataFrame) -> pd.DataFrame:
    """日内动量 intra_mom（batch-4 D2，逐字复制 characteristics_alpha4 口径）：
    formation (i−126, i−21] 共105日，Σ(close_d/open_d − 1) 仅日内（排除隔夜），
    open<=0→NaN，有效日<60→NaN。从共用 open/close 面板算，避免重复日频加载。"""
    ov, cvv = op.values, cl.values
    out = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        if i < 126:
            continue
        cidx = np.where(d.univ.iloc[j].values)[0]
        if len(cidx) < 10:
            continue
        sff = slice(i - 125, i - 20)            # 105 日（close[i-126]→close[i-21]）
        aof = ov[sff][:, cidx].astype(float)
        cvf = cvv[sff][:, cidx].astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            intra = cvf / np.where(aof > 0, aof, np.nan) - 1.0
        vi = ~np.isnan(intra)
        im = np.where(vi, intra, 0.0).sum(0)
        im[vi.sum(0) < 60] = np.nan
        out.iloc[j, cidx] = im
    return out


def core_net(d, comp, args, cost):
    """核心引擎：复合信号 → build_ls → target-vol → 对冲 → 净收益（指定成本）。"""
    daily, monthly, base_to = build_ls(d, comp)
    sigma = realized_vol(daily, monthly.index, args.window)
    w = (args.target / sigma).clip(upper=args.cap)
    w = w.where(sigma.notna(), 1.0)
    mk, beta = hedge_series(monthly, d, args.beta_win)
    to_base = base_to.fillna(float(base_to.mean()))
    dw = w.diff().abs().fillna(0.0)
    dwbeta = (w * beta).diff().abs().fillna(0.0)
    gross = w * (monthly - beta * mk)
    # 统一成本口径：to=Σ|Δw|/2。成分 w·(τL+τS)；杠杆两腿各|Δw|→to项 dw；
    # 期货对冲单腿名义 w·beta → 成交|Δ(w·beta)| → to项 dwbeta/2（旧版双倍已修）。
    to = w * to_base + dw + 0.5 * dwbeta
    net = gross - 2 * cost * to.where(gross.notna())
    del daily, monthly, base_to, sigma, w, mk, beta, gross, to
    gc.collect()
    return net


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
    tag = f"u{args.univ}"

    print("[1/6] 准备数据 + 裁活跃列 + 日频 open/close 只载一次 ...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active],
                   d.dollarvol[active], d.ff, d.rebal, d.univ[active])
    print(f"    {len(d.rebal)} 月, top{args.univ}; 活跃列 {len(active)}", flush=True)
    px = load_crsp(columns=["permno", "date", "adjopen", "adjclose"],
                   start=args.start, end=args.end, float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    cl = px.pivot(index="date", columns="permno", values="adjclose").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    cl = cl.reindex(index=d.close.index, columns=d.close.columns)

    print("[2/6] 构造成分：动量 / 日内动量 / 隔夜反转小盘腿 / 现金盈利tilt ...", flush=True)
    mom = raw_momentum(d)
    intra = build_intra_mom(d, op, cl)
    # 隔夜反转小盘腿（与 §19 同口径）：on=今开/昨收−1 → 月复利 → 12-1 → 翻原始定向
    with np.errstate(divide="ignore", invalid="ignore"):
        on = op / cl.shift(1) - 1.0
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
    oriented_on = -on_mom                                   # 翻原始信号→反转定向
    del on_m, on; gc.collect()
    # 真实开盘执行月频前向（t+1 开盘建仓→下一调仓月 t+1 开盘平）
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
    band = rank_band(d, d.rebal, *PRIMARY_BAND, top=args.univ)
    # 现金盈利 tilt（batch-2 季报，固定滞后 PIT）
    qchars = quarterly_chars_alpha2(d)
    cashop = qchars["cash_op_q"]
    del qchars; gc.collect()

    # sanity：纯动量核心 +对冲 净夏普（历史锚点 15bp≈1.038/10bp≈1.066 为旧半额成本口径，
    # 统一口径重跑后以 portfolio_momentum_stats 为准；此处仅打印对照）
    zs = {"mom": zscore_frame(mom, d.univ),
          "intra": zscore_frame(intra, d.univ),          # EXPECT_SIGN +1
          "cashop": zscore_frame(cashop, d.univ)}        # 盈利 +1
    c0_check = core_net(d, make_composite(zs, CORE_VARIANTS["C0纯动量核心"]), args, 0.0015)
    print(f"    [sanity] C0纯动量核心 +对冲 净夏普@15bp={perf(c0_check)['sharpe']:.3f}"
          f"（对照 portfolio_momentum_stats 同口径值）", flush=True)
    del c0_check; gc.collect()

    print("[3/6] 核心引擎三变体（信号级复合 + target-vol + 对冲）× 成本 ...", flush=True)
    core_store = {}      # (variant, cost_lab) -> net
    for vname, weights in CORE_VARIANTS.items():
        comp = make_composite(zs, weights)
        for c, lab in COST_GRID:
            core_store[(vname, lab)] = core_net(d, comp, args, c)
        ps = perf(core_store[(vname, "10bp默认")])
        print(f"    {vname:22s} +对冲 净夏普@10bp={ps['sharpe']:.3f} "
              f"净MDD={ps['mdd']*100:.1f}% 净年化={ps['ann']*100:.1f}%", flush=True)
        del comp; gc.collect()

    print("[4/6] 独立分散腿：隔夜反转小盘（band 1000-3000，开盘执行）× 成本 ...", flush=True)
    sleeve_r = evaluate(oriented_on.where(band), d, fwd_open, "小盘隔夜腿")
    sleeve_ls, sleeve_to = sleeve_r["ls_series"], sleeve_r["turnover"]
    sleeve_store = {lab: sleeve_ls - 2 * c * sleeve_to for c, lab in COST_GRID}
    dv = d.dollarvol.loc[d.rebal].where(band)
    cap_med = float(dv.median().median()) / 1e6
    n_names = float(band.sum(axis=1).mean())
    for c, lab in COST_GRID:
        print(f"    小盘腿 standalone 净夏普@{lab}={net_sharpe(sleeve_ls, sleeve_to, c):+.3f}"
              f" 换手={sleeve_to:.3f} 成交额中位=${cap_med:.1f}M/日 名数={n_names:.0f}", flush=True)
    del oriented_on, on_mom, band, dv; gc.collect()

    print("[5/6] 资本级混合（核心 + 小盘腿）+ 相关 + Δ ...", flush=True)
    rows, series_store = [], {}
    # 总基线＝C0纯动量核心 w=0（当前核心腿），各成本
    base_sharpe = {lab: perf(core_store[("C0纯动量核心", lab)])["sharpe"]
                   for _, lab in COST_GRID}
    corr_rows = []
    for vname in CORE_VARIANTS:
        for _, lab in COST_GRID:
            cn = core_store[(vname, lab)]
            sl = sleeve_store[lab]
            idx = cn.index.intersection(sl.index)
            ca, sa = cn.reindex(idx), sl.reindex(idx)
            corr_cs = float(ca.corr(sa))
            corr_rows.append(dict(核心=vname, 成本=lab, 核心vs小盘腿相关=corr_cs))
            core_base = perf(ca)["sharpe"]      # 同核心 w=0 基线（隔离腿贡献）
            for ws in LEG_WEIGHTS:
                comb = (1 - ws) * ca + ws * sa
                ps = perf(comb)
                rows.append(dict(核心=vname, 成本=lab, 小盘权重=ws,
                                 净夏普=ps["sharpe"], 净年化=ps["ann"],
                                 净MDD=ps["mdd"], 净Calmar=ps["calmar"],
                                 净CVaR95=ps["cvar95"],
                                 Δvs纯动量核心=ps["sharpe"] - base_sharpe[lab],
                                 Δvs同核心无腿=ps["sharpe"] - core_base))
                series_store[(vname, lab, ws)] = comb
    stats = pd.DataFrame(rows).set_index(["核心", "成本", "小盘权重"])
    corr_df = pd.DataFrame(corr_rows).set_index(["核心", "成本"])

    print("\n===== 多因子交易策略：净夏普（核心 × 小盘腿资本权重，新默认10bp）=====", flush=True)
    show = stats.reset_index()
    for _, lab in COST_GRID:
        piv = show[show["成本"] == lab].pivot(index="核心", columns="小盘权重", values="净夏普")
        piv = piv.reindex(index=list(CORE_VARIANTS), columns=LEG_WEIGHTS)
        print(f"\n[{lab}] 净夏普：\n" + zh(piv).round(3).to_string(), flush=True)
        pivd = show[show["成本"] == lab].pivot(index="核心", columns="小盘权重", values="Δvs纯动量核心")
        pivd = pivd.reindex(index=list(CORE_VARIANTS), columns=LEG_WEIGHTS)
        print(f"[{lab}] Δ净夏普 vs 纯动量核心（总增量）：\n" + zh(pivd).round(3).to_string(), flush=True)
    print("\n核心 vs 小盘腿 月净收益相关（分散证据）：\n" + zh(corr_df).round(3).to_string(), flush=True)

    # 旗舰策略：C1动量+日内 + 20%小盘腿（先验权重，§19），@10bp
    flag = stats.loc[("C1动量+日内", "10bp默认", 0.2)]
    print(f"\n[旗舰] C1动量+日内核心 + 20%小盘隔夜腿 @10bp：净夏普={flag['净夏普']:.3f} "
          f"净年化={flag['净年化']*100:.1f}% 净MDD={flag['净MDD']*100:.1f}% "
          f"净CVaR95={flag['净CVaR95']*100:.2f}% Δvs纯动量核心={flag['Δvs纯动量核心']:+.3f}", flush=True)
    print("[诚实保留] 小盘腿容量受限（成交额中位 $%.1fM/日）→ 真实冲击成本可能高于10bp"
          "（故另列15bp参照）；不能外推大盘/提频（§19）；采纳须负责人拍板。" % cap_med, flush=True)

    print("[6/6] 图 + CSV ...", flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    plot_cfg = [("C0纯动量核心", 0.0, "tab:red", "纯动量核心(方向A)"),
                ("C1动量+日内", 0.0, "tab:orange", "C1动量+日内"),
                ("C1动量+日内", 0.2, "tab:blue", "C1+20%小盘腿(旗舰)"),
                ("C2动量+日内+盈利tilt", 0.2, "tab:green", "C2+20%小盘腿")]
    for vname, ws, color, lab in plot_cfg:
        s = series_store[(vname, "10bp默认", ws)].dropna()
        c = (1 + s).cumprod()
        ax[0].plot(c.index, c.values, label=lab, color=color, lw=1.1)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=9)
    ax[0].set_title("多因子策略累计净值（@10bp默认，log）"); ax[0].set_ylabel("净值（起始=1）")
    for vname, ws, color, lab in plot_cfg:
        s = series_store[(vname, "10bp默认", ws)].dropna()
        c = (1 + s).cumprod()
        ax[1].plot(c.index, (c / c.cummax().clip(lower=1.0) - 1).values, label=lab, color=color, lw=1.0)
    ax[1].axvspan(pd.Timestamp("2008-09-01"), pd.Timestamp("2009-06-01"), color="grey", alpha=0.2)
    ax[1].legend(fontsize=9); ax[1].set_title("回撤（灰影=2009动量崩溃）")
    fig.tight_layout()
    fig.savefig(RESULTS / f"portfolio_mf_strategy_{tag}.png", dpi=110)
    plt.close(fig)

    stats.to_csv(RESULTS / f"portfolio_mf_strategy_stats_{tag}.csv")
    corr_df.to_csv(RESULTS / f"portfolio_mf_strategy_corr_{tag}.csv")
    out = pd.DataFrame({f"{v}|{lab}|{ws}": s for (v, lab, ws), s in series_store.items()})
    out.index.name = "date"
    out.to_csv(RESULTS / f"portfolio_mf_strategy_series_{tag}.csv")
    meta = pd.Series({
        "旗舰净夏普10bp": flag["净夏普"], "旗舰净年化10bp": flag["净年化"],
        "旗舰净MDD10bp": flag["净MDD"], "旗舰Δvs纯动量核心10bp": flag["Δvs纯动量核心"],
        "小盘腿成交额中位百万": cap_med, "小盘腿名数": n_names,
        "小盘腿换手": sleeve_to, "C0核心净夏普15bp_sanity": base_sharpe["15bp参照"],
    }, name="value")
    meta.to_csv(RESULTS / f"portfolio_mf_strategy_meta_{tag}.csv")
    print(f"\n已存到 {RESULTS}: portfolio_mf_strategy_stats_{tag}.csv / _corr_{tag}.csv /"
          f" _series_{tag}.csv / _meta_{tag}.csv / _{tag}.png", flush=True)
    del series_store, out, stats, core_store, sleeve_store, d, zs, mom, intra, cashop
    gc.collect()


if __name__ == "__main__":
    main()
