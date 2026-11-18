"""batch-10 按名成本重跑原策略（FIM 冲击×参与率模型 vs 平价10/15bp），并回答
「滑点假设是否准确 + 是否需要调整载荷」。

重跑对象（月频、净序列自算）：
  O1 = A4核心56% + 隔夜小盘24% + wq40 20%（2010+同窗190月）
  O2 = B2三信号核心56% + 同腿24% + 同腿20%
  隔夜小盘腿 standalone（band1000-3000，open→open，含开盘溢价+2bp）
  wq40 学习定向腿 standalone（先验学习+1，2010+ OOS）
成本变体：flat10bp / flat15bp / FIM(K)，K∈{$1M,$10M,$100M}（单腿名义）。
FIM 成本按名聚合（见 cost_model.py）。overlay 沿用 core_net 后乘杠杆。
另：K=$1M/$10M 下小盘腿权重网格 {0.1,0.2,0.24,0.3}（描述性，回答是否调载荷）。
sanity：FIM(K=$1M) 小盘腿有效成本 ~8-9bp ≈ 默认10bp；K=$10M → ~28bp；K=$100M → ~88bp。
结果 -> results/sota_costv2_*。用法：PYTHONIOENCODING=utf-8 py rerun_sota_costv2.py
"""
from __future__ import annotations

import gc
from pathlib import Path
from types import SimpleNamespace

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
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4
from momentum_targetvol import build_ls, perf, realized_vol
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom, core_net
from flagship_optimize import dyn_composite
from overnight_smallcap_leg import rank_band
from sota_additions import iv3_weights, static_blend
from cost_model import FIM_MI_BP, OPEN_PREMIUM_BP

R = Path(__file__).resolve().parent / "results"
C10, C15 = 0.0010, 0.0015
NQ = 10
KGRID = [1e6, 1e7, 1e8]
ADV_MED_FALLBACK = 1e6


def adv_median(d):
    dv = d.dollarvol.rolling(21, min_periods=10).median()
    return dv.reindex(d.rebal)


def ls_names(d, sig: pd.DataFrame, valid: pd.DataFrame | None = None):
    """逐月十分位多空并记录真实持仓；valid 为建仓时可执行收益矩阵。
    返回 (gross月, [(newL, prevL, newS, prevS)])；元素为 permno 标签名集
    （首月 prev=空集）。成本按全权重差计费（进/出/留仓稀释），见 cost_series。"""
    rv = d.ret.values
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    m_dates, m_val, changed = [], [], []
    prevL = prevS = None
    for k in range(len(d.rebal) - 1):
        s = sig.iloc[k]
        if valid is None:
            mask = d.univ.iloc[k].values & np.isfinite(s.values)
        else:
            mc = d.mcap.loc[d.rebal[k]].values
            # evaluate 不额外叠 d.univ；信号自身已经含 universe，市值按日期标签取。
            mask = (s.notna().values & valid.iloc[k].notna().values
                    & pd.notna(mc) & (mc > 0))
        idx = np.where(mask)[0]
        if len(idx) < NQ * 5:
            prevL = prevS = None
            continue
        sv = pd.Series(s.values[idx], index=idx)
        q = pd.qcut(sv.rank(method="first"), NQ, labels=False).values
        li, si = idx[q == NQ - 1], idx[q == 0]
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        win = rv[a:b]
        with np.errstate(invalid="ignore"):
            dl = np.nanmean(win[:, li], axis=1) - np.nanmean(win[:, si], axis=1)
        m_dates.append(d.rebal[k])
        m_val.append(float(np.nanprod(1.0 + dl) - 1.0))
        # 持仓用 permno 标签名集（成本按名查 ADV 用），收益计算仍用位置索引
        li_l, si_l = d.close.columns.values[li], d.close.columns.values[si]
        newL, newS = set(li_l), set(si_l)
        changed.append((newL, prevL if prevL is not None else set(),
                        newS, prevS if prevS is not None else set()))
        prevL, prevS = newL, newS
    return pd.Series(m_val, index=pd.DatetimeIndex(m_dates)), changed


def cost_series(d, changed, K: float, open_premium: bool, dates=None,
                lev=None, dw=None, dwbeta=None) -> pd.Series:
    """FIM 按名成本（收益单位），统一成本口径 to=Σ|Δw|/2（审计 P1-C/E 修复版）。

    changed 元素 = (newL, prevL, newS, prevS) 持仓名集。成分交易全权重差计费：
      进入名 |Δw|=1/n_new；退出名 |Δw|=1/n_prev（旧版误按新权重）；
      留仓名 |Δw|=|1/n_new−1/n_prev|（腿规模变化引起的稀释，旧版完全漏收）。
    lev  : 逐月杠杆（核心 target-vol）→ 成分 |Δw| 与 Q 同乘 lev（K=单腿名义本金）。
    dw   : 逐月 |Δlev| → 存量持仓按比例 overlay 交易（逐名 |Δw|=dw/n_new）。
    dwbeta: 逐月 |Δ(lev·beta)| → 股指期货对冲单腿交易，按平价 C10 计（高流动性）。
    open_premium: 开盘执行腿按成交名义 Σ|Δw| 加 2bp（旧版半额已修）。
    返回 (cost, to)；to 为统一口径全换手 = lev·base_to + dw + 0.5·dwbeta
    （lev/dw/dwbeta 缺省时退化为 base_to=双腿 Σ|Δw_base|/2，供平价对照）。
    """
    adv = adv_median(d)
    small = rank_band(d, d.rebal, 1000, 3000, top=3000)
    idx = adv.index[:len(changed)] if dates is None else pd.DatetimeIndex(dates)
    if len(idx) != len(changed):
        raise ValueError("dates 与 changed 长度不一致")
    cols = d.close.columns
    out, tos = [], []
    for k, (newL, prevL, newS, prevS) in enumerate(changed):
        adv_row = adv.loc[idx[k]]
        finite = adv_row.values[np.isfinite(adv_row.values)]
        adv_med = float(np.nanmedian(finite)) if len(finite) else ADV_MED_FALLBACK
        sm_row = small.loc[idx[k]]
        lv = 1.0 if lev is None else float(lev[k])
        dwk = 0.0 if dw is None else float(dw[k])
        dbk = 0.0 if dwbeta is None else float(dwbeta[k])
        cost = 0.0

        def charge(names, aw_base):
            nonlocal cost
            aw = lv * aw_base
            if aw <= 0:
                return
            for perm in names:
                j = cols.get_loc(perm)
                mi = FIM_MI_BP["small"] if bool(sm_row.iloc[j]) else FIM_MI_BP["large"]
                a = adv_row.iloc[j]
                if not np.isfinite(a) or a <= 0:
                    a = adv_med
                part = min(K * aw / a, 1.0)
                cost += aw * mi * np.sqrt(part / 0.01) * 1e-4
                if open_premium:
                    cost += aw * OPEN_PREMIUM_BP * 1e-4

        base_to = 0.0
        for new, prev in ((newL, prevL), (newS, prevS)):
            n_new, n_prev = len(new), len(prev)
            if n_new == 0 and n_prev == 0:
                continue
            w_new = 1.0 / n_new if n_new else 0.0
            w_old = 1.0 / n_prev if n_prev else 0.0
            enter, exit_, ret = new - prev, prev - new, new & prev
            charge(enter, w_new)
            charge(exit_, w_old)
            charge(ret, abs(w_new - w_old))
            base_to += 0.5 * (len(enter) * w_new + len(exit_) * w_old
                              + len(ret) * abs(w_new - w_old))
            if dwk > 0 and n_new:
                charge(new, dwk / n_new)      # 杠杆变化 overlay（存量按比例）
        if dbk > 0:
            cost += C10 * dbk                 # 期货对冲单腿，平价单边10bp
        out.append(cost)
        tos.append(lv * base_to + dwk + 0.5 * dbk)
    return pd.Series(out, index=idx), pd.Series(tos, index=idx)


def core_components(d, comp, args):
    """核心 overlay 组件（与 core_net 同函数同口径）：逐月杠杆 w 与对冲 beta。"""
    daily, monthly, _ = build_ls(d, comp)
    sigma = realized_vol(daily, monthly.index, args.window)
    w = (args.target / sigma).clip(upper=args.cap).where(sigma.notna(), 1.0)
    _, beta = hedge_series(monthly, d, args.beta_win)
    return w, beta


def core_cost_inputs(w, beta):
    """由 w/beta 生成 cost_series 的 lev/dw/dwbeta 逐月数组。"""
    dw = w.diff().abs().fillna(0.0)
    dwbeta = (w * beta).diff().abs().fillna(0.0)
    return w.values, dw.values, dwbeta.values


def main():
    print("[1/4] 数据 + 复合核心 + 腿 ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act],
                   d.ff, d.rebal, d.univ[act])
    ov_args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)
    fo = pd.read_csv(R / "flagship_opt_series_u3000.csv", index_col=0, parse_dates=True)
    wm_iv = fo["wm_iv"]
    sleeve10 = fo["sleeve10"].dropna()
    del fo; gc.collect()
    fr = pd.read_csv(R / "flagship_revisit_series_u3000.csv", index_col=0, parse_dates=True)
    legL3 = fr["leg_L3wq40学习定向"].dropna()
    del fr; gc.collect()
    px = load_crsp(columns=["permno", "date", "adjopen", "adjhigh"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    ah = px.pivot(index="date", columns="permno", values="adjhigh").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    ah = ah.reindex(index=d.close.index, columns=d.close.columns)
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    compA4 = dyn_composite(zm, zi, wm_iv)
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    del g3; gc.collect()
    _, ls_m, _ = build_ls(d, zm)
    _, ls_i, _ = build_ls(d, zi)
    _, ls_h, _ = build_ls(d, zh52)
    w3 = iv3_weights({"m": ls_m, "i": ls_i, "h": ls_h}, 36, 0.6)
    compB2 = zm.mul(w3["m"], axis=0) + zi.fillna(0.0).mul(w3["i"], axis=0) \
        + zh52.fillna(0.0).mul(w3["h"], axis=0)
    # 核心毛/对冲序列（成本前）：core_net 先跑 c=0 再自算成本
    coreA4_g = core_net(d, compA4, ov_args, 0.0)
    coreB2_g = core_net(d, compB2, ov_args, 0.0)
    print(f"    核心(毛) A4 {perf(coreA4_g)['sharpe']:.4f} B2 {perf(coreB2_g)['sharpe']:.4f}",
          flush=True)
    # 腿：隔夜小盘（open→open）
    from characteristics_alpha import _monthly_from_daily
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
    oriented_on = -on_mom
    band = rank_band(d, d.rebal, 1000, 3000, top=3000)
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
    sleeve_ls = evaluate(oriented_on.where(band), d, fwd_open, "小盘隔夜腿")
    sleeve_g = sleeve_ls["ls_series"]
    sleeve_to = sleeve_ls["turnover"]
    # wq40 学习定向腿（+1，2010+ OOS）
    g4 = all_chars_alpha4(d)
    w40 = g4["wq_alpha40"].where(d.univ)
    fwd40 = forward_returns(d)
    r40 = evaluate(w40, d, fwd40, "wq40_raw")
    ls40 = r40["ls_series"]
    to40 = r40["turnover"]
    net40 = ls40 - 2 * C10 * to40
    net40 = net40.loc["2010-01-01":]
    print("    腿序列就绪", flush=True)
    # 各腿/核心的变动名；腿持仓与 evaluate 一样要求建仓时收益可执行、正市值。
    ch_coreA4 = ls_names(d, compA4)
    ch_coreB2 = ls_names(d, compB2)
    ch_sleeve = ls_names(d, oriented_on.where(band), valid=fwd_open)
    ch_wq40 = ls_names(d, w40, valid=fwd40)
    # 核心 overlay 组件（lev/dw/dwbeta）：FIM 成本随杠杆缩放并计 overlay/对冲交易
    wA, betaA = core_components(d, compA4, ov_args)
    wB, betaB = core_components(d, compB2, ov_args)
    levA, dwA, dwbA = core_cost_inputs(wA, betaA)
    levB, dwB, dwbB = core_cost_inputs(wB, betaB)
    del compA4, compB2, zm, zi, zh52, ls_m, ls_i, ls_h, w3, g4, w40, on, on_m, on_mom, oriented_on
    gc.collect()

    print("[2/4] FIM 按名成本 K 网格 ...", flush=True)
    idx2010 = net40.index
    rows = []
    for K in KGRID:
        ccA, toA = cost_series(d, ch_coreA4[1], K, False, dates=ch_coreA4[0].index,
                               lev=levA, dw=dwA, dwbeta=dwbA)
        ccB, toB = cost_series(d, ch_coreB2[1], K, False, dates=ch_coreB2[0].index,
                               lev=levB, dw=dwB, dwbeta=dwbB)
        cs, tos = cost_series(d, ch_sleeve[1], K, True, dates=ch_sleeve[0].index)
        cw, tow = cost_series(d, ch_wq40[1], K, False, dates=ch_wq40[0].index)
        for leg, g, cst, to in [("小盘腿", sleeve_g, cs, tos), ("wq40腿", ls40, cw, tow)]:
            net = g - cst.reindex(g.index).fillna(0.0)
            net10 = g - 2 * C10 * to.reindex(g.index).fillna(0.0)
            net15 = g - 2 * C15 * to.reindex(g.index).fillna(0.0)
            for wn, ws in [("全样本", None), ("2010+", "2010-01-01"), ("2016+", "2016-01-01")]:
                seg = net if wn is None else net.loc[ws:]
                seg10 = net10 if wn is None else net10.loc[ws:]
                seg15 = net15 if wn is None else net15.loc[ws:]
                rows.append(dict(对象=leg, K=K, 窗口=wn, FIM净夏普=perf(seg)["sharpe"],
                                 FIM净MDD=perf(seg)["mdd"],
                                 flat10净夏普=perf(seg10)["sharpe"],
                                 flat15净夏普=perf(seg15)["sharpe"],
                                 FIM有效单边成本bp=float(cst.mean() * 1e4)))
        # 组合 O1/O2：FIM 版 vs 平价10bp版（56/24/20）。toA/toB 已含 lev+overlay+对冲
        # （统一口径）；平价净 = 毛 − 2·C10·to_full，与 FIM 覆盖同一组交易。
        ncA = coreA4_g - ccA.reindex(coreA4_g.index).fillna(0.0)
        ncB = coreB2_g - ccB.reindex(coreB2_g.index).fillna(0.0)
        ncA10 = coreA4_g - 2 * C10 * toA.reindex(coreA4_g.index).fillna(0.0)
        ncB10 = coreB2_g - 2 * C10 * toB.reindex(coreB2_g.index).fillna(0.0)
        ns = sleeve_g - cs.reindex(sleeve_g.index).fillna(0.0)
        ns10 = sleeve_g - 2 * C10 * tos.reindex(sleeve_g.index).fillna(0.0)
        nw = ls40 - cw.reindex(ls40.index).fillna(0.0)
        nw10 = ls40 - 2 * C10 * tow.reindex(ls40.index).fillna(0.0)
        for nm, nc, nc10, cc in [("O1(A4)", ncA, ncA10, ccA), ("O2(B2)", ncB, ncB10, ccB)]:
            mix = 0.56 * nc.reindex(idx2010) + 0.24 * ns.reindex(idx2010) \
                + 0.20 * nw.reindex(idx2010)
            mix10 = 0.56 * nc10.reindex(idx2010) + 0.24 * ns10.reindex(idx2010) \
                + 0.20 * nw10.reindex(idx2010)
            rows.append(dict(对象=nm, K=K, 窗口="2010+", FIM净夏普=perf(mix)["sharpe"],
                             FIM净MDD=perf(mix)["mdd"],
                             flat10净夏普=perf(mix10)["sharpe"], flat15净夏普=np.nan,
                             # P1-R 修复：O2 用 ccB（旧版两行都误用 ccA）；该列=核心腿成本
                             FIM有效单边成本bp=float(cc.mean() * 1e4)))
        print(f"    K={K:.0e}: 小盘腿有效成本 {cs.mean()*1e4:.1f}bp / "
              f"wq40腿 {cw.mean()*1e4:.1f}bp / 核心 {ccA.mean()*1e4:.2f}bp", flush=True)
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False), flush=True)

    print("[3/4] 小盘腿权重网格（FIM K=$1M/$10M，描述性）...", flush=True)
    grid = []
    for K in [1e6, 1e7]:
        ccB, toB = cost_series(d, ch_coreB2[1], K, False, dates=ch_coreB2[0].index,
                               lev=levB, dw=dwB, dwbeta=dwbB)
        cs, tos = cost_series(d, ch_sleeve[1], K, True, dates=ch_sleeve[0].index)
        cw, tow = cost_series(d, ch_wq40[1], K, False, dates=ch_wq40[0].index)
        nc = coreB2_g - ccB.reindex(coreB2_g.index).fillna(0.0)
        ns = sleeve_g - cs.reindex(sleeve_g.index).fillna(0.0)
        nw = ls40 - cw.reindex(ls40.index).fillna(0.0)
        for ws in [0.10, 0.20, 0.24, 0.30]:
            mix = (1 - ws - 0.2) * nc.reindex(idx2010) + ws * ns.reindex(idx2010) \
                + 0.20 * nw.reindex(idx2010)
            grid.append(dict(K=K, 小盘权重=ws, 净夏普=perf(mix)["sharpe"],
                             净MDD=perf(mix)["mdd"]))
    gdf = pd.DataFrame(grid)
    print(gdf.round(4).to_string(index=False), flush=True)

    print("[4/4] CSV + 图 ...", flush=True)
    df.to_csv(R / "sota_costv2_stats_u3000.csv", index=False)
    gdf.to_csv(R / "sota_costv2_ws_grid_u3000.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    for leg, color in [("小盘腿", "tab:green"), ("wq40腿", "tab:orange"), ("核心", "tab:blue")]:
        sub = df[(df["对象"] == leg) & (df["窗口"] == "全样本")]
        ax[0].plot(sub["K"], sub["FIM有效单边成本bp"], "o-", color=color, label=leg)
    ax[0].set_xscale("log"); ax[0].set_xlabel("单腿名义本金 K（美元）")
    ax[0].set_ylabel("FIM 有效单边成本（bp）")
    ax[0].axhline(10, color="red", ls="--", lw=1, label="默认10bp")
    ax[0].axhline(15, color="gray", ls=":", lw=1, label="参照15bp")
    ax[0].legend(); ax[0].set_title("FIM 按名有效成本 vs 本金（全样本均值）")
    for K, color in [(1e6, "tab:blue"), (1e7, "tab:red")]:
        sub = gdf[gdf["K"] == K]
        ax[1].plot(sub["小盘权重"], sub["净夏普"], "o-", color=color, label=f"K={K:.0e}")
    ax[1].set_xlabel("小盘腿资本权重"); ax[1].set_ylabel("组合净夏普（2010+）")
    ax[1].legend(); ax[1].set_title("FIM 成本下小盘腿权重网格（B2核心，描述性）")
    fig.tight_layout()
    fig.savefig(R / "sota_costv2_u3000.png", dpi=110)
    plt.close(fig)
    meta = pd.Series({"模型": "FIM冲击按市值档×Kissell参与率平方根", "K网格": str(KGRID),
                      "开盘溢价bp": OPEN_PREMIUM_BP,
                      "成本口径": "统一to=Σ|Δw|/2；核心FIM含lev缩放+杠杆overlay+期货flat10bp；"
                                  "O1/O2成本列=核心腿；平价10bp与FIM覆盖同一组交易"},
                     name="value")
    meta.to_csv(R / "sota_costv2_meta_u3000.csv")
    print(f"已存 {R}: sota_costv2_stats/ws_grid/meta_u3000.csv + png", flush=True)
    del d, ch_coreA4, ch_coreB2, ch_sleeve, ch_wq40
    gc.collect()


if __name__ == "__main__":
    main()