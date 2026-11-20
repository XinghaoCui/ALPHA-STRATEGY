"""回访被拒/边缘高夏普因子，尝试并入旗舰（负责人 2026-11-17 指令④，任务 #96）。

哲学（负责人）：「那些因子夏普高肯定有他们的原因，不能因为某一方面有大缺陷就直接
抛弃……很多因子只是在少数年份不契合市场，可以找到原因重新从合理的维度评估。」
本脚本把此前被拒但有可取之处的因子做成【独立资本腿】，测试能否给旗舰带来分散增量：

腿清单（全部净收益 @单边10bp，月频）：
  L1 low_vol 对冲BAB腿：batch-3 低波动（先验−1），core_net 同款 target-vol+对冲
     overlay。此前被拒原因=Δ71-90% 来自 beta/对冲渠道；这里诚实标注为【风险溢价
     倾斜】而非纯 alpha，报 beta 诊断。近年重估：2021+ 净夏普 1.94（全样本 0.68）。
  L2 net_equity_iss 腿：净股票发行（先验−1），IC_t 6.6、换手仅 0.14，
     近年重估最强新候选（2021+ 净夏普 1.91）。此前因关4增量不足被拒→换资本腿维度。
  L3 wq_alpha40 学习定向腿：先验−1 全样本 IC_t −10.2（方向反了）。诚实做法=
     【walk-forward 符号学习】：只用 2010 年前训练窗 IC 均值定符号，2010+ 样本外
     应用学到的符号（不是事后翻向）。换手 0.89 成本高，净夏普≈0.84 全样本。
  L4 SUE 小盘腿：PEAD sue（真 PIT rdq），rank_band(1000,3000) 小盘带，
     close-forward。此前被拒=与核心相关 0.335 但三腿 Δ≤0→再试四腿维度。
  L5 AP-tree SDF 腿（仅近年窗）：aptree_series_20220101_s2011.csv（2022+ 47月）
     低波动 SDF（年化≈5%、MDD≈−4%）。毛收益序列→按假设月换手 0.30 扣成本
     （6bp/月，明确标注为假设；树权重固定、成分换手未逐月实测）。

基线（读已验证的 flagship_opt_series_u3000.csv，不重算）：
  旗舰 C1+20%小盘 = 1.3625；A4逆波动核心+20% = 1.4152；+30% = 1.4319。

组合测试（诚实区分）：
  C1 静态三腿（描述性，全样本事后挑权重）：base=A4+30%，
     comb = (1−wx)·base + wx·腿X，wx∈{0.1,0.2,0.3}，X∈{L1,L2,L3,L4}。
  C2 多资产滚动逆波动（OOS，shift(1) 只用≤t−1）：腿=[A4核心,小盘,L1,L2,L3,L4]，
     w_i ∝ 1/σ_i(滚动36月)，单腿帽 0.5，换仓成本 2c·Σ|Δw_i|；
     OOS 窗=热身期满后，与固定权重 base 同窗对比。
  C3 AP-tree 近年窗拼腿（描述性，2022+ 短窗）：base + wx·AP-tree（毛/假设成本两版）。

严格无前视：符号学习只用训练窗；滚动 σ shift(1)；信号构造沿用已验证模块（PIT）。
内存卫生：alpha3/alpha4 日频面板逐批构造→提取腿→del+gc。
结果（派生聚合，无原始授权数据）-> results/flagship_revisit_*。中文标签。
用法：PYTHONIOENCODING=utf-8 py flagship_revisit.py [--univ 3000]
"""
from __future__ import annotations

import argparse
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

from factors import FactorData, prepare
from factor_eval import forward_returns, evaluate, COST
from characteristics_alpha import _monthly_from_daily  # noqa: F401  (口径参照)
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4, EXPECT_SIGN as ES4
from characteristics_pead import sue_chars
from momentum_targetvol import perf
from overnight_smallcap_leg import rank_band
from portfolio_multifactor_strategy import core_net
from factors import _monthly_factors
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
PRIMARY_BAND = (1000, 3000)
WX_GRID = [0.1, 0.2, 0.3]          # 静态三腿候选腿权重（描述性）
IV_WIN = 36                        # 多资产逆波动滚动窗
IV_CAP = 0.5                       # 单腿权重帽（先验，防低波腿独大）
APTREE_TO_ASSUME = 0.60            # AP-tree 假设月换手（统一双腿口径 to=Σ|Δw|/2，R2-N8-B1；旧0.30为单腿语义）
SIGN_TRAIN_END = "2010-01-01"      # wq40 符号学习训练窗截止
SQRT12 = np.sqrt(12.0)


def perf_row(name, s, **extra):
    p = perf(s)
    return dict(方案=name, **{f"净_{k}": v for k, v in p.items()},
                净夏普2016起=perf(s.loc["2016-01-01":])["sharpe"], **extra)


def static_blend(base: pd.Series, leg: pd.Series, wx: float) -> pd.Series:
    idx = base.index.intersection(leg.index)
    return (1.0 - wx) * base.reindex(idx) + wx * leg.reindex(idx)


def iv_weights(legs: pd.DataFrame, win: int, cap: float) -> pd.DataFrame:
    """多资产逆波动权重：w_i ∝ 1/σ_i（滚动 win 月，shift(1)），单腿帽 cap 后归一。
    早期 σ 缺失→该腿当月不参与（权重在可得腿间归一）；全部缺失→NaN（后续填先验）。"""
    sd = legs.rolling(win, min_periods=24).std().shift(1)
    inv = 1.0 / sd
    w = inv.div(inv.sum(axis=1), axis=0)
    # 迭代帽+归一（两次足够收敛到近似；先验规则，非事后优化）
    for _ in range(3):
        over = w > cap
        if not over.any().any():
            break
        w = w.clip(upper=cap)
        w = w.div(w.sum(axis=1), axis=0)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"u{args.univ}"
    c10 = COST
    ov_args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)

    print("[1/6] 读已验证旗舰序列（不重算）+ sanity ...", flush=True)
    fs = pd.read_csv(RESULTS / f"flagship_opt_series_{tag}.csv",
                     index_col=0, parse_dates=True)
    core10 = fs["core10"].dropna()
    sleeve10 = fs["sleeve10"].dropna()
    coreA4 = fs["sig_A4信号逆波动36月"].dropna()
    del fs; gc.collect()
    common0 = core10.index.intersection(sleeve10.index)
    base_c1 = perf(core10.reindex(common0))["sharpe"]
    flag20 = perf(0.8 * core10.reindex(common0)
                  + 0.2 * sleeve10.reindex(common0))["sharpe"]
    a4_20 = perf(static_blend(coreA4, sleeve10, 0.2))["sharpe"]
    base = static_blend(coreA4, sleeve10, 0.3)          # A4+30% = 当前最优诚实候选
    a4_30 = perf(base)["sharpe"]
    print(f"    [sanity] C1核心={base_c1:.4f} 旗舰20%={flag20:.4f} "
          f"A4+20%={a4_20:.4f} A4+30%={a4_30:.4f}", flush=True)
    # 锚点改读同批重跑的上游 CSV（审计 P1-I：不硬编码旧口径数字）
    _mfs = pd.read_csv(RESULTS / f"portfolio_mf_strategy_stats_{tag}.csv", index_col=[0, 1, 2])
    _foc = pd.read_csv(RESULTS / f"flagship_opt_capital_{tag}.csv", index_col=0)
    assert abs(base_c1 - _mfs.loc[("C1动量+日内", "10bp默认", 0.0), "净夏普"]) < 0.01
    assert abs(flag20 - _mfs.loc[("C1动量+日内", "10bp默认", 0.2), "净夏普"]) < 0.01
    assert abs(a4_20 - _foc.loc["A4静态 w_s=0.2", "净_sharpe"]) < 0.01
    assert abs(a4_30 - _foc.loc["A4静态 w_s=0.3", "净_sharpe"]) < 0.01

    print("[2/6] 准备数据 + 裁活跃列 ...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active],
                   d.dollarvol[active], d.ff, d.rebal, d.univ[active])
    fwd = forward_returns(d)
    print(f"    {len(d.rebal)} 月, top{args.univ}; 活跃列 {len(active)}", flush=True)
    legs, leg_rows = {}, []

    print("[3/6] L1 low_vol 对冲BAB腿 + L2 net_equity_iss 腿（batch-3）...", flush=True)
    g3 = all_chars_alpha3(d)
    lv = ES3["low_vol"] * g3["low_vol"].where(d.univ)
    legs["L1低波对冲BAB"] = core_net(d, lv, ov_args, c10)
    # beta 渠道诊断（样本内，仅诊断）：腿毛收益 vs 市场
    mk_all = pd.Series(_monthly_factors(d)["mktrf"], index=d.rebal).shift(-1)
    lv_gross = core_net(d, lv, ov_args, 0.0)
    mk_a = mk_all.reindex(lv_gross.index)
    ok = lv_gross.notna() & mk_a.notna()
    beta_lv = float(np.cov(lv_gross[ok], mk_a[ok])[0, 1] / np.var(mk_a[ok]))
    corr_lv = float(lv_gross[ok].corr(mk_a[ok]))
    print(f"    L1 净夏普={perf(legs['L1低波对冲BAB'])['sharpe']:.4f} "
          f"beta(对冲后残留,样本内诊断)={beta_lv:+.3f} corr_mk={corr_lv:+.3f}", flush=True)
    leg_rows.append(perf_row("L1低波对冲BAB", legs["L1低波对冲BAB"],
                             类型="风险溢价倾斜(非纯alpha)", beta残留=beta_lv))
    del lv, lv_gross, mk_a; gc.collect()
    ni = ES3["net_equity_iss"] * g3["net_equity_iss"].where(d.univ)
    r_ni = evaluate(ni, d, fwd, "net_equity_iss")
    legs["L2净发行"] = r_ni["net_series"]
    leg_rows.append(perf_row("L2净发行", legs["L2净发行"], 类型="独立alpha腿",
                             换手=r_ni["turnover"]))
    print(f"    L2 净夏普={perf(legs['L2净发行'])['sharpe']:.4f} "
          f"换手={r_ni['turnover']:.3f}", flush=True)
    del g3, ni, r_ni; gc.collect()

    print("[4/6] L3 wq_alpha40 walk-forward 符号学习腿（batch-4）...", flush=True)
    g4 = all_chars_alpha4(d)
    w40 = g4["wq_alpha40"].where(d.univ)
    r40 = evaluate(w40, d, fwd, "wq_alpha40_raw")     # 先不定向，拿原始 IC
    ic = r40["ic_series"]
    ic_train = ic.loc[:SIGN_TRAIN_END].dropna()
    sign_learned = int(np.sign(ic_train.mean())) if len(ic_train) >= 60 else ES4["wq_alpha40"]
    ls40 = sign_learned * r40["ls_series"]
    net40 = ls40 - 2 * c10 * r40["turnover"]
    legs["L3wq40学习定向"] = net40.loc[SIGN_TRAIN_END:]   # 只用样本外段
    leg_rows.append(perf_row("L3wq40学习定向", legs["L3wq40学习定向"],
                             类型="符号学习OOS(2010+)", 学到符号=sign_learned,
                             训练窗IC均值=float(ic_train.mean()), 换手=r40["turnover"]))
    print(f"    训练窗(<{SIGN_TRAIN_END}) {len(ic_train)} 月 IC均值={ic_train.mean():+.4f}"
          f" → 学到符号 {sign_learned:+d}（先验 {ES4['wq_alpha40']:+d}）", flush=True)
    print(f"    L3 OOS(2010+) 净夏普={perf(legs['L3wq40学习定向'])['sharpe']:.4f} "
          f"换手={r40['turnover']:.3f}", flush=True)
    del g4, w40, r40, ic, ls40, net40; gc.collect()

    print("[5/6] L4 SUE 小盘腿 + L5 AP-tree SDF（近年窗）...", flush=True)
    gp = sue_chars(d)
    band = rank_band(d, d.rebal, *PRIMARY_BAND, top=args.univ)
    r_sue = evaluate(gp["sue"].where(band), d, fwd, "SUE小盘")
    legs["L4SUE小盘"] = r_sue["net_series"]
    leg_rows.append(perf_row("L4SUE小盘", legs["L4SUE小盘"], 类型="独立alpha腿(小盘带)",
                             换手=r_sue["turnover"]))
    print(f"    L4 净夏普={perf(legs['L4SUE小盘'])['sharpe']:.4f} "
          f"换手={r_sue['turnover']:.3f}", flush=True)
    del gp, band, r_sue, fwd; gc.collect()
    ap_path = RESULTS / "aptree_series_20220101_s2011.csv"
    apt = pd.read_csv(ap_path, index_col=0, parse_dates=True)["AP-tree_SDF"]
    apt_net = apt - 2 * c10 * APTREE_TO_ASSUME
    legs["L5APtree_SDF"] = apt_net
    leg_rows.append(perf_row("L5APtree_SDF", apt_net, 类型="近年窗2022+(假设换手0.30)",
                             毛夏普=perf(apt)["sharpe"]))
    print(f"    L5 AP-tree 2022+ {len(apt)} 月 毛夏普={perf(apt)['sharpe']:.4f} "
          f"假设成本后={perf(apt_net)['sharpe']:.4f}（换手0.30为假设，未逐月实测）",
          flush=True)

    print("[6/6] 拼腿测试：C1静态三腿(描述性) + C2多资产逆波动(OOS) + C3近年窗 ...",
          flush=True)
    rows = list(leg_rows)
    rows.append(perf_row("基线:旗舰C1+20%", static_blend(core10, sleeve10, 0.2), 类型="基线"))
    rows.append(perf_row("基线:A4+20%", static_blend(coreA4, sleeve10, 0.2), 类型="基线"))
    rows.append(perf_row("基线:A4+30%", base, 类型="基线(当前最优诚实候选)"))
    series_store = {"基线_A4+30%": base}
    # C1 静态三腿（描述性：全样本事后挑权重，采纳前须 OOS/纸面验证）
    # 注意：序列 CSV 的 index 是各腿并集；Δ 必须在 comb 自身有效窗上对比同窗 base
    # （L3 腿 2010+ 才存在 → 其混合有效窗=2010+，不能拿 2004+ 全样本 base 比）。
    for lname in ["L1低波对冲BAB", "L2净发行", "L3wq40学习定向", "L4SUE小盘"]:
        leg = legs[lname]
        corr_base = float(base.reindex(leg.index).corr(leg))
        for wx in WX_GRID:
            comb = static_blend(base, leg, wx)
            valid = comb.dropna().index
            base_same = perf(base.reindex(valid))["sharpe"]
            nm = f"C1静态 {lname} wx={wx:.1f}"
            rows.append(perf_row(nm, comb, 类型="静态描述性", 腿相关=corr_base,
                                 同窗base夏普=base_same,
                                 Δvs基线=perf(comb)["sharpe"] - base_same))
            series_store[nm] = comb
        print(f"    {lname}: 与base相关={corr_base:+.3f} | "
              + " ".join(f"wx={wx:.1f}→{perf(static_blend(base, leg, wx))['sharpe']:.4f}"
                         for wx in WX_GRID), flush=True)
    # L3 混合有效窗（2010+）的同窗基线行（诚实对比锚）
    l3_valid = legs["L3wq40学习定向"].dropna().index
    rows.append(perf_row("基线:旗舰C1+20%(2010+同窗)",
                         static_blend(core10, sleeve10, 0.2).reindex(l3_valid),
                         类型="同窗基线"))
    rows.append(perf_row("基线:A4+30%(2010+同窗)", base.reindex(l3_valid),
                         类型="同窗基线"))
    # C2 多资产滚动逆波动（OOS）
    leg_names = ["A4核心", "小盘隔夜", "L1低波对冲BAB", "L2净发行",
                 "L3wq40学习定向", "L4SUE小盘"]
    leg_df = pd.DataFrame({"A4核心": coreA4, "小盘隔夜": sleeve10,
                           **{k: legs[k] for k in leg_names[2:]}})
    idx = leg_df.dropna(how="all").index
    leg_df = leg_df.reindex(idx)
    w = iv_weights(leg_df, IV_WIN, IV_CAP)
    # 热身期（前36月）用固定先验：base 结构 A4核心0.7/小盘0.3，其余0
    prior = pd.Series(0.0, index=leg_df.columns)
    prior["A4核心"], prior["小盘隔夜"] = 0.7, 0.3
    w = w.fillna(0.0)
    warm = w.sum(axis=1) == 0
    w.loc[warm] = prior.values
    gross_mix = (w * leg_df).sum(axis=1)
    rebal_to = w.diff().abs().sum(axis=1).fillna(0.0)      # Σ_i|Δw_i| = 总成交名义
    # 统一成本口径（R2-N2-B1）：全成本 = c·Σ|Δw| = 2c·to（to=Σ|Δw|/2）。
    # 旧版 2c·Σ|Δw_i| 把双腿和再乘 2 → 双倍计费（与 flagship_optimize.blend 的
    # 2c|Δw| 分裂；两腿权重移 Δ 时 Σ|Δw_i|=2|Δw|，c·Σ|Δw_i|=2c|Δw| 才一致）。
    comb_iv = gross_mix - c10 * rebal_to
    oos_start = idx[IV_WIN]
    base_oos = perf(base.reindex(idx).loc[oos_start:])["sharpe"]
    iv_oos = perf(comb_iv.loc[oos_start:])
    rows.append(dict(方案="C2多资产逆波动36月", 类型="滚动OOS",
                     **{f"净_{k}": v for k, v in perf(comb_iv).items()},
                     净夏普2016起=perf(comb_iv.loc["2016-01-01":])["sharpe"],
                     OOS净夏普=iv_oos["sharpe"], OOS净MDD=iv_oos["mdd"],
                     OOSΔvs基线=iv_oos["sharpe"] - base_oos,
                     **{f"平均w_{k}": float(w.loc[oos_start:, k].mean())
                        for k in leg_df.columns}))
    series_store["C2多资产逆波动36月"] = comb_iv
    print(f"    C2 多资产逆波动：全样本净夏普={perf(comb_iv)['sharpe']:.4f} "
          f"OOS({oos_start.date()}起)={iv_oos['sharpe']:.4f} "
          f"Δvs基线同窗={iv_oos['sharpe']-base_oos:+.4f}", flush=True)
    print("    OOS 平均权重：" + " ".join(
        f"{k}={w.loc[oos_start:, k].mean():.3f}" for k in leg_df.columns), flush=True)
    # C2b 四腿精简版（核心+小盘+L1+L2，去掉高换手/短窗腿）——先验子集，非事后挑
    sub = leg_df[["A4核心", "小盘隔夜", "L1低波对冲BAB", "L2净发行"]]
    w2 = iv_weights(sub, IV_WIN, IV_CAP).fillna(0.0)
    warm2 = w2.sum(axis=1) == 0
    w2.loc[warm2] = prior[["A4核心", "小盘隔夜"]].reindex(sub.columns).fillna(0.0).values
    comb_iv2 = (w2 * sub).sum(axis=1) - c10 * w2.diff().abs().sum(axis=1).fillna(0.0)   # R2-N2-B1 同口径
    iv2_oos = perf(comb_iv2.loc[oos_start:])
    rows.append(dict(方案="C2b四腿逆波动36月", 类型="滚动OOS(先验子集)",
                     **{f"净_{k}": v for k, v in perf(comb_iv2).items()},
                     净夏普2016起=perf(comb_iv2.loc["2016-01-01":])["sharpe"],
                     OOS净夏普=iv2_oos["sharpe"], OOS净MDD=iv2_oos["mdd"],
                     OOSΔvs基线=iv2_oos["sharpe"] - base_oos,
                     **{f"平均w_{k}": float(w2.loc[oos_start:, k].mean())
                        for k in sub.columns}))
    series_store["C2b四腿逆波动36月"] = comb_iv2
    print(f"    C2b 四腿逆波动：OOS={iv2_oos['sharpe']:.4f} "
          f"Δvs基线={iv2_oos['sharpe']-base_oos:+.4f}", flush=True)
    # C3 AP-tree 近年窗拼腿（描述性短窗）
    apt_idx = base.index.intersection(apt.index)
    base_recent = base.reindex(apt_idx)
    rows.append(perf_row("C3基线:A4+30%(2022+同窗)", base_recent, 类型="近年窗基线"))
    for wx in WX_GRID:
        comb_g = (1 - wx) * base_recent + wx * apt.reindex(apt_idx)
        comb_n = (1 - wx) * base_recent + wx * apt_net.reindex(apt_idx)
        rows.append(perf_row(f"C3 APtree毛 wx={wx:.1f}(2022+)", comb_g,
                             类型="静态描述性(短窗,毛腿)"))
        rows.append(perf_row(f"C3 APtree假设成本 wx={wx:.1f}(2022+)", comb_n,
                             类型="静态描述性(短窗,假设换手0.30)"))
        series_store[f"C3_APtrree_wx{wx:.1f}"] = comb_n
    print(f"    C3 AP-tree 2022+ 同窗基线={perf(base_recent)['sharpe']:.4f} | "
          + " ".join(f"wx={wx:.1f}→{perf((1-wx)*base_recent + wx*apt_net.reindex(apt_idx))['sharpe']:.4f}"
                     for wx in WX_GRID), flush=True)

    stats = pd.DataFrame(rows).set_index("方案")
    print("\n===== 回访拼腿汇总（净@10bp）=====", flush=True)
    show_cols = ["类型", "净_ann", "净_sharpe", "净_mdd", "净夏普2016起"]
    print(zh(stats[[c for c in show_cols if c in stats.columns]]).round(3).to_string(),
          flush=True)

    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    for nm, color in [("基线_A4+30%", "tab:red"), ("C1静态 L1低波对冲BAB wx=0.2", "tab:green"),
                      ("C1静态 L2净发行 wx=0.2", "tab:blue"),
                      ("C2多资产逆波动36月", "tab:purple"), ("C2b四腿逆波动36月", "tab:orange")]:
        if nm in series_store:
            s = series_store[nm].dropna()
            c = (1 + s).cumprod()
            ax[0].plot(c.index, c.values, label=nm, color=color, lw=1.0)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=8)
    ax[0].set_title("回访拼腿 累计净值（@10bp，log）")
    for nm, color in [("基线_A4+30%", "tab:red"), ("C2多资产逆波动36月", "tab:purple"),
                      ("C2b四腿逆波动36月", "tab:orange")]:
        if nm in series_store:
            s = series_store[nm].dropna()
            c = (1 + s).cumprod()
            ax[1].plot(c.index, (c / c.cummax() - 1).values, label=nm, color=color, lw=1.0)
    ax[1].legend(fontsize=8); ax[1].set_title("回撤对比")
    fig.tight_layout()
    fig.savefig(RESULTS / f"flagship_revisit_{tag}.png", dpi=110)
    plt.close(fig)

    stats.to_csv(RESULTS / f"flagship_revisit_stats_{tag}.csv")
    out = pd.DataFrame({**series_store, **{f"leg_{k}": v for k, v in legs.items()}})
    out.index.name = "date"
    out.to_csv(RESULTS / f"flagship_revisit_series_{tag}.csv")
    w.to_csv(RESULTS / f"flagship_revisit_ivweights_{tag}.csv")
    meta = pd.Series({
        "sanity_C1核心": base_c1, "sanity_旗舰20pct": flag20,
        "sanity_A4_20pct": a4_20, "sanity_A4_30pct": a4_30,
        "wq40学到符号": sign_learned, "wq40训练窗IC均值": float(ic_train.mean()),
        "L1beta残留": beta_lv, "OOS起点": str(oos_start.date()),
        "基线OOS净夏普": base_oos,
        "C2_OOS净夏普": iv_oos["sharpe"], "C2b_OOS净夏普": iv2_oos["sharpe"],
        "APtree假设换手": APTREE_TO_ASSUME,
    }, name="value")
    meta.to_csv(RESULTS / f"flagship_revisit_meta_{tag}.csv")
    print(f"\n已存到 {RESULTS}: flagship_revisit_stats_{tag}.csv / _series_{tag}.csv /"
          f" _ivweights_{tag}.csv / _meta_{tag}.csv / _{tag}.png", flush=True)
    print("提醒：C1/C3 静态拼腿=全样本描述性（事后挑权重）；采纳前须负责人拍板 + "
          "纸面交易验证。L1 为风险溢价倾斜（beta 渠道），非纯 alpha。", flush=True)
    del legs, leg_df, w, w2, sub, series_store, out, stats, d, core10, sleeve10, coreA4
    gc.collect()


if __name__ == "__main__":
    main()