"""小盘 SUE 腿独立性检验（batch-5 延伸）：PEAD 在小盘段强（NW+6.27/净夏普0.512），
但是不是独立于【已落地的隔夜反转小盘腿】的第二条分散腿？还是同一小盘误定价的重复暴露？

factor_pead 已判：SUE 在【信号级核心复合】里稀释动量（正式关4 Δ净夏普 −0.199/−0.023，
corr-mom 0.555 高）→ 不作核心增强。但小盘带 standalone 强（Martineau 2021：大盘 PEAD
消失 NW1.55、小盘存活 NW6.27）。本脚本回答唯一未决问题：把小盘 SUE 当【独立资本腿】
（而非塞进核心信号），与核心 + 隔夜小盘腿做资本级混合，是否真增益？

复用已保存序列（不重建核心/隔夜腿，省内存省时间）：
  · 核心@10bp/15bp ← portfolio_mf_strategy_series_u3000.csv 的 C0/C1 |成本|0.0 列。
  · 隔夜小盘腿 gross LS + 标量换手 ← overnight_smallcap_series.csv 的 小盘腿@15bp/50bp
    精确反推：net15−net50 = 2·to·(0.005−0.0015)=0.007·to（常数，因 evaluate 换手是标量）
    → to=mean(diff)/0.007；ls=net15+0.003·to；任意成本净=ls−2·c·to。sanity：std(diff)≈0。
  · 小盘 SUE 腿 fresh：prepare→sue_chars→rank_band(1000,3000)→evaluate(定向+1,收盘tot_ret)。
    SUE 是月频收盘漂移信号（rdq 真 PIT），用 close→close（标准 PEAD），非隔夜腿的 open→open。

关键：evaluate 换手是【标量】→ net=ls−常数 → 净序列相关==毛序列相关（成本不变性）。
故 corr(SUE腿, 隔夜腿) 直接测两条小盘腿的独立度，与成本档无关。

检验：
  [1] 小盘 SUE standalone：IC/NW-t/净夏普@10bp·15bp/换手/容量代理（成交额中位/名数）。
  [2] 相关矩阵：SUE腿 vs 隔夜腿 vs 核心（月净收益；低相关=独立信息渠道证据）。
  [3] 资本级混合（非信号级）：
      2-way 核心+SUE腿；3-way 核心+20%隔夜腿+w_sue·SUE腿（旗舰 C1 核心为基）。
      Δ净夏普 vs 基线；网格 w_sue∈{0,0.1,0.2,0.3}。
  [4] 诚实判定：低相关(<~0.3) 且 3-way Δ>0 → 候选第二分散腿（须负责人拍板+容量约束）；
      高相关 或 Δ≤0 → 与隔夜小盘腿冗余/不增益，记录负结果，不采纳。

严格无前视：SUE rdq 真 PIT（characteristics_pead 自测过）；band 滞后市值秩；信号≤t；
前向 t→t+1 收盘 tot_ret 含退市；gvkey 字符串。内存：裁活跃列 + del+gc，单进程串行。
结果（派生聚合，无原始授权数据）-> results/pead_smallcap_sleeve_*。中文标签。
用法：PYTHONIOENCODING=utf-8 py pead_smallcap_sleeve.py [--univ 3000]
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd

from factors import FactorData, prepare
from factor_eval import forward_returns, evaluate, COST
from factor_fundamentals import nw_t
from characteristics_pead import sue_chars, EXPECT_SIGN
from momentum_targetvol import perf
from overnight_smallcap_leg import rank_band
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
BAND = (1000, 3000)                      # 与隔夜小盘腿同 band（先验，非事后挑最优）
COST_GRID = [(0.0010, "10bp默认"), (0.0015, "15bp参照")]
SUE_WEIGHTS = [0.0, 0.1, 0.2, 0.3]       # SUE 腿资本权重（容量受限→小权重）
ON_WEIGHT = 0.2                          # 隔夜腿固定 20%（旗舰已验证权重）


def _sharpe(x, ppy=12):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    sd = x.std()
    return float(x.mean() / sd * np.sqrt(ppy)) if sd > 0 else np.nan


def reconstruct_overnight(on_series: pd.DataFrame):
    """从已保存 小盘腿@15bp/50bp 净序列精确反推 gross LS + 标量换手。
    net_bp = ls − 2·(bp/1e4)·to → net15−net50 = 0.007·to（常数）。"""
    n15 = on_series["小盘腿@15bp"].astype(float)
    n50 = on_series["小盘腿@50bp"].astype(float)
    diff = (n15 - n50).dropna()
    spread = float(diff.std())
    to = float(diff.mean()) / 0.007
    ls = n15 + 0.003 * to                 # 反推 gross（加回 15bp 成本拖累）
    print(f"    [反推sanity] std(net15−net50)={spread:.2e}（应≈0，证换手为标量）"
          f" → 隔夜腿换手={to:.4f}", flush=True)
    if spread > 1e-6:
        raise SystemExit("反推假设失败：net15−net50 非常数，换手非标量，停止。")
    return ls, to


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"u{args.univ}"

    mf_path = RESULTS / f"portfolio_mf_strategy_series_{tag}.csv"
    on_path = RESULTS / "overnight_smallcap_series.csv"
    if not mf_path.exists() or not on_path.exists():
        raise SystemExit("缺 portfolio_mf_strategy_series / overnight_smallcap_series，请先跑相应脚本。")

    print("[1/4] 准备数据 + 小盘 SUE 腿（band 1000-3000，rdq 真 PIT，收盘前向）...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active],
                   d.dollarvol[active], d.ff, d.rebal, d.univ[active])
    fwd = forward_returns(d)
    chars = sue_chars(d)
    s = EXPECT_SIGN["sue"]
    band = rank_band(d, d.rebal, *BAND, top=args.univ)
    sig = (s * chars["sue"]).where(band)
    r = evaluate(sig, d, fwd, "小盘SUE", cost=COST)
    sue_ls, sue_to = r["ls_series"], r["turnover"]
    sue_net = {lab: sue_ls - 2 * c * sue_to for c, lab in COST_GRID}
    # 容量代理：band 内成交额中位（$百万/日）与名数
    dv = d.dollarvol.loc[d.rebal].where(band)
    cap_med = float(dv.median().median()) / 1e6
    n_names = float(band.sum(axis=1).mean())
    print(f"    小盘SUE IC={r['ic']['mean']:+.4f} NW-t={nw_t(r['ic_series'].values):+.2f} "
          f"净夏普@10bp={r['net_sharpe']:+.3f} 换手={sue_to:.3f} "
          f"成交额中位=${cap_med:.1f}M/日 名数={n_names:.0f}", flush=True)
    del chars, band, sig, dv; gc.collect()

    print("[2/4] 载入已保存核心 + 反推隔夜小盘腿（不重建）...", flush=True)
    mf = pd.read_csv(mf_path, parse_dates=["date"]).set_index("date")
    on = pd.read_csv(on_path, parse_dates=["date"]).set_index("date")
    on_ls, on_to = reconstruct_overnight(on)
    on_net = {lab: on_ls - 2 * c * on_to for c, lab in COST_GRID}
    core_cols = {"C0纯动量核心": f"C0纯动量核心|{{lab}}|0.0",
                 "C1动量+日内": f"C1动量+日内|{{lab}}|0.0"}
    core_net = {}
    for cname, tmpl in core_cols.items():
        for c, lab in COST_GRID:
            col = tmpl.format(lab=lab)
            if col not in mf.columns:
                raise SystemExit(f"MF series 缺列 {col}")
            core_net[(cname, lab)] = mf[col].astype(float)
    # R2-P1-8 跨 CSV 新鲜度闸门：mf series 与 mf stats 必须同批。旧 laneB 把 pead
    # 排在 mf_strategy 之前 → pead 读修复前核心（ws=0 基线 1.0699 vs 当前 0.7428），
    # 公开渲染陈旧 corr/旗舰。此处用 mf stats 的旗舰 C1+20% 净夏普做参照，按同窗
    # （C1∩隔夜，不含 SUE 裁剪）重算并断言一致；不匹配=输入陈旧，硬失败。
    # 容差 1e-3：窗口对齐可能有微差，但陈旧 vintage 差距 ~0.3 ≫ 容差，必被捕获。
    mfs = pd.read_csv(RESULTS / "portfolio_mf_strategy_stats_u3000.csv", index_col=0)
    ref_flag = float(mfs.loc[(mfs.index == "C1动量+日内") & (mfs["成本"] == "10bp默认")
                             & (mfs["小盘权重"] == 0.2), "净夏普"].iloc[0])
    cc1_chk = core_net[("C1动量+日内", "10bp默认")]
    onn_chk = on_net["10bp默认"]
    idx_chk = cc1_chk.index.intersection(onn_chk.index)
    flag_chk = perf((1 - ON_WEIGHT) * cc1_chk.reindex(idx_chk)
                    + ON_WEIGHT * onn_chk.reindex(idx_chk))["sharpe"]
    if abs(flag_chk - ref_flag) > 1e-3:
        raise SystemExit(f"[R2-P1-8] pead 旗舰基线 {flag_chk:.6f} != mf_stats {ref_flag:.6f}"
                         " —— mf series/stats 非同批（陈旧核心）；先重跑 "
                         "portfolio_multifactor_strategy 再跑 pead")
    ref_c0_15 = float(mfs.loc[(mfs.index == "C0纯动量核心") & (mfs["成本"] == "15bp参照")
                              & (mfs["小盘权重"] == 0.0), "净夏普"].iloc[0])
    c0_15 = _sharpe(core_net[("C0纯动量核心", "15bp参照")].values)
    on_15 = _sharpe(on_net["15bp参照"].values)
    print(f"    [sanity] C0纯动量核心@15bp 净夏普={c0_15:.3f}（mf_stats={ref_c0_15:.3f}）"
          f" / 隔夜小盘腿@15bp={on_15:.3f} / 旗舰C1+20%跨CSV校验={flag_chk:.6f}"
          f"=={ref_flag:.6f} ✓", flush=True)

    print("[3/4] 相关矩阵（月净收益；换手标量→净相关==毛相关，成本不变）...", flush=True)
    # 对齐到共同非空索引（核心/隔夜/SUE 各有 warmup/覆盖缺口）
    lab0 = "10bp默认"
    idx = core_net[("C1动量+日内", lab0)].index
    for sr in [on_net[lab0], sue_net[lab0], core_net[("C0纯动量核心", lab0)]]:
        idx = idx.intersection(sr.index)
    frame = pd.DataFrame({
        "核心C1": core_net[("C1动量+日内", lab0)].reindex(idx),
        "核心C0": core_net[("C0纯动量核心", lab0)].reindex(idx),
        "隔夜小盘腿": on_net[lab0].reindex(idx),
        "SUE小盘腿": sue_net[lab0].reindex(idx),
    }).dropna()
    corr = frame.corr()
    print(zh(corr).round(3).to_string(), flush=True)
    corr_sue_on = float(corr.loc["SUE小盘腿", "隔夜小盘腿"])
    corr_sue_core = float(corr.loc["SUE小盘腿", "核心C1"])
    print(f"    SUE腿 vs 隔夜腿 相关={corr_sue_on:+.3f}"
          f"（<~0.3=独立；高=同一小盘误定价重复暴露）", flush=True)
    print(f"    SUE腿 vs 核心C1 相关={corr_sue_core:+.3f}", flush=True)

    print("[4/4] 资本级混合（2-way 核心+SUE；3-way 核心+20%隔夜+SUE）× 成本 ...", flush=True)
    blend_rows = []
    series_store = {}
    flag10 = None
    for c, lab in COST_GRID:
        cidx = core_net[("C1动量+日内", lab)].index
        for sr in [on_net[lab], sue_net[lab], core_net[("C0纯动量核心", lab)]]:
            cidx = cidx.intersection(sr.index)
        cc1 = core_net[("C1动量+日内", lab)].reindex(cidx)
        cc0 = core_net[("C0纯动量核心", lab)].reindex(cidx)
        onn = on_net[lab].reindex(cidx)
        suen = sue_net[lab].reindex(cidx)
        ok = cc1.notna() & onn.notna() & suen.notna()
        cc1, cc0, onn, suen = cc1[ok], cc0[ok], onn[ok], suen[ok]
        base_c1 = perf(cc1); base_c0 = perf(cc0)
        flag = perf((1 - ON_WEIGHT) * cc1 + ON_WEIGHT * onn)   # 旗舰 C1+20%隔夜
        if lab == "10bp默认":
            flag10 = float(flag["sharpe"])
        series_store[f"旗舰C1+20%隔夜|{lab}"] = (1 - ON_WEIGHT) * cc1 + ON_WEIGHT * onn
        # 2-way：C0 核心 + SUE 腿
        for ws in SUE_WEIGHTS:
            comb = (1 - ws) * cc0 + ws * suen
            ps = perf(comb)
            blend_rows.append(dict(成本=lab, 结构="2-way C0+SUE", SUE权重=ws,
                                   净夏普=ps["sharpe"], 净年化=ps["ann"], 净MDD=ps["mdd"],
                                   净CVaR95=ps["cvar95"], ΔvsC0=ps["sharpe"] - base_c0["sharpe"]))
            if abs(ws - 0.2) < 1e-9:
                series_store[f"C0+20%SUE|{lab}"] = comb
        # 3-way：旗舰 C1+20%隔夜 为基，再叠 SUE 腿（剩余资本按比例）
        for ws in SUE_WEIGHTS:
            comb = (1 - ws) * ((1 - ON_WEIGHT) * cc1 + ON_WEIGHT * onn) + ws * suen
            ps = perf(comb)
            blend_rows.append(dict(成本=lab, 结构="3-way 旗舰+SUE", SUE权重=ws,
                                   净夏普=ps["sharpe"], 净年化=ps["ann"], 净MDD=ps["mdd"],
                                   净CVaR95=ps["cvar95"], Δvs旗舰=ps["sharpe"] - flag["sharpe"]))
            if abs(ws - 0.2) < 1e-9:
                series_store[f"旗舰+20%SUE|{lab}"] = comb
        print(f"\n[{lab}] 旗舰C1+20%隔夜 基线净夏普={flag['sharpe']:.3f}"
              f"（C0核心={base_c0['sharpe']:.3f} / C1核心={base_c1['sharpe']:.3f}）", flush=True)
    blend = pd.DataFrame(blend_rows)
    for lab in ["10bp默认", "15bp参照"]:
        sub = blend[blend["成本"] == lab]
        piv = sub.pivot(index="SUE权重", columns="结构", values="净夏普")
        print(f"\n[{lab}] 净夏普（行=SUE腿资本权重）：\n" + zh(piv).round(3).to_string(), flush=True)
        dcol = "Δvs旗舰" if "Δvs旗舰" in sub.columns else "ΔvsC0"
        pivd = sub.pivot(index="SUE权重", columns="结构", values=dcol)
        print(f"[{lab}] Δ净夏普：\n" + zh(pivd).round(3).to_string(), flush=True)

    # 诚实判定
    b3 = blend[(blend["成本"] == "10bp默认") & (blend["结构"] == "3-way 旗舰+SUE")]
    d20 = float(b3[b3["SUE权重"] == 0.2]["Δvs旗舰"].iloc[0])
    dmax = float(b3["Δvs旗舰"].max())
    independent = corr_sue_on < 0.3
    additive = dmax > 0.02
    print("\n===== 小盘 SUE 腿诚实判定 =====", flush=True)
    print(f"    SUE腿 vs 隔夜腿 相关={corr_sue_on:+.3f} → {'独立信息渠道' if independent else '与隔夜小盘腿高度重叠（同一小盘误定价）'}", flush=True)
    print(f"    3-way 旗舰+SUE腿 最大Δ净夏普@10bp={dmax:+.3f}（20%权重={d20:+.3f}）"
          f" → {'有边际增益' if additive else '无实质增益/稀释'}", flush=True)
    if independent and additive:
        verdict = ("候选第二分散腿（低相关+正增益）；但容量受限（成交额中位$%.1fM/日），"
                   "采纳须负责人拍板，且与隔夜腿共享小盘容量预算。" % cap_med)
    elif independent and not additive:
        # R2-C2-9：判定数字动态（旧硬编码 0.512/1.362 为修复前陈旧值）。
        sue10 = _sharpe(sue_net["10bp默认"].values)
        verdict = ("不采纳【独立但无增益】：SUE小盘腿与隔夜腿低相关(%.3f)=独立信息渠道，"
                   "但 standalone 净夏普(%.3f)远低于旗舰(%.3f)、且与核心相关(%.3f)偏高"
                   "→资本级混合 Δ≤0，不改善策略。独立≠可投：腿还须够强且与核心够疏。"
                   "PEAD 是真实异象但不产出新的独立可投腿。"
                   % (corr_sue_on, sue10, flag10, corr_sue_core))
    else:
        verdict = ("不采纳【冗余】：与隔夜小盘腿高相关(%.3f)=同一小盘误定价重复暴露，"
                   "或资本级混合无增益。PEAD 是真实异象但不产出新的独立可投腿。" % corr_sue_on)
    print(f"    判定：{verdict}", flush=True)
    print(f"    容量诚实保留：SUE小盘腿成交额中位=${cap_med:.1f}M/日、名数={n_names:.0f}"
          f" → 真实冲击成本可能高于10bp；不能外推大盘/提频。", flush=True)

    # 存盘
    standalone = pd.DataFrame([{
        "腿": "小盘SUE(1000-3000)", "IC": r["ic"]["mean"], "NW_t": nw_t(r["ic_series"].values),
        "净夏普@10bp": _sharpe(sue_net["10bp默认"].values),
        "净夏普@15bp": _sharpe(sue_net["15bp参照"].values),
        "换手": sue_to, "成交额中位百万": cap_med, "名数": n_names, "月数": r["n_months"],
    }]).set_index("腿")
    standalone.to_csv(RESULTS / f"pead_smallcap_sleeve_standalone_{tag}.csv", encoding="utf-8-sig")
    corr.to_csv(RESULTS / f"pead_smallcap_sleeve_corr_{tag}.csv", encoding="utf-8-sig")
    blend.to_csv(RESULTS / f"pead_smallcap_sleeve_blend_{tag}.csv", index=False, encoding="utf-8-sig")
    out = pd.DataFrame(series_store); out.index.name = "date"
    out.to_csv(RESULTS / f"pead_smallcap_sleeve_series_{tag}.csv", encoding="utf-8-sig")
    meta = pd.Series({
        "SUE腿vs隔夜腿相关": corr_sue_on, "SUE腿vs核心C1相关": corr_sue_core,
        "3way最大Δ净夏普@10bp": dmax, "3wayΔ净夏普_20%SUE@10bp": d20,
        "独立": independent, "有增益": additive,
        "SUE腿成交额中位百万": cap_med, "SUE腿名数": n_names,
        "反推隔夜腿换手": on_to, "C0核心@15bp_sanity": c0_15, "隔夜腿@15bp_sanity": on_15,
    }, name="value")
    meta.to_csv(RESULTS / f"pead_smallcap_sleeve_meta_{tag}.csv", encoding="utf-8-sig")
    print(f"\n已存到 {RESULTS}: pead_smallcap_sleeve_standalone/corr/blend/series/meta_{tag}.csv", flush=True)
    del d, fwd, r, sue_ls, sue_net, mf, on, on_ls, on_net, core_net, frame, out, blend, series_store
    gc.collect()


if __name__ == "__main__":
    main()