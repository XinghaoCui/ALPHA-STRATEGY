"""容量（AUM）：按组成部分和整体策略，在不同资金规模下的有效成本、净夏普、净 FF6 alpha。

资金分配：总资金 × 占比（动量组合 44.8%、小盘隔夜反转 19.2%、wq40 16%、IPCA 20%）。
净收益 = 无成本收益（含对冲与杠杆）− 股票交易成本(本部分资金) − 对冲期货成本。不叠加在同学 flat 10bp 的 *_net 上。
IPCA（20%）没有持仓，整体策略里固定用 CSV 的净收益（flat 10bp），因此整体在大资金下偏乐观。

输出：
  cap_grid.csv          组成部分 × 模型 × 资金规模（报告档） × 窗口
  cap_thresholds.csv    "净夏普降到无成本一半"和"净 alpha 归零"对应的总资金
  cap_participation.csv 各档资金下参与率分布（主模型）
  cap_advcap.csv        "单票交易额 ≤ ADV 的 x%" 简单上限
  cap_total.csv         整体策略
  cap_dense.csv         密网格（画图用）
  fig_capacity.png
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from common_cap import OUTC, SHARE, COMPONENTS, stats_row, ff6, win
import costs as K

REPORT_AUM = [1e6, 1e7, 5e7, 1e8, 5e8]
DENSE = np.logspace(5, 11, 121)
COMPS = {"core_ew": "core", "core_vw": "core", "core_top1000": "core",
         "sc_ew": "smallcap", "sc_vw": "smallcap", "wq40_ew": "wq40"}
LABEL = {"core_ew": "动量组合（原版等权）", "core_vw": "动量组合（市值加权）", "core_top1000": "动量组合（前1000等权）",
         "sc_ew": "小盘隔夜反转（原版等权）", "sc_vw": "小盘隔夜反转（市值加权）", "wq40_ew": "wq40（原版）"}


def models_for(cn, rows, S0, S1, S0o, S1o):
    is_open = cn.startswith("sc")
    m = {"主口径Y=0.5": lambda A: K.sqrt_cost(S0, S1, A, 0.5),
         "保守Y=1.0": lambda A: K.sqrt_cost(S0, S1, A, 1.0),
         "主口径Y=0.5,半价差减半": lambda A: K.sqrt_cost(0.5 * S0, S1, A, 0.5),
         "同学FIM原式(参与率截断100%)": lambda A: K.fim_cost(rows, A, cap=True, open_premium=is_open),
         "同学FIM去截断": lambda A: K.fim_cost(rows, A, cap=False, open_premium=is_open)}
    if is_open:
        m["主口径Y=0.5+开盘成交量按ADV的10%"] = lambda A: K.sqrt_cost(S0o, S1o, A, 0.5)
    return m


def threshold(aums, vals, target):
    """vals 随资金单调下降；返回首次 ≤ target 的资金（对数插值）。"""
    v = np.asarray(vals)
    below = np.where(v <= target)[0]
    if len(below) == 0:
        return np.inf
    j = below[0]
    if j == 0:
        return aums[0]
    x0, x1 = np.log(aums[j - 1]), np.log(aums[j]); y0, y1 = v[j - 1], v[j]
    return float(np.exp(x0 + (target - y0) * (x1 - x0) / (y1 - y0)))


def main():
    ref = pd.read_csv(COMPONENTS, index_col=0, parse_dates=True)
    grid, thr, parts, advc, dense_rows = [], [], [], [], []
    nets_dense = {}       # (cn, model) -> {AUM: net series}
    for cn, grp in COMPS.items():
        C, rows = K.month_arrays(cn)
        share = SHARE[grp]
        S0, S1, T = K.sqrt_model_terms(rows)
        S0o, S1o, _ = K.sqrt_model_terms(rows, open_adv_frac=0.1)
        gross = C["comp"].dropna()
        hc = K.hedge_cost(C).reindex(gross.index).fillna(0.0)
        T = T.reindex(gross.index)
        for w in ["全样本", "2010+"]:
            g = win(gross, w)
            z = stats_row(g)
            grid.append(dict(部分=LABEL[cn], 模型="无成本", 总资金=0, 窗口=w, 月均成本bp=0.0, 每成交1美元成本bp=0.0,
                             年化成本拖累pct=0.0, 年化双边成交额倍数=12 * T.reindex(g.index).mean(), **z))
        for mname, fn in models_for(cn, rows, S0, S1, S0o, S1o).items():
            sr0 = {w: stats_row(win(gross, w)) for w in ["全样本", "2010+"]}
            dense_sr = {w: [] for w in sr0}; dense_al = {w: [] for w in sr0}
            for A in sorted(set(DENSE.tolist()) | set(REPORT_AUM)):
                cost = fn(A * share).reindex(gross.index).fillna(0.0)
                net = gross - cost - hc
                nets_dense[(cn, mname, A)] = net
                for w in ["全样本", "2010+"]:
                    y = win(net, w)
                    if A in REPORT_AUM:
                        z = stats_row(y)
                        cc = cost.reindex(y.index)
                        grid.append(dict(部分=LABEL[cn], 模型=mname, 总资金=A, 窗口=w,
                                         月均成本bp=cc.mean() * 1e4,
                                         每成交1美元成本bp=cc.mean() / T.reindex(y.index).mean() * 1e4,
                                         年化成本拖累pct=12 * (cc + hc.reindex(y.index)).mean() * 100,
                                         年化双边成交额倍数=12 * T.reindex(y.index).mean(), **z))
                    if A in DENSE:
                        f = ff6(y)
                        sr = y.mean() / y.std() * np.sqrt(12)
                        dense_sr[w].append(sr); dense_al[w].append(f["alpha年化%"])
                        dense_rows.append(dict(部分=cn, 模型=mname, 窗口=w, 总资金=A, 净夏普=sr, 净alpha=f["alpha年化%"]))
            for w in sr0:
                thr.append(dict(部分=LABEL[cn], 模型=mname, 窗口=w, 无成本夏普=sr0[w]["夏普"],
                                无成本FF6_alpha=sr0[w]["FF6_alpha%"],
                                夏普减半_总资金=threshold(DENSE, dense_sr[w], sr0[w]["夏普"] / 2),
                                alpha归零_总资金=threshold(DENSE, dense_al[w], 0.0),
                                夏普减半_本部分资金=threshold(DENSE, dense_sr[w], sr0[w]["夏普"] / 2) * share,
                                alpha归零_本部分资金=threshold(DENSE, dense_al[w], 0.0) * share))
            print(cn, mname, "done", flush=True)
        for A in REPORT_AUM:
            p = K.participation(rows, A * share); p.update(部分=LABEL[cn], 总资金=A, 口径="全天ADV")
            parts.append(p)
            if cn.startswith("sc"):
                p = K.participation(rows, A * share, frac=0.1); p.update(部分=LABEL[cn], 总资金=A, 口径="开盘可用量=ADV的10%")
                parts.append(p)
        for x in [0.05, 0.10]:
            for q in [0.5, 0.9, 0.95]:
                advc.append(dict(部分=LABEL[cn], x=x, 分位=q, 总资金上限=K.adv_cap_aum(rows, share, x, q),
                                 本部分资金上限=K.adv_cap_aum(rows, share, x, q) * share,
                                 口径="全天ADV"))
                if cn.startswith("sc"):
                    advc.append(dict(部分=LABEL[cn], x=x, 分位=q, 总资金上限=K.adv_cap_aum(rows, share, x, q, 0.1),
                                     本部分资金上限=K.adv_cap_aum(rows, share, x, q, 0.1) * share,
                                     口径="开盘可用量=ADV的10%"))
    pd.DataFrame(grid).to_csv(OUTC / "cap_grid.csv", index=False)
    pd.DataFrame(thr).to_csv(OUTC / "cap_thresholds.csv", index=False)
    pd.DataFrame(parts).to_csv(OUTC / "cap_participation.csv", index=False)
    pd.DataFrame(advc).to_csv(OUTC / "cap_advcap.csv", index=False)

    # ---------------- 整体策略
    ipca = ref["ipca_olsmu_net"]
    tot_rows, tot_dense = [], []
    combos = {"原版（等权）": ("core_ew", "sc_ew"), "动量组合与小盘均市值加权": ("core_vw", "sc_vw"),
              "仅动量组合市值加权": ("core_vw", "sc_ew")}
    for cname, (cc, sc) in combos.items():
        for mname in ["主口径Y=0.5", "保守Y=1.0", "主口径Y=0.5,半价差减半", "同学FIM原式(参与率截断100%)", "主口径Y=0.5+开盘成交量按ADV的10%"]:
            mc = mname if mname != "主口径Y=0.5+开盘成交量按ADV的10%" else "主口径Y=0.5"
            sr_list = {"2010+(新结构,含IPCA)": [], "2004+(旧结构56/24/20)": []}
            al_list = {k: [] for k in sr_list}
            for A in sorted(set(DENSE.tolist()) | set(REPORT_AUM) | {0.0}):
                if A == 0.0:
                    gc_ = {n: load_comp_gross(n) for n in (cc, sc, "wq40_ew")}
                    a, b, c_ = gc_[cc], gc_[sc], gc_["wq40_ew"]
                else:
                    a = nets_dense[(cc, mc, A)]; b = nets_dense[(sc, mname, A)]; c_ = nets_dense[("wq40_ew", mc, A)]
                idx = a.index.intersection(b.index).intersection(c_.index)
                new = (SHARE["core"] * a + SHARE["smallcap"] * b + SHARE["wq40"] * c_).reindex(idx) + SHARE["ipca"] * ipca.reindex(idx)
                old = (0.56 * a + 0.24 * b + 0.20 * c_).reindex(idx)
                for wk, y in [("2010+(新结构,含IPCA)", new.dropna().loc["2010-01-01":]), ("2004+(旧结构56/24/20)", old.dropna())]:
                    if A == 0.0 or A in REPORT_AUM:
                        z = stats_row(y)
                        tot_rows.append(dict(组合=cname, 模型=mname if A else "无成本(IPCA 用 CSV 净值)", 总资金=A, 窗口=wk, **z))
                    if A in DENSE:
                        sr_list[wk].append(y.mean() / y.std() * np.sqrt(12)); al_list[wk].append(ff6(y)["alpha年化%"])
                        tot_dense.append(dict(组合=cname, 模型=mname, 窗口=wk, 总资金=A, 净夏普=sr_list[wk][-1], 净alpha=al_list[wk][-1]))
            for wk in sr_list:
                z0 = [r for r in tot_rows if r["组合"] == cname and r["总资金"] == 0 and r["窗口"] == wk][0]
                thr.append(dict(部分=f"整体策略：{cname}", 模型=mname, 窗口=wk, 无成本夏普=z0["夏普"], 无成本FF6_alpha=z0["FF6_alpha%"],
                                夏普减半_总资金=threshold(DENSE, sr_list[wk], z0["夏普"] / 2),
                                alpha归零_总资金=threshold(DENSE, al_list[wk], 0.0)))
    T = pd.DataFrame(tot_rows).drop_duplicates(subset=["组合", "模型", "总资金", "窗口"])
    T.to_csv(OUTC / "cap_total.csv", index=False)
    pd.DataFrame(thr).to_csv(OUTC / "cap_thresholds.csv", index=False)
    pd.DataFrame(dense_rows + tot_dense).to_csv(OUTC / "cap_dense.csv", index=False)
    # 供 summary 用：$10M 主口径净收益序列
    keep = {}
    for cn in COMPS:
        for mname in ["主口径Y=0.5", "保守Y=1.0", "主口径Y=0.5,半价差减半", "同学FIM原式(参与率截断100%)"]:
            keep[f"{cn}|{mname}|1e7"] = nets_dense[(cn, mname, 1e7)]
    keep["sc_ew|主口径Y=0.5+开盘成交量按ADV的10%|1e7"] = nets_dense[("sc_ew", "主口径Y=0.5+开盘成交量按ADV的10%", 1e7)]
    keep["sc_vw|主口径Y=0.5+开盘成交量按ADV的10%|1e7"] = nets_dense[("sc_vw", "主口径Y=0.5+开盘成交量按ADV的10%", 1e7)]
    pd.DataFrame(keep).to_csv(OUTC / "cap_net_10m_monthly.csv")
    print("完成", flush=True)


def load_comp_gross(cn):
    from common_cap import load_c
    return load_c(f"comp_{cn}")["comp"].dropna()


if __name__ == "__main__":
    main()
