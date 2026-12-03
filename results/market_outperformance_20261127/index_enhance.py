# -*- coding: utf-8 -*-
"""路径A：全投资、行业内选股的指数增强（第一个可跑版本）。

从可交易基准权重 b 出发，在行业×市值组内用三个经济来源各投一票：
  ① 行业残差 12-1 动量（raw_momentum 减 as-of 行业均值）
  ② 毛利/资产 gp（Novy-Marx 盈利能力）
  ③ 低净发行（-net_equity_iss，Pontiff-Woodgate）
月度排序，温和增配强股/减配弱股，保持全投资、非负权重。主动 a=w-b。
对照：基准(a=0)、各单因子、三者等权。拆解增配端/低配端/行业配置/前十大贡献。

用法：py -3.14 -B results/market_outperformance_20261127/index_enhance.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from factors import prepare, raw_momentum
from characteristics import fundamental_chars
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from factor_fundamentals_ext import load_industry_map, industry_neutralize
from benchmark import long_only_ledger, ff_monthly, cagr, sharpe_excess, mdd, COST, WIN_A, WIN_B


def within_group_z(score, ind, mcap, univ):
    """行业×市值三分位组内 z-score（仅当月截面，PIT）。NaN 保留。"""
    out = pd.DataFrame(np.nan, index=score.index, columns=score.columns)
    for t in score.index:
        s = score.loc[t]; g = ind.loc[t]; mc = mcap.loc[t]; u = univ.loc[t]
        mask = s.notna() & g.notna() & mc.notna() & u
        if mask.sum() < 30:
            continue
        sv = s[mask]; gv = g[mask]; mv = mc[mask]
        size_grp = pd.qcut(mv.rank(method="first"), 3, labels=False)
        grp = gv.astype(int).astype(str) + "_" + size_grp.astype(str)
        z = sv.groupby(grp).transform(lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0.0)
        out.loc[t, z.index] = z.values
    return out


def tilt_weights(b, score, lam):
    """w = b*(1+lam*clip(score,-2,2))，非负、归一（全投资）。score NaN→不倾斜。"""
    sc = score.clip(-2, 2).fillna(0.0)
    w = b * (1.0 + lam * sc)
    w = w.clip(lower=0.0)
    w = w.div(w.sum(axis=1), axis=0)
    return w


def main():
    print("[1/5] 面板 + 行业 + 三信号 ...", flush=True)
    d = prepare(None, None, top_univ=100000, min_price=5.0)
    ind = load_industry_map(d.close.columns, d.rebal)
    mc = d.mcap.where(d.univ)
    b = mc.div(mc.sum(axis=1), axis=0).loc[d.rebal]

    mom = raw_momentum(d).where(d.univ)
    mom_res = industry_neutralize(mom, ind)
    gp = fundamental_chars(d)["gp"].where(d.univ)
    g3 = all_chars_alpha3(d)
    neiss = (ES3["net_equity_iss"] * g3["net_equity_iss"]).where(d.univ)
    del g3
    print("    信号就绪，组内标准化 ...", flush=True)
    z_mom = within_group_z(mom_res, ind, d.mcap, d.univ)
    z_gp = within_group_z(gp, ind, d.mcap, d.univ)
    z_neiss = within_group_z(neiss, ind, d.mcap, d.univ)
    composite = (z_mom.fillna(0) + z_gp.fillna(0) + z_neiss.fillna(0)) / 3.0
    # 至少一票有效才倾斜
    valid = z_mom.notna() | z_gp.notna() | z_neiss.notna()
    composite = composite.where(valid)

    print("[2/5] 倾斜变体账本 ...", flush=True)
    mkt, rf = ff_monthly()
    variants = {"基准a0": b}
    for nm, z in [("动量残差", z_mom), ("毛利", z_gp), ("低净发行", z_neiss), ("三票等权", composite)]:
        variants[nm] = tilt_weights(b, z, lam=0.5)
    res = {}
    for nm, w in variants.items():
        book = long_only_ledger(w, d.ret, d.rebal, COST)
        net = book["net"].copy(); net.index = net.index.to_period("M") + 1
        net.index = net.index.to_timestamp(how="end")
        res[nm] = (net, book["turnover"])
        print(f"    {nm} 完成", flush=True)

    print("[3/5] 同窗指标 ...", flush=True)
    base_net = res["基准a0"][0]
    rows = []
    for nm, (net, to) in res.items():
        w = pd.concat([net.rename("s"), mkt, rf, base_net.rename("b")], axis=1).loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "s"])
        s = w["s"]; bb = w["b"].reindex(s.index)
        active = s - bb
        beta = float(np.cov(s, w["mkt"])[0, 1] / np.var(w["mkt"]))
        rows.append(dict(变体=nm, 月数=len(s), CAGR=cagr(s), CAGR差vs市场=cagr(s) - cagr(w["mkt"]),
                         超额夏普=sharpe_excess(s, w["rf"]), 夏普差vs市场=sharpe_excess(s, w["rf"]) - sharpe_excess(w["mkt"], w["rf"]),
                         主动年化=float(active.mean() * 12), 主动IR=float(active.mean() / active.std() * np.sqrt(12)) if active.std() > 0 else np.nan,
                         跟踪误差=float(active.std() * np.sqrt(12)), 市场β=beta, MDD=mdd(s),
                         月均换手=float(to.mean())))
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "index_enhance_stats.csv", index=False)
    print(stats.round(4).to_string(index=False), flush=True)
    pd.DataFrame({nm: v[0] for nm, v in res.items()}).to_csv(HERE / "index_enhance_monthly.csv")

    print("[4/5] 主动收益精确归因（三票等权，主窗）...", flush=True)
    w = tilt_weights(b, composite, 0.5)
    bench_book, bench_det = long_only_ledger(b, d.ret, d.rebal, COST, execution_lag=1,
                                             return_details=True)
    book, det = long_only_ledger(w, d.ret, d.rebal, COST, execution_lag=1,
                                 return_details=True)
    bench_det = bench_det.set_index(["date", "permno"])
    det = det.set_index(["date", "permno"])
    idx = det.index.union(bench_det.index)
    dd = det.reindex(idx, fill_value=0.0)
    bd = bench_det.reindex(idx, fill_value=0.0)
    active = pd.DataFrame({"旧仓carry": dd["old_carry"] - bd["old_carry"],
                           "新仓持仓": dd["new_holding"] - bd["new_holding"],
                           "成本": dd["cost"] - bd["cost"]})
    active["主动合计"] = active.sum(axis=1)
    monthly = active.groupby(level="date").sum().reindex(book.index, fill_value=0.0)
    recon = float((monthly["主动合计"] - (book["net"] - bench_book["net"])).abs().max())
    if recon >= 1e-10:
        raise RuntimeError(f"指增归因与精确主动净收益不符 max diff={recon}")
    attr = monthly.copy()
    attr["正贡献股"] = attr["主动合计"].clip(lower=0)
    attr["负贡献股"] = attr["主动合计"].clip(upper=0)
    attr.index = attr.index.to_period("M") + 1
    attr.index = attr.index.to_timestamp(how="end")
    attr = attr.loc[WIN_A:WIN_B]
    print(f"    正贡献股年化={attr['正贡献股'].mean()*12:+.4f} 负贡献股年化={attr['负贡献股'].mean()*12:+.4f} "
          f"主动合计={attr['主动合计'].mean()*12:+.4f} 对账maxdiff={recon:.2e}", flush=True)
    attr.to_csv(HERE / "index_enhance_attribution.csv")
    print("[5/5] 已存 index_enhance_stats/monthly/attribution.csv（逐股归因硬对账PASS）", flush=True)


if __name__ == "__main__":
    main()