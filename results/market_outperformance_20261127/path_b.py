# -*- coding: utf-8 -*-
"""路径B：从负面信号识别应低配的股票（单边低配，第一个可跑版本）。

两类事前可观测风险：① 股本持续稀释（issuance 高）；② 应计利润上升且经营现金流未跟上
（accr_bs 高 + cfo_at 低）。只低配行业内最弱一组，释放资金按基准比例回投同行
→ 行业权重保持＝基准（β 稳定），主动收益纯来自行业内避弱。

对照：基准(a=0) / 只作市值过滤(低配最小盘) / 同行业随机低配同换手 / 双向选股。
归因：避开少数退市股 vs 躲开一个行业 vs 广泛避跌。未覆盖公司中性权重(=基准)。
用法：py -3.14 -B results/market_outperformance_20261127/path_b.py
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
from benchmark import long_only_ledger, ff_monthly, cagr, sharpe_excess, mdd, COST, WIN_A, WIN_B
from research_panel import build


def within_ind_z(score, ind, univ):
    out = pd.DataFrame(np.nan, index=score.index, columns=score.columns)
    for t in score.index:
        s = score.loc[t]; g = ind.loc[t]; u = univ.loc[t]
        mask = s.notna() & g.notna() & u
        if mask.sum() < 30:
            continue
        sv = s[mask]; gv = g[mask]
        z = sv.groupby(gv).transform(lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0.0)
        out.loc[t, z.index] = z.values
    return out


def underweight(b, bad, ind, worst_frac=0.2, alpha=0.0, rng=None, random=False):
    """行业内低配最弱 worst_frac（按 bad 排名），权重×alpha，释放资金按比例回投同行。
    保持行业总权重＝基准。random=True 时随机选低配组（对照，同换手）。bad NaN→不低配（中性）。"""
    w = b.copy()
    for t in b.index:
        bt = b.loc[t]; gt = ind.loc[t]; badt = bad.loc[t]
        for g in gt.dropna().unique():
            members = gt.index[gt == g]
            members = members[bt.reindex(members).fillna(0) > 0]
            if len(members) < 5:
                continue
            bw = bt.reindex(members)
            if random:
                score = pd.Series(rng.random(len(members)), index=members)
            else:
                score = badt.reindex(members)
                if score.notna().sum() < 5:
                    continue
                score = score.fillna(score.median())
            n_worst = max(1, int(np.ceil(len(members) * worst_frac)))
            worst = score.sort_values(ascending=False).index[:n_worst]   # bad 高=最弱
            keep = members.difference(worst)
            released = float(bw.reindex(worst).sum() * (1 - alpha))
            w.loc[t, worst] = bw.reindex(worst) * alpha
            keep_w = bw.reindex(keep)
            if keep_w.sum() > 0 and released > 0:
                w.loc[t, keep] = keep_w + released * keep_w / keep_w.sum()
    return w


def two_way(b, bad, ind, frac=0.2):
    """双向：低配最弱 frac（×0.5）+ 增配最强 frac（×1.5），残差按比例补中间组，保持行业总权重。"""
    w = b.copy()
    for t in b.index:
        bt = b.loc[t]; gt = ind.loc[t]; badt = bad.loc[t]
        for g in gt.dropna().unique():
            members = gt.index[gt == g]
            members = members[bt.reindex(members).fillna(0) > 0]
            if len(members) < 5:
                continue
            bw = bt.reindex(members)
            score = badt.reindex(members)
            if score.notna().sum() < 5:
                continue
            score = score.fillna(score.median())
            n = max(1, int(np.ceil(len(members) * frac)))
            worst = score.sort_values(ascending=False).index[:n]
            best = score.sort_values(ascending=True).index[:n]
            mid = members.difference(worst).difference(best)
            new = bw.copy()
            new.loc[worst] = bw.loc[worst] * 0.5
            new.loc[best] = bw.loc[best] * 1.5
            resid = float(bw.sum() - new.sum())
            if len(mid) > 0 and bw.loc[mid].sum() > 0:
                new.loc[mid] = bw.loc[mid] + resid * bw.loc[mid] / bw.loc[mid].sum()
            elif new.sum() > 0:
                new = new * float(bw.sum()) / float(new.sum())
            w.loc[t, members] = new
    return w


def run(panel):
    d_ret = panel.ret; rebal = panel.rebal; univ = panel.univ; ind = panel.ind
    mc = panel.mcap.loc[rebal].where(univ)
    b = mc.div(mc.sum(axis=1), axis=0)
    # 负面综合：稀释 + 应计升CFO未跟（行业内 z）
    z_iss = within_ind_z(panel.issuance, ind, univ)
    z_accr = within_ind_z(panel.accr_bs, ind, univ)
    z_cfo = within_ind_z(panel.cfo_at, ind, univ)
    bad = z_iss.fillna(0) + (z_accr.fillna(0) - z_cfo.fillna(0))
    bad = bad.where(z_iss.notna() | z_accr.notna())
    # 市值过滤对照：bad = 小市值（负市值→小盘最弱），用月频市值对齐 rebal
    bad_size = within_ind_z(-panel.mcap.loc[rebal], ind, univ)

    mkt, rf = ff_monthly()
    rng = np.random.default_rng(7)
    variants = {
        "基准a0": b,
        "负面低配20%": underweight(b, bad, ind, 0.2, 0.0),
        "负面低配20%随机": underweight(b, bad, ind, 0.2, 0.0, rng=rng, random=True),
        "市值过滤低配20%": underweight(b, bad_size, ind, 0.2, 0.0),
        "双向选股": two_way(b, bad, ind, 0.2),
    }
    res = {}
    for nm, w in variants.items():
        book = long_only_ledger(w, d_ret, rebal, COST)
        net = book["net"].copy(); net.index = net.index.to_period("M") + 1
        net.index = net.index.to_timestamp(how="end")
        res[nm] = (net, book["turnover"])
        print(f"    [B] {nm} 完成", flush=True)
    base = res["基准a0"][0]
    rows = []
    for nm, (net, to) in res.items():
        w = pd.concat([net.rename("s"), mkt, rf, base.rename("b")], axis=1).loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "s"])
        s = w["s"]; active = s - w["b"].reindex(s.index)
        beta = float(np.cov(s, w["mkt"])[0, 1] / np.var(w["mkt"]))
        rows.append(dict(变体=nm, 月数=len(s), CAGR=cagr(s), CAGR差vs市场=cagr(s) - cagr(w["mkt"]),
                         超额夏普=sharpe_excess(s, w["rf"]),
                         夏普差vs市场=sharpe_excess(s, w["rf"]) - sharpe_excess(w["mkt"], w["rf"]),
                         主动年化=float(active.mean() * 12),
                         主动IR=float(active.mean() / active.std() * np.sqrt(12)) if active.std() > 0 else np.nan,
                         跟踪误差=float(active.std() * np.sqrt(12)), 市场β=beta, MDD=mdd(s), 月均换手=float(to.mean())))
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "path_b_stats.csv", index=False)
    print(stats.round(4).to_string(index=False), flush=True)
    pd.DataFrame({nm: v[0] for nm, v in res.items()}).to_csv(HERE / "path_b_monthly.csv")
    return stats


if __name__ == "__main__":
    run(build())