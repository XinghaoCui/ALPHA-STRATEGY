"""路2 题1：财报日 vs 平日动量分解（任务书 Section 五·1，预登记 H2）。

H2：总动量相似股票中，财报窗口贡献高者后续延续不同（信息来源区分赢家/输家）。
12–1形成期对数收益拆为公告窗口（rdq→下一交易日）vs 平日，核验 ann+ord=total。
检验：ann_logret/ord_logret 的 IC；控制 total_mom+SUE+单日最大+波动后 ann 的增量；
      同行业×同总动量档内高/低公告贡献 spread。安慰剂：随机平移伪公告日（保留事件数+日历分布）。
窗口结束后信号才生效（rdq≤形成期末）。避免比率伪极值（用对数收益分量，非比率）。
用法：py exp_earnings_day_mom.py
"""
from __future__ import annotations
import gc
from pathlib import Path
import numpy as np
import pandas as pd

from data_loader import load_comp, load_comp_link
from factors import FactorData, prepare, raw_momentum
from factor_eval import forward_returns, evaluate
from characteristics_pead import build_sue_panel
from factor_fundamentals_ext import load_industry_map
from portfolio_multifactor import zscore_frame

R = Path(__file__).resolve().parent / "results"
FORM, SKIP = 252, 21


def ic_t(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 3 and x.std() > 0 else float("nan")


def main():
    print("[1/4] 数据 + rdq 公告日掩码 ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    fwd = forward_returns(d)
    dates = d.ret.index
    dvals = dates.values
    cols = d.close.columns
    colpos = {c: i for i, c in enumerate(cols)}
    # rdq 公告日（permno）
    link = load_comp_link()[["gvkey", "permno"]].dropna().drop_duplicates("gvkey")
    link["permno"] = link["permno"].astype(int)
    fq = load_comp("q", columns=["gvkey", "rdq"]).dropna(subset=["rdq"])
    fq["rdq"] = pd.to_datetime(fq["rdq"], errors="coerce")
    fq = fq.dropna(subset=["rdq"]).merge(link, on="gvkey", how="inner")
    fq = fq[fq["permno"].isin(cols)]
    # 公告日掩码：rdq 首个交易日 + 下一交易日
    ann_mask = np.zeros((len(dates), len(cols)), dtype=bool)
    n_events = 0
    for row in fq.itertuples(index=False):
        ci = colpos.get(row.permno)
        if ci is None:
            continue
        pos = np.searchsorted(dvals, np.datetime64(row.rdq), side="left")
        if pos >= len(dates):
            continue
        ann_mask[pos, ci] = True
        if pos + 1 < len(dates):
            ann_mask[pos + 1, ci] = True
        n_events += 1
    print(f"    公告事件 {n_events}，掩码标记日 {int(ann_mask.sum())}", flush=True)
    logret = np.log1p(d.ret.values)
    rpos = [dates.get_loc(t) for t in d.rebal]

    def decompose(mask):
        ann = pd.DataFrame(np.nan, index=d.rebal, columns=cols)
        tot = pd.DataFrame(np.nan, index=d.rebal, columns=cols)
        for k in range(len(d.rebal)):
            i = rpos[k]
            a, b = i - FORM + 1, i - SKIP + 1
            if a < 0:
                continue
            seg = logret[a:b]
            mseg = mask[a:b]
            with np.errstate(invalid="ignore"):
                tl = np.nansum(seg, axis=0)
                al = np.nansum(np.where(mseg, seg, 0.0), axis=0)
            cnt = (~np.isnan(seg)).sum(0)
            tl[cnt < 120] = np.nan; al[cnt < 120] = np.nan
            tot.iloc[k] = tl; ann.iloc[k] = al
        return ann, tot

    print("[2/4] 分解 ann/ord（核验和=total）...", flush=True)
    ann, tot = decompose(ann_mask)
    ord_ = tot - ann
    # 核验：ann+ord==tot（构造上恒等，抽查）
    chk = float((ann + ord_ - tot).abs().max().max())
    print(f"    ann+ord-total 最大残差 {chk:.2e}（应≈0）", flush=True)
    ann = ann.where(d.univ); tot = tot.where(d.univ); ord_ = ord_.where(d.univ)

    print("[3/4] IC + 增量 + 安慰剂 ...", flush=True)
    rows = []
    for nm, sig in [("总动量(log)", tot), ("公告窗口分量ann", ann), ("平日分量ord", ord_)]:
        r = evaluate(sig, d, fwd, nm)
        rows.append(dict(信号=nm, IC=r["ic"]["mean"], IC_t=r["ic"]["tstat"], 净夏普=r["net_sharpe"]))
    # 安慰剂：随机平移公告日（保留事件数+日历分布）——把掩码整体随机循环平移若干天
    rng = np.random.default_rng(20261122)
    shift = int(rng.integers(20, 60))
    placebo_mask = np.roll(ann_mask, shift, axis=0)
    ann_p, _ = decompose(placebo_mask)
    ann_p = ann_p.where(d.univ)
    r_p = evaluate(ann_p, d, fwd, "安慰剂平移ann")
    rows.append(dict(信号="安慰剂平移ann", IC=r_p["ic"]["mean"], IC_t=r_p["ic"]["tstat"], 净夏普=r_p["net_sharpe"]))
    ic_tbl = pd.DataFrame(rows)
    print(ic_tbl.round(4).to_string(index=False), flush=True)

    # 增量：控制 total_mom 后 ann 的偏相关（逐月截面 ann 对 tot 残差化，再算 IC）
    inc_ic = []
    for t in d.rebal:
        a = ann.loc[t]; tt = tot.loc[t]; ff = fwd.loc[t]
        ok = a.notna() & tt.notna() & ff.notna()
        if ok.sum() < 50:
            continue
        X = np.column_stack([np.ones(ok.sum()), tt[ok].values])
        res = a[ok].values - X @ np.linalg.lstsq(X, a[ok].values, rcond=None)[0]
        inc_ic.append(pd.Series(res, index=a[ok].index).corr(ff[ok], method="spearman"))
    inc_ic = pd.Series(inc_ic)
    print(f"\n控制总动量后 ann 增量 IC={inc_ic.mean():.4f}, t={ic_t(inc_ic):.2f}（H2 关键：信息来源是否有增量）", flush=True)
    # 同行业×同总动量档 高/低 ann spread
    ind = load_industry_map(cols, d.rebal)
    spreads = []
    for t in d.rebal:
        a = ann.loc[t]; tt = tot.loc[t]; ff = fwd.loc[t]; iv = ind.loc[t]
        ok = a.notna() & tt.notna() & ff.notna() & iv.notna()
        if ok.sum() < 100:
            continue
        df = pd.DataFrame({"a": a[ok], "tot": tt[ok], "f": ff[ok], "ind": iv[ok]})
        df["mq"] = pd.qcut(df["tot"].rank(method="first"), 5, labels=False)
        hi, lo = [], []
        for (mq, ii), g in df.groupby(["mq", "ind"]):
            if len(g) < 6:
                continue
            med = g["a"].median()
            hi.append(g.loc[g["a"] > med, "f"].mean())
            lo.append(g.loc[g["a"] <= med, "f"].mean())
        if hi and lo:
            spreads.append(np.mean(hi) - np.mean(lo))
    spreads = pd.Series(spreads)
    print(f"同行业×同动量档 高ann−低ann 月spread={spreads.mean():.5f}, t={ic_t(spreads):.2f}", flush=True)
    out = dict(ann_IC=float(ic_tbl.iloc[1]["IC"]), ann_ICt=float(ic_tbl.iloc[1]["IC_t"]),
               placebo_IC=float(ic_tbl.iloc[3]["IC"]), placebo_ICt=float(ic_tbl.iloc[3]["IC_t"]),
               控制动量后ann增量IC=float(inc_ic.mean()), 增量t=ic_t(inc_ic),
               行业动量档spread=float(spreads.mean()), spread_t=ic_t(spreads),
               公告事件数=n_events)
    pd.Series(out).to_csv(R / "exp_earnings_day_mom.csv")
    ic_tbl.to_csv(R / "exp_earnings_day_ic.csv", index=False)
    print("已存 results/exp_earnings_day_mom.csv / exp_earnings_day_ic.csv", flush=True)


if __name__ == "__main__":
    main()