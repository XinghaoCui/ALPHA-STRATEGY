"""拆解 3：持有期的钱是白天还是晚上赚的。

隔夜 = adjopen_t / adjclose_{t−1} − 1；日内 = adjclose_t / adjopen_t − 1。adj 价格只做拆股调整、不含股息
（probe_adj_vs_ret.csv：除息日 ret 比 adjclose 收益高出股息），因此 core 的逐名拆分里另有"股息/退市"一桶。
开盘价缺失或 ≤0 的日子整天收益记入"无法拆分"，四桶相加逐月精确等于组合收益（逐名净值恒等式，见 portfolios.py）。
稳健性：把 open == close 的日子（疑似没有真实开盘成交、开盘价被填成收盘价）也视为缺失，再拆一次。
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from common import OUT, load_d, load_panel, nw_reg
from portfolios import daynight_core, daynight_smallcap

BUCKETS = ["overnight", "intraday", "resid_div", "unsplit", "total"]
ZH = {"overnight": "隔夜", "intraday": "日内", "resid_div": "股息/退市", "unsplit": "无法拆分", "total": "合计"}


def summarize(df, name, ref):
    piv = {b: df.pivot(index="t", columns="leg", values=b) for b in BUCKETS + ["share_valid_days"]}
    M = pd.DataFrame({f"{b}_{leg}": piv[b][leg] for b in BUCKETS for leg in ["long", "short"]})
    for b in BUCKETS:
        M[f"{b}_ls"] = M[f"{b}_long"] - M[f"{b}_short"]
    M["share_valid_long"] = piv["share_valid_days"]["long"]; M["share_valid_short"] = piv["share_valid_days"]["short"]
    err = float((M["total_ls"] - ref.reindex(M.index)).abs().max())
    err2 = float((M[[f"{b}_ls" for b in BUCKETS[:-1]]].sum(axis=1) - M["total_ls"]).abs().max())
    print(f"{name}: 合计 vs 已核对多空 最大误差 {err:.2e}；四桶之和 vs 合计 最大误差 {err2:.2e}", flush=True)
    rows = []
    for per, lo in [("全样本", None), ("2010+", "2010-01-01")]:
        X = M if lo is None else M.loc[lo:]
        for leg in ["ls", "long", "short"]:
            for b in BUCKETS:
                y = X[f"{b}_{leg}"].dropna()
                res = nw_reg(y, None, 4)
                rows.append({"组合": name, "窗口": per, "端": {"ls": "多空", "long": "做多端", "short": "做空端"}[leg],
                             "部分": ZH[b], "N月": len(y), "年化均值%": y.mean() * 1200, "NW t": res.tvalues.iloc[0]})
    return M, pd.DataFrame(rows), err


def main():
    d = load_d()
    op = load_panel("op")
    opv = op.values.astype(float); opv[~(opv > 0)] = np.nan
    clv = d.close.values.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        on = np.full_like(opv, np.nan); on[1:] = opv[1:] / clv[:-1] - 1.0
        intr = clv / opv - 1.0
    stale = np.isclose(opv, clv, rtol=0, atol=1e-6) & np.isfinite(opv)
    opv2 = np.where(stale, np.nan, opv)
    with np.errstate(divide="ignore", invalid="ignore"):
        on2 = np.full_like(opv2, np.nan); on2[1:] = opv2[1:] / clv[:-1] - 1.0
        intr2 = clv / opv2 - 1.0
    rb = pd.read_csv(OUT / "rebuild_monthly.csv", index_col=0, parse_dates=True)
    comp = load_panel("compB2"); sigS = load_panel("sigS")
    fwd_open = load_panel("fwd_open"); fwd40 = load_panel("fwd40")

    out_tabs, out_m = [], {}
    for tag, o_, i_, ops in [("主口径", on, intr, None), ("剔除open==close", on2, intr2, opv2)]:
        dc = daynight_core(d, comp, o_, i_)
        Mc, Tc, _ = summarize(dc, "core", rb["core_gross_unhedged"])
        ds_ = daynight_smallcap(d, sigS, fwd_open, fwd40, np.where(np.isfinite(opv), opv, np.nan), clv, ops)
        Ms, Ts, _ = summarize(ds_, "smallcap", rb["smallcap_gross"])
        Tc["口径"] = tag; Ts["口径"] = tag
        out_tabs += [Tc, Ts]
        out_m[f"core_{tag}"] = Mc; out_m[f"smallcap_{tag}"] = Ms
    T = pd.concat(out_tabs)
    T.to_csv(OUT / "a3_daynight_table.csv", index=False)
    for k, M in out_m.items():
        M.to_csv(OUT / f"a3_daynight_monthly_{k}.csv")
    # 持仓里开盘价可拆的比例（按年）
    yr = []
    for k, M in out_m.items():
        g = M[["share_valid_long", "share_valid_short"]].groupby(M.index.year).mean()
        g.columns = [f"{k}|做多端", f"{k}|做空端"]; yr.append(g)
    Y = pd.concat(yr, axis=1); Y.index.name = "建仓年"
    Y.to_csv(OUT / "a3_valid_open_share_by_year.csv")
    # 全面板 open==close 比例（3000 池内股票-日）
    univ_daily = d.univ.reindex(d.close.index, method="ffill").shift(1).fillna(False).values.astype(bool)
    s_rate = pd.Series([stale[i][univ_daily[i]].mean() if univ_daily[i].any() else np.nan for i in range(len(stale))],
                       index=d.close.index)
    m_rate = pd.Series([(~np.isfinite(opv[i][univ_daily[i]])).mean() if univ_daily[i].any() else np.nan for i in range(len(opv))],
                       index=d.close.index)
    pd.DataFrame({"3000池 open==close 比例": s_rate.groupby(s_rate.index.year).mean(),
                  "3000池 开盘价缺失比例": m_rate.groupby(m_rate.index.year).mean()}).to_csv(OUT / "a3_open_quality_univ_by_year.csv")
    pd.set_option("display.width", 250)
    print(T.round(2).to_string(index=False))
    print(Y.round(3).to_string())


if __name__ == "__main__":
    main()
