"""拆解 5：什么时候赚钱。状态全部用 t 时点（建仓月末）已知的信息。

  市场波动  过去 21 个交易日市场日收益（FF mkt，1958 起）的标准差；高 = 高于 1958 年以来、严格早于 t 的所有月末值的中位数
  过去24月  t−24 月末到 t 的市场总收益累计；跌 = <0
  截面离散度 当月（t−1 月末到 t）池内股票月收益的截面标准差（1%/99% 截尾）；高 = 高于严格早于 t 的扩展中位数，
            只有 2000 年以后的数据，前 24 个月作预热，不分组
散户情绪：没有数据，不做。
每组报月均收益与 NW t（只回归常数），组间差用 y = a + b·D 的 NW t（滞后 4）。
另外报告小盘隔夜反转的最大回撤区间及当时状态，以及与"持有月内的市场波动"（同期、事后量，不能用于交易）的关系。
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from common import OUT, FF_DAILY_FULL, load_d, nw_reg


def market_states(rebal):
    ff = pd.read_parquet(FF_DAILY_FULL).set_index("date").sort_index()
    m = ff["mkt"] if ff["mkt"].notna().all() else ff["mktrf"] + ff["rf"]
    vol21 = m.rolling(21).std() * np.sqrt(252)
    lvl = (1 + m).cumprod()
    me = m.groupby(m.index.to_period("M")).apply(lambda s: s.index.max())
    me = pd.DatetimeIndex(me.values)
    v = vol21.reindex(me)
    med = v.expanding().median().shift(1)        # 严格早于 t
    lv = lvl.reindex(me)
    r24 = lv / lv.shift(24) - 1
    st = pd.DataFrame({"mkt_vol21": v, "mkt_vol21_med_prior": med, "mkt_r24": r24}, index=me)
    st.index = st.index.to_period("M")
    out = st.reindex(rebal.to_period("M")); out.index = rebal
    # 持有月同期市场波动（事后量）
    fwd_vol = []
    for a, b in zip(rebal[:-1], rebal[1:]):
        fwd_vol.append(m.loc[(m.index > a) & (m.index <= b)].std() * np.sqrt(252))
    out["mkt_vol_holding(同期)"] = pd.Series(fwd_vol + [np.nan], index=rebal)
    out["mkt_ret_holding(同期)"] = pd.Series([(1 + m.loc[(m.index > a) & (m.index <= b)]).prod() - 1
                                             for a, b in zip(rebal[:-1], rebal[1:])] + [np.nan], index=rebal)
    return out


def dispersion(d):
    rv = d.ret.values
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    out = {}
    for k in range(1, len(d.rebal)):
        a, b = rpos[k - 1] + 1, rpos[k] + 1
        win = rv[a:b]
        mr = np.nanprod(1 + win, 0) - 1
        mr[np.isnan(win).all(0)] = np.nan
        x = mr[d.univ.iloc[k].values]
        x = x[np.isfinite(x)]
        lo, hi = np.percentile(x, [1, 99])
        out[d.rebal[k]] = np.std(np.clip(x, lo, hi), ddof=1)
    s = pd.Series(out)
    med = s.expanding(min_periods=24).median().shift(1)
    return s, med


def group_stats(y, D, name, sname, lab1, lab0):
    df = pd.concat([y.rename("y"), D.rename("D")], axis=1).dropna()
    rows = []
    for val, lab in [(1, lab1), (0, lab0)]:
        z = df.loc[df["D"] == val, "y"]
        rows.append({"序列": name, "状态": sname, "组": lab, "月数": len(z), "月均%": z.mean() * 100,
                     "NW t": nw_reg(z, None, 4).tvalues.iloc[0] if len(z) > 5 else np.nan})
    res = nw_reg(df["y"], df[["D"]], 4)
    rows.append({"序列": name, "状态": sname, "组": f"{lab1}−{lab0}", "月数": len(df), "月均%": res.params["D"] * 100,
                 "NW t": res.tvalues["D"]})
    return rows


def main():
    d = load_d()
    rb = pd.read_csv(OUT / "rebuild_monthly.csv", index_col=0, parse_dates=True)
    st = market_states(d.rebal)
    disp, dmed = dispersion(d)
    st["xs_disp"] = disp; st["xs_disp_med_prior"] = dmed
    st["D_高波动"] = (st["mkt_vol21"] > st["mkt_vol21_med_prior"]).astype(float).where(st["mkt_vol21_med_prior"].notna())
    st["D_过去24月下跌"] = (st["mkt_r24"] < 0).astype(float).where(st["mkt_r24"].notna())
    st["D_高离散度"] = (st["xs_disp"] > st["xs_disp_med_prior"]).astype(float).where(st["xs_disp_med_prior"].notna())
    st.to_csv(OUT / "a5_states_monthly.csv")
    series = {"core 毛（未对冲）": rb["core_gross_unhedged"], "core 净（对冲+缩放）": rb["core_net"],
              "小盘隔夜反转 毛": rb["smallcap_gross"], "小盘隔夜反转 净": rb["smallcap_net"]}
    rows = []
    for per, lo in [("全样本", None), ("2010+", "2010-01-01")]:
        for nm, y in series.items():
            y = y.dropna()
            if lo:
                y = y.loc[lo:]
            for D, sname, l1, l0 in [("D_高波动", "上月市场波动", "高", "低"), ("D_过去24月下跌", "过去24月市场", "跌", "涨"),
                                     ("D_高离散度", "截面离散度", "高", "低")]:
                for r in group_stats(y, st[D], nm, sname, l1, l0):
                    r["窗口"] = per; rows.append(r)
    T = pd.DataFrame(rows)[["窗口", "序列", "状态", "组", "月数", "月均%", "NW t"]]
    T.to_csv(OUT / "a5_regimes_table.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(2).to_string(index=False))

    # 小盘隔夜反转：与同期市场波动（事后）的关系；连续状态变量回归
    cont = []
    for nm in ["小盘隔夜反转 毛", "小盘隔夜反转 净", "core 毛（未对冲）"]:
        y = series[nm].dropna()
        for xn in ["mkt_vol21", "mkt_vol_holding(同期)", "xs_disp"]:
            x = st[xn].rename("x")
            res = nw_reg(y, x.to_frame(), 4)
            cont.append({"序列": nm, "解释变量": xn, "N": int(res.nobs), "斜率": res.params["x"], "NW t": res.tvalues["x"],
                         "解释变量标准差": float(x.reindex(y.index).std()),
                         "1倍标准差对应月收益变化%": res.params["x"] * float(x.reindex(y.index).std()) * 100})
    C = pd.DataFrame(cont); C.to_csv(OUT / "a5_continuous.csv", index=False)
    print(C.round(4).to_string(index=False))

    # 最大回撤
    dd_rows = []
    for nm in ["小盘隔夜反转 净", "小盘隔夜反转 毛", "core 净（对冲+缩放）", "core 毛（未对冲）"]:
        y = series[nm].dropna()
        curve = (1 + y).cumprod(); peak = curve.cummax(); dd = curve / peak - 1
        trough = dd.idxmin(); pk = curve.loc[:trough].idxmax()
        rec = curve.loc[trough:][curve.loc[trough:] >= peak.loc[trough]]
        dd_rows.append({"序列": nm, "最大回撤%": dd.min() * 100, "峰值(建仓月,含该月收益)": pk.strftime("%Y-%m"),
                        "谷底(建仓月,含该月收益)": trough.strftime("%Y-%m"),
                        "回撤月数": int(((y.index > pk) & (y.index <= trough)).sum()),
                        "恢复到前高": rec.index[0].strftime("%Y-%m") if len(rec) else "未恢复"})
    DD = pd.DataFrame(dd_rows); DD.to_csv(OUT / "a5_maxdd.csv", index=False)
    print(DD.to_string(index=False))
    y = series["小盘隔夜反转 净"].dropna()
    r = DD.iloc[0]
    pk = pd.Timestamp(r["峰值(建仓月,含该月收益)"] + "-01") + pd.offsets.MonthEnd(0)
    tr = pd.Timestamp(r["谷底(建仓月,含该月收益)"] + "-01") + pd.offsets.MonthEnd(0)
    win = y[(y.index.to_period("M") > pk.to_period("M")) & (y.index.to_period("M") <= tr.to_period("M"))]
    W = pd.DataFrame({"小盘净": win, "小盘毛": series["小盘隔夜反转 毛"].reindex(win.index)})
    W.index = W.index.to_period("M")
    S2 = st.copy(); S2.index = S2.index.to_period("M")
    W = W.join(S2[["mkt_vol21", "mkt_vol21_med_prior", "D_高波动", "mkt_r24", "D_过去24月下跌", "xs_disp", "D_高离散度",
                   "mkt_ret_holding(同期)", "mkt_vol_holding(同期)"]])
    W.index.name = "建仓月t(收益为t→t+1)"
    W.to_csv(OUT / "a5_smallcap_drawdown_months.csv")
    print(W.round(4).to_string())
    full = st[["D_高波动", "D_过去24月下跌", "D_高离散度"]].reindex(y.index).mean()
    print("全样本各状态占比：", full.round(3).to_dict(), " 回撤期占比：", W[["D_高波动", "D_过去24月下跌", "D_高离散度"]].mean().round(3).to_dict())


if __name__ == "__main__":
    main()
