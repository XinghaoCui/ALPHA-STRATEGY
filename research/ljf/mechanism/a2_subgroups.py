"""拆解 2：在哪类股票上赚钱。

每月先在选股池内按特征分三组，在每组内用同一信号、同一规则做十分位多空（直接调用同学的
buyhold_core_monthly / ls_names2，只把组外股票的信号置为 NaN）。毛收益、未对冲、未缩放。
特征（全部只用 t 及以前数据）：
  规模      mvel1（前一日市值）
  换手率    过去 252 个交易日 CRSP turnover 的均值（≥120 个有效日）
  总波动率  过去 252 个交易日 tot_ret 的标准差（≥120 个有效日）
  上市年限  t 与 securitybegdt（CRSP 证券首个数据日，来自新 CRSP 文件、只读 2000 年后的行）之间的月数
  价格      原始收盘价 |prc|
另外：OpenAssetPricing DelBreadth 旁证。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.compute as pc

from common import OUT, FULL_CRSP, OAP, load_d, load_panel, ff6, basic, qtile_masks, ff_monthly, nw_reg, FACTORS
from execution_capacity import ls_names2
from rerun_fix2_shortside import buyhold_core_monthly


def rolling_at_rebal(d, panel: pd.DataFrame, fn: str, win=252, min_obs=120):
    v = panel.values.astype(float)
    out = pd.DataFrame(np.nan, index=d.rebal, columns=panel.columns)
    for j, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        if i < win - 1:
            continue
        blk = v[i - win + 1:i + 1]
        cnt = np.isfinite(blk).sum(0)
        with np.errstate(invalid="ignore"):
            x = np.nanmean(blk, 0) if fn == "mean" else np.nanstd(blk, 0, ddof=1)
        x[cnt < min_obs] = np.nan
        out.iloc[j] = x
    return out


def age_months(d):
    t = ds.dataset(FULL_CRSP).to_table(columns=["permno", "securitybegdt"],
                                       filter=pc.field("date") >= pd.Timestamp("2000-01-01").to_pydatetime()).to_pandas()
    beg = t.groupby("permno")["securitybegdt"].min()
    beg = beg.reindex(d.close.columns)
    match = float(beg.notna().mean())
    days = (d.rebal.values[:, None] - beg.values.astype("datetime64[ns]")[None, :]) / np.timedelta64(1, "D")
    age = pd.DataFrame(days / 30.4375, index=d.rebal, columns=d.close.columns)
    age = age.where(age >= 0)
    return age, match


def stats_row(y):
    b = basic(y); f = ff6(y, 4)
    return {"N月": b["N月"], "年化均值%": b["年化均值%"], "夏普": b["夏普"], "t(均值)": b["t(均值)"],
            "alpha年化%": f["alpha年化%"], "t(alpha)": f["t(alpha)"], "b_umd": f["b_umd"], "b_mktrf": f["b_mktrf"]}


def main():
    d = load_d()
    comp = load_panel("compB2"); sigS = load_panel("sigS")
    fwd_open = load_panel("fwd_open"); fwd40 = load_panel("fwd40")
    prc = load_panel("prc").reindex(index=d.rebal).abs()
    to = load_panel("turnover")
    chars = {
        "规模": d.mcap.reindex(d.rebal),
        "换手率": rolling_at_rebal(d, to, "mean"),
        "总波动率": rolling_at_rebal(d, d.ret, "std"),
        "价格": prc,
    }
    del to
    age, match = age_months(d)
    chars["上市年限"] = age
    print(f"securitybegdt 匹配率（按 permno）{match:.4f}", flush=True)

    base_core = d.univ & comp.notna()
    mc = d.mcap.reindex(d.rebal)
    base_sc = sigS.notna() & mc.notna() & (mc > 0)
    rows, series, desc = [], {}, []
    jobs = [("core", c) for c in chars] + [("smallcap", "规模"), ("smallcap", "换手率")]
    for strat, cname in jobs:
        base = base_core if strat == "core" else base_sc
        masks = qtile_masks(chars[cname], base, 3)
        grp = {}
        for g, m in enumerate(masks):
            cov = (m.sum(axis=1) / base.sum(axis=1).replace(0, np.nan)).mean()
            if strat == "core":
                y, _ = buyhold_core_monthly(d, comp.where(m))
            else:
                y = ls_names2(d, sigS.where(m), stock_monthly=fwd_open, pit_selection=True, fallback_monthly=fwd40)[0]
            grp[g] = y
            series[f"{strat}|{cname}|G{g + 1}"] = y
            cv = chars[cname].where(m)
            desc.append({"组合": strat, "特征": cname, "组": f"G{g + 1}", "平均每月股票数": float(m.sum(axis=1)[m.sum(axis=1) > 0].mean()),
                         "覆盖池子比例": float(cov), "特征截面中位数(时间均值)": float(cv.median(axis=1).mean())})
        grp["diff"] = (grp[2] - grp[0]).dropna()
        series[f"{strat}|{cname}|G3-G1"] = grp["diff"]
        for per, lo in [("全样本", None), ("2010+", "2010-01-01")]:
            for g, lab in [(0, "G1(低)"), (1, "G2"), (2, "G3(高)"), ("diff", "G3−G1")]:
                y = grp[g].dropna()
                if lo:
                    y = y.loc[lo:]
                r = {"组合": strat, "特征": cname, "窗口": per, "组": lab}
                r.update(stats_row(y)); rows.append(r)
        print(strat, cname, "完成", flush=True)
    T = pd.DataFrame(rows); T.to_csv(OUT / "a2_subgroups_table.csv", index=False)
    pd.DataFrame(desc).to_csv(OUT / "a2_subgroups_desc.csv", index=False)
    pd.DataFrame(series).to_csv(OUT / "a2_subgroups_monthly.csv")
    pd.set_option("display.width", 250)
    print(T.round(2).to_string(index=False))
    print(pd.DataFrame(desc).round(2).to_string(index=False))

    # ---------------- DelBreadth 旁证 ----------------
    o = pd.read_parquet(OAP, columns=["date", "DelBreadth", "Mom12m"])
    o["date"] = pd.to_datetime(o["date"]); o = o.set_index("date") / 100.0
    o["ym"] = o.index.to_period("M")
    rb = pd.read_csv(OUT / "rebuild_monthly.csv", index_col=0, parse_dates=True)
    ret_month = (rb.index.to_period("M") + 1)
    al = o.set_index("ym").reindex(ret_month)
    al.index = rb.index
    # 对齐检查：OAP Mom12m 与 core 毛收益在 −1/0/+1 月错位下的相关
    chk = {}
    for s in (-1, 0, 1):
        chk[f"Mom12m 错位{s:+d}月"] = float(rb["core_gross_unhedged"].corr(al["Mom12m"].shift(s)))
    print("对齐检查（core 毛收益与 OAP Mom12m 相关）：", {k: round(v, 3) for k, v in chk.items()})
    db = al["DelBreadth"]
    out = []
    for nm in ["core_gross_unhedged", "core_net"]:
        for per, lo in [("全样本", None), ("2010+", "2010-01-01")]:
            y = rb[nm].dropna()
            if lo:
                y = y.loc[lo:]
            x = db.reindex(y.index)
            base = ff6(y, 4)
            withdb = ff6(y, 4, extra=x.rename("DelBreadth").to_frame())
            out.append({"序列": nm, "窗口": per, "N月": withdb["N月"], "与DelBreadth相关": float(y.corr(x)),
                        "FF6 alpha年化%": base["alpha年化%"], "t": base["t(alpha)"],
                        "FF6+DelBreadth alpha年化%": withdb["alpha年化%"], "t ": withdb["t(alpha)"],
                        "b_DelBreadth": withdb["b_DelBreadth"], "t(b_DelBreadth)": withdb["t_DelBreadth"],
                        "DelBreadth自身年化%": float(x.mean() * 1200), "DelBreadth的FF6 alpha年化%": ff6(x.dropna(), 4)["alpha年化%"],
                        "DelBreadth与UMD相关": float(x.corr(ff_monthly()["umd"].reindex(x.index)))})
    D = pd.DataFrame(out); D.to_csv(OUT / "a2_delbreadth.csv", index=False)
    pd.DataFrame([chk]).to_csv(OUT / "a2_delbreadth_alignment.csv", index=False)
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
