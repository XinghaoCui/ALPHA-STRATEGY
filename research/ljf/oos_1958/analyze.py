"""读 build_series.py 的输出，按 PROTOCOL.md 的口径出表和图。

用法：python analyze.py            （需要 out/series_full.csv、out/series_legacy.csv）
输出：tables/*.csv、cumret_1963_2025.png、终端打印的汇总表
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
TAB = HERE / "tables"
sys.path.insert(0, str(HERE.parent))           # analysis/ff6_alpha.py
from ff6_alpha import forward_monthly_factors, regress, FACTORS  # noqa: E402

FF5 = Path("/path/to/quant_lab/class/data_views/full/Compustat/raw/ff_fivefactors.parquet")
FFD = Path("/path/to/quant_lab/class/data_views/full/ff_factors_daily.parquet")
CORE = Path("/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv")

SEGS = [("1963–1979", 1963, 1979), ("1980–1999", 1980, 1999), ("1963–1999", 1963, 1999),
        ("2000–2009", 2000, 2009), ("2010–2025", 2010, 2025),
        ("2000–2025", 2000, 2025)]   # 合计行：判断标准（PROTOCOL §5）需要
EPISODES = [("1974-75 熊市后反弹", "1974-10", "1975-02"),
            ("1982 大反弹", "1982-08", "1983-01"),
            ("1987 股灾", "1987-10", "1987-11"),
            ("1999-2000 泡沫顶部与破裂", "1999-11", "2000-05"),
            ("2001-01 反弹", "2001-01", "2001-01"),
            ("2009 危机后反弹", "2009-03", "2009-05")]
C10 = 0.0010


def hold_index(idx) -> pd.PeriodIndex:
    """建仓日 t → 持有月（t 的下一个日历月）。"""
    return pd.DatetimeIndex(idx).to_period("M") + 1


def nw_t(y: pd.Series, lags=4) -> float:
    y = y.dropna()
    r = sm.OLS(y.values, np.ones(len(y))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(r.tvalues[0])


def stats(r: pd.Series, to: pd.Series | None = None, lev: pd.Series | None = None) -> dict:
    r = r.dropna()
    ann = r.mean() * 12; vol = r.std() * np.sqrt(12)
    curve = (1 + r).cumprod()
    mdd = (curve / curve.cummax() - 1).min()
    out = {"月数": len(r), "年化收益%": ann * 100, "年化波动%": vol * 100, "夏普": ann / vol,
           "均值t(NW4)": nw_t(r), "最大回撤%": mdd * 100, "最差月%": r.min() * 100,
           "最差月份": str(r.idxmin())}
    if to is not None:
        t = to.reindex(r.index)
        out["平均换手"] = t.mean()
        if lev is not None:
            out["平均杠杆"] = lev.reindex(r.index).mean()
            out["年化成本%"] = (2 * C10 * t * lev.reindex(r.index)).mean() * 1200
    return out


def seg(s: pd.Series, y0, y1) -> pd.Series:
    return s[(s.index.year >= y0) & (s.index.year <= y1)]


def main():
    TAB.mkdir(exist_ok=True)
    full = pd.read_csv(OUT / "series_full.csv", index_col=0, parse_dates=True)
    leg = pd.read_csv(OUT / "series_legacy.csv", index_col=0, parse_dates=True)
    core = pd.read_csv(CORE, index_col=0, parse_dates=True)
    wts = pd.read_csv(OUT / "weights_full.csv", index_col=0, parse_dates=True)
    univ = pd.read_csv(OUT / "univ_full.csv", index_col=0, parse_dates=True)

    # ---------- 0. 接线校验：legacy 三信号 vs 同学 core_net ----------
    chk = []
    pairs = [("core_net", "three_net"), ("core_gross_unhedged", "three_gross_unhedged"),
             ("core_beta", "three_beta"), ("core_lev", "three_lev"), ("core_turnover", "three_turnover"),
             ("mkt_fwd", "mkt_fwd")]
    for c_ref, c_me in pairs:
        x = core[c_ref].dropna(); y = leg[c_me].reindex(x.index)
        chk.append({"同学列": c_ref, "本脚本列": c_me, "共同月数": int(y.notna().sum()),
                    "最大绝对差": float((x - y).abs().max())})
    chk = pd.DataFrame(chk)
    chk.to_csv(TAB / "check_reproduce_core_net.csv", index=False)
    print("=== 校验 1：legacy 数据上三信号复现同学 core_net ===")
    print(chk.to_string(index=False))

    # 校验 2：两信号在 legacy 数据与全样本数据上 2004 年以后是否一致（预热结束后应相同）
    c2 = []
    for c in ["two_net", "two_gross_unhedged", "two_lev", "two_beta", "mom_net"]:
        x = full[c].loc["2004-01-01":]; y = leg[c].reindex(x.index)
        diff = (x - y).abs()
        first_eq = diff[diff < 1e-9].index.min()
        c2.append({"列": c, "2004起最大绝对差": float(diff.max()),
                   "2008起最大绝对差": float(diff.loc["2008-01-01":].max()),
                   "首个差<1e-9 的建仓月": str(first_eq.date()) if pd.notna(first_eq) else ""})
    c2 = pd.DataFrame(c2)
    c2.to_csv(TAB / "check_full_vs_legacy.csv", index=False)
    print("\n=== 校验 2：两信号组合，全样本数据 vs 同学原数据（2004 起）===")
    print(c2.to_string(index=False))

    # ---------- 1. 序列，换成持有月 ----------
    def H(s):
        s = s.copy(); s.index = hold_index(s.index); return s

    V = {
        "(a) 两信号·对冲+缩放+成本": dict(r=H(full["two_net"]), to=H(full["two_turnover"]), lev=H(full["two_lev"])),
        "(b) 仅12-1动量·同样处理": dict(r=H(full["mom_net"]), to=H(full["mom_turnover"]), lev=H(full["mom_lev"])),
        "(c) 两信号·毛多空(不对冲不缩放)": dict(r=H(full["two_gross_unhedged"]), to=H(full["two_turnover"]), lev=None),
        "(a') 两信号·对冲+缩放·未扣成本": dict(r=H(full["two_hedged_scaled_gross"]), to=H(full["two_turnover"]), lev=H(full["two_lev"])),
    }
    ref = {
        "(d1) 两信号·同学原数据(2000起)": dict(r=H(leg["two_net"]), to=H(leg["two_turnover"]), lev=H(leg["two_lev"])),
        "(d2) 同学 core_net(三信号)": dict(r=H(core["core_net"]), to=H(core["core_turnover"]), lev=H(core["core_lev"])),
    }
    first = V["(a) 两信号·对冲+缩放+成本"]["r"].dropna().index.min()
    print(f"\n(a) 首个有效持有月：{first}；(c) 首个：{V['(c) 两信号·毛多空(不对冲不缩放)']['r'].dropna().index.min()}")
    assert first < pd.Period("1963-01", "M"), "预热未在 1963 年前结束"

    # ---------- 2. FF 因子（按 CRSP 建仓日对齐）----------
    ffd = pd.read_parquet(FFD, columns=["date"])["date"]
    rebal = pd.DatetimeIndex(ffd.groupby(ffd.dt.to_period("M")).max().values)
    assert set(full.index) <= set(rebal), "策略建仓日与交易日历月末不一致"
    F = forward_monthly_factors(FF5, rebal)
    F.index = hold_index(F.index)
    F = F[F.index >= pd.Period("1963-07", "M")]
    print(f"FF5+UMD 前向月因子：{F.index.min()}..{F.index.max()}，{len(F)} 月")

    # ---------- 3. 分时段表 ----------
    rows = []
    for vname, v in {**V, **ref}.items():
        for lab, y0, y1 in SEGS:
            r = seg(v["r"].dropna(), y0, y1)
            if len(r) < 12:
                continue
            row = {"版本": vname, "时段": lab, **stats(r, v["to"], v["lev"])}
            y = r[r.index >= pd.Period("1963-07", "M")]
            if len(y) >= 24:
                X = F.reindex(y.index)
                assert X.notna().all().all() and len(X) == len(y), (vname, lab)
                y_ = y.copy(); y_.index = y_.index.to_timestamp(); X.index = X.index.to_timestamp()
                f6 = regress(y_, X[FACTORS], 4)
                f5 = regress(y_, X[[f for f in FACTORS if f != "umd"]], 4)
                assert f6["N月"] == len(y)
                row.update({"FF6_N": f6["N月"], "FF6_alpha年化%": f6["alpha年化%"], "FF6_t": f6["t(alpha)"],
                            "b_UMD": f6["b_umd"], "t_UMD": f6["t_umd"], "b_Mkt": f6["b_mktrf"],
                            "FF6_R2": f6["R2"], "FF5_alpha年化%": f5["alpha年化%"], "FF5_t": f5["t(alpha)"]})
            rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(TAB / "segment_stats.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    show = ["版本", "时段", "月数", "年化收益%", "年化波动%", "夏普", "均值t(NW4)", "最大回撤%", "最差月%",
            "最差月份", "平均换手", "FF6_alpha年化%", "FF6_t", "b_UMD", "t_UMD", "FF5_alpha年化%"]
    print("\n=== 分时段（持有月）===")
    print(T[show].round(3).to_string(index=False))

    # 同期 UMD 因子本身（参照）
    umd = F["umd"]
    urows = []
    for lab, y0, y1 in SEGS:
        u = seg(umd, y0, y1)
        if len(u) > 12:
            urows.append({"时段": lab, "月数": len(u), "UMD年化%": u.mean() * 1200,
                          "UMD夏普": u.mean() / u.std() * np.sqrt(12), "UMD最差月%": u.min() * 100})
    U = pd.DataFrame(urows); U.to_csv(TAB / "umd_reference.csv", index=False)
    print("\n=== 参照：FF 的 UMD 因子（1963-07 起）===")
    print(U.round(3).to_string(index=False))

    # ---------- 4. 崩溃月份 ----------
    A = pd.DataFrame({k: v["r"] for k, v in V.items()})
    A["(d2) core_net"] = ref["(d2) 同学 core_net(三信号)"]["r"]
    A["UMD"] = umd; A["市场超额"] = F["mktrf"]
    A["(a) 杠杆"] = V["(a) 两信号·对冲+缩放+成本"]["lev"]
    crow = []
    for nm, p0, p1 in EPISODES:
        blk = A.loc[pd.Period(p0, "M"):pd.Period(p1, "M")]
        for p, r in blk.iterrows():
            crow.append({"事件": nm, "持有月": str(p), **(r * 100).round(2).to_dict(), "(a) 杠杆": round(r["(a) 杠杆"], 3)})
        cum = (1 + blk.drop(columns=["(a) 杠杆"])).prod(min_count=1) - 1
        crow.append({"事件": nm, "持有月": "区间累计", **(cum * 100).round(2).to_dict()})
    Cr = pd.DataFrame(crow); Cr.to_csv(TAB / "crash_episodes.csv", index=False)
    print("\n=== 崩溃月份（%，杠杆为倍数）===")
    print(Cr.to_string(index=False))

    cname = "(c) 两信号·毛多空(不对冲不缩放)"
    worst = A[cname].loc[pd.Period("1963-01", "M"):].nsmallest(10).index
    W = (A.loc[worst].drop(columns=["(a) 杠杆"]) * 100).round(2)
    W["(a) 杠杆"] = A.loc[worst, "(a) 杠杆"].round(3)
    W.index = W.index.astype(str); W.index.name = "持有月"
    W.to_csv(TAB / "worst10_months_c.csv")
    print("\n=== (c) 在 1963–2025 最差的 10 个月（%）===")
    print(W.to_string())

    # ---------- 5. 权重与股票池 ----------
    w = wts[["w2_m", "w2_h"]].copy(); w.index = hold_index(w.index)
    wr = []
    for lab, y0, y1 in SEGS:
        x = seg(w, y0, y1)
        mx = x.max(axis=1)
        wr.append({"时段": lab, "动量权重均值": x["w2_m"].mean(), "新高权重均值": x["w2_h"].mean(),
                   "单信号权重最大值": mx.max(), "权重>0.6 的月份占比": (mx > 0.6 + 1e-12).mean()})
    WR = pd.DataFrame(wr); WR.to_csv(TAB / "weights_by_segment.csv", index=False)
    print("\n=== 逆波动权重（帽 0.6，原函数）===")
    print(WR.round(3).to_string(index=False))

    u = univ.copy(); u["year"] = u.index.year
    UY = u.groupby("year").mean().round(0)
    UY["每侧股票数(约)"] = (UY["sortable_two"] / 10).round(0)
    UY.to_csv(TAB / "universe_by_year.csv")
    print("\n=== 股票池规模（年内月均）===")
    print(UY.loc[[1958, 1960, 1963, 1968, 1972, 1973, 1978, 1983, 1985, 1990, 1995, 1999, 2000, 2010, 2025]].to_string())

    # ---------- 6. 探索性补充（不在 PROTOCOL 中事先指定，只作解释）----------
    explore(V, ref, wts)

    # ---------- 7. 图 ----------
    plot(V, ref)


def explore(V, ref, wts):
    rows = []
    # 两个单信号的原始十分位多空（build_ls，日度再平衡、不对冲不缩放），各自表现与相关
    ls = wts[["ls_m", "ls_h"]].copy(); ls.index = hold_index(ls.index)
    for lab, y0, y1 in SEGS:
        x = seg(ls.dropna(), y0, y1)
        rows.append({"时段": lab, "动量多空夏普": x["ls_m"].mean() / x["ls_m"].std() * np.sqrt(12),
                     "新高多空夏普": x["ls_h"].mean() / x["ls_h"].std() * np.sqrt(12),
                     "两者相关": x["ls_m"].corr(x["ls_h"]),
                     "新高多空 1 月均值%": x["ls_h"][x.index.month == 1].mean() * 100,
                     "新高多空 非1月均值%": x["ls_h"][x.index.month != 1].mean() * 100,
                     "动量多空 1 月均值%": x["ls_m"][x.index.month == 1].mean() * 100,
                     "动量多空 非1月均值%": x["ls_m"][x.index.month != 1].mean() * 100})
    E = pd.DataFrame(rows); E.to_csv(TAB / "explore_single_signals.csv", index=False)
    print("\n=== 探索：两个单信号的原始十分位多空（不对冲不缩放不扣成本）===")
    print(E.round(3).to_string(index=False))
    # (a) 与 (b) 去掉 1 月后的夏普
    rows = []
    for vn in ["(a) 两信号·对冲+缩放+成本", "(b) 仅12-1动量·同样处理"]:
        r = V[vn]["r"].dropna()
        for lab, y0, y1 in SEGS:
            x = seg(r, y0, y1); xn = x[x.index.month != 1]
            rows.append({"版本": vn, "时段": lab, "夏普": x.mean() / x.std() * np.sqrt(12),
                         "去掉1月的夏普": xn.mean() / xn.std() * np.sqrt(12), "1月均值%": x[x.index.month == 1].mean() * 100})
    J = pd.DataFrame(rows); J.to_csv(TAB / "explore_january.csv", index=False)
    print("\n=== 探索：1 月效应 ===")
    print(J.round(3).to_string(index=False))
    a = V["(a) 两信号·对冲+缩放+成本"]["r"]; c = ref["(d2) 同学 core_net(三信号)"]["r"].dropna()
    print(f"\n(a) 与同学 core_net 在 {c.index.min()}..{c.index.max()} 的月度相关：{a.reindex(c.index).corr(c):.3f}")


def plot(V, ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ["/path/to/home/.local/share/fonts/windows/msyh.ttc", "/usr/share/fonts/wenquanyi/wqy-zenhei/wqy-zenhei.ttc"]:
        if Path(f).exists():
            font_manager.fontManager.addfont(f)
            plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=f).get_name(), "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    ink, ink2, muted, grid = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
    series = [("(a) 两信号，对冲+缩放+扣成本（主结果）", V["(a) 两信号·对冲+缩放+成本"]["r"], "#2a78d6", "-"),
              ("(b) 仅 12-1 动量，同样处理", V["(b) 仅12-1动量·同样处理"]["r"], "#eb6834", "-"),
              ("(c) 两信号毛多空，不对冲不缩放不扣成本", V["(c) 两信号·毛多空(不对冲不缩放)"]["r"], "#1baf7a", "-")]
    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=150)
    fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
    start = pd.Period("1963-01", "M")
    for lab, s, col, ls in series:
        s = s.dropna(); s = s[s.index >= start]
        c = (1 + s).cumprod()
        x = c.index.to_timestamp(how="end")
        c00 = c[c.index <= pd.Period("1999-12", "M")].iloc[-1]
        ax.plot(x, c.values, color=col, lw=2, ls=ls,
                label=f"{lab}　[1999 年末 {c00:,.0f}×，2025 年末 {c.iloc[-1]:,.0f}×]")
    ax.set_yscale("log")
    ax.axvline(pd.Timestamp("2000-01-01"), color=ink2, lw=1.2, ls="--")
    ax.text(pd.Timestamp("2000-06-01"), 0.97, "2000 年：同学数据起点\n左侧为他从未用过的数据", transform=ax.get_xaxis_transform(),
            va="top", fontsize=9, color=ink2)
    ax.grid(True, which="major", color=grid, lw=0.6); ax.grid(False, which="minor")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#c3c2b7")
    ax.tick_params(colors=muted, labelsize=9)
    ax.set_ylabel("累计净值（1963 年初 = 1，对数坐标）", color=ink2, fontsize=10)
    ax.set_title("动量组合（12-1 动量 + 52 周新高）1963–2025 累计收益，参数按同学最终版本冻结",
                 color=ink, fontsize=12, loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=ink2)
    fig.tight_layout()
    fig.savefig(HERE / "cumret_1963_2025.png", facecolor=fig.get_facecolor())
    print("\n已存 cumret_1963_2025.png")


if __name__ == "__main__":
    main()
