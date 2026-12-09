"""实验 2：按 PROTOCOL_hedge.md（sha256 见 PROTOCOL_hedge.sha256）用 IPCA 条件 beta 做市场对冲。只跑一次。

主变体：cb 特征、K=5、Γ_B（t <= 2009-11-30）、beta_IPCA = (w'ZΓ)·c，c_k = Cov(f_k, mktrf)/Var(mktrf)（2009-12 前）。
稳健性变体：0.5×(beta_IPCA + 滚动 beta)。现状：滚动 36 月 beta（CSV core_beta）。
其余（毛多空、杠杆、名单换手、市场收益）全部取自 new_baseline_components.csv。

输出：hedge_monthly.csv、hedge_table.csv、hedge_P3.csv、hedge_events.csv、hedge_sensitivity.csv、
      hedge_checks.txt、fig_hedge_beta.png、fig_hedge_cum.png
"""
from __future__ import annotations

import hashlib
import sys
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm

from lib import (OUT, SPECS, B_CUTOFF, COMPONENTS, CAPC, load_z, fit, month_blocks, factor_returns, ff_monthly,
                 ff_daily, core_holdings, mech, portfolio_exposure, daily_ls_buyhold, realized_beta_dimson,
                 realized_beta, hedge_futures_cost, nw)

sys.path.insert(0, "/path/to/quant_lab/class/analysis/capacity")
C10 = 0.0010
FF6 = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
LOG = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.append(s)


def ipca_beta(z, spec, K, ver, L, S, months, cols_d, F):
    cols = SPECS[spec]
    zest = z[z["has_ret"]]
    zfit = zest[zest["t"] <= B_CUTOFF] if ver == "B" else zest
    G, _ = fit(zfit, cols, K)
    Fz, cond = factor_returns(G, month_blocks(zfit, cols))     # 只在估计样本月份上算 f（用于映射）
    mk = F["mktrf"].reindex(Fz.index)
    c = Fz.apply(lambda f: np.cov(f, mk)[0, 1]) / mk.var()
    E, cov = portfolio_exposure(G, z, cols, L, S, months, cols_d)
    return E @ c.values, c, cov, E, cond, G


def stats(y, F):
    y = y.dropna()
    ann = y.mean() * 12; vol = y.std() * np.sqrt(12)
    curve = (1 + y).cumprod(); mdd = float((curve / curve.cummax() - 1).min())
    capm = nw(y, F[["mktrf"]].reindex(y.index))
    ff6 = nw(y, F[FF6].reindex(y.index))
    return {"N月": len(y), "年化%": ann * 100, "波动%": vol * 100, "夏普": ann / vol, "最大回撤%": mdd * 100,
            "CAPM_beta": capm.params["mktrf"], "t(CAPM_beta)": capm.tvalues["mktrf"],
            "FF6_alpha%": ff6.params["const"] * 1200, "t(FF6_alpha)": ff6.tvalues["const"],
            "FF6_b_mktrf": ff6.params["mktrf"], "t(FF6_b_mktrf)": ff6.tvalues["mktrf"]}


def p3(real, est):
    df = pd.concat([real.rename("r"), est.rename("e")], axis=1).dropna()
    r = sm.OLS(df["r"], sm.add_constant(df["e"])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    return {"N月": len(df), "斜率": r.params["e"], "t(斜率)": r.tvalues["e"],
            "t(斜率=1)": (r.params["e"] - 1) / r.bse["e"], "截距": r.params["const"], "R2": r.rsquared,
            "均方误差": float(((df["r"] - df["e"]) ** 2).mean()), "平均误差(实现-估计)": float((df["r"] - df["e"]).mean()),
            "估计均值": df["e"].mean(), "估计标准差": df["e"].std(), "实现均值": df["r"].mean()}


WINDOWS = {"2010+（主）": ("2010-01-01", "2025-12-31"), "2004–2009（Γ 样本内）": ("2004-01-01", "2009-12-31"),
           "2004+ 全部": ("2004-01-01", "2025-12-31")}
EVENTS = {"2020-03": ("2020-02-28", "2020-02-28"), "2020-04": ("2020-03-31", "2020-03-31"),
          "2022 全年": ("2021-12-31", "2022-11-30"), "2023-01": ("2022-12-30", "2022-12-30"),
          "2008-09..2009-05（Γ 样本内）": ("2008-08-29", "2009-04-30"), "2009-03..05（Γ 样本内）": ("2009-02-27", "2009-04-30")}


def main():
    t0 = time.time()
    h = hashlib.sha256((OUT / "PROTOCOL_hedge.md").read_bytes()).hexdigest()
    reg = (OUT / "PROTOCOL_hedge.sha256").read_text().split()[0]
    p(f"协议 sha256 {h}，登记值 {reg}，一致={h == reg}")
    assert h == reg
    ref = pd.read_csv(COMPONENTS, index_col=0, parse_dates=True)
    F = ff_monthly(); ffd = ff_daily()
    L, S, Ccap = core_holdings()
    cols_d = mech("close").columns.to_numpy(); ret = mech("ret"); rebal = mech("rebal")
    z = load_z()
    months = [t for t in rebal if t in L]

    # ---- 主设定
    b_ipca, cmap, cov, E, cond, G = ipca_beta(z, "cb", 5, "B", L, S, months, cols_d, F)
    p("映射 c_k:", cmap.round(4).to_dict(), f"；cond 最大 {cond:.1f}")
    p("持仓覆盖率 最小:", cov.min().round(4).to_dict(), "均值:", cov.mean().round(4).to_dict())
    pd.DataFrame(G, index=SPECS["cb"], columns=[f"F{k+1}" for k in range(5)]).to_csv(OUT / "hedge_gamma_cbK5B.csv")

    idx = ref["core_net"].dropna().index
    bh, mk, lev, cto, b_roll = (ref[c].reindex(idx) for c in
                                ["core_gross_unhedged", "mkt_fwd", "core_lev", "core_turnover", "core_beta"])
    chk = (mk - F["mktrf"].reindex(idx)).abs().max()
    p(f"mkt_fwd 与 FF mktrf (t,t+1] 最大差 {chk:.2e}（同学用 legacy 日度 FF 复利，此处只作核对）")
    betas = {"现状(滚动36月)": b_roll, "IPCA(主)": b_ipca.reindex(idx), "平均(稳健)": 0.5 * (b_ipca.reindex(idx) + b_roll)}
    assert betas["IPCA(主)"].notna().all()

    # ---- 实现 beta
    dls = daily_ls_buyhold(L, S, list(idx), ret, rebal)
    real_d = realized_beta_dimson(dls, ffd)
    real_p = realized_beta(dls, ffd)
    # 核对日度买入持有：月内复合 = core_gross_unhedged？（逐腿复合之差，与日差复利不同；这里核对腿复合）
    chk_rows = []

    # ---- 成本
    import costs as K
    hc_cap = K.hedge_cost(Ccap)
    net10m = pd.read_csv("/path/to/quant_lab/class/analysis/capacity/cap_net_10m_monthly.csv",
                         index_col=0, parse_dates=True)["core_ew|主口径Y=0.5|1e7"]
    comp_cap = Ccap["comp"]
    stock_cost_real = (comp_cap - hc_cap.reindex(comp_cap.index) - net10m.reindex(comp_cap.index)).reindex(idx)
    out = {"mkt_fwd": mk, "lev": lev, "real_beta_dimson": real_d.reindex(idx), "real_beta_daily": real_p.reindex(idx),
           "stock_cost_10bp": 2 * C10 * cto * lev, "stock_cost_real": stock_cost_real}
    nets = {}
    for nm, b in betas.items():
        gross = (bh - b * mk) * lev
        hc, H, dH = hedge_futures_cost(b, lev, mk, gross)
        out[f"beta|{nm}"] = b; out[f"gross|{nm}"] = gross; out[f"fut_cost|{nm}"] = hc; out[f"H|{nm}"] = H
        nets[("10bp", nm)] = gross - 2 * C10 * cto * lev - hc
        nets[("现实", nm)] = gross - stock_cost_real - hc
        out[f"net10bp|{nm}"] = nets[("10bp", nm)]; out[f"net_real|{nm}"] = nets[("现实", nm)]
        if nm == "现状(滚动36月)":
            g0 = gross - 2 * C10 * cto * lev
            chk_rows.append(f"现状 10bp 不含期货成本 vs CSV core_net 最大差 {(g0 - ref['core_net'].reindex(idx)).abs().max():.2e}")
            chk_rows.append(f"本脚本期货成本 vs capacity hedge_cost 最大差 "
                            f"{(hc - hc_cap.reindex(idx)).abs().max():.2e}")
            chk_rows.append(f"毛收益 vs capacity comp 最大差 {(gross - comp_cap.reindex(idx)).abs().max():.2e}")
    for r in chk_rows:
        p(r)
    M = pd.DataFrame(out)
    M.to_csv(OUT / "hedge_monthly.csv")

    # ---- 表
    rows = []
    for w, (a, b) in WINDOWS.items():
        for cost in ["10bp", "现实"]:
            for nm in betas:
                y = nets[(cost, nm)].loc[a:b]
                rows.append(dict(窗口=w, 成本=cost, 对冲=nm, **stats(y, F)))
            for nm in ["IPCA(主)", "平均(稳健)"]:
                dlt = (nets[(cost, nm)] - nets[(cost, "现状(滚动36月)")]).loc[a:b]
                s = stats(dlt, F)
                rows.append(dict(窗口=w, 成本=cost, 对冲=f"差值：{nm} − 现状", **s))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "hedge_table.csv", index=False)
    rows = []
    for w, (a, b) in WINDOWS.items():
        for rn, real in [("Dimson(主)", real_d), ("日度未修正", real_p)]:
            for nm, bb in betas.items():
                rows.append(dict(窗口=w, 实现beta=rn, 估计=nm, **p3(real.loc[a:b], bb.loc[a:b])))
    P3 = pd.DataFrame(rows)
    P3.to_csv(OUT / "hedge_P3.csv", index=False)
    rows = []
    for ev, (a, b) in EVENTS.items():
        r = dict(事件=ev, 市场超额累计=float((1 + F["mktrf"].loc[a:b]).prod() - 1))
        for cost in ["10bp"]:
            for nm in betas:
                r[f"{nm}"] = float((1 + nets[(cost, nm)].loc[a:b]).prod() - 1)
                r[f"beta|{nm}"] = float(betas[nm].loc[a:b].mean())
        r["实现beta(Dimson)均值"] = float(real_d.loc[a:b].mean())
        r["未对冲毛多空×lev"] = float((1 + (bh * lev).loc[a:b]).prod() - 1)
        rows.append(r)
    EV = pd.DataFrame(rows)
    EV.to_csv(OUT / "hedge_events.csv", index=False)

    # ---- 敏感性（协议第 6 节；不改变结论）
    sens = []
    for spec, K_, ver in [("cb", 3, "B"), ("cb", 4, "B"), ("cb", 6, "B"), ("a", 5, "B"), ("c", 5, "B"), ("cb", 5, "A")]:
        bb, _, _, _, _, _ = ipca_beta(z, spec, K_, ver, L, S, months, cols_d, F)
        bb = bb.reindex(idx)
        for w in ["2010+（主）"]:
            a, b = WINDOWS[w]
            gross = (bh - bb * mk) * lev
            hc, _, _ = hedge_futures_cost(bb, lev, mk, gross)
            net = gross - 2 * C10 * cto * lev - hc
            s = stats(net.loc[a:b], F); d = stats((net - nets[("10bp", "现状(滚动36月)")]).loc[a:b], F)
            q = p3(real_d.loc[a:b], bb.loc[a:b])
            sens.append(dict(设定=spec, K=K_, 版本=ver, 窗口=w, 夏普=s["夏普"], CAPM_beta=s["CAPM_beta"],
                             t_CAPM_beta=s["t(CAPM_beta)"], FF6_alpha=s["FF6_alpha%"], 差值FF6_alpha=d["FF6_alpha%"],
                             t_差值=d["t(FF6_alpha)"], P3斜率=q["斜率"], P3_R2=q["R2"], P3均方误差=q["均方误差"],
                             beta均值=q["估计均值"], beta标准差=q["估计标准差"]))
        p(f"敏感性 {spec}/K={K_}/{ver} 完成")
    pd.DataFrame(sens).to_csv(OUT / "hedge_sensitivity.csv", index=False)

    # ---- 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(idx, real_d.reindex(idx).rolling(3, min_periods=1).mean(), color="0.6", lw=1,
            label="下月实现 beta（Dimson，3 个月平滑）")
    ax.plot(idx, b_roll, color="tab:red", lw=1.6, label="现状：36 个月滚动 beta")
    ax.plot(idx, betas["IPCA(主)"], color="tab:blue", lw=1.6, label="IPCA 条件 beta（Γ 只用 2010 年前）")
    ax.axvline(pd.Timestamp("2010-01-01"), color="k", ls="--", lw=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title("动量组合（未缩放）的市场 beta：估计与实现"); ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig_hedge_beta.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for nm, col in [("现状(滚动36月)", "tab:red"), ("IPCA(主)", "tab:blue"), ("平均(稳健)", "tab:green")]:
        y = nets[("10bp", nm)].loc["2010-01-01":]
        ax.plot(y.index, (1 + y).cumprod(), color=col, label=nm)
    ax.set_yscale("log"); ax.set_title("动量组合净值（10bp + 期货成本），2010-01 起"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "fig_hedge_cum.png", dpi=130); plt.close(fig)
    (OUT / "hedge_checks.txt").write_text("\n".join(LOG) + f"\n用时 {time.time()-t0:.0f}s\n")
    p(f"完成 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
