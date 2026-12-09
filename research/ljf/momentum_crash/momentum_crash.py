"""Daniel-Moskowitz (2016, JFE) 动量崩溃检验 + 三个事前固定的调仓规则 (V0/V1/V2)。

对象:
  (a) 长历史 UMD（FF 日度复利成月度），1963-07 起;
  (b) 同学策略的 core_gross_unhedged（2004 起），并把规则落到 core_net 与 total_new 上。

时间约定（全脚本统一）: 行标签 = 月末最后一个交易日 t，收益列 = (t, t+1] 的复利收益，
状态变量（I_B、sigma2_m、sigma2_mom、中位数）只用 <= t 的日度数据。
扩展窗口回归在 t 时点只用标签 <= t-1 的行（这些行的收益在 t 时点已实现）。

只读输入，不写 work_legacy。输出全部写到本目录。
用法: python momentum_crash.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
ROOT = Path("/path/to/quant_lab/class")
COMP = ROOT / "work_legacy/results/new_baseline_components.csv"
FFD = ROOT / "data_views/full/ff_factors_daily.parquet"
FF5 = ROOT / "data_views/full/Compustat/raw/ff_fivefactors.parquet"
sys.dont_write_bytecode = True   # 不在 analysis/ 下留 __pycache__
sys.path.insert(0, str(ROOT / "analysis"))
from ff6_alpha import forward_monthly_factors, regress as ff6_regress, FACTORS  # noqa: E402

C10 = 0.0010          # 单边 10bp
TARGET, CAP = 0.12, 1.5
VOLWIN, MINOBS = 126, 60
WARMUP = 120          # UMD 上 V1 至少 10 年热身
NW = 4
UMD_START = "1963-06-01"   # 第一行标签 1963-06 月末 -> 1963-07 收益
OOS = pd.Period("2014-01", "M")   # 收益月 >= 2014-01 记为 DM 论文样本外


# ---------------------------------------------------------------- 数据与状态变量
def monthly_panel() -> pd.DataFrame:
    ff = pd.read_parquet(FFD).set_index("date").sort_index()
    me = pd.DatetimeIndex(ff.index.to_series().groupby(ff.index.to_period("M")).max().values)
    # 第 g 个月末之后的交易日属于 (me[g-1], me[g]]，标签记为 me[g-1]
    pos = np.searchsorted(me.values, ff.index.values, side="left")
    fwd = (1 + ff[["mktrf", "mkt", "umd"]]).groupby(pos).prod() - 1
    keep = fwd.index > 0
    fwd = fwd[keep]; fwd.index = me[fwd.index - 1]
    fwd.columns = ["mktrf_fwd", "mkt_fwd_tot", "umd_fwd"]
    P = pd.DataFrame(index=me)
    P = P.join(fwd)
    # 过去 24 个月市场总收益累计（截至 t）
    back = P["mkt_fwd_tot"].shift(1)                       # (t-1, t] 的收益
    cum24 = (1 + back).rolling(24).apply(np.prod, raw=True) - 1
    P["cum24"] = cum24
    P["I_B"] = (cum24 < 0).astype(float).where(cum24.notna())
    # 过去 126 个交易日（含 t 当日）方差，年化
    def rv(x):
        v = x.rolling(VOLWIN, min_periods=MINOBS).var() * 252
        return v.reindex(me)
    P["sig2_m"] = rv(ff["mktrf"])
    P["sig2_umd"] = rv(ff["umd"])
    P["sig_m"] = np.sqrt(P["sig2_m"])
    # sigma_m 的扩展中位数：只用 t 以前的月份（1958 起全部市场历史）
    P["sig_m_med"] = P["sig_m"].shift(1).expanding(min_periods=12).median()
    P["I_U"] = (P["mktrf_fwd"] > 0).astype(float).where(P["mktrf_fwd"].notna())
    P["ret_month"] = (P.index.to_period("M") + 1)
    return P


# ---------------------------------------------------------------- 回归
def nw_ols(y, X, names):
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    res = sm.OLS(df["y"], sm.add_constant(df[names])).fit(cov_type="HAC", cov_kwds={"maxlags": NW})
    out = {"N": len(df), "R2": res.rsquared}
    for k in ["const"] + names:
        out[k] = res.params[k]; out["t_" + k] = res.tvalues[k]
    return out


def dm_regressions(R: pd.Series, Rm: pd.Series, P: pd.DataFrame, label: str) -> list[dict]:
    X = pd.DataFrame(index=R.index)
    X["I_B"] = P["I_B"]; X["R_m"] = Rm
    X["I_B*R_m"] = P["I_B"] * Rm
    X["I_B*I_U*R_m"] = P["I_B"] * P["I_U"] * Rm
    X["sig2_m"] = P["sig2_m"]; X["I_B*sig2_m"] = P["I_B"] * P["sig2_m"]
    rows = []
    r1 = nw_ols(R, X, ["I_B", "R_m", "I_B*R_m", "I_B*I_U*R_m"])
    r1.update(对象=label, 模型="条件CAPM: a0+aB*I_B+[b0+I_B(bB+I_U*bBU)]R_m",
              N_bear=int(X["I_B"].reindex(R.dropna().index).sum()),
              N_bear_up=int((X["I_B"] * P["I_U"]).reindex(R.dropna().index).sum()))
    rows.append(r1)
    r2 = nw_ols(R, X, ["I_B", "sig2_m", "I_B*sig2_m"])
    r2.update(对象=label, 模型="可预测性: g0+gB*I_B+gV*sig2_m+gInt*I_B*sig2_m",
              N_bear=r1["N_bear"], N_bear_up=r1["N_bear_up"])
    rows.append(r2)
    return rows


def expanding_mu_coefs(R: pd.Series, x: pd.Series, labels: pd.DatetimeIndex, warmup: int) -> pd.DataFrame:
    """对每个 t: 用标签 < t 的行拟合 R = g0 + gInt*x，返回 (g0, gInt)。"""
    df = pd.concat([R.rename("R"), x.rename("x")], axis=1).dropna()
    out = {}
    for t in labels:
        h = df.loc[df.index < t]
        if len(h) < warmup:
            continue
        Xh = np.column_stack([np.ones(len(h)), h["x"].values])
        b = np.linalg.lstsq(Xh, h["R"].values, rcond=None)[0]
        out[t] = b
    return pd.DataFrame(out, index=["g0", "gInt"]).T


# ---------------------------------------------------------------- 绩效
def perf(s: pd.Series, rm: pd.Series) -> dict:
    s = s.dropna()
    ann = s.mean() * 12; vol = s.std() * np.sqrt(12)
    curve = (1 + s).cumprod(); dd = curve / curve.cummax() - 1
    def cum(a, b):
        w = s[(rm.reindex(s.index) >= pd.Period(a, "M")) & (rm.reindex(s.index) <= pd.Period(b, "M"))]
        return (1 + w).prod() - 1 if len(w) else np.nan
    worst = s.idxmin()
    return {"月数": len(s), "年化收益%": ann * 100, "年化波动%": vol * 100, "夏普": ann / vol,
            "最大回撤%": dd.min() * 100, "最差月%": s.min() * 100, "最差月": str(rm[worst]),
            "2008-09累计%": cum("2008-01", "2009-12") * 100,
            "2009-03至05累计%": cum("2009-03", "2009-05") * 100,
            "2020累计%": cum("2020-01", "2020-12") * 100,
            "2022-23累计%": cum("2022-01", "2023-12") * 100}


def perf_table(series: dict, rm: pd.Series, split: bool) -> pd.DataFrame:
    rows = []
    for nm, s in series.items():
        segs = [("全样本", s)]
        if split:
            segs += [("2014前", s[rm.reindex(s.index) < OOS]), ("2014后", s[rm.reindex(s.index) >= OOS])]
        for lab, ss in segs:
            r = perf(ss, rm); r.update(序列=nm, 区间=lab, 起=str(rm[ss.dropna().index[0]]),
                                      止=str(rm[ss.dropna().index[-1]])); rows.append(r)
    df = pd.DataFrame(rows)
    lead = ["序列", "区间", "起", "止"]
    return df[lead + [c for c in df.columns if c not in lead]]


def wstats(nm, w):
    w = w.dropna()
    return {"序列": nm, "月数": len(w), "均值": w.mean(), "最小": w.min(), "最大": w.max(),
            "负权重月数": int((w < 0).sum()), "平均|Δw|": w.diff().abs().mean()}


# ---------------------------------------------------------------- 主流程
def main():
    P = monthly_panel()
    rm = P["ret_month"]
    out_rows, worst_tabs = [], []

    # ======== (a) UMD 长历史
    U = P.loc[UMD_START:].dropna(subset=["umd_fwd", "I_B", "sig2_m", "sig2_umd"]).copy()
    R = U["umd_fwd"]
    reg = dm_regressions(R, U["mktrf_fwd"], U, "UMD 全样本")
    for lab, mask in [("UMD 2014前", U["ret_month"] < OOS), ("UMD 2014后", U["ret_month"] >= OOS)]:
        try:
            reg += dm_regressions(R[mask], U["mktrf_fwd"][mask], U[mask], lab)
        except Exception as e:  # 样本外熊市月太少时可能奇异
            print("回归失败", lab, e)

    # ======== (b) core_gross_unhedged
    C = pd.read_csv(COMP, index_col=0, parse_dates=True)
    assert (C["mkt_fwd"] - P["mktrf_fwd"].reindex(C.index)).abs().max() < 1e-12
    rec = (C.core_gross_unhedged - C.core_beta * C.mkt_fwd) * C.core_lev - 2 * C10 * C.core_turnover * C.core_lev
    rec_tot = 0.8 * (0.56 * C.core_net + 0.24 * C.smallcap_on_rev_net + 0.20 * C.wq40_net) + 0.2 * C.ipca_olsmu_net
    chk = {"core_net 复现最大误差": float((rec - C.core_net).abs().max()),
           "total_new 复现最大误差": float((rec_tot - C.total_new).abs().max())}
    print(chk)
    PC = P.reindex(C.index)
    reg += dm_regressions(C["core_gross_unhedged"], C["mkt_fwd"], PC, "core_gross_unhedged 2004+")
    reg += dm_regressions(C["core_gross_unhedged"] - C["core_beta"] * C["mkt_fwd"], C["mkt_fwd"], PC,
                          "core 对冲后未缩放 2004+ (参考)")
    # 稳健性：2014 后预测回归去掉 2023-01（样本外最大一次崩溃）
    mk = (U["ret_month"] >= OOS) & (U["ret_month"] != pd.Period("2023-01", "M"))
    for r_ in dm_regressions(R[mk], U["mktrf_fwd"][mk], U[mk], "UMD 2014后 去掉2023-01"):
        reg.append(r_)
    regdf = pd.DataFrame(reg)
    lead = ["对象", "模型", "N", "N_bear", "N_bear_up", "R2"]
    regdf = regdf[lead + [c for c in regdf.columns if c not in lead]]
    regdf.to_csv(HERE / "dm_regressions.csv", index=False)

    # ======== 扩展窗口 mu 系数（UMD，标签 < t）
    x_umd = U["I_B"] * U["sig2_m"]
    labels_all = U.index.union(C.index)
    coefs = expanding_mu_coefs(R, x_umd, labels_all, WARMUP)
    coefs.to_csv(HERE / "v1_expanding_coefs_umd.csv")

    # ======== UMD 上 V0/V1/V2（毛收益；另报扣 2*10bp*|Δw| 后）
    lev_u = (TARGET / np.sqrt(U["sig2_umd"])).clip(upper=CAP)
    trig_u = ((U["I_B"] == 1) & (U["sig_m"] > U["sig_m_med"])).astype(float)
    w2_u = lev_u * np.where(trig_u == 1, 0.5, 1.0)
    cu = coefs.reindex(U.index)
    mu_u = cu["g0"] + cu["gInt"] * x_umd
    w1_raw_u = mu_u / U["sig2_umd"]
    win = w1_raw_u.dropna().index           # 热身后共同窗口
    v0 = (lev_u * R)[win]; v2 = (w2_u * R)[win]; v1r = (w1_raw_u * R)[win]
    k_u = v0.std() / v1r.std()
    w1_u = w1_raw_u * k_u; v1 = (w1_u * R)[win]
    umd_series = {"UMD 原始(不缩放)": R[win], "UMD V0 目标波动": v0, "UMD V1 DM动态": v1, "UMD V2 熊市高波减半": v2}
    for nm, w in [("V0", lev_u), ("V1", w1_u), ("V2", w2_u)]:
        net = (w * R - 2 * C10 * w.diff().abs().fillna(0))[win]
        umd_series[f"UMD {nm} 扣仓位变化成本"] = net
    umd_perf = perf_table(umd_series, rm, split=True)
    umd_perf.to_csv(HERE / "perf_umd.csv", index=False)

    # ======== core 上 V0/V1/V2
    g = C["core_gross_unhedged"]; b = C["core_beta"]; m = C["mkt_fwd"]; to = C["core_turnover"]
    hedged = g - b * m
    sig2_core = (TARGET / C["core_lev"]) ** 2        # = max(sigma_hat, 8%)^2，触顶月只知道上界
    def core_ret(w, extra=True):
        r = hedged * w - 2 * C10 * to * w.abs()
        if extra:
            r = r - 2 * C10 * w.diff().abs().fillna(0)
        return r
    w0 = C["core_lev"]
    trig_c = ((PC["I_B"] == 1) & (PC["sig_m"] > PC["sig_m_med"])).astype(float)
    w2 = w0 * np.where(trig_c == 1, 0.5, 1.0)
    cc = coefs.reindex(C.index)
    mu_c = cc["g0"] + cc["gInt"] * PC["I_B"] * PC["sig2_m"]
    w1_raw = mu_c / sig2_core
    assert w1_raw.notna().all()
    c0 = core_ret(w0)
    k_c = c0.std() / core_ret(w1_raw).std()         # 净收益对 w 一次齐次 -> 缩放不改夏普
    w1 = w1_raw * k_c
    c1 = core_ret(w1); c2 = core_ret(w2)
    core_series = {"core_net 原始(未收仓位变化成本)": C["core_net"], "core V0 目标波动": c0,
                   "core V1 DM动态": c1, "core V2 熊市高波减半": c2}
    core_perf = perf_table(core_series, rm, split=True)
    core_perf.to_csv(HERE / "perf_core.csv", index=False)

    # ======== total_new 对应版本
    def total_of(core):
        return 0.8 * (0.56 * core + 0.24 * C.smallcap_on_rev_net + 0.20 * C.wq40_net) + 0.2 * C.ipca_olsmu_net
    tot_series = {"total_new 原始": C["total_new"], "total V0": total_of(c0), "total V1": total_of(c1),
                  "total V2": total_of(c2)}
    tot_series = {k: v.dropna() for k, v in tot_series.items()}
    tot_perf = perf_table(tot_series, rm, split=True)
    tot_perf.to_csv(HERE / "perf_total.csv", index=False)

    # ======== 权重统计、触发月数
    ws = pd.DataFrame([wstats("UMD V0", lev_u[win]), wstats("UMD V1", w1_u[win]), wstats("UMD V2", w2_u[win]),
                       wstats("core V0", w0), wstats("core V1", w1), wstats("core V2", w2)])
    ws["缩放常数k"] = [np.nan, k_u, np.nan, np.nan, k_c, np.nan]
    ws.to_csv(HERE / "weights_stats.csv", index=False)
    cnt = []
    for nm, D, idx in [("UMD", U, win), ("core", PC, C.index)]:
        D = D.loc[idx]
        for lab, mk in [("全样本", slice(None)), ("2014前", D["ret_month"] < OOS), ("2014后", D["ret_month"] >= OOS)]:
            DD = D[mk]
            cnt.append({"对象": nm, "区间": lab, "月数": len(DD), "I_B=1": int(DD["I_B"].sum()),
                        "I_B=1且I_U=1": int((DD["I_B"] * DD["I_U"]).sum()),
                        "V2触发(I_B=1且sig_m>中位数)": int(((DD["I_B"] == 1) & (DD["sig_m"] > DD["sig_m_med"])).sum())})
    pd.DataFrame(cnt).to_csv(HERE / "state_counts.csv", index=False)

    # ======== 最差 10 个月
    def worst(Rs, D, wdict, nm, n=10):
        idx = Rs.dropna().nsmallest(n).index
        t = pd.DataFrame({"对象": nm, "建仓日t": idx.strftime("%Y-%m-%d"), "收益月": D.loc[idx, "ret_month"].astype(str),
                          "收益%": Rs[idx] * 100, "当月市场超额%": D.loc[idx, "mktrf_fwd"] * 100,
                          "过去24月市场累计%": D.loc[idx, "cum24"] * 100, "I_B": D.loc[idx, "I_B"],
                          "I_U(同期)": D.loc[idx, "I_U"], "sigma_m年化%": D.loc[idx, "sig_m"] * 100,
                          "sigma_m过去中位数%": D.loc[idx, "sig_m_med"] * 100})
        t["V2触发"] = ((t["I_B"] == 1) & (t["sigma_m年化%"] > t["sigma_m过去中位数%"])).astype(int)
        for k, w in wdict.items():
            t["w_" + k] = w.reindex(idx).values
        return t
    wu = worst(R, U, {"V0": lev_u, "V1": w1_u, "V2": w2_u}, "UMD 1963-07+")
    wc = worst(g, PC, {"V0": w0, "V1": w1, "V2": w2}, "core_gross_unhedged 2004+")
    pd.concat([wu, wc]).to_csv(HERE / "worst_months.csv", index=False)

    # ======== FF6 alpha（ff6_alpha.py 的函数，(t,t+1] 复利对齐）
    ff_dates = pd.read_parquet(FF5, columns=["date"])["date"]
    me5 = pd.DatetimeIndex(ff_dates.groupby(ff_dates.dt.to_period("M")).max().values)
    F = forward_monthly_factors(FF5, me5)
    arows = []
    alpha_sets = list(core_series.items()) + list(tot_series.items()) + \
        [(k, v) for k, v in umd_series.items() if "成本" not in k and "原始" not in k]
    for nm, s in alpha_sets:
        r = ff6_regress(s.dropna(), F[FACTORS], NW); r.update(序列=nm, 模型="FF6", NW滞后=NW); arows.append(r)
    # UMD V1/V2 相对 V0 的增量（DM 的生成检验思路：新序列对 V0 + FF6 回归）
    for nm in ["UMD V1 DM动态", "UMD V2 熊市高波减半"]:
        X = F[FACTORS].join(umd_series["UMD V0 目标波动"].rename("V0"), how="inner")
        r = ff6_regress(umd_series[nm], X, NW); r.update(序列=nm + " | FF6+V0", 模型="FF6+V0", NW滞后=NW); arows.append(r)
    for nm, s in [("core V1 DM动态", c1), ("core V2 熊市高波减半", c2)]:
        X = F[FACTORS].join(c0.rename("V0"), how="inner")
        r = ff6_regress(s, X, NW); r.update(序列=nm + " | FF6+V0", 模型="FF6+V0", NW滞后=NW); arows.append(r)
    # 增量 alpha 按 2014 前后拆分（全样本 t 值大部分来自 DM 论文样本内）
    for nm, s, base in [("UMD V1 DM动态", v1, v0), ("UMD V2 熊市高波减半", v2, v0),
                        ("core V1 DM动态", c1, c0), ("core V2 熊市高波减半", c2, c0)]:
        X = F[FACTORS].join(base.rename("V0"), how="inner")
        r_ = rm.reindex(s.index)
        for lab, mk in [("2014前", r_ < OOS), ("2014后", r_ >= OOS)]:
            r = ff6_regress(s[mk], X, NW); r.update(序列=f"{nm} | FF6+V0 | {lab}", 模型="FF6+V0", NW滞后=NW)
            arows.append(r)
    adf = pd.DataFrame(arows)
    lead = ["序列", "模型", "NW滞后", "N月", "alpha年化%", "t(alpha)", "R2"]
    adf = adf[lead + [c for c in adf.columns if c not in lead]]
    adf.to_csv(HERE / "ff6_alpha.csv", index=False)

    # ======== 诊断：证据集中度——剔除 2009 年 3-5 月（DM 样本内最大一次熊市反弹）后的夏普
    drows = []
    for grp, sd in [("UMD", {k: umd_series[k] for k in ["UMD V0 目标波动", "UMD V1 DM动态", "UMD V2 熊市高波减半"]}),
                    ("core", {k: core_series[k] for k in ["core V0 目标波动", "core V1 DM动态", "core V2 熊市高波减半"]}),
                    ("total", {k: tot_series[k] for k in ["total V0", "total V1", "total V2"]})]:
        for nm, s in sd.items():
            r_ = rm.reindex(s.index)
            ex = s[~((r_ >= pd.Period("2009-03", "M")) & (r_ <= pd.Period("2009-05", "M")))]
            ex2 = s[~((r_ >= pd.Period("2008-01", "M")) & (r_ <= pd.Period("2009-12", "M")))]
            sh = lambda z: z.mean() / z.std() * np.sqrt(12)
            drows.append({"序列": nm, "夏普_全部": sh(s), "夏普_剔除2009-03至05": sh(ex),
                          "夏普_剔除2008-01至2009-12": sh(ex2)})
    pd.DataFrame(drows).to_csv(HERE / "concentration_check.csv", index=False)
    # 诊断：按熊市状态拆分（I_B=0 月份里 mu_hat 近似常数 g0，V1 退化为 1/sigma^2 加杠杆）
    srows = []
    for grp, sd, D in [("UMD", {k: umd_series[k] for k in ["UMD V0 目标波动", "UMD V1 DM动态", "UMD V2 熊市高波减半"]}, U),
                       ("core", {k: core_series[k] for k in ["core V0 目标波动", "core V1 DM动态", "core V2 熊市高波减半"]}, PC)]:
        for nm, s in sd.items():
            ib = D["I_B"].reindex(s.index)
            for st in [0, 1]:
                z = s[ib == st]
                srows.append({"序列": nm, "I_B": st, "月数": len(z), "月均收益%": z.mean() * 100,
                              "累计贡献(月收益之和)%": z.sum() * 100, "月波动%": z.std() * 100,
                              "该状态内年化夏普": z.mean() / z.std() * np.sqrt(12)})
    pd.DataFrame(srows).to_csv(HERE / "state_decomp.csv", index=False)
    print(pd.DataFrame(srows).round(3).to_string(index=False))
    print(pd.DataFrame(drows).round(3).to_string(index=False))

    # ======== 逐月序列导出（供作图、复核）
    ser = pd.DataFrame({"ret_month": rm.reindex(labels_all).astype(str)}, index=labels_all)
    for k in ["I_B", "I_U", "sig_m", "sig_m_med", "sig2_m", "sig2_umd", "cum24", "mktrf_fwd"]:
        ser[k] = P[k].reindex(labels_all)
    ser["umd"] = R; ser["w_umd_V0"] = lev_u; ser["w_umd_V1"] = w1_u; ser["w_umd_V2"] = w2_u
    ser["mu_hat"] = pd.concat([mu_u, mu_c]).groupby(level=0).first()
    ser["umd_V0"] = v0; ser["umd_V1"] = v1; ser["umd_V2"] = v2
    ser["w_core_V0"] = w0; ser["w_core_V1"] = w1; ser["w_core_V2"] = w2
    ser["core_net"] = C["core_net"]; ser["core_V0"] = c0; ser["core_V1"] = c1; ser["core_V2"] = c2
    for k, v in tot_series.items():
        ser[k.replace(" ", "_")] = v
    ser.index.name = "t"
    ser.to_csv(HERE / "monthly_series.csv")
    pd.Series(chk | {"UMD_V1缩放常数k": k_u, "core_V1缩放常数k": k_c,
                     "UMD_V1首个月": str(rm[win[0]])}).to_csv(HERE / "checks.csv", header=["值"])

    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    for nm, df in [("回归", regdf), ("状态计数", pd.DataFrame(cnt)), ("权重", ws), ("UMD", umd_perf),
                   ("core", core_perf), ("total", tot_perf), ("最差月", pd.concat([wu, wc])), ("FF6", adf)]:
        print(f"\n===== {nm} =====")
        print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
