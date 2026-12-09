"""E1 评价：十分组多空（等权/市值权）、成本、FF6 alpha、与同学策略相关性、增量检验、
可解释性汇总与图表。

  --phase pseudo  1990–1999 演练（检验整条链能跑通；与同学序列的相关/增量用
                  随机占位序列代替 ML 序列，只为跑通代码，不是结果）
  --phase test    2000-01..2025-11（建仓月 t），子段 t >= 2010-01
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from e1_common import OUT, FEATS, FAMILIES, load_features, load_labels_all, month_groups, monthly_rank_ic

sys.path.insert(0, "/path/to/quant_lab/class/work_full")
sys.path.insert(0, "/path/to/quant_lab/class/analysis")
from factor_eval import _leg_to  # noqa: E402  同学的换手口径
from ff6_alpha import forward_monthly_factors, regress, FACTORS  # noqa: E402

FF5 = Path("/path/to/quant_lab/class/work_full/Data/Compustat/raw/ff_fivefactors.parquet")
COMP = Path("/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv")
COST = 0.0010           # 单边 10bp，净 = 毛 - 2*c*to，to = Σ|Δw|/2（同学统一口径）
MODELS = ["ridge", "lgbm", "nn"]
NAMES = {"ridge": "Ridge", "lgbm": "LightGBM", "nn": "NN3"}
COLORS = {"ridge": "#2a78d6", "lgbm": "#eb6834", "nn": "#1baf7a"}
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
STUDENT_COLS = ["core_net", "smallcap_on_rev_net", "wq40_net", "ipca_olsmu_net", "total_new"]
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei UI", "WenQuanYi Zen Hei Mono", "DejaVu Sans"],
                     "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False})


def periods(phase):
    if phase == "test":
        return {"2000-2025": ("2000-01-01", "2025-11-30"), "2010+": ("2010-01-01", "2025-11-30")}
    return {"1990-1999(演练)": ("1990-01-01", "1999-12-31"), "1995+(演练)": ("1995-01-01", "1999-12-31")}


def decile_portfolios(df: pd.DataFrame, model: str, nq: int = 10):
    """逐月：按预测值分十组。缺失下月收益记 0（现金），不按未来收益可得性筛股。"""
    rows, dec_rows = [], []
    prev = {"ew": (set(), set()), "vw": (pd.Series(dtype=float), pd.Series(dtype=float))}
    for t, g in df.groupby("t", sort=True):
        g = g[(g["me"] > 0) & g[model].notna()]
        if len(g) < nq * 5:
            prev = {"ew": (set(), set()), "vw": (pd.Series(dtype=float), pd.Series(dtype=float))}
            continue
        f = g["fwd"].fillna(0.0).to_numpy()
        q = pd.qcut(g[model].rank(method="first"), nq, labels=False).to_numpy()
        me = g["me"].to_numpy()
        pm = g["permno"].to_numpy()
        ew = np.array([f[q == k].mean() for k in range(nq)])
        vw = np.array([(f[q == k] * me[q == k]).sum() / me[q == k].sum() for k in range(nq)])
        L, S = set(pm[q == nq - 1]), set(pm[q == 0])
        to_ew = _leg_to(L, prev["ew"][0]) + _leg_to(S, prev["ew"][1])
        wl = pd.Series(me[q == nq - 1] / me[q == nq - 1].sum(), index=pm[q == nq - 1])
        ws = pd.Series(me[q == 0] / me[q == 0].sum(), index=pm[q == 0])
        def vto(new, old):
            return 0.5 * new.sub(old, fill_value=0.0).abs().sum() if len(old) else 0.5 * new.abs().sum()
        to_vw = vto(wl, prev["vw"][0]) + vto(ws, prev["vw"][1])
        prev = {"ew": (L, S), "vw": (wl, ws)}
        rows.append(dict(t=t, ew_gross=ew[-1] - ew[0], vw_gross=vw[-1] - vw[0], ew_to=to_ew, vw_to=to_vw,
                         ew_long=ew[-1], ew_short=ew[0], vw_long=vw[-1], vw_short=vw[0], n=len(g)))
        dec_rows.append(dict(t=t, **{f"ew_d{k + 1}": ew[k] for k in range(nq)},
                             **{f"vw_d{k + 1}": vw[k] for k in range(nq)}))
    s = pd.DataFrame(rows).set_index("t")
    for w in ("ew", "vw"):
        s[f"{w}_net"] = s[f"{w}_gross"] - 2 * COST * s[f"{w}_to"]
    return s, pd.DataFrame(dec_rows).set_index("t")


def perf(r: pd.Series, to: pd.Series | None = None) -> dict:
    r = r.dropna()
    ann = r.mean() * 12
    vol = r.std() * np.sqrt(12)
    curve = (1 + r).cumprod()
    mdd = float((curve / curve.cummax() - 1).min())
    out = dict(月数=len(r), 月均收益pct=r.mean() * 100, 年化收益pct=ann * 100, 年化波动pct=vol * 100,
               夏普=ann / vol if vol > 0 else np.nan, t均值=r.mean() / r.std() * np.sqrt(len(r)),
               最大回撤pct=mdd * 100)
    if to is not None:
        out["月换手to"] = float(to.reindex(r.index).mean())
    return out


def ff6_table(series: dict[str, pd.Series], F: pd.DataFrame, extra: pd.DataFrame | None = None):
    rows = []
    for nm, y in series.items():
        for L in (3, 4, 5):
            X = F[FACTORS] if extra is None else pd.concat([F[FACTORS], extra], axis=1)
            r = regress(y.dropna(), X, L)
            r.update(序列=nm, NW滞后=L)
            rows.append(r)
    return pd.DataFrame(rows)


def to_period_index(s):
    s = s.copy()
    s.index = pd.DatetimeIndex(s.index).to_period("M")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["pseudo", "test"])
    a = ap.parse_args()
    out = OUT / a.phase
    feats = load_features()[["t", "permno", "me"]]
    lab = load_labels_all(a.phase)[["t", "permno", "fwd", "y"]]
    pc = pd.read_parquet(out / "preds_cpu.parquet")
    pn = pd.read_parquet(out / "preds_nn.parquet")
    df = feats.merge(pc, on=["t", "permno"]).merge(pn, on=["t", "permno"]).merge(lab, on=["t", "permno"], how="left")
    df = df.sort_values(["t", "permno"]).reset_index(drop=True)
    P = periods(a.phase)
    lo = min(v[0] for v in P.values()); hi = max(v[1] for v in P.values())
    df = df[(df["t"] >= lo) & (df["t"] <= hi)].reset_index(drop=True)

    # ---- 组合 ----
    series, decs = {}, {}
    for m in MODELS:
        s, d = decile_portfolios(df, m)
        series[m], decs[m] = s, d
        s.to_csv(out / f"ls_{m}.csv")
        d.to_csv(out / f"deciles_{m}.csv")
    # ---- RankIC ----
    g = month_groups(df["t"].values)
    tt = df["t"].values[[a_ for a_, _ in g]]
    ic = pd.DataFrame({m: monthly_rank_ic(df[m].to_numpy(), df["y"].to_numpy(), g) for m in MODELS}, index=tt)
    ic.to_csv(out / "rank_ic.csv")

    summ = []
    for pn_, (p0, p1) in P.items():
        for m in MODELS:
            s = series[m].loc[p0:p1]
            icm = ic[m].loc[p0:p1].dropna()
            for w in ("ew", "vw"):
                for kind in ("gross", "net"):
                    row = dict(区间=pn_, 模型=NAMES[m], 权重={"ew": "等权", "vw": "市值权"}[w],
                               口径={"gross": "毛", "net": "净"}[kind])
                    row.update(perf(s[f"{w}_{kind}"], s[f"{w}_to"]))
                    row["RankIC均值"] = icm.mean(); row["RankIC_t"] = icm.mean() / icm.std() * np.sqrt(len(icm))
                    summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "summary.csv", index=False)

    # ---- FF6 ----
    ffd = pd.read_parquet(FF5, columns=["date"])["date"]
    rebal = pd.DatetimeIndex(ffd.groupby(ffd.dt.to_period("M")).max().values)
    F = to_period_index(forward_monthly_factors(FF5, rebal))
    ff_rows = []
    for pn_, (p0, p1) in P.items():
        ser = {f"{NAMES[m]}_{w}_net": to_period_index(series[m][f"{w}_net"].loc[p0:p1])
               for m in MODELS for w in ("ew", "vw")}
        t6 = ff6_table(ser, F); t6["区间"] = pn_; ff_rows.append(t6)
    ff = pd.concat(ff_rows); ff.to_csv(out / "ff6.csv", index=False)

    # ---- 与同学策略：相关性、增量 ----
    comp = to_period_index(pd.read_csv(COMP, index_col=0, parse_dates=True))
    # 月份对齐断言：同学 CSV 的 mkt_fwd 必须与同一建仓月的前向 mktrf 一致（错一个月会静默出错）
    _j = pd.concat([comp["mkt_fwd"], F["mktrf"]], axis=1).dropna()
    assert _j.corr().iloc[0, 1] > 0.99, "同学序列与因子月份未对齐"
    ml = {f"{NAMES[m]}_{w}_net": to_period_index(series[m][f"{w}_net"]) for m in MODELS for w in ("ew", "vw")}
    if a.phase == "test":
        cper = {"2004-2025": ("2004-01", "2025-11"), "2010+": ("2010-01", "2025-11")}
    else:   # 演练：把 1990–1999 演练序列整体后移 14 年对到同学序列上，只为跑通同一条代码路径，不是结果
        ml = {k + "(后移14年)": pd.Series(v.values, index=v.index + 14 * 12) for k, v in ml.items()}
        cper = {"2004-2013(演练对位)": ("2004-01", "2013-12"), "2010-2013(演练对位)": ("2010-01", "2013-12")}
    corr_rows, inc_rows = [], []
    for cp, (c0, c1) in cper.items():
        M = pd.DataFrame(ml).loc[c0:c1]
        C = comp[STUDENT_COLS].loc[c0:c1]
        J = pd.concat([M, C], axis=1).dropna(subset=["core_net"])
        cr = J.corr().loc[list(M.columns), STUDENT_COLS + list(M.columns)]
        cr.insert(0, "区间", cp); corr_rows.append(cr)
        for nm in M.columns:
            for ctrl in (["core_net"], ["total_new"]):
                for L in (3, 4, 5):
                    X = pd.concat([F[FACTORS], comp[ctrl]], axis=1)
                    r = regress(M[nm].dropna(), X.loc[c0:c1], L)
                    r.update(序列=nm, 控制="FF6+" + ctrl[0], NW滞后=L, 区间=cp)
                    inc_rows.append(r)
    pd.concat(corr_rows).to_csv(out / "corr_student.csv")
    inc = pd.DataFrame(inc_rows); inc.to_csv(out / "incremental.csv", index=False)

    # ---- 可解释性汇总 ----
    imp = pd.concat([pd.read_csv(out / "importance_cpu.csv"), pd.read_csv(out / "importance_nn.csv")])
    imp.to_csv(out / "importance_all.csv", index=False)
    avg = imp.groupby(["model", "kind", "group"])["drop_ic"].mean().unstack(0)
    avg.to_csv(out / "importance_avg.csv")
    yrs = sorted(imp["year"].unique())
    half = yrs[len(yrs) // 2]
    drift = []
    for m in MODELS:
        fe = imp[(imp["model"] == m) & (imp["kind"] == "feature")]
        a1 = fe[fe["year"] < half].groupby("group")["drop_ic"].mean()
        a2 = fe[fe["year"] >= half].groupby("group")["drop_ic"].mean()
        piv = fe.pivot(index="year", columns="group", values="drop_ic")
        yr_rank_corr = piv.T.corr(method="spearman").values
        iu = np.triu_indices_from(yr_rank_corr, 1)
        drift.append(dict(模型=NAMES[m], 前半段=f"{yrs[0]}-{half - 1}", 后半段=f"{half}-{yrs[-1]}",
                          前后半段重要性秩相关=a1.corr(a2, method="spearman"),
                          逐年重要性两两秩相关均值=float(np.nanmean(yr_rank_corr[iu])),
                          前半段前五=", ".join(a1.sort_values(ascending=False).index[:5]),
                          后半段前五=", ".join(a2.sort_values(ascending=False).index[:5])))
    pd.DataFrame(drift).to_csv(out / "importance_drift.csv", index=False)
    pdc = pd.concat([pd.read_csv(out / "pd_cpu.csv"), pd.read_csv(out / "pd_nn.csv")])
    make_figures(out, a.phase, series, P, imp, pdc, avg)
    (out / "DONE_eval").write_text(pd.Timestamp.now().isoformat())


def make_figures(out, phase, series, P, imp, pdc, avg):
    fig_dir = out / "fig"; fig_dir.mkdir(exist_ok=True)
    p0, p1 = list(P.values())[0]
    # 1) 累计净收益（等权、市值权两张小图，共用 y 轴尺度各自独立）
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, w, ttl in zip(axes, ("ew", "vw"), ("等权十分组多空，扣成本", "市值权十分组多空，扣成本")):
        for m in MODELS:
            s = series[m][f"{w}_net"].loc[p0:p1]
            c = (1 + s).cumprod()
            ax.plot(c.index, c.values, color=COLORS[m], lw=2)
            ax.annotate(NAMES[m], (c.index[-1], c.values[-1]), xytext=(4, 0), textcoords="offset points",
                        color="#0b0b0b", fontsize=9, va="center")
        ax.set_yscale("log"); ax.set_title(ttl, fontsize=11); ax.grid(axis="y", color="#e6e5e0", lw=0.8)
        ax.set_ylabel("累计净值（对数）")
    fig.tight_layout(); fig.savefig(fig_dir / "cum_net.png", dpi=150); plt.close(fig)
    # 2) 逐年异象族置换重要性热图（每模型一张）
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#fcfcfb"] + SEQ)
    for m in MODELS:
        fam = imp[(imp["model"] == m) & (imp["kind"] == "family")].pivot(index="group", columns="year",
                                                                          values="drop_ic")
        fam = fam.loc[fam.mean(axis=1).sort_values(ascending=False).index]
        fig, ax = plt.subplots(figsize=(max(6, 0.35 * fam.shape[1] + 3), 4.2))
        im = ax.imshow(fam.clip(lower=0).values, aspect="auto", cmap=cmap)
        ax.set_yticks(range(len(fam))); ax.set_yticklabels(fam.index, fontsize=9)
        ax.set_xticks(range(fam.shape[1])); ax.set_xticklabels(fam.columns, rotation=90, fontsize=8)
        ax.set_title(f"{NAMES[m]}：逐年异象族置换重要性（RankIC 下降，负值按 0 显示）", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.03); fig.tight_layout()
        fig.savefig(fig_dir / f"importance_family_{m}.png", dpi=150); plt.close(fig)
    # 3) 前五特征偏依赖（每模型一行，按年代分线）
    fe_avg = avg.loc["feature"]
    for m in MODELS:
        top = [f for f in fe_avg[m].sort_values(ascending=False).index if f in FEATS][:5]
        d = pdc[pdc["model"] == m]
        yrs = sorted(d["year"].unique())
        if len(yrs) > 3:
            buckets = {"前段": yrs[: len(yrs) // 3], "中段": yrs[len(yrs) // 3: 2 * len(yrs) // 3],
                       "后段": yrs[2 * len(yrs) // 3:]}
        else:
            buckets = {"全部": yrs}
        fig, axes = plt.subplots(1, 5, figsize=(15, 3.2), sharey=True)
        shades = ["#9ec5f4", "#3987e5", "#0d366b"]
        for ax, f in zip(axes, top):
            for (bn, by), col in zip(buckets.items(), shades[-len(buckets):]):
                z = d[(d["feature"] == f) & d["year"].isin(by)].groupby("x")["pd"].mean()
                z = z - z.mean()
                ax.plot(z.index, z.values, color=col, lw=2, label=f"{bn} {by[0]}-{by[-1]}")
            ax.set_title(f, fontsize=10); ax.set_xlabel("特征截面秩"); ax.grid(axis="y", color="#e6e5e0", lw=0.8)
        axes[0].set_ylabel("平均预测（去均值）"); axes[-1].legend(fontsize=7, frameon=False)
        fig.suptitle(f"{NAMES[m]}：前五特征偏依赖", fontsize=11); fig.tight_layout()
        fig.savefig(fig_dir / f"pd_top5_{m}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
