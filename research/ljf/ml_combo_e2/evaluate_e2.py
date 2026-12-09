"""E2 评价：5 个变体 × 组合方式 × 成本口径，两个区间；腿、core_net 相关与增量、相对 V0 的差值。

  --phase pseudo  1990–1999 演练：只有毛、(i)、腿、FF6；没有 capacity 的 ADV/σ，(ii)(iii) 与 core_net 跳过
  --phase test    2000-01..2025-11 与 2010+
输出（out/<phase>/）：monthly.csv（逐月全部序列）、summary.csv（主表）、diff_vs_v0.csv、
  incremental.csv、rank_ic.csv、check_v0_vs_e1.txt
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from e2_common import (DATA, OUT, E1, FF5, COMP, VARIANTS, MODEL_SPECS, ALGOS, EVAL, YEARS, verify_freeze_e2)
from e1_common import load_features, load_labels_all, month_groups, monthly_rank_ic
from ff6_alpha import forward_monthly_factors, regress, FACTORS
import portfolio_e2 as P

AUM = 1e7
LAG = 4


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def to_p(s):
    s = s.copy(); s.index = pd.DatetimeIndex(s.index).to_period("M"); return s


def sharpe(r):
    r = r.dropna(); return float(r.mean() / r.std() * np.sqrt(12)) if len(r) > 2 else np.nan


def ff6(y, F, extra=None):
    X = F[FACTORS] if extra is None else pd.concat([F[FACTORS], extra], axis=1)
    r = regress(y.dropna(), X, LAG)
    return r["alpha年化%"], r["t(alpha)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["pseudo", "test"])
    a = ap.parse_args()
    test = a.phase == "test"
    if test:
        verify_freeze_e2()
    out = OUT / a.phase
    feats = load_features()[["t", "permno", "me"]]
    lab = load_labels_all(a.phase)[["t", "permno", "fwd", "y"]]
    ex = pd.read_parquet(DATA / "extra.parquet", columns=["t", "permno", "nyse", "alive_next"])
    pr = pd.read_parquet(out / "preds.parquet")
    df = pr.merge(feats, on=["t", "permno"]).merge(lab, on=["t", "permno"], how="left").merge(ex, on=["t", "permno"])
    df = df.sort_values(["t", "permno"]).reset_index(drop=True)
    y0 = min(YEARS[a.phase])
    hi = max(v[1] for v in EVAL[a.phase].values())
    df = df[(df["t"] >= f"{y0}-01-01") & (df["t"] <= hi)].reset_index(drop=True)
    lo = min(v[0] for v in EVAL[a.phase].values())
    log("rows", len(df), "months", df["t"].nunique())

    # ---- RankIC（对下月收益，参考）
    ev = df[df["t"] >= lo].reset_index(drop=True)
    g = month_groups(ev["t"].values); tt = ev["t"].values[[x for x, _ in g]]
    ic = pd.DataFrame({f"{al}_{sp}": monthly_rank_ic(ev[f"{al}_{sp}"].to_numpy(), ev["y"].to_numpy(), g)
                       for al in ALGOS for sp in MODEL_SPECS}, index=tt)
    ic.to_csv(out / "rank_ic.csv")

    # ---- 因子、rf、core_net
    ffd = pd.read_parquet(FF5, columns=["date"])["date"]
    rebal = pd.DatetimeIndex(ffd.groupby(ffd.dt.to_period("M")).max().values)
    rebal = rebal[rebal >= "1985-01-01"]
    F = to_p(forward_monthly_factors(FF5, rebal))
    comp = to_p(pd.read_csv(COMP, index_col=0, parse_dates=True))
    _j = pd.concat([comp["mkt_fwd"], F["mktrf"]], axis=1).dropna()
    assert _j.corr().iloc[0, 1] > 0.99, "core_net 与因子月份未对齐"

    # ---- 组合
    M = {}          # (algo, variant, cons) -> 逐月 DataFrame
    for al in ALGOS:
        for vn, (spec, slow) in VARIANTS.items():
            col = f"{al}_{spec}"
            if slow:
                df["_s"] = P.smooth_scores(df, col); sc = "_s"
                cons = [("a", "a", True), ("b", "b", True), ("c", "c", True)]
            else:
                sc = col
                cons = [("a", "a", False), ("b", "b", False), ("c", "c", False), ("d", "a", True)]
            for cn, kind, buf in cons:
                t0 = time.time()
                m, (tL, tS, sh) = P.run_construction(df, sc, kind, buf, keep_trades=test)
                m = m.loc[lo:]
                if test:
                    cL, dL = P.capacity_cost([x for x in tL if x[0] >= pd.Timestamp(lo)], AUM)
                    cS, dS = P.capacity_cost([x for x in tS if x[0] >= pd.Timestamp(lo)], AUM)
                    shp = [x for x in sh if x[0] >= pd.Timestamp(lo)]
                    m["costL"] = cL.reindex(m.index).fillna(0.0); m["costS"] = cS.reindex(m.index).fillna(0.0)
                    m["fee_mid"] = P.borrow_fee(shp, P.SCEN_MID).reindex(m.index).fillna(0.0)
                    m["fee_htb"] = P.borrow_fee(shp, P.SCEN_HTB).reindex(m.index).fillna(0.0)
                    m["dropped_permno"] = dL + dS
                m["net_i"] = m["gross"] - 2 * P.COST10 * m["to"]
                if test:
                    m["net_ii"] = m["gross"] - m["costL"] - m["costS"]
                    m["net_iii"] = m["net_ii"] - m["fee_mid"]
                    m["net_iii_htb"] = m["net_ii"] - m["fee_htb"]
                M[(al, vn, cn)] = m
                log(al, vn, cn, f"to={m['to'].mean():.3f}", f"gross SR={sharpe(m['gross']):.2f}",
                    f"{time.time() - t0:.0f}s")
    df.drop(columns=["_s"], inplace=True)

    # ---- 逐月表
    allm = pd.concat({f"{al}|{vn}|{cn}": m for (al, vn, cn), m in M.items()}, axis=1)
    allm.to_csv(out / "monthly.csv")

    # ---- V0(a) 与 E1 的十分组逐月核对
    lines = []
    for al in ALGOS:
        e1 = pd.read_csv(E1 / "out" / a.phase / f"ls_{al}.csv", index_col=0, parse_dates=True)
        m = M[(al, "V0", "a")]
        j = pd.concat([m[["gross", "to"]], e1[["ew_gross", "ew_to"]]], axis=1).dropna()
        j2 = j.iloc[1:]
        lines.append(f"{al} V0(a) vs E1 {a.phase} ls：共同月 {len(j)}；毛收益最大绝对差 {(j['gross'] - j['ew_gross']).abs().max():.2e}；"
                     f"换手（除首月）最大绝对差 {(j2['to'] - j2['ew_to']).abs().max():.2e}；首月换手 E2 {j['to'].iloc[0]:.3f} / E1 {j['ew_to'].iloc[0]:.3f}")
    (out / "check_v0_vs_e1.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- 主表
    rows = []
    for (al, vn, cn), m in M.items():
        for pn, (p0, p1) in EVAL[a.phase].items():
            s = to_p(m.loc[p0:p1])
            rf = F["rf"].reindex(s.index)
            r = dict(模型=ALGOS[al], 变体=vn, 组合=cn, 区间=pn, 月数=len(s),
                     毛夏普=sharpe(s["gross"]), 月换手=s["to"].mean(), dw换手=s["dw_to"].mean(),
                     多头名数=s["nL"].mean(), 空头名数=s["nS"].mean(),
                     年化毛收益pct=s["gross"].mean() * 1200, 净夏普_i=sharpe(s["net_i"]))
            r["alpha_毛"], r["t_毛"] = ff6(s["gross"], F)
            r["alpha_i"], r["t_i"] = ff6(s["net_i"], F)
            r["多头alpha_毛"], r["多头t_毛"] = ff6(s["RL"] - rf, F)
            r["空头alpha_毛"], r["空头t_毛"] = ff6(rf - s["RS"], F)
            if test:
                r.update(净夏普_ii=sharpe(s["net_ii"]), 净夏普_iii=sharpe(s["net_iii"]),
                         净夏普_iii_难借=sharpe(s["net_iii_htb"]),
                         年化成本ii_pct=(s["costL"] + s["costS"]).mean() * 1200,
                         年化借券费_pct=s["fee_mid"].mean() * 1200,
                         每成交1美元成本bp=float((s["costL"] + s["costS"]).sum() / (2 * s["dw_to"]).sum() * 1e4))
                r["alpha_ii"], r["t_ii"] = ff6(s["net_ii"], F)
                r["alpha_iii"], r["t_iii"] = ff6(s["net_iii"], F)
                r["alpha_iii_难借"], r["t_iii_难借"] = ff6(s["net_iii_htb"], F)
                r["多头alpha_iii"], r["多头t_iii"] = ff6(s["RL"] - rf - s["costL"], F)
                r["空头alpha_iii"], r["空头t_iii"] = ff6(rf - s["RS"] - s["costS"] - s["fee_mid"], F)
            rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(out / "summary.csv", index=False)

    # ---- 相对 V0 的差值（同一模型、同一组合方式；另加 V3(a) − V0(d) 只看"平滑"）
    kinds = ["gross", "net_i"] + (["net_ii", "net_iii"] if test else [])
    pairs = []
    for al in ALGOS:
        for vn in ["V1", "V2", "V3", "V4"]:
            for cn in ["a", "b", "c", "d"]:
                if (al, vn, cn) in M:
                    pairs.append((al, vn, cn, "V0", cn))
        pairs += [(al, "V3", "a", "V0", "d"), (al, "V4", "a", "V0", "d"), (al, "V0", "d", "V0", "a")]
    drows = []
    for al, vn, cn, bv, bc in pairs:
        A_, B_ = M[(al, vn, cn)], M[(al, bv, bc)]
        for pn, (p0, p1) in EVAL[a.phase].items():
            for k in kinds:
                dser = to_p((A_[k] - B_[k]).loc[p0:p1])
                al_, t_ = ff6(dser, F)
                drows.append(dict(模型=ALGOS[al], 比较=f"{vn}({cn}) − {bv}({bc})", 区间=pn, 口径=k,
                                  alpha差=al_, t=t_, 夏普差=sharpe(to_p(A_[k].loc[p0:p1])) - sharpe(to_p(B_[k].loc[p0:p1])),
                                  换手差=A_["to"].loc[p0:p1].mean() - B_["to"].loc[p0:p1].mean()))
    pd.DataFrame(drows).to_csv(out / "diff_vs_v0.csv", index=False)

    # ---- core_net：相关与增量
    if test:
        irows = []
        cper = {"2004-2025": ("2004-01", "2025-11"), "2010+": ("2010-01", "2025-11")}
        for (al, vn, cn), m in M.items():
            for pn, (c0, c1) in cper.items():
                for k in ["net_iii", "net_i", "gross"]:
                    y = to_p(m[k]).loc[c0:c1]
                    J = pd.concat([y.rename("y"), comp["core_net"]], axis=1).dropna()
                    al_, t_ = ff6(y, F.loc[c0:c1], comp[["core_net"]].loc[c0:c1])
                    irows.append(dict(模型=ALGOS[al], 变体=vn, 组合=cn, 区间=pn, 口径=k, 月数=len(J),
                                      与core_net相关=J.corr().iloc[0, 1], 增量alpha=al_, 增量t=t_))
        pd.DataFrame(irows).to_csv(out / "incremental.csv", index=False)
    (out / "DONE_eval").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("done")


if __name__ == "__main__":
    main()
