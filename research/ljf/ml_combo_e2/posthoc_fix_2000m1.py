"""事后修正（见 PROTOCOL_E2_AMENDMENTS.md 第 2 条）。

缺陷：capacity 缓存 attrs.pkl 在第一个调仓日 2000-01-31 的 σ63 全部缺失（它的底层数据从 2000-01-03 才开始，
凑不满 40 个日收益），costs.month_arrays 的"截面中位数填补"也就是 NaN，evaluate_e2 把这一个月的 (ii)(iii)
交易成本 fillna 成了 0。2000-01 正好是换手较高的暖启动后第一个月，所以这是一个偏向高换手变体的小缺陷。

修正：用 work_full 的同一份 CRSP 日度 tot_ret（交易所 1/2/3，与 prepare 相同），按 capacity
build_holdings.attributes 的同一公式（截至 t 的 63 个交易日、ddof=1、至少 40 个有效值）补出 2000-01-31 的 σ63；
先在 2000-04-28（attrs 已有完整 63 日窗口）上与 attrs 逐只核对。把补好的 σ 只放进内存里的 attrs 副本
（costs._A），重算各组合 2000-01 的交易成本，其余月份原样沿用 out/test/monthly.csv。
原结果文件不动；修正结果写 out/posthoc/fix_monthly.csv、fix_summary.csv、fix_diff.csv、fix_check.txt。
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from e2_common import OUT, DATA, FF5, ALGOS, VARIANTS, EVAL
from e1_common import load_features, load_labels_all
from data_loader import load_crsp
from ff6_alpha import forward_monthly_factors, regress, FACTORS
import portfolio_e2 as P

T = OUT / "test"; PH = OUT / "posthoc"; PH.mkdir(parents=True, exist_ok=True)
T0 = pd.Timestamp("2000-01-31")


def sig63_at(ret: pd.DataFrame, t: pd.Timestamp) -> pd.Series:
    i = ret.index.get_loc(t)
    rb = ret.iloc[max(i - 62, 0):i + 1].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(rb, axis=0, ddof=1)
    sd[np.isfinite(rb).sum(0) < 40] = np.nan
    return pd.Series(sd, index=ret.columns)


def to_p(s):
    s = s.copy(); s.index = pd.DatetimeIndex(s.index).to_period("M"); return s


def sharpe(r):
    r = r.dropna(); return float(r.mean() / r.std() * np.sqrt(12))


def ff6(y, F):
    g = regress(y.dropna(), F[FACTORS], 4); return g["alpha年化%"], g["t(alpha)"]


def main():
    # ---- 1. 补 σ63，并在 2000-04-28 上核对
    px = load_crsp(columns=["permno", "date", "tot_ret", "exchcd"], start="1999-06-01", end="2000-05-31", float32=True)
    px = px[px["exchcd"].isin([1, 2, 3])]
    ret = px.pivot(index="date", columns="permno", values="tot_ret").sort_index()
    A = P.attrs()
    cols = pd.Index(A["columns"]); idx = pd.DatetimeIndex(A["index"])
    tchk = pd.Timestamp("2000-04-28")
    mine = sig63_at(ret, tchk).reindex(cols).to_numpy()
    ref = A["sig63"][idx.get_loc(tchk)].astype(float)
    both = np.isfinite(mine) & np.isfinite(ref)
    chk = (f"σ63 核对 {tchk.date()}：attrs 有值 {np.isfinite(ref).sum()}，两边都有值 {both.sum()}，"
           f"一边缺失 {int((np.isfinite(mine) != np.isfinite(ref)).sum())}，最大相对差 "
           f"{np.nanmax(np.abs(mine[both] / ref[both] - 1)):.2e}")
    s0 = sig63_at(ret, T0).reindex(cols).to_numpy().astype(np.float32)
    Ap = copy.copy(A); Ap["sig63"] = A["sig63"].copy(); Ap["sig63"][idx.get_loc(T0)] = s0
    chk += f"\n2000-01-31 补出的 σ63 有值 {np.isfinite(s0).sum()} 只，截面中位数 {np.nanmedian(s0):.4f}"
    print(chk)
    P.K._A = Ap        # 只改内存中的副本；capacity 目录与缓存文件不动

    # ---- 2. 重建组合，只取 2000-01 的交易计费
    feats = load_features()[["t", "permno", "me"]]
    lab = load_labels_all("test")[["t", "permno", "fwd"]]
    ex = pd.read_parquet(DATA / "extra.parquet", columns=["t", "permno", "nyse", "alive_next"])
    df = pd.read_parquet(T / "preds.parquet").merge(feats, on=["t", "permno"]).merge(
        lab, on=["t", "permno"], how="left").merge(ex, on=["t", "permno"])
    df = df[(df["t"] >= "1999-01-01") & (df["t"] <= "2000-01-31")].sort_values(["t", "permno"]).reset_index(drop=True)
    M = pd.read_csv(T / "monthly.csv", header=[0, 1], index_col=0, parse_dates=True)
    fix_rows = []
    for al in ALGOS:
        for vn, (spec, slow) in VARIANTS.items():
            col = f"{al}_{spec}"
            if slow:
                df["_s"] = P.smooth_scores(df, col); sc = "_s"; cons = [("a", "a", True), ("b", "b", True), ("c", "c", True)]
            else:
                sc = col; cons = [("a", "a", False), ("b", "b", False), ("c", "c", False), ("d", "a", True)]
            for cn, kind, buf in cons:
                m, (tL, tS, _) = P.run_construction(df, sc, kind, buf, keep_trades=True)
                k = f"{al}|{vn}|{cn}"
                assert abs(m.loc[T0, "gross"] - M.loc[T0, (k, "gross")]) < 1e-12
                cL, _ = P.capacity_cost([x for x in tL if x[0] == T0], 1e7)
                cS, _ = P.capacity_cost([x for x in tS if x[0] == T0], 1e7)
                M.loc[T0, (k, "costL")] = float(cL.loc[T0]); M.loc[T0, (k, "costS")] = float(cS.loc[T0])
                M.loc[T0, (k, "net_ii")] = M.loc[T0, (k, "gross")] - M.loc[T0, (k, "costL")] - M.loc[T0, (k, "costS")]
                M.loc[T0, (k, "net_iii")] = M.loc[T0, (k, "net_ii")] - M.loc[T0, (k, "fee_mid")]
                M.loc[T0, (k, "net_iii_htb")] = M.loc[T0, (k, "net_ii")] - M.loc[T0, (k, "fee_htb")]
                fix_rows.append(dict(序列=k, 换手_2000_01=M.loc[T0, (k, "to")],
                                     补上的成本_2000_01_pct=(M.loc[T0, (k, "costL")] + M.loc[T0, (k, "costS")]) * 100))
    M.to_csv(PH / "fix_monthly.csv")
    fr = pd.DataFrame(fix_rows); fr.to_csv(PH / "fix_2000m1_costs.csv", index=False)
    chk += f"\n2000-01 补上的单月成本：{fr['补上的成本_2000_01_pct'].min():.2f}% 到 {fr['补上的成本_2000_01_pct'].max():.2f}%"
    (PH / "fix_check.txt").write_text(chk + "\n")

    # ---- 3. 用修正后的逐月序列重算 2000–2025 段（2010+ 不受影响，照抄重算以便同表）
    ffd = pd.read_parquet(FF5, columns=["date"])["date"]
    rebal = pd.DatetimeIndex(ffd.groupby(ffd.dt.to_period("M")).max().values)
    F = to_p(forward_monthly_factors(FF5, rebal[rebal >= "1999-01-01"]))
    keys = list(dict.fromkeys(M.columns.get_level_values(0)))
    rows = []
    for k in keys:
        al, vn, cn = k.split("|")
        for pn, (p0, p1) in EVAL["test"].items():
            s = to_p(M[k].loc[p0:p1]); rf = F["rf"].reindex(s.index)
            r = dict(模型=ALGOS[al], 变体=vn, 组合=cn, 区间=pn, 月数=len(s), 毛夏普=sharpe(s["gross"]), 月换手=s["to"].mean(),
                     净夏普_i=sharpe(s["net_i"]), 净夏普_ii=sharpe(s["net_ii"]), 净夏普_iii=sharpe(s["net_iii"]),
                     年化成本ii_pct=(s["costL"] + s["costS"]).mean() * 1200)
            for nm, y in [("毛", s["gross"]), ("ii", s["net_ii"]), ("iii", s["net_iii"]), ("iii_难借", s["net_iii_htb"]),
                          ("多头iii", s["RL"] - rf - s["costL"]), ("空头iii", rf - s["RS"] - s["costS"] - s["fee_mid"])]:
                r[f"alpha_{nm}"], r[f"t_{nm}"] = ff6(y, F)
            rows.append(r)
    pd.DataFrame(rows).to_csv(PH / "fix_summary.csv", index=False)
    drows = []
    for al in ALGOS:
        pairs = [(f"{al}|{v}|{c}", f"{al}|V0|{c}") for v in ["V1", "V2", "V3", "V4"] for c in "abcd" if f"{al}|{v}|{c}" in keys]
        pairs += [(f"{al}|V0|d", f"{al}|V0|a"), (f"{al}|V3|a", f"{al}|V0|d"), (f"{al}|V4|a", f"{al}|V0|d")]
        for a_, b_ in pairs:
            for pn, (p0, p1) in EVAL["test"].items():
                for kc in ["gross", "net_i", "net_ii", "net_iii"]:
                    d = to_p((M[a_][kc] - M[b_][kc]).loc[p0:p1])
                    al_, t_ = ff6(d, F)
                    nm = lambda s: f"{s.split('|')[1]}({s.split('|')[2]})"
                    drows.append(dict(模型=ALGOS[al], 比较=f"{nm(a_)} − {nm(b_)}", 区间=pn, 口径=kc, alpha差=al_, t=t_))
    D = pd.DataFrame(drows); D.to_csv(PH / "fix_diff.csv", index=False)
    # 敏感性：2000–2025 段去掉建仓月 2000-01（持有期 2000 年 2 月，单月极端）后的差值
    erows = []
    for al in ALGOS:
        for a_, b_ in [(f"{al}|V{v}|a", f"{al}|V0|a") for v in "1234"] + [(f"{al}|V0|d", f"{al}|V0|a")]:
            for kc in ["gross", "net_iii"]:
                d = to_p((M[a_][kc] - M[b_][kc]).loc["2000-02-01":"2025-11-30"])
                al_, t_ = ff6(d, F)
                erows.append(dict(模型=ALGOS[al], 比较=f"{a_.split('|')[1]}(a) − {b_.split('|')[1]}({b_.split('|')[2]})"
                                  if a_.split('|')[2] == "a" else f"V0(d) − V0(a)", 区间="2000-02..2025-11", 口径=kc,
                                  alpha差=al_, t=t_))
    pd.DataFrame(erows).to_csv(PH / "fix_diff_excl_2000m1.csv", index=False)
    print(pd.DataFrame(erows).round(2).to_string(index=False))
    print(D[(D.口径 == "net_iii") & (D.模型 == "LightGBM")].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
