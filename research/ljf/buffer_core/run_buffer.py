"""按 PROTOCOL.md 计算：两部分 × {不加缓冲, 加缓冲} 的换手、只数、毛/净夏普、FF6 alpha、差值序列与判定，
以及整体策略 2010+ 的 (i)、(iii) 口径。运行前校验 PROTOCOL.md 的 sha256。

输出：buffer_table.csv、buffer_subperiods.csv、buffer_primary.csv、buffer_total.csv、buffer_monthly.csv、
      buffer_holdings_check.csv（加缓冲名单的规则自检）
"""
from __future__ import annotations
import hashlib
import resource
import numpy as np
import pandas as pd

import bc_common as BC
from bc_common import OUT, BCC, COMPONENTS, SUBPERIODS

ARMS = [("nobuf", False, "不加缓冲"), ("buf", True, "加缓冲")]
COMPS = [("core", "动量组合"), ("sc", "小盘隔夜反转")]
WINS = ["全样本", "2010+"]


def verify_protocol():
    want = (OUT / "PROTOCOL.sha256").read_text().split()[0]
    got = hashlib.sha256((OUT / "PROTOCOL.md").read_bytes()).hexdigest()
    assert got == want, f"PROTOCOL.md 已被改动：{got} != {want}"
    return got


def check_holdings(d, comp, recs, P):
    """逐月检查加缓冲名单：前 10% ⊆ 多头 ⊆ 前 20%；多头中不在前 10% 的都是上月多头；空头对称；两端不相交。"""
    sig = P["compB2"] if comp == "core" else P["sigS"]
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    bad = 0; keep_share = []; prevL = prevS = set()
    for r in recs:
        k = r["k"]; s = sig.iloc[k].values.astype(float)
        if comp == "core":
            m = d.univ.iloc[k].values & np.isfinite(s)
        else:
            mc = d.mcap.values[rpos[k]]
            m = np.isfinite(s) & np.isfinite(mc) & (mc > 0)
        idx = np.where(m)[0]
        rk = pd.Series(s[idx]).rank(method="first")
        q10 = pd.qcut(rk, 10, labels=False).values
        top10, top20 = set(idx[q10 == 9].tolist()), set(idx[q10 >= 8].tolist())
        bot10, bot20 = set(idx[q10 == 0].tolist()), set(idx[q10 <= 1].tolist())
        L, S = set(r["L"].tolist()), set(r["S"].tolist())
        ok = (top10 <= L <= top20) and (bot10 <= S <= bot20) and not (L & S) \
            and (L - top10) <= prevL and (S - bot10) <= prevS
        bad += int(not ok)
        keep_share.append((len(L - top10) / len(L), len(S - bot10) / len(S)))
        prevL, prevS = L, S
    ks = np.array(keep_share)
    return dict(部分=comp, 检查月数=len(recs), 违规月数=bad,
                多头中缓冲保留股占比_均值=float(ks[:, 0].mean()), 空头中缓冲保留股占比_均值=float(ks[:, 1].mean()))


def main():
    h = verify_protocol()
    print("PROTOCOL.md sha256 OK:", h, flush=True)
    d = BC.load_d()
    P = BC.load_panels()
    ref = pd.read_csv(COMPONENTS, index_col=0, parse_dates=True)
    R = {}            # (comp, arm) -> dict(C=..., N=...)
    hchk = []
    for comp, _ in COMPS:
        for arm, buf, _ in ARMS:
            C, recs = BC.build_arm(d, comp, buffer=buf, panels=P)
            N = BC.net_series(C, comp, f"{comp}_{arm}")
            R[(comp, arm)] = dict(C=C, N=N)
            if buf:
                hchk.append(check_holdings(d, comp, recs, P))
            del recs
            print(comp, arm, "完成", flush=True)
        # 不加缓冲一侧与开跑前核对时缓存的序列一致
        old = pd.read_pickle(BCC / f"arm_{comp}_nobuf.pkl")["N"]
        for k_ in ["gross", "net_i", "net_ii", "net_iii"]:
            assert (old[k_] - R[(comp, "nobuf")]["N"][k_]).abs().max() == 0.0
    pd.DataFrame(hchk).to_csv(OUT / "buffer_holdings_check.csv", index=False)

    # ---------------- 组成部分对比表
    rows, mon = [], {}
    for comp, clab in COMPS:
        idx_common = R[(comp, "nobuf")]["N"]["gross"].index.intersection(R[(comp, "buf")]["N"]["gross"].index)
        for arm, _, alab in ARMS:
            C, N = R[(comp, arm)]["C"], R[(comp, arm)]["N"]
            for k_ in ["gross", "net_i", "net_ii", "net_iii", "sum_abs_dw", "cost_main", "borrow_fee", "hedge_cost"]:
                mon[f"{comp}_{arm}__{k_}"] = N[k_]
            for k_ in ["ls", "lev", "beta", "cto", "nL", "nS"]:
                mon[f"{comp}_{arm}__{k_}"] = C[k_]
            for w in WINS:
                ix = BC.win(N["gross"].reindex(idx_common), w).index
                g = BC.stats_row(N["gross"].reindex(ix)); n3 = BC.stats_row(N["net_iii"].reindex(ix))
                n1 = BC.stats_row(N["net_i"].reindex(ix)); n2 = BC.stats_row(N["net_ii"].reindex(ix))
                rows.append({"部分": clab, "变体": alab, "窗口": w, "起": g["起"], "止": g["止"], "N月": g["N月"],
                             "月单边换手Σ|dw|/2": float((N["sum_abs_dw"].reindex(ix) / 2).mean()),
                             "同学口径名单换手": float(C["cto"].reindex(ix).mean()),
                             "多头只数": float(C["nL"].reindex(ix).mean()), "空头只数": float(C["nS"].reindex(ix).mean()),
                             "平均lev": float(C["lev"].reindex(ix).mean()),
                             "月均主口径成本bp": float(N["cost_main"].reindex(ix).mean() * 1e4),
                             "月均借券费bp": float(N["borrow_fee"].reindex(ix).mean() * 1e4),
                             "毛年化%": g["年化均值%"], "毛夏普": g["夏普"], "毛alpha%": g["FF6_alpha%"], "毛t": g["t(alpha)"],
                             "(i)年化%": n1["年化均值%"], "(i)夏普": n1["夏普"],
                             "(ii)年化%": n2["年化均值%"], "(ii)夏普": n2["夏普"],
                             "(iii)年化%": n3["年化均值%"], "(iii)夏普": n3["夏普"],
                             "(iii)alpha%": n3["FF6_alpha%"], "(iii)t": n3["t(alpha)"],
                             "(i)alpha%": n1["FF6_alpha%"], "(i)t": n1["t(alpha)"],
                             "(ii)alpha%": n2["FF6_alpha%"], "(ii)t": n2["t(alpha)"]})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "buffer_table.csv", index=False)
    pd.DataFrame(mon).to_csv(OUT / "buffer_monthly.csv")

    # ---------------- 子时段
    sub = []
    for comp, clab in COMPS:
        for lab, a, b in SUBPERIODS:
            r = {"部分": clab, "子时段": lab}
            for arm, _, alab in ARMS:
                N = R[(comp, arm)]["N"]
                for nm in ["gross", "net_i", "net_ii", "net_iii"]:
                    y = N[nm].loc[a:b].dropna()
                    r[f"{alab}_{nm}_夏普"] = BC.sharpe(y)
                    r[f"{alab}_{nm}_年化%"] = float(y.mean() * 1200)
                r["N月"] = len(N["net_iii"].loc[a:b].dropna())
            r["(iii)夏普不下降"] = bool(r["加缓冲_net_iii_夏普"] >= r["不加缓冲_net_iii_夏普"])
            sub.append(r)
    S = pd.DataFrame(sub)
    S.to_csv(OUT / "buffer_subperiods.csv", index=False)

    # ---------------- 主要指标与判定
    prim = []
    for comp, clab in COMPS:
        for nm, role in [("net_iii", "主要指标"), ("gross", "辅助"), ("net_i", "辅助"), ("net_ii", "辅助")]:
            dd = (R[(comp, "buf")]["N"][nm] - R[(comp, "nobuf")]["N"][nm]).dropna()
            for w in WINS:
                y = BC.win(dd, w)
                f = BC.ff6(y)
                prim.append(dict(部分=clab, 口径=nm, 角色=role if w == "全样本" else "辅助", 窗口=w,
                                 起=y.index.min().strftime("%Y-%m"), N月=len(y),
                                 差值年化均值pct=float(y.mean() * 1200), 差值alpha_pct=f["alpha年化%"], t=f["t(alpha)"]))
    PR = pd.DataFrame(prim)
    verdict = []
    for comp, clab in COMPS:
        p = PR[(PR["部分"] == clab) & (PR["角色"] == "主要指标")].iloc[0]
        c1 = bool(p["差值alpha_pct"] > 0 and p["t"] > 2)
        ss = S[S["部分"] == clab]
        c2 = bool(ss["(iii)夏普不下降"].all())
        verdict.append(dict(部分=clab, 主要指标alpha_pct=p["差值alpha_pct"], 主要指标t=p["t"], 条件1_t大于2=c1,
                            条件2_三段iii夏普均不下降=c2,
                            三段情况="；".join(f"{r['子时段']}: {r['不加缓冲_net_iii_夏普']:.2f}→{r['加缓冲_net_iii_夏普']:.2f}"
                                           for _, r in ss.iterrows()),
                            判定="建议采用" if (c1 and c2) else "不建议采用"))
    V = pd.DataFrame(verdict)
    PR.to_csv(OUT / "buffer_primary.csv", index=False)
    V.to_csv(OUT / "buffer_verdict.csv", index=False)

    # ---------------- 整体策略 2010+
    tot = []
    z = BC.stats_row(ref["total_new"].dropna().loc["2010-01-01":])
    tot.append(dict(口径="官方CSV（flat 10bp 名单口径）", 动量与小盘="原版", **z))
    tot_series = {}
    for nm, lab in [("net_i", "(i) 单边10bp"), ("net_iii", "(iii) 主口径1000万+中档借券费")]:
        for arm, _, alab in ARMS:
            y = BC.combine_total(R[("core", arm)]["N"][nm], R[("sc", arm)]["N"][nm], ref)
            tot_series[f"{nm}_{arm}"] = y
            z = BC.stats_row(y)
            r = dict(口径=lab, 动量与小盘=alab, **z)
            for sl, a, b in SUBPERIODS:
                r[f"{sl}夏普"] = BC.sharpe(y.loc[a:b])
            tot.append(r)
        dd = tot_series[f"{nm}_buf"] - tot_series[f"{nm}_nobuf"]
        f = BC.ff6(dd)
        tot.append(dict(口径=lab, 动量与小盘="差值（加缓冲−不加）", 起=dd.index.min().strftime("%Y-%m"), N月=len(dd),
                        年化均值pct=dd.mean() * 1200, FF6_alpha_pct=f["alpha年化%"], t_alpha=f["t(alpha)"]))
    TT = pd.DataFrame(tot)
    TT.to_csv(OUT / "buffer_total.csv", index=False)

    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    cols = ["部分", "变体", "窗口", "N月", "月单边换手Σ|dw|/2", "同学口径名单换手", "多头只数", "空头只数", "毛夏普", "毛alpha%", "毛t",
            "(i)夏普", "(ii)夏普", "(iii)夏普", "(iii)alpha%", "(iii)t"]
    print(T[cols].round(3).to_string(index=False))
    print(S.round(3).to_string(index=False))
    print(PR.round(3).to_string(index=False))
    print(V.to_string(index=False))
    print(TT.round(3).to_string(index=False))
    print(pd.DataFrame(hchk).to_string(index=False))
    print("峰值RSS GB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    (BCC / "RUN_OK").write_text(pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
