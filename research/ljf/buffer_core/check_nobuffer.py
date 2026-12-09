"""开跑前核对（只算不加缓冲的一侧，不计算任何加缓冲的数字）：

1. 用替换后的选股（Picker(buffer=False)）重建两部分，与官方 new_baseline_components.csv 逐月比对；
2. 与 capacity 缓存 comp_core_ew / comp_sc_ew 的名单、毛收益、逐月 Σ|dw| 逐项比对；
3. (i) 10bp 净收益与 capacity/vw_monthly.csv 的 *_net_flat10 比对；
4. (ii) 1000 万美元主口径净收益与 capacity/cap_net_10m_monthly.csv 比对；
5. 中档借券费与 capacity/borrow_fee_monthly.csv 比对；
6. 整体策略 2010+ 在 (i) 口径下（wq40、IPCA 用 CSV）应复现 capacity/summary_table.csv 第 1b 行；
7. 记录各部分的起止月份（窗口事实）。
输出：check_nobuffer.csv、check_nobuffer_windows.csv；缓存 buffer_cache/arm_{core,sc}_nobuf.pkl
"""
from __future__ import annotations
import numpy as np
import pandas as pd

import bc_common as BC
from bc_common import OUT, BCC, COMPONENTS, C10, CC


def maxerr(a, b):
    a = pd.Series(a); b = pd.Series(b)
    ok = a.reindex(b.index).notna() & b.notna()
    return int(b.notna().sum()), int(ok.sum()), float((a.reindex(b.index) - b)[ok].abs().max())


def main():
    d = BC.load_d()
    P = BC.load_panels()
    ref = pd.read_csv(COMPONENTS, index_col=0, parse_dates=True)
    vw = pd.read_csv(BC.CAPDIR / "vw_monthly.csv", index_col=0, parse_dates=True)
    n10 = pd.read_csv(BC.CAPDIR / "cap_net_10m_monthly.csv", index_col=0, parse_dates=True)
    fee = pd.read_csv(BC.CAPDIR / "borrow_fee_monthly.csv", index_col=0, parse_dates=True)
    rows, wins = [], []
    nets = {}
    for comp, capname in [("core", "core_ew"), ("sc", "sc_ew")]:
        C, recs = BC.build_arm(d, comp, buffer=False, panels=P)
        N = BC.net_series(C, comp, f"{comp}_nobuf")
        nets[comp] = N
        pd.to_pickle(dict(C=C, N=N), BCC / f"arm_{comp}_nobuf.pkl")
        # 1. 官方 CSV
        if comp == "core":
            cm = C["comp"] - 2 * C10 * C["cto"] * C["lev"]
            pairs = [(C["ls"], "core_gross_unhedged"), (C["lev"], "core_lev"), (C["beta"], "core_beta"),
                     (C["cto"], "core_turnover"), (cm, "core_net")]
        else:
            pairs = [(C["ls"] - 2 * C10 * C["cto"], "smallcap_on_rev_net")]
        for mine, col in pairs:
            n, m, e = maxerr(mine, ref[col])
            rows.append(dict(核对="官方CSV", 部分=comp, 对象=col, 参照月数=n, 共同月数=m, 最大绝对误差=e))
        # 2. capacity 缓存
        Cc = CC.load_c(f"comp_{capname}")
        same_names = all(np.array_equal(a[1], b[1]) for a, b in zip(C["longs"], Cc["longs"])) and \
            all(np.array_equal(a[1], b[1]) for a, b in zip(C["shorts_full"], Cc["shorts_full"])) and \
            len(C["longs"]) == len(Cc["longs"])
        rows.append(dict(核对="capacity缓存", 部分=comp, 对象="逐月多空名单完全相同", 参照月数=len(Cc["longs"]),
                         共同月数=len(C["longs"]), 最大绝对误差=0.0 if same_names else np.nan))
        for key in ["ls", "comp", "lev", "beta"]:
            n, m, e = maxerr(C[key], Cc[key])
            rows.append(dict(核对="capacity缓存", 部分=comp, 对象=key, 参照月数=n, 共同月数=m, 最大绝对误差=e))
        sdw_c = pd.Series({t: float(np.abs(dw).sum()) for t, _, dw in Cc["trades"]})
        n, m, e = maxerr(N["sum_abs_dw"], sdw_c)
        rows.append(dict(核对="capacity缓存", 部分=comp, 对象="Σ|dw|", 参照月数=n, 共同月数=m, 最大绝对误差=e))
        # 3-5. capacity 的净收益与借券费
        for mine, ser, lab in [(N["net_i"], vw[f"{capname}__net_flat10"], "(i) vs vw_monthly net_flat10"),
                               (N["net_ii"], n10[f"{capname}|主口径Y=0.5|1e7"], "(ii) vs cap_net_10m_monthly 主口径1e7"),
                               (N["borrow_fee"], fee[f"{capname}|{BC.SCEN_MID}"], "中档借券费 vs borrow_fee_monthly")]:
            n, m, e = maxerr(mine, ser.dropna())
            rows.append(dict(核对="capacity结果", 部分=comp, 对象=lab, 参照月数=n, 共同月数=m, 最大绝对误差=e))
        # 7. 窗口事实
        for nm in ["gross", "net_iii"]:
            y = N[nm].dropna()
            wins.append(dict(部分=comp, 序列=nm, 起=y.index.min().strftime("%Y-%m"), 止=y.index.max().strftime("%Y-%m"),
                             N月=len(y), 首个选股月=d.rebal[C["first_k"]].strftime("%Y-%m"), 选股月数=C["n_recs"]))
        print(comp, "完成", flush=True)
    # 6. 整体策略 (i)
    tot = BC.combine_total(nets["core"]["net_i"], nets["sc"]["net_i"], ref)
    z = BC.stats_row(tot)
    st = pd.read_csv(BC.CAPDIR / "summary_table.csv")
    r1b = st[st["口径"].str.startswith("1b")].iloc[0]
    rows.append(dict(核对="capacity结果", 部分="整体2010+", 对象=f"(i) 夏普 {z['夏普']:.4f} vs 1b {r1b['2010+夏普']:.4f}",
                     参照月数=int(r1b["N月(2010+)"]), 共同月数=z["N月"], 最大绝对误差=abs(z["夏普"] - r1b["2010+夏普"])))
    rows.append(dict(核对="capacity结果", 部分="整体2010+", 对象=f"(i) alpha {z['FF6_alpha%']:.4f} vs 1b {r1b['2010+FF6_alpha%']:.4f}",
                     参照月数=int(r1b["N月(2010+)"]), 共同月数=z["N月"], 最大绝对误差=abs(z["FF6_alpha%"] - r1b["2010+FF6_alpha%"])))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "check_nobuffer.csv", index=False)
    W = pd.DataFrame(wins)
    W.to_csv(OUT / "check_nobuffer_windows.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print(T.to_string(index=False))
    print(W.to_string(index=False))
    (BCC / "CHECK_NOBUF_OK").write_text(pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
