"""第 2 步：主窗口（work_legacy 数据，2000–2025）上按 PROTOCOL.md 评价盈利动量。

用法：
  python 02_evaluate.py --dry     调试：所有盈利动量信号换成安慰剂 12-1 动量 z（zm），输出只写 scratch/em_cache/dry/；
                                  用来核对 (e) 复现官方 core_net、buffer_core 的 (i)/(iii)、improved_combo 的 D 行，
                                  以及"(c) 在安慰剂下 ≡ (e)"。不产生任何盈利动量的收益数字。
  python 02_evaluate.py           正式运行，只允许一次（FORMAL_STARTED 存在即拒绝）。
所有引擎只读复用：
  选股、买入持有、36 月 beta 对冲、目标波动率：capacity/build_holdings（经 buffer_core/bc_common.build_arm），
    与同学 buyhold_core_monthly / hedge_series / realized_vol 同口径（capacity 检查 1）；
  逆波动合成：sota_additions.iv3_weights（36 月、上限 0.6）；单信号多空：momentum_targetvol.build_ls；
  成本：同学 10bp（2×10bp×名单换手×杠杆）；现实口径 = bc_common.net_series 的 (iii)
    （总资金 1000 万美元 × 0.448，半价差 + 0.5·σ·√参与率，期货成本，中档借券费）；
  FF6：mechanism/common.ff6（FF5+UMD，(t,t+1] 复利，NW 滞后 4）。
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
A = Path("/path/to/quant_lab/class/analysis")
sys.path.insert(0, str(A / "buffer_core"))
import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
import bc_common as BC        # noqa: E402  （会导入 capacity 与 mechanism 的公用模块）
from common import load_d, load_panel, ff6, ff_monthly, nw_reg, COMPONENTS, C10   # noqa: E402
from momentum_targetvol import build_ls   # noqa: E402
from sota_additions import iv3_weights    # noqa: E402

SCR = Path("/tmp/ljf/scratchpad")
EMC = SCR / "em_cache"
T0 = time.time()

CRASH_MAIN = ["2001-01", "2009-03", "2009-04", "2009-05", "2016-03", "2020-04", "2020-11", "2023-01",
              # momentum_crash/worst_months.csv：UMD 最差 10 个月与 core 毛收益最差 10 个月中落在 2000–2025 的
              "2002-11", "2008-01", "2008-07", "2012-01", "2015-04", "2019-09"]
SUBP = [("2004-09", "2004-01-01", "2009-12-31"), ("2010-15", "2010-01-01", "2015-12-31"),
        ("2016-20", "2016-01-01", "2020-12-31"), ("2021-25", "2021-01-01", "2025-12-31")]
LABEL = {"a": "(a) EM 单独", "b": "(b) EM 控制过去表现", "c": "(c) 替换：EM 换掉 12-1 动量", "d": "(d) 补充：EM 作第四个信号",
         "e": "(e) 现状 core", "p": "价格动量 12-1 单独", "x_sue": "附：SUE 单独", "x_car3": "附：CAR3 单独",
         "x_bsue": "附：SUE 控制过去表现", "x_bres": "附：EM 对动量残差化"}
ORDER = ["a", "b", "c", "d", "e", "p", "x_sue", "x_car3", "x_bsue", "x_bres"]


def log(m):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:6.0f}s 峰值RSS {rss:5.1f}GB] {m}", flush=True)


def check_protocol():
    h = hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
    reg = (HERE / "PROTOCOL.sha256").read_text().split()[0]
    if h != reg:
        raise SystemExit(f"PROTOCOL.md 已被改动：{h} != {reg}")
    return h


def stats(y: pd.Series) -> dict:
    y = y.dropna()
    if len(y) < 24:
        return {"起": None, "N月": len(y)}
    ann, vol = y.mean() * 12, y.std() * np.sqrt(12)
    c = (1 + y).cumprod()
    f = ff6(y)
    return {"起": y.index.min().strftime("%Y-%m"), "止": y.index.max().strftime("%Y-%m"), "N月": len(y),
            "年化%": ann * 100, "波动%": vol * 100, "夏普": ann / vol, "最大回撤%": float((c / c.cummax() - 1).min() * 100),
            "FF6_alpha%": f["alpha年化%"], "t": f["t(alpha)"], "b_umd": f["b_umd"]}


def sharpe(y):
    y = y.dropna()
    return float(y.mean() / y.std() * np.sqrt(12)) if len(y) > 12 else np.nan


def moments(y: pd.Series) -> dict:
    """Novy-Marx Table 5 口径：波动、偏度、超额峰度、最大损失（自然波动 / 缩放到 10% 年化波动）、夏普。"""
    y = y.dropna()
    vol = y.std() * np.sqrt(12)
    def mdd(z):
        c = (1 + z).cumprod(); return float((c / c.cummax() - 1).min() * 100)
    return {"N月": len(y), "年化均值%": y.mean() * 1200, "波动%": vol * 100, "偏度": float(y.skew()),
            "超额峰度": float(y.kurt()), "最大损失%(自然波动)": mdd(y), "最大损失%(缩放到10%波动)": mdd(y * 0.10 / vol),
            "最差月%": float(y.min() * 100), "夏普": y.mean() * 12 / vol}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    ph = check_protocol()
    out = (EMC / "dry") if a.dry else HERE
    out.mkdir(parents=True, exist_ok=True)
    if not a.dry:
        flag = HERE / "FORMAL_STARTED"
        if flag.exists():
            raise SystemExit("正式运行已经开始过一次，协议只允许运行一次。")
        flag.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + " " + ph)
    log(f"protocol {ph}  dry={a.dry}")

    d = load_d()
    zm, zi, zh52, compB2 = (load_panel(k) for k in ["zm", "zi", "zh52", "compB2"])
    sg = {k: pd.read_pickle(EMC / "legacy" / f"sig_{k}.pkl") for k in ["zEM", "cEM", "zEMr", "zSUE", "zCAR3", "cSUE"]}
    if a.dry:
        sg = {k: zm.copy() for k in sg}          # 安慰剂：不看任何盈利动量结果
    for k in sg:
        assert sg[k].index.equals(d.rebal) and sg[k].columns.equals(d.close.columns), k
    zEM = sg["zEM"]

    _, ls_m, _ = build_ls(d, zm); _, ls_i, _ = build_ls(d, zi); _, ls_h, _ = build_ls(d, zh52)
    _, ls_em, _ = build_ls(d, zEM)
    w3 = iv3_weights({"m": ls_m, "i": ls_i, "h": ls_h}, 36, 0.6)
    e_re = zm.mul(w3["m"], axis=0) + zi.fillna(0).mul(w3["i"], axis=0) + zh52.fillna(0).mul(w3["h"], axis=0)
    err_b2 = float((e_re - compB2).abs().max().max())
    w3c = iv3_weights({"em": ls_em, "i": ls_i, "h": ls_h}, 36, 0.6)
    compC = (zEM.fillna(0).mul(w3c["em"], axis=0) + zi.fillna(0).mul(w3c["i"], axis=0)
             + zh52.fillna(0).mul(w3c["h"], axis=0)).where(zm.notna())
    w4 = iv3_weights({"m": ls_m, "i": ls_i, "h": ls_h, "em": ls_em}, 36, 0.6)
    compD = (zm.mul(w4["m"], axis=0) + zi.fillna(0).mul(w4["i"], axis=0) + zh52.fillna(0).mul(w4["h"], axis=0)
             + zEM.fillna(0).mul(w4["em"], axis=0))
    pd.DataFrame({**{f"core_{k}": v for k, v in w3.items()}, **{f"c_{k}": v for k, v in w3c.items()},
                  **{f"d_{k}": v for k, v in w4.items()}}).to_csv(out / "weights_monthly.csv")
    log(f"合成完成；重算 compB2 与缓存最大差 {err_b2:.2e}")
    sigs = {"a": zEM, "b": sg["cEM"], "c": compC, "d": compD, "e": compB2, "p": zm,
            "x_sue": sg["zSUE"], "x_car3": sg["zCAR3"], "x_bsue": sg["cSUE"], "x_bres": sg["zEMr"]}
    nsort = pd.DataFrame({k: (d.univ & v.notna()).sum(axis=1) for k, v in sigs.items()})
    nsort.to_csv(out / "sortable_names.csv")

    M = {}
    for k in ORDER:
        C, recs = BC.build_arm(d, "core", False, {"compB2": sigs[k]})
        ns = BC.net_series(C, "core", f"em_{k}")
        net10 = C["comp"] - 2 * C10 * C["cto"].reindex(C["comp"].index).fillna(0) * C["lev"]
        for col, s in [("gross_ls", C["ls"]), ("lev", C["lev"]), ("beta", C["beta"]), ("cto", C["cto"]),
                       ("sum_abs_dw", ns["sum_abs_dw"]), ("net10", net10), ("net_i", ns["net_i"]),
                       ("net_iii", ns["net_iii"]), ("cost_main", ns["cost_main"]), ("borrow_fee", ns["borrow_fee"]),
                       ("nL", C["nL"]), ("nS", C["nS"])]:
            M[f"{k}__{col}"] = s
        log(f"{k} 完成：毛序列 {C['ls'].index.min().date()} 起，净序列 {net10.dropna().index.min().date()} 起")
        del C, recs, ns; gc.collect()
    M = pd.DataFrame(M)
    M["protocol_sha256"] = ph
    M.to_csv(out / "monthly_series.csv")

    # ---------------- 复现核对
    ref = pd.read_csv(COMPONENTS, index_col=0, parse_dates=True)
    buf = pd.read_csv(A / "buffer_core/buffer_monthly.csv", index_col=0, parse_dates=True)
    chk = []
    for mine, theirs, src in [("e__net10", "core_net", ref), ("e__gross_ls", "core_gross_unhedged", ref),
                              ("e__lev", "core_lev", ref), ("e__beta", "core_beta", ref), ("e__cto", "core_turnover", ref),
                              ("e__net_i", "core_nobuf__net_i", buf), ("e__net_iii", "core_nobuf__net_iii", buf)]:
        b = src[theirs]; x = M[mine].reindex(b.index); ok = x.notna() & b.notna()
        chk.append(dict(本文=mine, 参照=theirs, 共同月数=int(ok.sum()), 参照月数=int(b.notna().sum()),
                        最大绝对误差=float((x - b)[ok].abs().max())))
    chk.append(dict(本文="重算 compB2", 参照="mech_cache compB2", 最大绝对误差=err_b2))
    if a.dry:
        for col in ["net10", "net_iii", "gross_ls"]:
            x, y = M[f"c__{col}"], M[f"e__{col}"]; ok = x.notna() | y.notna()
            chk.append(dict(本文=f"安慰剂 (c) {col}", 参照=f"(e) {col}", 共同月数=int(ok.sum()),
                            最大绝对误差=float((x - y)[ok].abs().max())))

    # ---------------- 结果总表
    net_ok = M[[f"{k}__net10" for k in "abcde"]].dropna()
    common = net_ok.index
    rows = []
    for k in ORDER:
        for cost, col in [("10bp", "net10"), ("现实(iii)", "net_iii")]:
            s = M[f"{k}__{col}"]
            for w, y in [("各自全窗口", s), ("共同窗口", s.reindex(common)), ("2010+", s.reindex(common).loc["2010-01-01":])]:
                r = stats(y); r.update(版本=LABEL[k], 代号=k, 成本=cost, 窗口=w)
                yy = M[f"{k}__net10"].reindex(common)
                r["与价格动量相关(10bp,共同窗口)"] = float(yy.corr(M["p__net10"].reindex(common)))
                r["与core相关(10bp,共同窗口)"] = float(yy.corr(M["e__net10"].reindex(common)))
                win_idx = y.dropna().index
                r["名单换手月均"] = float(M[f"{k}__cto"].reindex(win_idx).mean())
                r["实际单边换手月均(Σ|dw|/2)"] = float(M[f"{k}__sum_abs_dw"].reindex(win_idx).mean() / 2)
                r["平均杠杆"] = float(M[f"{k}__lev"].reindex(win_idx).mean())
                r["月均现实成本bp"] = float(M[f"{k}__cost_main"].reindex(win_idx).mean() * 1e4)
                rows.append(r)
    T1 = pd.DataFrame(rows)
    T1["protocol_sha256"] = ph
    T1.to_csv(out / "results_table.csv", index=False)

    # ---------------- 主要指标：(c)−(e)、(d)−(e) 差值序列的 FF6 alpha
    prim = []
    for k in ["c", "d"]:
        for cost, col in [("现实(iii)", "net_iii"), ("10bp", "net10")]:
            dd = (M[f"{k}__{col}"] - M[f"e__{col}"]).reindex(common)
            for w, y in [("共同窗口", dd), ("2010+", dd.loc["2010-01-01":])]:
                f = ff6(y); mt = nw_reg(y.dropna(), None, 4)
                prim.append(dict(比较=f"{LABEL[k]} − (e)", 成本=cost, 窗口=w, N月=f["N月"],
                                 差值年化均值pct=y.mean() * 1200, 均值t=float(mt.tvalues.iloc[0]),
                                 FF6_alpha年化pct=f["alpha年化%"], t_alpha=f["t(alpha)"],
                                 主要指标=(cost == "现实(iii)" and w == "共同窗口")))
    T2 = pd.DataFrame(prim); T2["protocol_sha256"] = ph
    T2.to_csv(out / "primary_metric.csv", index=False)

    # ---------------- 子时段夏普
    sub = []
    for k in ORDER:
        for cost, col in [("现实(iii)", "net_iii"), ("10bp", "net10")]:
            s = M[f"{k}__{col}"].reindex(common)
            r = {"版本": LABEL[k], "代号": k, "成本": cost}
            for lab, a0, b0 in SUBP:
                r[f"夏普{lab}"] = sharpe(s.loc[a0:b0])
            sub.append(r)
    T3 = pd.DataFrame(sub); T3["protocol_sha256"] = ph
    T3.to_csv(out / "subperiod_sharpe.csv", index=False)

    # ---------------- 崩溃月份
    F = ff_monthly()
    crash = []
    for hm in CRASH_MAIN:
        p_ = pd.Period(hm, "M")
        cand = [t for t in d.rebal if (t.to_period("M") + 1) == p_]
        t = cand[0]
        r = {"持有月": hm, "建仓日t": t.date(), "UMD%": F["umd"].get(t, np.nan) * 100, "市场超额%": F["mktrf"].get(t, np.nan) * 100}
        for k in ORDER:
            for col, lab in [("gross_ls", "毛多空"), ("net10", "净10bp"), ("net_iii", "净现实")]:
                r[f"{k}|{lab}"] = M[f"{k}__{col}"].get(t, np.nan) * 100
        crash.append(r)
    T4 = pd.DataFrame(crash)
    have = T4[[f"{k}|净现实" for k in "cde"]].notna().all(axis=1)
    mrow = {"持有月": f"均值（(c)(d)(e) 净现实都有的 {int(have.sum())} 个月）"}
    for c in T4.columns[4:]:
        mrow[c] = T4.loc[have, c].mean()
    have_g = T4[[f"{k}|毛多空" for k in ORDER]].notna().all(axis=1)
    grow = {"持有月": f"均值（全部版本毛多空都有的 {int(have_g.sum())} 个月）"}
    for c in T4.columns[4:]:
        grow[c] = T4.loc[have_g, c].mean()
    T4 = pd.concat([T4, pd.DataFrame([mrow, grow])], ignore_index=True)
    T4["protocol_sha256"] = ph
    T4.to_csv(out / "crash_months.csv", index=False)

    # ---------------- Novy-Marx 复现：高阶矩（毛多空）与张成回归
    gcols = ["p", "a", "b", "x_sue", "x_bsue", "x_car3", "x_bres", "e"]
    G = pd.DataFrame({k: M[f"{k}__gross_ls"] for k in gcols}).dropna()
    mom_rows = []
    for k in gcols:
        r = moments(G[k]); r.update(版本=LABEL[k], 代号=k, 窗口=f"{G.index.min():%Y-%m}..{G.index.max():%Y-%m}")
        mom_rows.append(r)
    for x, y in [("b", "a"), ("x_bsue", "x_sue")]:
        dd = G[x] - G[y]; mt = nw_reg(dd, None, 4)
        mom_rows.append({"版本": f"均值差 {LABEL[x]} − {LABEL[y]}", "年化均值%": dd.mean() * 1200,
                         "均值差t": float(mt.tvalues.iloc[0]), "N月": len(dd)})
    T5 = pd.DataFrame(mom_rows); T5["protocol_sha256"] = ph
    T5.to_csv(out / "novymarx_moments.csv", index=False)

    F3 = F[["mktrf", "smb", "hml"]]
    span = []
    for y, xs in [("p", ["x_sue", "x_car3"]), ("p", ["a"]), ("a", ["p"]), ("b", ["p"]), ("x_sue", ["p"]),
                  ("x_bsue", ["p", "x_sue"]), ("x_car3", ["p"])]:
        X = pd.concat([F3, G[xs]], axis=1).reindex(G.index)
        res = nw_reg(G[y], X, 4)
        r = {"因变量": LABEL[y], "解释变量": "FF3 + " + " + ".join(LABEL[x] for x in xs), "N月": int(res.nobs),
             "alpha月%": res.params["const"] * 100, "t(alpha)": res.tvalues["const"], "R2": res.rsquared}
        for x in xs:
            r[f"系数[{LABEL[x]}]"] = res.params[x]; r[f"t[{LABEL[x]}]"] = res.tvalues[x]
        span.append(r)
    T6 = pd.DataFrame(span); T6["protocol_sha256"] = ph
    T6.to_csv(out / "novymarx_spanning.csv", index=False)

    # ---------------- 整体策略（improved_combo/compare.py 的 D 结构：去 WQ40 + 熊市动量减半 + 小盘缓冲）
    mc = pd.read_csv(A / "momentum_crash/monthly_series.csv", index_col=0, parse_dates=True)
    cap = pd.read_csv(A / "capacity/cap_net_10m_monthly.csv", index_col=0, parse_dates=True)
    bor = pd.read_csv(A / "capacity/borrow_fee_monthly.csv", index_col=0, parse_dates=True)
    idx = ref["total_new"].dropna().index
    ratio = (mc["w_core_V2"] / mc["w_core_V0"]).reindex(idx)
    dm_cost = 2 * 0.001 * ratio.diff().abs().fillna(0)
    ip = ref["ipca_olsmu_net"].reindex(idx)
    WQ = {"i": ref["wq40_net"].reindex(idx),
          "iii": (cap["wq40_ew|主口径Y=0.5|1e7"] - bor["wq40_ew|中：大0.35%/中1%/小2%"]).reindex(idx)}
    def orig_A(cost):
        return (.448 * buf[f"core_nobuf__net_{cost}"].reindex(idx) + .192 * buf[f"sc_nobuf__net_{cost}"].reindex(idx)
                + .16 * WQ[cost] + .20 * ip)
    target = orig_A("i").std()
    w = {"c": .448 / .84, "s": .192 / .84, "i": .20 / .84}
    Fx = pd.read_csv(A / "improved_combo/improved_vs_original_2010.csv")
    tot, tot_m = [], {}
    for cost in ["i", "iii"]:
        for k in ["e", "c", "d"]:
            core = M[f"{k}__net_{cost}"].reindex(idx) * ratio - dm_cost
            r = w["c"] * core + w["s"] * buf[f"sc_buf__net_{cost}"].reindex(idx) + w["i"] * ip
            r = r * target / r.std()
            tot_m[f"total_{k}_{cost}"] = r
            c_ = (1 + r).cumprod(); f6 = ff6(r)
            row = {"成本口径": cost, "版本": f"整体策略（core 用 {LABEL[k]}）", "N月": len(r.dropna()), "夏普": sharpe(r),
                   "年化%": r.mean() * 1200, "最大回撤%": float((c_ / c_.cummax() - 1).min() * 100),
                   "FF6_alpha%": f6["alpha年化%"], "t": f6["t(alpha)"]}
            for lab, a0, b0 in SUBP[1:]:
                row[f"夏普{lab}"] = sharpe(r.loc[a0:b0])
            if k != "e":
                dd = r - tot_m[f"total_e_{cost}"]; fd = ff6(dd)
                row["相对(e)差值FF6_alpha%"] = fd["alpha年化%"]; row["相对(e)差值t"] = fd["t(alpha)"]
            tot.append(row)
        ref_D = Fx[(Fx["成本口径"] == cost) & Fx["版本"].str.startswith("D ")].iloc[0]
        chk.append(dict(本文=f"整体策略 (e) 夏普 {cost}", 参照="improved_vs_original_2010.csv D 行",
                        最大绝对误差=abs(sharpe(tot_m[f"total_e_{cost}"]) - ref_D["夏普"])))
    T7 = pd.DataFrame(tot); T7["protocol_sha256"] = ph
    T7.to_csv(out / "total_strategy_2010.csv", index=False)
    pd.DataFrame(tot_m).to_csv(out / "total_strategy_monthly.csv")

    CK = pd.DataFrame(chk); CK["protocol_sha256"] = ph
    CK.to_csv(out / "reproduction_checks.csv", index=False)

    # ---------------- 判定
    ver = []
    crash_mean = T4.iloc[-2]
    for k in ["c", "d"]:
        p0 = T2[(T2["比较"].str.startswith(LABEL[k])) & T2["主要指标"]].iloc[0]
        s_k = T3[(T3["代号"] == k) & (T3["成本"] == "现实(iii)")].iloc[0]
        s_e = T3[(T3["代号"] == "e") & (T3["成本"] == "现实(iii)")].iloc[0]
        sub_ok = all(s_k[f"夏普{lab}"] >= s_e[f"夏普{lab}"] for lab in ["2010-15", "2016-20", "2021-25"])
        cr_ok = crash_mean[f"{k}|净现实"] > crash_mean["e|净现实"]
        ver.append({"版本": LABEL[k], "主要指标 t": p0["t_alpha"], "t>2": bool(p0["t_alpha"] > 2),
                    "崩溃月均值(净现实)": crash_mean[f"{k}|净现实"], "(e) 崩溃月均值": crash_mean["e|净现实"],
                    "崩溃月改善": bool(cr_ok),
                    **{f"夏普{lab} 本/现状": f"{s_k[f'夏普{lab}']:.3f}/{s_e[f'夏普{lab}']:.3f}" for lab in ["2010-15", "2016-20", "2021-25"]},
                    "三段都不下降": bool(sub_ok),
                    "判定": "建议采用" if (p0["t_alpha"] > 2 and cr_ok and sub_ok) else "不建议采用"})
    V = pd.DataFrame(ver); V["protocol_sha256"] = ph
    V.to_csv(out / "verdict.csv", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(CK.to_string(index=False), flush=True)
    if not a.dry:
        print(V.to_string(index=False), flush=True)
        (HERE / "FORMAL_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + " " + ph)
    else:
        (out / "DRY_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("完成")


if __name__ == "__main__":
    main()
