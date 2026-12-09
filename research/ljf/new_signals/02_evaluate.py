"""按 PROTOCOL.md 第 3–6 节评价 5 个信号。

用法：
  python -B 02_evaluate.py --debug   用非目标信号（12-1 动量）调试流水线，输出到 scratchpad，不产生正式结果
  python -B 02_evaluate.py           正式运行（只运行一次），输出到本目录
"""
from __future__ import annotations
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/path/to/quant_lab/class/work_legacy")
sys.path.insert(0, "/path/to/quant_lab/class/analysis")
from factors import FactorData, prepare, raw_momentum  # noqa: E402
from factor_eval import forward_returns, _leg_to  # noqa: E402
from execution_capacity import ls_names2  # noqa: E402
from ff6_alpha import forward_monthly_factors, regress, FACTORS  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = Path("/tmp/ljf/scratchpad/newsig_cache")
COMP = "/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv"
FF5 = "/path/to/quant_lab/class/data_views/full/Compustat/raw/ff_fivefactors.parquet"
C10 = 0.0010
NW = 4
T_BONF = 2.576          # 双侧 5%/5 = 1% 的临界值
SIGN = {"VolumeTrend": -1, "VolMkt": -1, "ExchSwitch": -1, "AnnouncementReturn": +1, "IntanBM": -1}
SUBS = [("2010-15", "2010-01-01", "2015-12-31"), ("2016-20", "2016-01-01", "2020-12-31"),
        ("2021-25", "2021-01-01", "2025-12-31")]


def check_protocol():
    h = hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
    reg = (HERE / "PROTOCOL.sha256").read_text().split()[0]
    if h != reg:
        raise SystemExit(f"PROTOCOL.md 已被改动：{h} != 登记的 {reg}")
    return h


def decile_ls(d, sig, fwd):
    """十分位等权多空，同学 leg_net 口径（pit_selection + 缺失收益记 0）。sig 已含方向、已限制在池内。"""
    g, ch = ls_names2(d, sig, stock_monthly=fwd, pit_selection=True, fallback_monthly=fwd)
    to = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in ch], index=g.index)
    return g, to


def binary_ls(d, flag, fwd, min_flag=5):
    """ExchSwitch：做多未转板（0）、做空转板（1），等权；转板 < min_flag 只时不持仓（收益 0）。"""
    cols = d.close.columns
    g, to, idle = {}, {}, []
    prevL = prevS = set()
    started = False
    for k in range(len(d.rebal) - 1):
        t = d.rebal[k]
        s = flag.iloc[k]
        if s.notna().sum() == 0:
            if started:
                raise RuntimeError("ExchSwitch 信号中途缺失")
            continue
        started = True
        mr = fwd.iloc[k].to_numpy(float)
        mr = np.where(np.isfinite(mr), mr, 0.0)
        Lm = (s == 0).to_numpy(); Sm = (s == 1).to_numpy()
        if Sm.sum() < min_flag:
            newL, newS = set(), set(); ret = 0.0; idle.append(t)
        else:
            newL, newS = set(cols[Lm]), set(cols[Sm])
            ret = float(mr[Lm].mean() - mr[Sm].mean())
        g[t] = ret
        to[t] = _leg_to(newL, prevL) + _leg_to(newS, prevS)
        prevL, prevS = newL, newS
    return pd.Series(g), pd.Series(to), idle


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    ann, vol = r.mean() * 12, r.std() * np.sqrt(12)
    c = (1 + r).cumprod(); mdd = (c / c.cummax() - 1).min()
    return dict(年化收益=ann, 年化波动=vol, 夏普=ann / vol if vol > 0 else np.nan, 最大回撤=mdd)


def sharpe(r):
    r = r.dropna()
    return r.mean() / r.std() * np.sqrt(12)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--debug", action="store_true"); a = ap.parse_args()
    ph = check_protocol()
    out_dir = (CACHE / "debug") if a.debug else HERE
    out_dir.mkdir(parents=True, exist_ok=True)
    print("protocol sha256", ph, "->", out_dir, flush=True)

    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    fwd = forward_returns(d)

    if a.debug:
        sigs = {"Mom12_1_debug": raw_momentum(d).where(d.univ)}
        sign = {"Mom12_1_debug": +1}
    else:
        univ_c = pd.read_parquet(CACHE / "univ.parquet").astype(bool)
        univ_c.columns = univ_c.columns.astype(d.univ.columns.dtype)
        assert univ_c.index.equals(d.rebal) and univ_c.columns.equals(d.univ.columns) and (univ_c.values == d.univ.values).all()
        sigs = {}
        for k in SIGN:
            s = pd.read_parquet(CACHE / f"sig_{k}.parquet").astype(float)
            s.columns = s.columns.astype(d.univ.columns.dtype)
            sigs[k] = s.reindex(index=d.rebal, columns=d.univ.columns).where(d.univ)
        sign = SIGN

    gross, turn, net, notes = {}, {}, {}, {}
    for k, s in sigs.items():
        if k == "ExchSwitch":
            g, to, idle = binary_ls(d, s, fwd)
            notes[k] = f"转板股<5只而不持仓的月份: {len(idle)}"
        else:
            g, to = decile_ls(d, sign[k] * s, fwd)
            notes[k] = ""
        gross[k], turn[k] = g, to
        net[k] = g - 2 * C10 * to.reindex(g.index).fillna(0)
        print(k, "months", len(g), g.index.min().date(), g.index.max().date(), notes[k], flush=True)
    G, TO, N = pd.DataFrame(gross), pd.DataFrame(turn), pd.DataFrame(net)

    comp = pd.read_csv(COMP, index_col=0, parse_dates=True)
    tn = comp["total_new"].dropna()
    assert len(tn) == 191 and tn.index.min() == pd.Timestamp("2010-01-29"), (len(tn), tn.index.min())
    idx10 = tn.index
    assert idx10.isin(N.index).all(), "信号月份未覆盖 total_new 的 191 个月"
    ffd = pd.read_parquet(FF5, columns=["date"])["date"]
    F = forward_monthly_factors(Path(FF5), pd.DatetimeIndex(ffd.groupby(ffd.dt.to_period("M")).max().values))

    # ---------- 4.1 单信号
    rows = []
    for k in N.columns:
        for per, ix in [("全期", N[k].dropna().index), ("2010+", idx10)]:
            n, g = N[k].reindex(ix), G[k].reindex(ix)
            sn, sg = stats(n), stats(g)
            f6 = regress(n, F[FACTORS], NW)
            if per == "2010+":
                assert f6["N月"] == 191, f6["N月"]
            else:
                assert f6["N月"] == len(ix), (f6["N月"], len(ix))
            r = dict(信号=k, 方向=sign[k], 期间=per, 起=ix.min().strftime("%Y-%m"), 止=ix.max().strftime("%Y-%m"), 月数=len(ix),
                     毛年化收益=sg["年化收益"], 净年化收益=sn["年化收益"], 年化波动=sn["年化波动"],
                     毛夏普=sg["夏普"], 净夏普=sn["夏普"], 月均换手=TO[k].reindex(ix).mean(), 净最大回撤=sn["最大回撤"],
                     FF6_alpha年化=f6["alpha年化%"] / 100, FF6_t=f6["t(alpha)"], FF6_R2=f6["R2"],
                     过Bonferroni=abs(f6["t(alpha)"]) > T_BONF)
            for b in FACTORS:
                r[f"b_{b}"] = f6[f"b_{b}"]
            if per == "2010+":
                for c in ["core_net", "smallcap_on_rev_net", "total_new"]:
                    r[f"相关_{c}"] = n.corr(comp[c].reindex(ix))
            r["备注"] = notes[k]
            rows.append(r)
    single = pd.DataFrame(rows)

    # ---------- 4.2 增量检验
    X = pd.concat([F[FACTORS], tn.rename("total_new")], axis=1)
    inc = []
    for k in N.columns:
        r = regress(N[k].reindex(idx10), X.reindex(idx10), NW)
        assert r["N月"] == 191
        inc.append(dict(信号=k, 增量alpha年化=r["alpha年化%"] / 100, 增量t=r["t(alpha)"], b_total_new=r["b_total_new"],
                        t_b_total_new=r["t_total_new"], R2=r["R2"], 过Bonferroni=r["t(alpha)"] > T_BONF))
    inc = pd.DataFrame(inc)

    # ---------- 4.3 组合检验
    sd_tn = tn.std()
    S = pd.DataFrame({k: N[k].reindex(idx10) * sd_tn / N[k].reindex(idx10).std() for k in N.columns})
    kconst = {k: sd_tn / N[k].reindex(idx10).std() for k in N.columns}
    series = {"total_new（原策略）": tn}
    for k in N.columns:
        series[f"+10% {k}"] = 0.9 * tn + 0.1 * S[k]
    if not a.debug:
        cm = S.mean(axis=1); cm = cm * sd_tn / cm.std()
        S["合成5信号"] = cm; kconst["合成5信号"] = np.nan
        series["+10% 合成5信号"] = 0.9 * tn + 0.1 * cm
    base_sub = {lab: sharpe(tn.loc[x:y]) for lab, x, y in SUBS}
    crows = []
    for nm, r in series.items():
        assert len(r.dropna()) == 191
        st = stats(r); f6 = regress(r, F[FACTORS], NW); assert f6["N月"] == 191
        row = dict(组合=nm, 缩放常数k=kconst.get(nm.replace("+10% ", ""), np.nan) if nm != "total_new（原策略）" else np.nan,
                   夏普=st["夏普"], 年化收益=st["年化收益"], 年化波动=st["年化波动"], 最大回撤=st["最大回撤"],
                   FF6_alpha年化=f6["alpha年化%"] / 100, FF6_t=f6["t(alpha)"])
        for lab, x, y in SUBS:
            row[f"夏普{lab}"] = sharpe(r.loc[x:y])
            row[f"夏普{lab}_变化"] = row[f"夏普{lab}"] - base_sub[lab]
        row["三段都不下降"] = all(row[f"夏普{lab}_变化"] >= 0 for lab, _, _ in SUBS)
        crows.append(row)
    combo = pd.DataFrame(crows)

    # ---------- 6 附录敏感性：用 2010 年以前的信号波动定缩放常数
    sens = []
    for k in N.columns:
        pre = N[k].loc[:"2009-12-31"].dropna()
        kp = sd_tn / pre.std()
        r = 0.9 * tn + 0.1 * kp * N[k].reindex(idx10)
        row = {"信号": k, "2010前月数": len(pre), "k_事后": kconst[k], "k_2010前": kp, "夏普": sharpe(r)}
        for lab, x, y in SUBS:
            row[f"夏普{lab}"] = sharpe(r.loc[x:y]); row[f"夏普{lab}_变化"] = row[f"夏普{lab}"] - base_sub[lab]
        row["三段都不下降"] = all(row[f"夏普{lab}_变化"] >= 0 for lab, _, _ in SUBS)
        sens.append(row)
    sens = pd.DataFrame(sens)

    # ---------- 5 判定
    ver = []
    for k in N.columns:
        c1 = bool(inc.set_index("信号").loc[k, "增量t"] > T_BONF)
        c2 = bool(combo.set_index("组合").loc[f"+10% {k}", "三段都不下降"])
        c3 = True   # 协议第 5 节事先判定：五个信号均有已发表的经济学解释
        ver.append(dict(信号=k, 条件1_增量t大于2_58=c1, 条件2_三段夏普不降=c2, 条件3_经济学解释=c3,
                        结论="建议纳入" if (c1 and c2 and c3) else "只作附录记录"))
    ver = pd.DataFrame(ver)

    corr = N.reindex(idx10).join(comp[["core_net", "smallcap_on_rev_net", "wq40_net", "ipca_olsmu_net", "total_new"]].reindex(idx10)).corr()

    pref = "debug_" if a.debug else ""
    for nm, df in [("single_signal", single), ("incremental", inc), ("combo_2010", combo),
                   ("sensitivity_prescale", sens), ("verdict", ver), ("corr_2010", corr)]:
        df = df.copy(); df["protocol_sha256"] = ph
        df.to_csv(out_dir / f"{pref}{nm}.csv", index=(nm == "corr_2010"), encoding="utf-8-sig")
    mon = pd.concat({"gross": G, "turnover": TO, "net": N}, axis=1)
    mon.columns = [f"{b}_{a_}" for a_, b in mon.columns]
    mon = mon.join(S.add_prefix("scaled_"), how="left").join(tn.rename("total_new"), how="left")
    mon["protocol_sha256"] = ph
    mon.to_csv(out_dir / f"{pref}monthly_returns.csv", encoding="utf-8-sig")

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(single[["信号", "期间", "起", "月数", "毛夏普", "净夏普", "月均换手", "净最大回撤", "FF6_alpha年化", "FF6_t"]].round(3).to_string(index=False))
    print(inc.round(3).to_string(index=False))
    print(combo.drop(columns=[c for c in combo.columns if c.endswith("_变化")]).round(3).to_string(index=False))
    print(sens.round(3).to_string(index=False))
    print(ver.to_string(index=False))
    print("done", flush=True)


if __name__ == "__main__":
    main()
