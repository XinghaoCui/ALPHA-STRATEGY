"""借券费：做空端持仓结构、盈亏平衡借券费、按市值分档的借券费敏感性。

计费：每月 fee_t = Σ_空头 |w_i|·f_i / 12，w_i 为月初空头权重（占该部分资金，动量组合含 lev），即"持仓权重 × 月数"。
没有借券费数据（Markit/DataExplorers），"难借股"只能用代理或假设占比，均属推断。

盈亏平衡借券费（统一费率 f，年化）：
  净 alpha 归零：FF6 alpha 对收益序列线性，alpha(y − f·x) = alpha(y) − f·alpha(x)，x_t = 空头名义/12，
               故 f* = alpha(y)/alpha(x)。
  净收益归零：f* = mean(y)/mean(x)。
基准净收益 y：等权原版用 CSV 的净收益（现状，flat 10bp）；市值加权版用 vw_table 的 10bp 净收益；
另给 $1000 万主口径（capacity.py）下的净收益。

输出：borrow_tiers.csv、borrow_breakeven.csv、borrow_scenarios.csv、borrow_total.csv、borrow_htb_grid.csv
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from common_cap import OUTC, COMPONENTS, SHARE, load_c, stats_row, ff6, win, ff_monthly, FACTORS, nw_reg

COMPS = {"core_ew": "动量组合（原版等权）", "core_vw": "动量组合（市值加权）", "sc_ew": "小盘隔夜反转（原版等权）",
         "sc_vw": "小盘隔夜反转（市值加权）", "wq40_ew": "wq40（原版）"}

# 场景：按 top3000 内市值排名分档的年化借券费（小数）；htb 为"难借股"代理规则与费率
SCEN = {
    "低：大0.25%/中0.5%/小1%": dict(fee=(0.0025, 0.005, 0.01), htb=None),
    "中：大0.35%/中1%/小2%": dict(fee=(0.0035, 0.01, 0.02), htb=None),
    "中+难借代理：另价格<$10且排名>2000按10%": dict(fee=(0.0035, 0.01, 0.02), htb=("p10_r2000", 0.10)),
    "高：大0.5%/中1.5%/小5%，价格<$10按20%": dict(fee=(0.005, 0.015, 0.05), htb=("p10", 0.20)),
}
# 难借代理：p10_r2000 = 价格 < $10 且市值排名 > 2000；p10 = 价格 < $10（任意市值）


def short_frame(cn):
    """逐月逐名空头：t、权重（含 lev）、排名、价格、NYSE 市值分位。"""
    A = load_c("attrs"); C = load_c(f"comp_{cn}")
    out = []
    for t, S, w in C["shorts"]:
        k = A["index"].get_loc(t)
        out.append(pd.DataFrame({"t": t, "w": w, "rank": A["rank_u"][k, S], "prc": A["prc"][k, S],
                                 "nyse_pct": A["nyse_pct"][k, S]}))
    L = []
    for t, Lx, w in C["longs"]:
        if t not in C["comp"].dropna().index:
            continue
        k = A["index"].get_loc(t)
        L.append(pd.DataFrame({"t": t, "w": w * float(C["lev"][t]), "rank": A["rank_u"][k, Lx], "prc": A["prc"][k, Lx],
                               "nyse_pct": A["nyse_pct"][k, Lx]}))
    return pd.concat(out, ignore_index=True), pd.concat(L, ignore_index=True), C


def tier_shares(df, side, lab):
    rows = []
    df = df.copy()
    df["市值排名档"] = pd.cut(df["rank"], [0, 500, 1000, 2000, 3000], labels=["1-500", "501-1000", "1001-2000", "2001-3000"])
    df["NYSE市值分位档"] = pd.cut(df["nyse_pct"], [-0.01, 0.2, 0.5, 1.01], labels=["<20%(微盘)", "20-50%(小盘)", ">50%(大盘)"])
    df["价格档"] = pd.cut(df["prc"], [0, 10, 20, 50, np.inf], right=False, labels=["$5-10", "$10-20", "$20-50", "≥$50"])
    for per in ["全样本", "2010+"]:
        d = df if per == "全样本" else df[df["t"] >= "2010-01-01"]
        tot = d.groupby("t")["w"].sum()
        for dim in ["市值排名档", "NYSE市值分位档", "价格档"]:
            g = d.groupby(["t", dim], observed=False)["w"].sum().unstack().div(tot, axis=0).mean()
            for k_, v in g.items():
                rows.append(dict(部分=lab, 端=side, 窗口=per, 维度=dim, 档=str(k_), 平均权重占比=v))
    return rows


def fee_series(df, scen):
    f_l, f_m, f_s = scen["fee"]
    r = df["rank"].values
    f = np.where(r <= 1000, f_l, np.where(r <= 2000, f_m, f_s))
    if scen["htb"] is not None:
        rule, fh = scen["htb"]
        m = (df["prc"].values < 10) & ((r > 2000) if rule == "p10_r2000" else True)
        f = np.where(m, np.maximum(f, fh), f)
    return (df["w"] * f / 12).groupby(df["t"]).sum(), pd.Series(f, index=df.index)


def alpha_of(y):
    return ff6(y)["alpha年化%"] / 100


def main():
    ref = pd.read_csv(COMPONENTS, index_col=0, parse_dates=True)
    vw = pd.read_csv(OUTC / "vw_monthly.csv", index_col=0, parse_dates=True)
    n10 = pd.read_csv(OUTC / "cap_net_10m_monthly.csv", index_col=0, parse_dates=True)
    base_net = {"core_ew": ref["core_net"], "sc_ew": ref["smallcap_on_rev_net"], "wq40_ew": ref["wq40_net"],
                "core_vw": vw["core_vw__net_flat10"], "sc_vw": vw["sc_vw__net_flat10"]}
    tiers, be, scen_rows, fees = [], [], [], {}
    for cn, lab in COMPS.items():
        S, L, C = short_frame(cn)
        tiers += tier_shares(S, "做空端", lab) + tier_shares(L, "做多端", lab)
        x = S.groupby("t")["w"].sum() / 12                       # 空头名义 / 12
        for nm, y in [("现状净收益(flat 10bp)", base_net[cn]), ("$1000万主口径净收益", n10[f"{cn}|主口径Y=0.5|1e7"]),
                      ("无交易成本", C["comp"])]:
            for w in ["全样本", "2010+"]:
                yy = win(y, w); xx = x.reindex(yy.index)
                be.append(dict(部分=lab, 基准=nm, 窗口=w, 起=yy.index.min().strftime("%Y-%m"),
                               平均空头名义=float(xx.mean() * 12),
                               净alpha归零的借券费pct=alpha_of(yy) / alpha_of(xx) * 100,
                               净收益归零的借券费pct=float(yy.mean() / xx.mean()) * 100,
                               基准alpha=alpha_of(yy) * 100, 基准年化均值=yy.mean() * 1200))
        for sn, sc in SCEN.items():
            fs, f = fee_series(S, sc)
            fees[(cn, sn)] = fs
            for w in ["全样本", "2010+"]:
                yy = win(base_net[cn], w); fee = fs.reindex(yy.index).fillna(0)
                z0 = stats_row(yy); z1 = stats_row(yy - fee)
                scen_rows.append(dict(部分=lab, 场景=sn, 窗口=w, 年化借券费占部分资金pct=fee.mean() * 1200,
                                      空头加权平均费率pct=float((S["w"] * f).sum() / S["w"].sum() * 100),
                                      难借代理覆盖空头权重pct=float((S["w"] * (f >= 0.0999)).sum() / S["w"].sum() * 100),
                                      扣前夏普=z0["夏普"], 扣后夏普=z1["夏普"], 扣前alpha=z0["FF6_alpha%"],
                                      扣后alpha=z1["FF6_alpha%"], 扣后t=z1["t(alpha)"]))
        print(cn, "done", flush=True)
    pd.DataFrame(tiers).to_csv(OUTC / "borrow_tiers.csv", index=False)
    pd.DataFrame(be).to_csv(OUTC / "borrow_breakeven.csv", index=False)
    pd.DataFrame(scen_rows).to_csv(OUTC / "borrow_scenarios.csv", index=False)
    F = pd.DataFrame({f"{cn}|{sn}": s for (cn, sn), s in fees.items()})
    F.to_csv(OUTC / "borrow_fee_monthly.csv")

    # 整体策略（2010+ 新结构；IPCA 无持仓，不计借券费）
    tot = []
    ipca = ref["ipca_olsmu_net"]
    for combo, (cc, sc) in {"原版（等权）": ("core_ew", "sc_ew"), "动量组合与小盘均市值加权": ("core_vw", "sc_vw")}.items():
        for sn in ["不计借券费"] + list(SCEN):
            fc = 0 if sn == "不计借券费" else F[f"{cc}|{sn}"]; fs_ = 0 if sn == "不计借券费" else F[f"{sc}|{sn}"]
            fw = 0 if sn == "不计借券费" else F[f"wq40_ew|{sn}"]
            parts = [base_net[cc] - fc, base_net[sc] - fs_, base_net["wq40_ew"] - fw]
            idx = parts[0].dropna().index.intersection(parts[1].dropna().index).intersection(parts[2].dropna().index)
            new = (SHARE["core"] * parts[0] + SHARE["smallcap"] * parts[1] + SHARE["wq40"] * parts[2]).reindex(idx) + SHARE["ipca"] * ipca.reindex(idx)
            old = (0.56 * parts[0] + 0.24 * parts[1] + 0.20 * parts[2]).reindex(idx)
            for wk, y in [("2010+(新结构,含IPCA)", new.dropna().loc["2010-01-01":]), ("2004+(旧结构56/24/20)", old.dropna().loc["2004-01-01":])]:
                tot.append(dict(组合=combo, 场景=sn, 窗口=wk, **stats_row(y)))
    T = pd.DataFrame(tot)
    T.to_csv(OUTC / "borrow_total.csv", index=False)

    # 难借股占比 × 费率的附加敏感性（在"中"档普通费率之上，额外 h 比例空头按 f_h 计费），整体策略 2010+
    grid = []
    base_tot = {}
    for h in [0.0, 0.05, 0.10, 0.20, 0.30]:
        for fh in [0.10, 0.20, 0.30]:
            parts = []
            for cn in ["core_ew", "sc_ew", "wq40_ew"]:
                S, _, C = short_frame(cn) if cn not in base_tot else base_tot[cn]
                base_tot[cn] = (S, _, C)
                x = S.groupby("t")["w"].sum() / 12
                mid = fee_series(S, dict(fee=(0.0035, 0.01, 0.02), htb=None))[0]   # "中"档普通费率，不含代理难借
                parts.append(base_net[cn] - mid - h * fh * x.reindex(base_net[cn].index).fillna(0))
            idx = parts[0].dropna().index.intersection(parts[1].dropna().index).intersection(parts[2].dropna().index)
            y = ((SHARE["core"] * parts[0] + SHARE["smallcap"] * parts[1] + SHARE["wq40"] * parts[2]).reindex(idx)
                 + SHARE["ipca"] * ipca.reindex(idx)).dropna().loc["2010-01-01":]
            z = stats_row(y)
            grid.append(dict(难借股占空头比例=h, 难借费率=fh, 整体夏普=z["夏普"], 整体alpha=z["FF6_alpha%"], t=z["t(alpha)"]))
    pd.DataFrame(grid).to_csv(OUTC / "borrow_htb_grid.csv", index=False)
    print("完成")


if __name__ == "__main__":
    main()
