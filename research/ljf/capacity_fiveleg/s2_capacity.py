"""第 2 步：五部分版本的容量与借券费重测。

做法：不改他的任何代码。复用 s1 缓存的各部分逐月持仓 holdings 和外层权重 W，
调用他的 holdings_ledger.combined_net，通过它自带的 order_cost(t, orders) 接口，
把"单边 10bp"换成"半价差 + 平方根冲击"。订单是跨部分净额化之后、按成交时点
（次日收盘 / 次日开盘）分开的真实订单。再把逐月多空净收益交给他的 p03 PB 资本账本，
只替换借券费的分档方式。

单只股票单边成本：  c_i = hs_i + Y * sigma_i * sqrt(Q_i / ADV_i)
  Q_i = 总资金 A * |订单_i|（订单以每 1 美元权益计）；一天内完成。
  ADV_i：形成日前 21 个交易日成交额（|prc|*vol）中位数；sigma_i：前 63 日日收益标准差。
  hs_i：按市值排名档的半价差（2008 年后：1-500 名 2bp，501-1000 名 4bp，1001-2000 名 8bp，
        2001-3000 名 15bp，3000 名以后 20bp），不低于 0.005/价格。与 capacity/ 相同。
  开盘成交（小盘隔夜反转）可选只用 ADV 的 10%。
  期货对冲：每次调整 1bp × |订单|；展期/基差沿用他账本里的 20bp/年。

在 work_five（上游 main）中运行：  ./run.sh ../analysis/capacity_fiveleg/s2_capacity.py
"""
from __future__ import annotations

import multiprocessing as mp
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

WORK = Path.cwd()
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(WORK / "results" / "fiveleg_improvement_20261201"))
HERE = Path(__file__).resolve().parent
CACHE = Path("/tmp/ljf/fiveleg_cache")
FF5 = WORK.parent / "data_views/full/Compustat/raw/ff_fivefactors.parquet"

import p01_baseline as p01  # noqa: E402
import p03_capital_ledger as p03  # noqa: E402
from holdings_ledger import combined_net  # noqa: E402

FUT = "index_future"
HS_BP = [(500, 2.0), (1000, 4.0), (2000, 8.0), (3000, 15.0), (np.inf, 20.0)]
AUMS = [1e6, 3e6, 1e7, 3e7, 5e7, 1e8, 3e8]
PB = __import__("json").loads((WORK / "results/fiveleg_improvement_20261201/p03_config_pb.json").read_text())
FACT = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- 逐股属性
def build_attrs(dates=None) -> dict:
    from data_loader import load_crsp
    df = load_crsp(columns=["permno", "date", "prc", "vol", "tot_ret", "mvel1", "exchcd", "adjclose"],
                   start="2009-01-01", float32=True)
    df = df[df["exchcd"].isin([1, 2, 3])]
    piv = lambda c: df.pivot(index="date", columns="permno", values=c).sort_index()  # noqa: E731
    prc = piv("prc").abs(); vol = piv("vol"); ret = piv("tot_ret"); mv = piv("mvel1"); cl = piv("adjclose")
    del df
    dv = (prc * vol).where(lambda x: x > 0)
    days = prc.index
    if dates is None:
        from holdings_ledger import freq_dates
        dates = freq_dates(days, "M")
        dates = dates[dates >= "2009-12-01"]
    out = {}
    for t in dates:
        i = days.get_loc(t)
        blk = dv.iloc[max(i - 20, 0):i + 1]
        adv = blk.median(skipna=True).where(blk.notna().sum() >= 10)
        rb = ret.iloc[max(i - 62, 0):i + 1]
        sig = rb.std(ddof=1).where(rb.notna().sum() >= 40)
        p, m = prc.iloc[i], mv.iloc[i]
        elig = (p >= 5) & cl.iloc[i].notna() & m.notna()
        r_el = m.where(elig).rank(ascending=False, method="first")
        # 不在合格池里的股票（价格<5 等）：按全部有市值股票的排名，最低落在 3001 以后
        r_all = m.rank(ascending=False, method="first")
        rank = r_el.fillna(np.maximum(r_all, 3001))
        base = np.full(len(rank), HS_BP[-1][1])
        rk = rank.fillna(9999).values
        for hi, v in reversed(HS_BP[:-1]):
            base = np.where(rk <= hi, v, base)
        hs = np.maximum(base * 1e-4, np.where(p > 0, 0.005 / p, 0.0))
        a = pd.DataFrame({"adv": adv, "sig": sig, "rank": rank, "prc": p, "hs": hs})
        a["adv"] = a["adv"].fillna(a["adv"].median())
        a["sig"] = a["sig"].fillna(a["sig"].median())
        a["rank"] = a["rank"].fillna(9999); a["hs"] = a["hs"].fillna(HS_BP[-1][1] * 1e-4)
        out[t] = a.astype(float)
    return out


# ---------------------------------------------------------------- 成本函数
G: dict = {}


class Cost:
    def __init__(self, aum, Y=0.5, open_frac=1.0, hs_mult=1.0, fut_bp=1.0, kind="sqrt"):
        self.aum, self.Y, self.open_frac, self.hs_mult, self.fut_bp, self.kind = aum, Y, open_frac, hs_mult, fut_bp, kind
        self.rec = {}

    def __call__(self, t, orders):
        if self.kind == "flat10":
            c = 0.001 * float(orders.abs().sum()); self.rec[t] = (c, float(orders.abs().sum()), np.nan, np.nan, np.nan, np.nan); return c
        if self.kind == "zero":
            self.rec[t] = (0.0, float(orders.abs().sum()), np.nan, np.nan, np.nan, np.nan); return 0.0
        att = G["attrs"][t]
        tot = 0.0; vol_usd = 0.0; over10 = 0.0; open_c = 0.0; open_v = 0.0
        for clock in orders.index.get_level_values(0).unique():
            o = orders.xs(clock, level=0)
            fut = float(o[o.index == FUT].abs().sum()) if (o.index == FUT).any() else 0.0
            s = o[o.index != FUT]
            s.index = s.index.astype(np.int64)
            a = att.reindex(s.index)
            is_open = "open" in str(clock)          # 他的标签是 next_open / next_close
            adv = a["adv"].fillna(att["adv"].median()).values * (self.open_frac if is_open else 1.0)
            sig = a["sig"].fillna(att["sig"].median()).values
            hs = a["hs"].fillna(HS_BP[-1][1] * 1e-4).values * self.hs_mult
            w = np.abs(s.values)
            part = self.aum * w / adv
            c_stock = float(w @ hs) + self.Y * float((w * sig * np.sqrt(part)).sum())
            tot += c_stock + self.fut_bp * 1e-4 * fut
            if is_open:
                open_c += c_stock; open_v += w.sum()
            vol_usd += w.sum(); over10 += w[part > 0.10].sum()
        self.rec[t] = (tot, float(orders.abs().sum()), vol_usd, over10, open_c, open_v)
        return tot


def run_cost(spec):
    name, kw = spec
    c = Cost(**kw)
    det = combined_net(G["holdings"], G["W"], cost=0.001, order_cost=c, details=True)
    rec = pd.DataFrame(c.rec, index=["charge", "volume", "stock_volume", "over10", "open_charge", "open_volume"]).T
    return name, kw, det, rec


# ---------------------------------------------------------------- 空头结构 / 敞口
def exposures(holdings, W, attrs):
    rows = []
    for t, row in W.iterrows():
        if row.isna().any():
            continue
        start = {}
        for name, w in row.items():
            if w == 0:
                continue
            m = holdings[name][t]
            clock = m.execution_clock or ("open" if name == "small" else "close")
            for k, v in (m.target * w).items():
                start[(clock, k)] = start.get((clock, k), 0.0) + float(v)
        L = S = F = 0.0
        sh = {}
        for (clock, k), v in start.items():
            if k == FUT:
                F += abs(v)
            elif v > 0:
                L += v
            elif v < 0:
                S += -v; sh[int(k)] = sh.get(int(k), 0.0) - v
        a = attrs[t].reindex(list(sh))
        x = pd.Series(sh)
        rank = a["rank"].fillna(9999); prc = a["prc"].fillna(0)
        htb = (prc < 10) & (rank > 2000)
        f = lambda m: float(x[m.values].sum() / x.sum())  # noqa: E731
        rows.append({"date": t, "long_notional": L, "short_notional": S, "futures_notional": F,
                     "sh_large": f(rank <= 1000), "sh_mid": f((rank > 1000) & (rank <= 2000)),
                     "sh_small": f(rank > 2000), "sh_htb": f(htb), "sh_small_nonhtb": f((rank > 2000) & ~htb),
                     "sh_rank_gt3000": f(rank > 3000), "sh_px_lt10": f(prc < 10), "n_short": len(x)})
    return pd.DataFrame(rows).set_index("date")


BORROW = {
    "B0 他的设定（50/150/350bp，固定分布 40/30/30）": None,
    "B1 他的费率 + 实测空头分布": {"tiers": {"large": 50.0, "mid": 150.0, "small": 350.0}, "htb": False},
    "B2 中档 35/100/200bp + 实测分布": {"tiers": {"large": 35.0, "mid": 100.0, "small": 200.0}, "htb": False},
    "B3 中档 + 难借代理（价<10 且排名>2000 按 10%）": {"tiers": {"large": 35.0, "mid": 100.0, "small": 200.0, "htb": 1000.0}, "htb": True},
}


def ledger(det, ex, rf_m, bkey):
    e = ex.copy()
    e["ls_net"] = det["net"].reindex(e.index)
    e = e.dropna(subset=["ls_net"])
    cfg = p03.CapitalConfig()
    for k, v in PB.items():                  # 他的 p03_config_pb.json（保证金率与利息开关）
        setattr(cfg, k, v)
    b = BORROW[bkey]
    if b is not None:
        cfg.borrow_tiers_bp = dict(b["tiers"]); cfg.short_mix = {k: 1.0 / len(b["tiers"]) for k in b["tiers"]}
        e["mix_large"], e["mix_mid"] = e["sh_large"], e["sh_mid"]
        if b["htb"]:
            e["mix_small"], e["mix_htb"] = e["sh_small_nonhtb"], e["sh_htb"]
        else:
            e["mix_small"] = e["sh_small"]
    cfg.validate()
    keep = ["ls_net", "long_notional", "short_notional", "futures_notional"] + [c for c in e.columns if c.startswith("mix_")]
    monthly, _ = p03.build_ledger(e[keep], rf_m, cfg)
    rp = monthly["realized_month"].dt.to_period("M")
    return monthly.loc[(rp >= pd.Period("2015-02", "M")) & (rp <= pd.Period("2025-12", "M"))]


def ff_realized():
    ff = pd.read_parquet(FF5).set_index("date").sort_index()
    return (1 + ff[FACT + ["rf"]]).groupby(ff.index.to_period("M")).prod() - 1


def ff6(win, F, lags=4):
    y = (win["total_net"] - win["rf"]).values
    X = F.reindex(win["realized_month"].dt.to_period("M"))[FACT].values
    res = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return res.params[0] * 12 * 100, res.tvalues[0]


def summarize(win, F):
    st = {r["metric"]: r["value"] for r in p01.stats_block(win["total_net"], win["rf"], "w")}
    a4, t4 = ff6(win, F, 4); a5, t5 = ff6(win, F, 5)
    return {"夏普(相对现金)": st["sharpe_rf_excess_STANDARD"], "超额年化%": st["arith_excess_annual"] * 100,
            "波动%": st["vol_annual"] * 100, "最大回撤%": st["mdd"] * 100,
            "FF6_alpha%_NW4": a4, "t_NW4": t4, "FF6_alpha%_NW5": a5, "t_NW5": t5,
            "借券费年化%": win["borrow_fee"].mean() * 1200 + win["unborrowable_cost"].mean() * 1200}


def main():
    with open(CACHE / "books.pkl", "rb") as f:
        B = pickle.load(f)
    G["holdings"], G["W"] = B["holdings"], B["W"]
    W = G["W"]
    dates = pd.DatetimeIndex(W.dropna().index)
    apk = CACHE / "attrs.pkl"
    if apk.exists():
        G["attrs"] = pd.read_pickle(apk)
    else:
        log("[1] 逐股属性 ..."); G["attrs"] = build_attrs(dates); pd.to_pickle(G["attrs"], apk)
    log("[2] 空头结构 ...")
    ex = exposures(G["holdings"], W, G["attrs"])
    ex.to_csv(HERE / "short_book_monthly.csv")

    specs = [("flat10", {"aum": 0, "kind": "flat10"}), ("zero", {"aum": 0, "kind": "zero"})]
    for A in AUMS:
        specs += [(f"main|{A:.0f}", {"aum": A}), (f"Y1|{A:.0f}", {"aum": A, "Y": 1.0}),
                  (f"open10|{A:.0f}", {"aum": A, "open_frac": 0.10}),
                  (f"hshalf|{A:.0f}", {"aum": A, "hs_mult": 0.5})]
    log(f"[3] {len(specs)} 次账本重算 ...")
    ctx = mp.get_context("fork")
    with ctx.Pool(6) as pool:
        res = pool.map(run_cost, specs)
    rf_m = p01.rf_monthly(p01.load_rf_daily())
    F = ff_realized()
    rows, costrows, monthly_out = [], [], {}
    for name, kw, det, rec in res:
        scen, aum = (name.split("|") + ["0"])[:2]
        for bkey in BORROW:
            win = ledger(det, ex, rf_m, bkey)
            r = summarize(win, F); r.update(成本口径=scen, 总资金=float(aum), 借券口径=bkey); rows.append(r)
            if bkey.startswith("B2") or bkey.startswith("B0"):
                monthly_out[f"{name}|{bkey[:2]}"] = win["total_net"]
        rr = rec.reindex(win.index)
        costrows.append({"成本口径": scen, "总资金": float(aum),
                         "月均交易成本bp": rr["charge"].mean() * 1e4,
                         "每成交1美元成本bp": rr["charge"].sum() / rr["volume"].sum() * 1e4,
                         "月均单边成交额/权益": rr["volume"].mean() / 2,
                         "开盘成交的成本占比": rr["open_charge"].sum() / rr["charge"].sum() if rr["open_charge"].notna().any() else np.nan,
                         "开盘成交额占比": rr["open_volume"].sum() / rr["stock_volume"].sum() if rr["open_volume"].notna().any() else np.nan,
                         "参与率>10%的成交额占比": (rr["over10"].sum() / rr["stock_volume"].sum()) if rr["stock_volume"].notna().any() else np.nan,
                         "月内内部成本bp(未改价)": (det["cost"] - rr["charge"]).reindex(win.index).mean() * 1e4})
    tab = pd.DataFrame(rows); tab.to_csv(HERE / "capacity_grid.csv", index=False)
    pd.DataFrame(costrows).to_csv(HERE / "cost_grid.csv", index=False)
    pd.DataFrame(monthly_out).to_csv(HERE / "capacity_monthly.csv")
    log(tab.round(3).to_string())


if __name__ == "__main__":
    main()
