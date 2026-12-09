"""OpenAssetPricing 212 个已发表异象（多空收益）× 我们的策略：一张"已知异象地图"。

对每个异象（2010-01 起，与策略同一批收益月）：
  - FF6 alpha 及 NW-t（滞后 4）：近年还赚不赚钱；
  - 与 total_new / core_net 的相关：是否已在我们策略里；
  - 对 FF6 + total_new 的 alpha：我们策略之外它还有没有增量；
  - 同学是否测过（按名称手工映射，近似）。
对齐：策略 index t = 建仓月末，收益属于 t 的下一个日历月；OAP 的 date 是收益所在月。
OAP 收益为毛收益、各自构造口径不一，只作地图，不作选择依据。
"""
import pandas as pd, numpy as np, statsmodels.api as sm
from pathlib import Path
OAP = Path("/path/to/quant_lab/class/AlphaLabWS_extract/AlphaLabWS/Data/OpenAssetPricing")
COMP = "/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv"
FF5 = "/path/to/quant_lab/class/data_views/full/Compustat/raw/ff_fivefactors.parquet"
OUT = Path(__file__).resolve().parent
FAC = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
# 同学测过的因子 -> OAP 近似对应（只在 OAP 有该缩写时生效）
TESTED = {"Mom12m": "12-1动量", "High52": "52周新高", "IdioVol3F": "特质波动", "IdioRisk": "特质波动",
          "MaxRet": "最大日收益", "Illiquidity": "Amihud", "BetaFP": "BAB", "RealizedVol": "低波动",
          "ReturnSkew": "已实现偏度", "ShareIss1Y": "净发行", "NetEquityFinance": "净股权融资",
          "AssetGrowth": "资产增长", "Investment": "资本投资", "PS": "F-score", "GP": "毛利率",
          "BM": "账面市值比", "EP": "盈利收益率", "Accruals": "应计", "BookLeverage": "杠杆",
          "roaq": "ROA", "CF": "现金流", "RD": "研发", "OPLeverage": "经营杠杆",
          "PriceDelayRsq": "价格延迟", "PriceDelaySlope": "价格延迟", "STreversal": "短期反转",
          "Size": "规模", "EarningsSurprise": "SUE", "MomSeason": "季节动量", "MomSeasonShort": "季节动量",
          "DebtIssuance": "债务发行", "CBOperProf": "现金经营利润", "IntMom": "中期动量"}


def nw(y, X, lags=4):
    df = pd.concat([y.rename("y"), X], axis=1, sort=True).dropna()
    r = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return r.params["const"] * 1200, r.tvalues["const"], len(df)


def main():
    s = pd.read_csv(COMP, index_col=0, parse_dates=True)
    s.index = (s.index.to_period("M") + 1)            # 收益所在月
    ff = pd.read_parquet(FF5).set_index("date")
    ffm = (1 + ff[FAC]).groupby(ff.index.to_period("M")).prod() - 1
    w = pd.read_parquet(OAP / "PredictorLSretWide.parquet")
    w.index = pd.to_datetime(w.pop("date")).dt.to_period("M")
    w = w / 100.0 if w.abs().stack().median() > 0.2 else w    # OAP 以百分比给出
    doc = pd.read_csv(OAP / "SignalDoc.csv").set_index("Acronym")
    win = s["total_new"].dropna().index
    rows = []
    for c in w.columns:
        y = w[c].reindex(win)
        if y.notna().sum() < 120:
            continue
        a, t, n = nw(y, ffm.reindex(win))
        a2, t2, _ = nw(y, pd.concat([ffm.reindex(win), s[["total_new"]].reindex(win)], axis=1))
        rows.append({"异象": c, "数据类": doc.loc[c, "Cat.Data"] if c in doc.index else "",
                     "经济类": doc.loc[c, "Cat.Economic"] if c in doc.index else "",
                     "作者年份": f"{doc.loc[c,'Authors']} {doc.loc[c,'Year']}" if c in doc.index else "",
                     "月数": n, "年化均值%": y.mean() * 1200, "FF6_alpha%": a, "t_FF6": t,
                     "corr_total": y.corr(s["total_new"].reindex(win)),
                     "corr_core": y.corr(s["core_net"].reindex(win)),
                     "alpha_FF6+total%": a2, "t_FF6+total": t2,
                     "同学测过": TESTED.get(c, "")})
    df = pd.DataFrame(rows).sort_values("t_FF6+total", ascending=False)
    df.to_csv(OUT / "oap_map_2010.csv", index=False)
    cov = df.assign(测过=df["同学测过"] != "").groupby("数据类").agg(
        异象数=("异象", "size"), 同学测过=("测过", "sum"),
        FF6显著数=("t_FF6", lambda x: int((x.abs() > 2).sum())),
        增量显著数=("t_FF6+total", lambda x: int((x.abs() > 2).sum())),
        增量t中位=("t_FF6+total", "median"))
    cov.to_csv(OUT / "oap_coverage_by_datatype.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 40)
    print(cov.round(2).to_string())
    print(df.head(25).round(2).to_string(index=False))
    print("\n与 total 最相关:"); print(df.reindex(df["corr_total"].abs().sort_values(ascending=False).index).head(8)[["异象","经济类","corr_total","corr_core","同学测过"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
