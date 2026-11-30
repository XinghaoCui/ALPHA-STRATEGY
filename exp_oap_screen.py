"""OAP 已发表因子：独立验证 + 新 alpha 候选筛选（负责人「多路并行做有价值的」）。

数据：DAta.updated/OpenAssetPricing（Chen-Welch 开源资产定价，212 因子 LS 月收益 1926–2025 + SignalDoc 元数据）。
A. 独立验证：我们的组合腿（core/small/wq40Q/neissQ/ipca）vs OAP 因子相关——看是否重包装已知因子。
B. 新 alpha 候选：按 复现质量good + OP可预测clear + 近年夏普正 + 与我们腿低相关 排序，挑未测过的。
方向：沿用发布方 LS 组合方向。夏普=mean/std·√12。
用法：py exp_oap_screen.py
"""
from __future__ import annotations
import argparse
from pathlib import Path
from exp_ff_exposure import realized_month
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
OAP = ROOT / "DAta.updated" / "OpenAssetPricing"


def sharpe(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 24 and x.std() > 0 else np.nan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legs", type=Path, help="Fresh formation-labelled combo_legs.csv from this run")
    args = parser.parse_args()
    doc = pd.read_csv(OAP / "SignalDoc.csv")
    ret = pd.read_parquet(OAP / "PredictorLSretWide.parquet")
    ret["date"] = pd.to_datetime(ret["date"])
    ret = ret.set_index("date").sort_index()
    if args.legs is None:
        from exp_combo_methods import build_legs
        legs, _ = build_legs()
    else:
        legs = pd.read_csv(args.legs, index_col=0, parse_dates=True)
    legs = realized_month(legs)
    ret.index = ret.index.to_period("M")
    if not ret.index.is_unique:
        raise ValueError("Duplicate OAP calendar months")
    legcols = ["core", "small", "wq40Q", "neissQ", "ipca"]

    # PredictorLSretWide is the provider's return spread. Sign describes the raw signal.
    # verify_oap_direction.py cross-checks Size (-1) and Mom12m (+1) against
    # daily VW endpoint portfolios; a second sign multiplication reverses Size.
    acros = [c for c in ret.columns if c in set(doc["Acronym"])]
    oriented = ret[acros]

    # 各因子近期夏普 + 与我们腿的最大绝对相关
    common = oriented.index.intersection(legs.index)
    rows = []
    for a in acros:
        s = oriented[a]
        corr = legs[legcols].loc[common].corrwith(oriented[a].loc[common])
        maxcorr = float(corr.abs().max()) if corr.notna().any() else np.nan
        meta = doc[doc["Acronym"] == a].iloc[0]
        rows.append(dict(
            因子=a, 年份=meta.get("Year"), 期刊=meta.get("Journal"),
            复现质量=meta.get("Signal Rep Quality"), OP可预测=meta.get("Predictability in OP"),
            经济类=meta.get("Cat.Economic"), 发表t=meta.get("T-Stat"),
            夏普2000=sharpe(s.loc["2000-01":]), 夏普2010=sharpe(s.loc["2010-01":]),
            夏普2021=sharpe(s.loc["2021-01":]), 与腿最大相关=maxcorr))
    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / "exp_oap_all.csv", index=False)

    # A. 独立验证：我们每条腿最相关的 OAP 因子
    print("=== A. 独立验证：我们的腿 vs OAP 最相关因子 ===")
    for c in legcols:
        corr = oriented.loc[common].corrwith(legs[c].loc[common]).dropna().sort_values(key=abs, ascending=False)
        top = corr.head(3)
        print(f"  {c}: " + "; ".join(f"{k}={v:.2f}" for k, v in top.items()))

    # B. 新 alpha 候选：good复现 + clear可预测 + 近年夏普>0.3 + 与腿低相关(<0.5)
    cand = tbl[(tbl["复现质量"] == "1_good") & (tbl["OP可预测"] == "1_clear")
               & (tbl["夏普2010"] > 0.3) & (tbl["与腿最大相关"] < 0.5)].copy()
    cand = cand.sort_values("夏普2010", ascending=False)
    cand.to_csv(R / "exp_oap_candidates.csv", index=False)
    print(f"\n=== B. 新 alpha 候选（good+clear+近年夏普>0.3+与腿相关<0.5）共 {len(cand)} ===")
    print(cand.head(25)[["因子", "年份", "经济类", "发表t", "夏普2000", "夏普2010", "夏普2021", "与腿最大相关"]].round(3).to_string(index=False))
    print("\n已存 exp_oap_all.csv / exp_oap_candidates.csv")


if __name__ == "__main__":
    main()
