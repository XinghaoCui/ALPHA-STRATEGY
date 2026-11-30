# -*- coding: utf-8 -*-
"""OAP 外部因子筛选：212 已发表因子按夏普+市场相关排名（潜在覆盖层alpha源）。
发布方 LS 月收益（PredictorLSretWide），按实现月对齐市场。轻量（parquet）。
识别高夏普+低市场相关因子作路径D覆盖层候选；与本地旗舰腿相关查独立性。
用法：py -3.14 -B results/market_outperformance_20261127/oap_sleeve_screen.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from benchmark import ff_monthly, sharpe_excess

OAP = ROOT / "DAta.updated" / "OpenAssetPricing"


def main():
    ret = pd.read_parquet(OAP / "PredictorLSretWide.parquet")
    ret["date"] = pd.to_datetime(ret["date"]); ret = ret.set_index("date").sort_index()
    ret.index = ret.index.to_period("M")
    doc = pd.read_csv(OAP / "SignalDoc.csv").set_index("Acronym")
    mkt, rf = ff_monthly(); mkt.index = mkt.index.to_period("M"); rf.index = rf.index.to_period("M")
    rows = []
    for nm in ret.columns:
        s = ret[nm].dropna()
        if len(s) < 60:
            continue
        w = pd.concat([s.rename("s"), mkt, rf], axis=1).dropna(subset=["mkt", "rf"])
        if len(w) < 60:
            continue
        recent = w.loc["2021-01":]
        meta = doc.loc[nm] if nm in doc.index else {}
        rows.append(dict(因子=nm, 月数=len(w),
                         夏普全样本=sharpe_excess(w["s"], w["rf"]),
                         夏普2021=sharpe_excess(recent["s"], recent["rf"]) if len(recent) > 24 else np.nan,
                         市场相关=float(w["s"].corr(w["mkt"])),
                         年化=float(w["s"].mean() * 12),
                         复现质量=meta.get("Signal Rep Quality", ""),
                         OP可预测=meta.get("Predictability in OP", ""),
                         经济类=meta.get("Cat.Economic", "")))
    out = pd.DataFrame(rows)
    # 覆盖层候选：高夏普 + 低|市场相关|（市场中性alpha）
    out["abs市场相关"] = out["市场相关"].abs()
    out = out.sort_values("夏普2021", ascending=False)
    out.to_csv(HERE / "oap_sleeve_screen.csv", index=False)
    print("=== OAP 近年夏普 Top20（潜在覆盖层alpha源）===", flush=True)
    print(out.head(20).round(4).to_string(index=False), flush=True)
    cand = out[(out["夏普2021"] > 1.0) & (out["abs市场相关"] < 0.3) & (out["复现质量"] == "1_good")]
    print(f"\n=== 高夏普(2021>1)+低市场相关(<0.3)+复现good 候选 {len(cand)} 个 ===", flush=True)
    print(cand.round(4).to_string(index=False), flush=True)
    print("已存 oap_sleeve_screen.csv", flush=True)


if __name__ == "__main__":
    main()