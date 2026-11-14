"""③ 前置数据 QA： empirically 判定 Compustat 季报字段是「季度流量」还是「YTD 累计」。

为什么必须做：Compustat 季报同时存在季度流量字段（saleq/ibq/oancfq/capxq）与
年初至今累计字段（saley/niy/oancfy/capxy）。xrdq/dpq/oibdpq 语义不确定（常为 YTD）。
若把 YTD 当季度流量去算比率/同比，会静默高估 2-4 倍 → 因子全错。本脚本用真实数据
判定，不靠猜测。

判定法（对每个 gvkey×财年，要求 4 个季度齐全且年报匹配）：
  sum4/annual = (Q1+Q2+Q3+Q4)/年报值     季度流量→≈1；YTD→≈2.5（重复累计）
  q4/annual   = Q4/年报值                季度流量→≈0.25；YTD→≈1
  mono        = 财年内 Q1<=Q2<=Q3<=Q4 的比例   YTD（正流量）→≈1；季度流量→≈0.5
对照锚：saleq（已知季度流量）vs saley（已知 YTD），验证判定法本身正确。

只读派生统计，无原始授权数据落地。结果打印 + results/q_field_semantics.csv。
用法：PYTHONIOENCODING=utf-8 py verify_q_fields.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import load_comp

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

# (季报字段, 对应年报字段, 先验猜测) —— 先验仅用于对照，最终以实测为准
PAIRS = [
    ("saleq", "sale", "季度流量(锚)"),
    ("saley", "sale", "YTD(锚)"),
    ("ibq", "ni", "季度流量?"),       # ibq≈ni(净利) 口径接近，用于 SUE
    ("niy", "ni", "YTD?"),
    ("oancfq", "oancf", "季度流量?"),
    ("oancfy", "oancf", "YTD?"),
    ("capxq", "capx", "季度流量?"),
    ("capxy", "capx", "YTD?"),
    ("xrdq", "xrd", "不确定"),
    ("dpq", "dp", "不确定"),
    ("oibdpq", "oibdp", "不确定"),
]
QCOLS = ["gvkey", "datadate", "fyearq", "fqtr", "rdq"] + [p[0] for p in PAIRS]
ACOLS = ["gvkey", "datadate", "fyear"] + sorted({p[1] for p in PAIRS})


def verdict(sum4, q4, mono):
    """按实测比值给出语义判定。"""
    if not np.isfinite(sum4) or not np.isfinite(q4):
        return "数据不足"
    # 季度流量：sum4≈1 且 q4≈0.25；YTD：q4≈1 且 sum4≈2.5
    flow = abs(sum4 - 1.0) < abs(sum4 - 2.5) and q4 < 0.6
    ytd = abs(q4 - 1.0) < abs(q4 - 0.25) and sum4 > 1.6
    if flow and not ytd:
        return "季度流量"
    if ytd and not flow:
        return "YTD累计"
    return "模糊(需查手册)"


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("[1/3] 加载季报 + 年报（仅所需列）...", flush=True)
    fq = load_comp("q", columns=QCOLS)
    fa = load_comp("a", columns=ACOLS)
    fq["gvkey"] = fq["gvkey"].astype(str)
    fa["gvkey"] = fa["gvkey"].astype(str)
    print(f"    季报 {len(fq)} 行, 年报 {len(fa)} 行", flush=True)

    # rdq（真实 PIT 公告日）覆盖率：非空且晚于 datadate 的比例
    rdq_ok = fq["rdq"].notna()
    rdq_after = (pd.to_datetime(fq["rdq"]) > pd.to_datetime(fq["datadate"]))
    print(f"    rdq 覆盖率={rdq_ok.mean():.4f}；rdq>datadate 占比={rdq_after.mean():.4f}"
          f"（公告日应晚于季末，验证可作真实 PIT 滞后）", flush=True)

    print("[2/3] 按 gvkey×财年聚合四季，与年报匹配 ...", flush=True)
    # 只保留 fqtr in 1..4 且财年齐全（4 个季度）的组
    fq = fq[fq["fqtr"].isin([1, 2, 3, 4])].copy()
    # 年报去重（同 gvkey×财年可能有多条 restatement，取 datadate 最新）
    fa_u = fa.sort_values("datadate").drop_duplicates(["gvkey", "fyear"], keep="last")
    rows = []
    for qcol, acol, prior in PAIRS:
        sub = fq[["gvkey", "fyearq", "fqtr", qcol]].dropna()
        # 每 gvkey×财年：要求 4 季齐全（非空）
        cnt = sub.groupby(["gvkey", "fyearq"])["fqtr"].nunique()
        full = cnt[cnt == 4].index
        sub = sub.set_index(["gvkey", "fyearq"]).loc[full].reset_index()
        # 单一 pivot_table 聚合（重复季取均值），避免非唯一索引赋值
        piv = sub.pivot_table(index=["gvkey", "fyearq"], columns="fqtr",
                              values=qcol, aggfunc="mean")
        sum4 = piv[[1, 2, 3, 4]].sum(axis=1)
        q4 = piv[4]
        mono = float(((piv[1] <= piv[2]) & (piv[2] <= piv[3]) & (piv[3] <= piv[4])).mean())
        agg = pd.DataFrame({"sum4": sum4, "q4": q4}).reset_index().rename(
            columns={"fyearq": "fyear"})
        mg = agg.merge(fa_u[["gvkey", "fyear", acol]], on=["gvkey", "fyear"], how="inner")
        mg = mg[(mg[acol].abs() > 1e-6)]            # 年报非零才可作分母
        if len(mg) < 30:
            rows.append(dict(字段=qcol, 年报对照=acol, 先验=prior, 样本=len(mg),
                             sum4_over_annual=np.nan, q4_over_annual=np.nan,
                             单调比例=mono, 判定="数据不足"))
            continue
        s4 = float((mg["sum4"] / mg[acol]).median())
        q4r = float((mg["q4"] / mg[acol]).median())
        rows.append(dict(字段=qcol, 年报对照=acol, 先验=prior, 样本=len(mg),
                         sum4_over_annual=s4, q4_over_annual=q4r,
                         单调比例=float(mono), 判定=verdict(s4, q4r, mono)))
        print(f"    {qcol:8s} vs {acol:7s} n={len(mg):6d} "
              f"sum4/ann={s4:6.3f} q4/ann={q4r:6.3f} mono={mono:.3f} "
              f"→ {rows[-1]['判定']}", flush=True)

    tab = pd.DataFrame(rows).set_index("字段")
    tab.to_csv(RESULTS / "q_field_semantics.csv")
    print("\n===== 季报字段语义实测判定 =====", flush=True)
    print(tab.round(3).to_string(), flush=True)
    print("\n[3/3] 结论：", flush=True)
    print("    锚验证：saleq 应判『季度流量』、saley 应判『YTD累计』——若对，判定法可信。",
          flush=True)
    print("    xrdq/dpq/oibdpq 的判定决定 ③ 是否需要先差分去累计（YTD→当季=Qn−Qn-1）。",
          flush=True)
    print(f"\n已存到 {RESULTS}: q_field_semantics.csv", flush=True)


if __name__ == "__main__":
    main()