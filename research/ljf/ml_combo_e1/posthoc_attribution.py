"""事后归因（不在预登记协议内，检验期结果出来之后新增；不改动任何模型或预测）。

目的：回答“ML 多空的 FF6 alpha 里有多少只是 FF6 没有收录的已知异象”。
  1. 用与 evaluate.py 完全相同的十分组/成本函数，给 26 个特征各做一个单特征多空组合
     （方向 = 训练期 1963-01..1989-11 单特征 RankIC 的符号，只用训练期数据确定）。
  2. ML 等权净多空对 FF6 + 置换重要性前五特征的单特征组合回归，看截距还剩多少。
  3. 朴素合成：26 个秩特征按训练期符号等权平均，同样分十组，作为“不用机器学习”的对照。
输出 out/posthoc/。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from e1_common import OUT, FEATS, load_features, load_labels_all, load_labels_dev, month_groups, monthly_rank_ic
from evaluate import (decile_portfolios, perf, to_period_index, forward_monthly_factors, regress, FACTORS,
                      FF5, MODELS, NAMES)

PO = OUT / "posthoc"
PO.mkdir(parents=True, exist_ok=True)


def train_signs():
    X = load_features()
    L = load_labels_dev()
    D = X.merge(L, on=["t", "permno"])
    D = D[(D["t"] >= "1963-01-01") & (D["t"] <= "1989-11-30")].sort_values(["t", "permno"]).reset_index(drop=True)
    g = month_groups(D["t"].values)
    return {f: float(np.sign(np.nanmean(monthly_rank_ic(D["r_" + f].to_numpy(), D["y"].to_numpy(), g))))
            for f in FEATS}


def main():
    sg = train_signs()
    feats = load_features()
    lab = load_labels_all("test")[["t", "permno", "fwd", "y"]]
    df = feats.merge(lab, on=["t", "permno"], how="left")
    df = df[(df["t"] >= "2000-01-01") & (df["t"] <= "2025-11-30")].sort_values(["t", "permno"]).reset_index(drop=True)
    for f in FEATS:
        df["s_" + f] = sg[f] * df["r_" + f]
    df["s_naive"] = df[["s_" + f for f in FEATS]].mean(axis=1)
    ffd = pd.read_parquet(FF5, columns=["date"])["date"]
    rebal = pd.DatetimeIndex(ffd.groupby(ffd.dt.to_period("M")).max().values)
    F = to_period_index(forward_monthly_factors(FF5, rebal))

    single = {}
    rows = []
    for f in FEATS + ["naive"]:
        s, _ = decile_portfolios(df, "s_" + f)
        single[f] = s
        for pn_, p0 in (("2000-2025", "2000-01-01"), ("2010+", "2010-01-01")):
            x = s.loc[p0:]
            r = perf(x["ew_net"], x["ew_to"])
            a6 = regress(to_period_index(x["ew_net"]), F[FACTORS], 4)
            rows.append(dict(特征=f, 训练期方向=sg.get(f, 1.0), 区间=pn_, 等权净夏普=r["夏普"], 年化净收益pct=r["年化收益pct"],
                             月换手=r["月换手to"], FF6_alpha年化=a6["alpha年化%"], FF6_t=a6["t(alpha)"]))
    pd.DataFrame(rows).to_csv(PO / "single_feature_ls.csv", index=False)
    pd.DataFrame({f: single[f]["ew_net"] for f in single}).to_csv(PO / "single_feature_ew_net.csv")

    # ML 对 FF6 + 单特征组合
    imp = pd.read_csv(OUT / "test" / "importance_avg.csv", index_col=[0, 1]).loc["feature"]
    top5 = [f for f in imp["lgbm"].sort_values(ascending=False).index if f in FEATS][:5]
    att = []
    for m in MODELS:
        ml = pd.read_csv(OUT / "test" / f"ls_{m}.csv", index_col=0, parse_dates=True)
        for w in ("ew", "vw"):
            y = to_period_index(ml[f"{w}_net"])
            for spec_name, extra in (("FF6+前五特征组合", top5), ("FF6+rev1+vol1m", ["rev1", "vol1m"]),
                                     ("FF6+朴素合成", ["naive"])):
                Xe = pd.concat([F[FACTORS]] + [to_period_index(single[f][f"{w}_net"]).rename("p_" + f) for f in extra], axis=1)
                for pn_, p0 in (("2000-2025", "2000-01"), ("2010+", "2010-01")):
                    r = regress(y.loc[p0:"2025-11"], Xe.loc[p0:"2025-11"], 4)
                    r.update(模型=NAMES[m], 权重=w, 控制=spec_name, 区间=pn_, 前五=",".join(top5))
                    att.append(r)
    pd.DataFrame(att).to_csv(PO / "attribution.csv", index=False)


if __name__ == "__main__":
    main()
