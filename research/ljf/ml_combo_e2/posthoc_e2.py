"""E2 事后解释（不在协议内，不改任何预测或指标）：
1) 各模型规格 LightGBM 的 gain 占比，2000–2025 逐年平均，前 8；
2) 预测的月间截面秩自相关（解释换手为什么变低）；
3) LightGBM 组合 (a)/(d) 各变体的成本拆分：半价差部分 vs 冲击部分（$1000 万，2000–2025）。
输出 out/posthoc/。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from e2_common import OUT, DATA, VARIANTS
from e1_common import load_features, load_labels_all
import portfolio_e2 as P

PH = OUT / "posthoc"
PH.mkdir(parents=True, exist_ok=True)
T = OUT / "test"


def main():
    g = pd.read_csv(T / "lgbm_gain.csv")
    g = g[g["year"] >= 2000].groupby(["spec", "col"])["gain_share"].mean().reset_index()
    top = g.sort_values(["spec", "gain_share"], ascending=[True, False]).groupby("spec").head(8)
    top.to_csv(PH / "lgbm_gain_top8.csv", index=False)

    pr = pd.read_parquet(T / "preds.parquet")
    pr = pr[pr["t"] >= "1999-12-01"].sort_values(["permno", "t"])
    rows = []
    cols = [c for c in pr.columns if c not in ("t", "permno")]
    pct = pr.groupby("t")[cols].rank(pct=True)
    pct[["t", "permno"]] = pr[["t", "permno"]]
    months = np.sort(pct["t"].unique()); nxt = dict(zip(months[:-1], months[1:]))
    prev = pct.copy(); prev["t"] = prev["t"].map(nxt); prev = prev.dropna(subset=["t"])
    prev["t"] = prev["t"].astype(pct["t"].dtype)
    m = pct.merge(prev, on=["t", "permno"], suffixes=("", "_prev"))
    for c in cols:
        ac = m.groupby("t").apply(lambda d: d[c].corr(d[c + "_prev"], method="pearson")).mean()
        rows.append(dict(预测=c, 月间截面秩自相关=float(ac)))
    pd.DataFrame(rows).to_csv(PH / "pred_rank_autocorr.csv", index=False)

    feats = load_features()[["t", "permno", "me"]]
    lab = load_labels_all("test")[["t", "permno", "fwd"]]
    ex = pd.read_parquet(DATA / "extra.parquet", columns=["t", "permno", "nyse", "alive_next"])
    df = pd.read_parquet(T / "preds.parquet").merge(feats, on=["t", "permno"]).merge(
        lab, on=["t", "permno"], how="left").merge(ex, on=["t", "permno"])
    df = df[df["t"] <= "2025-11-30"].sort_values(["t", "permno"]).reset_index(drop=True)
    crow = []
    for vn, (spec, slow) in VARIANTS.items():
        col = f"lgbm_{spec}"
        if slow:
            df["_s"] = P.smooth_scores(df, col); sc = "_s"; cons = [("a", True)]
        else:
            sc = col; cons = [("a", False), ("d", True)]
        for kind, buf in cons:
            mm, (tL, tS, _) = P.run_construction(df, sc, "a", buf, keep_trades=True)
            S0 = S1 = Tn = 0.0
            for legtr in (tL, tS):                    # 两腿分别送入（与 evaluate_e2 相同），再相加
                ix, _ = P._to_ix([x for x in legtr if x[0] >= pd.Timestamp("2000-01-01")])
                orig = P.K.load_c
                P.K.load_c = lambda name, ix=ix: {"trades": ix} if name == "comp___ph__" else orig(name)
                try:
                    _, rws = P.K.month_arrays("__ph__")
                finally:
                    P.K.load_c = orig
                a0, a1, at = P.K.sqrt_model_terms(rws)
                S0 = S0 + a0; S1 = S1 + a1; Tn = Tn + at
            imp = 0.5 * np.sqrt(1e7) * S1
            crow.append(dict(变体=vn, 组合="d" if (buf and not slow) else "a",
                             年化半价差成本pct=S0.mean() * 1200, 年化冲击成本pct=imp.mean() * 1200,
                             每成交1美元半价差bp=S0.sum() / Tn.sum() * 1e4, 每成交1美元冲击bp=imp.sum() / Tn.sum() * 1e4))
    pd.DataFrame(crow).to_csv(PH / "cost_split_lgbm.csv", index=False)
    for f in ["lgbm_gain_top8.csv", "pred_rank_autocorr.csv", "cost_split_lgbm.csv"]:
        print(pd.read_csv(PH / f).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
