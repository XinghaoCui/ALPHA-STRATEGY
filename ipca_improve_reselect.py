"""对已落盘指标应用收敛资格筛选，不重拟合、不重看测试集选参。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dsr_recent import dsr
from ipca_improve import K_GRID, R


def reselect(label):
    mdf = pd.read_csv(R / f"ipca_improve_metrics_{label}.csv")
    rdf = pd.read_csv(R / f"ipca_improve_returns_{label}.csv")
    sdf = pd.read_csv(R / f"ipca_improve_stability_{label}.csv")
    ok = mdf[mdf["window"].isin(["val", "test"])].copy()
    eligible = ok[(~ok["iteration_cap"].fillna(False)) | (ok["train_status"] == "fixed_epochs")]
    valid = eligible[eligible["window"] == "val"].set_index("variant")
    test = ok[ok["window"] == "test"].set_index("variant")
    selected = []

    def choose(stage, candidates):
        candidates = [v for v in candidates if v in valid.index]
        if not candidates:
            return
        selected.append(dict(split=label, stage=stage, variant=valid.loc[candidates, "pred_r2"].idxmax(),
                             reason="收敛资格+验证predictive R²"))

    choose("P1_tau", [v for v in valid.index if v.startswith("P1_")])
    sim = sdf.set_index("K")["stability"].to_dict()
    eligible_k = [k for k in K_GRID if sim[k] >= 0.70]
    if not eligible_k:
        eligible_k = [max(K_GRID, key=lambda k: sim[k])]
    candidates = [f"P2_missing_huber_K{k}" for k in eligible_k]
    candidates = [v for v in candidates if v in valid.index]
    if candidates:
        selected.append(dict(split=label, stage="P2_stableK",
                             variant=valid.loc[candidates, "pred_r2"].idxmax(),
                             reason="相似度≥0.70后验证R²；不足则最高相似度；仍需收敛"))
    choose("P3_nonlinear", ["P3_spline", "P3_betanet"])
    choose("overall", [v for v in valid.index if v != "P0_legacy"])
    out = pd.DataFrame(selected, columns=["split", "stage", "variant", "reason"])
    if not out.empty:
        out["test_pred_r2"] = out["variant"].map(test["pred_r2"])
        out["test_total_r2"] = out["variant"].map(test["total_r2"])
        out["test_ic"] = out["variant"].map(test["ic"])
        out["test_net_sharpe"] = out["variant"].map(test["net_sharpe"])
        out["test_net_mdd"] = out["variant"].map(test["net_mdd"])
    else:
        for c in ["test_pred_r2", "test_total_r2", "test_ic", "test_net_sharpe", "test_net_mdd"]:
            out[c] = []
    out.to_csv(R / f"ipca_improve_selected_{label}.csv", index=False)

    rows = []
    if not out.empty:
        trials = (test["net_sharpe"] / np.sqrt(12)).dropna().to_numpy()
        for row in out.itertuples():
            if row.stage not in {"overall", "P1_tau"}:
                continue
            ser = rdf[(rdf["variant"] == row.variant) & (rdf["window"] == "test")].set_index("date")["net"].dropna()
            sr = float(ser.mean() / ser.std()) if ser.std() else np.nan
            rows.append(dict(split=label, stage=row.stage, variant=row.variant, **dsr(sr, trials, ser)))
    pd.DataFrame(rows).to_csv(R / f"ipca_improve_dsr_{label}.csv", index=False)
    print(out.to_string(index=False), flush=True)


def main():
    for label in ["long2015", "recent15y", "recent10y"]:
        if (R / f"ipca_improve_metrics_{label}.csv").exists():
            print(f"\n== {label} ==", flush=True)
            reselect(label)


if __name__ == "__main__":
    main()
