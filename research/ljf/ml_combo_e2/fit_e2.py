"""E2 拟合：四个模型规格（m0/m1/m2/m12）× Ridge、LightGBM，逐年扩展窗口重训。

  --phase pseudo  预测 1989–1999（1989 只作暖启动），只用 E1 dev 标签
  --phase test    预测 1999–2025（1999 只作暖启动）；读 E1 检验期标签前先过 E1 的冻结校验，
                  并校验 E2 的协议哈希与 FREEZE_E2.json
超参数全部取 E1 冻结值（selection_cpu.json 的 choice），不调参。
输出 out/<phase>/preds.parquet（t, permno, {algo}_{spec}）、lgbm_gain.csv、fit_check.txt。
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from e2_common import DATA, OUT, E1, MODEL_SPECS, YEARS, X_ALL, verify_freeze_e2
from e1_common import load_features, load_labels_all
from fit_linear_gbm import fit_ridge, fit_lgb, LGB_BASE  # E1 原函数（只 import，不调用写文件的函数）
import lightgbm as lgb


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def fit_lgb_cols(Xtr, ytr, cols, params, n_rounds):
    """与 E1 fit_lgb 相同，只是 feature_name 按实际列（V2/V4 为 30 列）。34 列时直接用 E1 的 fit_lgb。"""
    if cols == X_ALL:
        return fit_lgb(Xtr, ytr, params, n_rounds)
    p = {**LGB_BASE, **params}
    return lgb.train(p, lgb.Dataset(Xtr, ytr, feature_name=cols, free_raw_data=True), num_boost_round=n_rounds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["pseudo", "test"])
    a = ap.parse_args()
    if a.phase == "test":
        verify_freeze_e2()
    out = OUT / a.phase
    out.mkdir(parents=True, exist_ok=True)
    ch = json.loads((E1 / "out" / "val" / "selection_cpu.json").read_text())["choice"]
    log("E1 choice", ch)
    X = load_features()[["t", "permno", "me"] + X_ALL]
    lab = load_labels_all(a.phase)[["t", "permno", "y"]]
    ex = pd.read_parquet(DATA / "extra.parquet", columns=["t", "permno", "y3"])
    df = X.merge(lab, on=["t", "permno"], how="left").merge(ex, on=["t", "permno"], how="left")
    df = df.sort_values(["t", "permno"]).reset_index(drop=True)
    if a.phase == "pseudo":           # 演练：不允许任何 t >= 2000 的信息进入
        df = df[df["t"] < "2000-01-01"].reset_index(drop=True)
    tp = df["t"].dt.to_period("M")
    preds, gains, checks = [], [], []
    for Y in YEARS[a.phase]:
        t0 = time.time()
        pr = (df["t"] >= f"{Y}-01-01") & (df["t"] <= f"{Y}-12-31")
        prd = df[pr]
        p = prd[["t", "permno"]].copy()
        for spec, sp in MODEL_SPECS.items():
            cut = pd.Timestamp(f"{Y - 1}-{sp['cut_month']:02d}-01") + pd.offsets.MonthEnd(0)
            tr = (df["t"] >= "1963-01-01") & (df["t"] <= cut) & df[sp["target"]].notna()
            h = 3 if sp["target"] == "y3" else 1
            last = tp[tr].max()
            assert last + h <= pd.Period(f"{Y - 1}-12", "M"), (spec, Y, last)   # 标签在预测年之前全部实现
            checks.append(dict(year=Y, spec=spec, train_rows=int(tr.sum()), last_train_t=str(last),
                               label_end=str(last + h)))
            Xtr = df.loc[tr, sp["cols"]].to_numpy(); ytr = df.loc[tr, sp["target"]].to_numpy()
            Xp = prd[sp["cols"]].to_numpy()
            mr = fit_ridge(Xtr, ytr, ch["ridge_alpha"])
            ml = fit_lgb_cols(Xtr, ytr, sp["cols"], ch["lgbm_params"], ch["lgbm_rounds"])
            p[f"ridge_{spec}"] = mr.predict(Xp)
            p[f"lgbm_{spec}"] = ml.predict(Xp)
            g = ml.feature_importance(importance_type="gain")
            gains += [dict(year=Y, spec=spec, col=c, gain_share=float(v / g.sum())) for c, v in zip(sp["cols"], g)]
        preds.append(p)
        log(a.phase, Y, "pred rows", len(prd), f"{time.time() - t0:.0f}s")
    P = pd.concat(preds, ignore_index=True)
    P.to_parquet(out / "preds.parquet", index=False)
    pd.DataFrame(gains).to_csv(out / "lgbm_gain.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "fit_splits.csv", index=False)
    # V0 与 E1 预测逐行核对
    e1 = pd.read_parquet(E1 / "out" / a.phase / "preds_cpu.parquet")
    j = e1.merge(P[["t", "permno", "ridge_m0", "lgbm_m0"]], on=["t", "permno"], how="inner")
    msg = (f"V0 与 E1 {a.phase} 预测：共同行 {len(j)}（E1 {len(e1)}），"
           f"Ridge 最大绝对差 {np.abs(j['ridge'] - j['ridge_m0']).max():.3e}，"
           f"LightGBM 最大绝对差 {np.abs(j['lgbm'] - j['lgbm_m0']).max():.3e}")
    log(msg)
    (out / "fit_check.txt").write_text(msg + "\n")
    (out / "DONE_fit").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
