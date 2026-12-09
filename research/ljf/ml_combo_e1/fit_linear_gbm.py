"""E1 模型 (i) Ridge 与 (ii) LightGBM。

  --phase val     训练 1963-01..1989-11，在 1990–1999 上选超参数（LightGBM 早停），
                  写 out/val/selection_cpu.json、验证期预测与验证期可解释性。
  --phase pseudo  用选定超参数在 1990–1999 逐年扩展重训（演练检验期整条链，不是新结果）。
  --phase test    检验期 2000–2025 逐年扩展重训。读取检验期标签前校验协议哈希与 FREEZE.json。
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from e1_common import (OUT, X_COLS, FEATS, load_features, load_labels_all, month_groups,
                       monthly_rank_ic, permutation_importance, partial_dependence,
                       perm_groups_feature, perm_groups_family, split_masks)

RIDGE_GRID = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6]
LGB_BASE = dict(objective="regression", learning_rate=0.05, bagging_fraction=0.8, bagging_freq=1,
                lambda_l2=1.0, max_bin=63, num_threads=16, seed=0, deterministic=True,
                force_col_wise=True, verbosity=-1)
LGB_GRID = [dict(num_leaves=nl, min_data_in_leaf=md, feature_fraction=ff)
            for nl in (7, 31, 127) for md in (500, 5000) for ff in (0.5, 0.9)]
LGB_MAX_ROUNDS = 3000
LGB_EARLY_STOP = 100


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def load(phase):
    X = load_features()[["t", "permno", "me"] + X_COLS]
    lab = load_labels_all(phase)[["t", "permno", "y"]]
    df = X.merge(lab, on=["t", "permno"], how="left").sort_values(["t", "permno"]).reset_index(drop=True)
    return df


def fit_ridge(Xtr, ytr, alpha):
    m = Ridge(alpha=alpha)
    m.fit(Xtr, ytr)
    return m


def fit_lgb(Xtr, ytr, params, n_rounds, Xva=None, yva=None):
    p = {**LGB_BASE, **params}
    dtr = lgb.Dataset(Xtr, ytr, feature_name=X_COLS, free_raw_data=True)
    if Xva is None:
        return lgb.train(p, dtr, num_boost_round=n_rounds)
    dva = lgb.Dataset(Xva, yva, reference=dtr)
    return lgb.train(p, dtr, num_boost_round=n_rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(LGB_EARLY_STOP, verbose=False)])


def interpret(tag, year, predict, D, rows_imp, rows_pd, lgb_model=None, rows_shap=None):
    """D：某一年（或验证期）带标签的预测行。"""
    D = D[D["y"].notna()].reset_index(drop=True)
    g = month_groups(D["t"].values)
    Xd = D[X_COLS]
    y = D["y"].to_numpy()
    base, imp_f = permutation_importance(predict, Xd, y, g, perm_groups_feature(), seed=year)
    _, imp_fam = permutation_importance(predict, Xd, y, g, perm_groups_family(), seed=year + 7)
    for k, v in imp_f.items():
        rows_imp.append(dict(model=tag, year=year, kind="feature", group=k, drop_ic=v, base_ic=base))
    for k, v in imp_fam.items():
        rows_imp.append(dict(model=tag, year=year, kind="family", group=k, drop_ic=v, base_ic=base))
    grid, pdv = partial_dependence(lambda S: predict(S), Xd, FEATS, seed=year)
    for f, vals in pdv.items():
        for gx, v in zip(grid, vals):
            rows_pd.append(dict(model=tag, year=year, feature=f, x=float(gx), pd=v))
    if lgb_model is not None:
        contrib = lgb_model.predict(Xd.to_numpy(), pred_contrib=True)[:, :-1]
        for k, c in enumerate(X_COLS):
            rows_shap.append(dict(year=year, col=c, mean_abs_shap=float(np.mean(np.abs(contrib[:, k]))),
                                  corr_x_shap=float(np.corrcoef(Xd[c].to_numpy(), contrib[:, k])[0, 1])
                                  if np.std(contrib[:, k]) > 0 and np.std(Xd[c].to_numpy()) > 0 else np.nan))


def run_val(df):
    out = OUT / "val"
    out.mkdir(parents=True, exist_ok=True)
    tr, va = split_masks(df["t"], "val")
    trn = df[tr & df["y"].notna()]
    vad = df[va].reset_index(drop=True)
    vay = vad[vad["y"].notna()]
    g = month_groups(vad["t"].values)
    Xtr, ytr = trn[X_COLS].to_numpy(), trn["y"].to_numpy()
    log("train rows", len(trn), "val rows", len(vad))
    sel = {"ridge": [], "lgbm": []}
    best_r, best_ic = None, -9
    for a in RIDGE_GRID:
        m = fit_ridge(Xtr, ytr, a)
        ic = np.nanmean(monthly_rank_ic(m.predict(vad[X_COLS].to_numpy()), vad["y"].to_numpy(), g))
        sel["ridge"].append(dict(alpha=a, val_rank_ic=float(ic)))
        log("ridge", a, round(ic, 5))
        if ic > best_ic:
            best_ic, best_r = ic, a
    best_l, best_lic, best_iter = None, -9, None
    for k, cfg in enumerate(LGB_GRID):
        t0 = time.time()
        m = fit_lgb(Xtr, ytr, cfg, LGB_MAX_ROUNDS, vay[X_COLS].to_numpy(), vay["y"].to_numpy())
        bi = m.best_iteration
        ic = np.nanmean(monthly_rank_ic(m.predict(vad[X_COLS].to_numpy(), num_iteration=bi),
                                        vad["y"].to_numpy(), g))
        sel["lgbm"].append(dict(**cfg, best_iteration=int(bi), val_l2=float(m.best_score["valid_0"]["l2"]),
                                val_rank_ic=float(ic)))
        log("lgbm", cfg, "iter", bi, "ic", round(ic, 5), f"{time.time() - t0:.0f}s")
        if ic > best_lic:
            best_lic, best_l, best_iter = ic, cfg, bi
    choice = dict(ridge_alpha=best_r, ridge_val_ic=float(best_ic), lgbm_params=best_l,
                  lgbm_rounds=int(best_iter), lgbm_val_ic=float(best_lic))
    sel["choice"] = choice
    (out / "selection_cpu.json").write_text(json.dumps(sel, indent=1, ensure_ascii=False))
    log("choice", choice)
    # 验证期预测与解释（选定模型）
    rows_imp, rows_pd, rows_shap = [], [], []
    mr = fit_ridge(Xtr, ytr, best_r)
    ml = fit_lgb(Xtr, ytr, best_l, best_iter)
    preds = vad[["t", "permno"]].copy()
    preds["ridge"] = mr.predict(vad[X_COLS].to_numpy())
    preds["lgbm"] = ml.predict(vad[X_COLS].to_numpy())
    preds.to_parquet(out / "preds_cpu.parquet", index=False)
    interpret("ridge", 1990, lambda S: mr.predict(S[X_COLS].to_numpy()), vad, rows_imp, rows_pd)
    interpret("lgbm", 1990, lambda S: ml.predict(S[X_COLS].to_numpy()), vad, rows_imp, rows_pd, ml, rows_shap)
    pd.DataFrame(rows_imp).to_csv(out / "importance_cpu.csv", index=False)
    pd.DataFrame(rows_pd).to_csv(out / "pd_cpu.csv", index=False)
    pd.DataFrame(rows_shap).to_csv(out / "shap_lgbm.csv", index=False)
    pd.DataFrame({"col": X_COLS, "coef": mr.coef_}).to_csv(out / "ridge_coef.csv", index=False)


def run_rolling(df, phase):
    out = OUT / phase
    out.mkdir(parents=True, exist_ok=True)
    if phase == "test":
        ch = json.loads((OUT / "val" / "selection_cpu.json").read_text())["choice"]
        years = range(2000, 2026)
    else:
        ch = json.loads((OUT / "val" / "selection_cpu.json").read_text())["choice"]
        years = range(1990, 2000)
    preds, rows_imp, rows_pd, rows_shap, coefs = [], [], [], [], []
    for Y in years:
        t0 = time.time()
        tr, pr = split_masks(df["t"], phase, Y)
        trn = df[tr & df["y"].notna()]
        prd = df[pr].reset_index(drop=True)
        Xtr, ytr = trn[X_COLS].to_numpy(), trn["y"].to_numpy()
        mr = fit_ridge(Xtr, ytr, ch["ridge_alpha"])
        ml = fit_lgb(Xtr, ytr, ch["lgbm_params"], ch["lgbm_rounds"])
        p = prd[["t", "permno"]].copy()
        p["ridge"] = mr.predict(prd[X_COLS].to_numpy())
        p["lgbm"] = ml.predict(prd[X_COLS].to_numpy())
        preds.append(p)
        coefs.append(pd.DataFrame({"year": Y, "col": X_COLS, "coef": mr.coef_}))
        interpret("ridge", Y, lambda S: mr.predict(S[X_COLS].to_numpy()), prd, rows_imp, rows_pd)
        interpret("lgbm", Y, lambda S: ml.predict(S[X_COLS].to_numpy()), prd, rows_imp, rows_pd, ml, rows_shap)
        log(phase, Y, "train rows", len(trn), "pred rows", len(prd), f"{time.time() - t0:.0f}s")
    pd.concat(preds).to_parquet(out / "preds_cpu.parquet", index=False)
    pd.concat(coefs).to_csv(out / "ridge_coef.csv", index=False)
    pd.DataFrame(rows_imp).to_csv(out / "importance_cpu.csv", index=False)
    pd.DataFrame(rows_pd).to_csv(out / "pd_cpu.csv", index=False)
    pd.DataFrame(rows_shap).to_csv(out / "shap_lgbm.csv", index=False)
    (out / "DONE_cpu").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["val", "pseudo", "test"])
    a = ap.parse_args()
    df = load(a.phase)
    if a.phase == "val":
        run_val(df)
    else:
        run_rolling(df, a.phase)


if __name__ == "__main__":
    main()
