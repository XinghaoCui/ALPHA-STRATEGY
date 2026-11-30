"""IPCA P0–P3 实验执行器。预先登记 22 个变体，测试集不参与选参。

用法：PYTHONIOENCODING=utf-8 py ipca_improve_experiments.py
烟雾：py ipca_improve_experiments.py --splits recent10y --max-iter 2 --epochs 2
"""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd

from characteristics import all_chars_ext
from dsr_recent import dsr
from factors import prepare
from ipca_improve import (BetaNet, K_GRID, R, SPLITS, TAUS, Panel, evaluate_model,
                          fit_ipca, make_instruments, prepare_frames, subspace_stability)
from overnight_smallcap_leg import rank_band
from rerun_sota_costv2 import adv_median

N_VARIANTS = 22


def split_panel(panel: Panel, split: str, val_months=36):
    split_ts = pd.Timestamp(split)
    val_start = split_ts - pd.DateOffset(months=val_months)
    train = panel.subset(panel.times < val_start).observed()
    val = panel.subset((panel.times >= val_start) & (panel.times < split_ts))
    test = panel.subset(panel.times >= split_ts)
    return train, val, test


def eval_fit(fit, train, val, test, adv, small, dynamic=False):
    out = {}
    for label, panel in [("val", val), ("test", test)]:
        m, s = evaluate_model(fit, panel, adv, small, dynamic_lambda=dynamic)
        out[label] = (m, s)
    return out


def metric_row(meta, window, m):
    return dict(**meta, window=window, **m)


def run_split(label, start, split, args):
    print(f"\n========== {label}：start={start} split={split} ==========", flush=True)
    d = prepare(start, top_univ=args.univ)
    chars = all_chars_ext(d)
    complete, missing, legacy, nm, coverage = prepare_frames(d, chars)
    adv = adv_median(d)
    small = rank_band(d, d.rebal, 1000, 3000, top=3000)
    panel_cache = {}
    for key, df, mode, nonlinear in [
        ("paper", complete, "paper", False),
        ("missing", missing, "missing", False),
        ("legacy", legacy, "legacy", False),
        ("spline", complete, "paper", True),
    ]:
        z, names = make_instruments(df, nm, mode=mode, nonlinear=nonlinear)
        panel_cache[key] = (Panel.from_frame(z, names), names)
        del z
        gc.collect()
    del complete, missing, legacy, chars, d
    gc.collect()
    print(f"    特征 {len(nm)}；complete/missing 面板就绪；覆盖率中位 {np.median(list(coverage.values())):.3f}", flush=True)

    metrics, returns, stability_rows = [], [], []
    for key in ["legacy", "paper", "missing", "spline"]:
        panel, names = panel_cache[key]
        print(f"    {key}: L={len(names)}, months={len(panel.times)}", flush=True)

    specs = [dict(variant="P0_legacy", panel="legacy", K=4, note="旧zscore/raw")]
    for K in K_GRID:
        specs.append(dict(variant=f"P0_complete_K{K}", panel="paper", K=K, note="论文口径受限alpha=0"))
        specs.append(dict(variant=f"P0_complete_alpha_K{K}", panel="paper", K=K, alpha=True,
                          note="论文口径非受限alpha"))
    for alpha in [False, True]:
        specs.append(dict(variant=f"P0_missing_alpha{int(alpha)}_K4", panel="missing", K=4,
                          alpha=alpha, note="缺失指示"))
    specs.append(dict(variant="P0_fullrank", panel="paper", K=len(panel_cache["paper"][1]),
                      note="满秩≈Fama-MacBeth"))
    specs.append(dict(variant="P1_dynamic_tau0", panel="paper", K=4, dynamic=True,
                      note="仅EWMA风险价格"))
    for tau in TAUS:
        specs.append(dict(variant=f"P1_tau{tau:g}", panel="paper", K=4, tau=tau,
                          dynamic=True, note="联合目标+EWMA"))
    for data_mode in ["paper", "missing"]:
        for K in K_GRID:
            specs.append(dict(variant=f"P2_{data_mode}_huber_K{K}", panel=data_mode, K=K,
                              huber=True, note="Huber稳健"))
    specs.append(dict(variant="P3_spline", panel="spline", K=4, tau=1.0, huber=True,
                      note="9个有限基函数"))
    specs.append(dict(variant="P3_betanet", panel="missing", K=4, neural=True,
                      note="小型条件beta网络"))
    assert len(specs) == N_VARIANTS, len(specs)

    for K in K_GRID:
        panel, _ = panel_cache["missing"]
        train, _, _ = split_panel(panel, split, args.val)
        sim, _, _ = subspace_stability(train, K, huber=True, max_iter=args.max_iter)
        stability_rows.append(dict(split=label, K=K, stability=sim))
        print(f"    P2 stability K={K}: {sim:.3f}", flush=True)

    for idx, spec in enumerate(specs, 1):
        variant = spec["variant"]
        print(f"  [{idx}/{len(specs)}] {variant}", flush=True)
        try:
            panel, names = panel_cache[spec["panel"]]
            train, val, test = split_panel(panel, split, args.val)
            if spec.get("neural"):
                fit = BetaNet(len(names), K=spec["K"], hidden=args.hidden,
                              seed=2026, weight_decay=args.weight_decay).fit(
                                  train, epochs=args.epochs, lr=args.lr)
            else:
                fit = fit_ipca(train, spec["K"], alpha=spec.get("alpha", False),
                               tau=spec.get("tau", 0.0), huber=spec.get("huber", False),
                               max_iter=args.max_iter)
            evaluated = eval_fit(fit, train, val, test, adv, small, dynamic=spec.get("dynamic", False))
            for window, (m, ser) in evaluated.items():
                is_neural = bool(spec.get("neural", False))
                iteration_cap = (not is_neural) and fit.n_iter >= args.max_iter
                meta = dict(split=label, variant=variant, K=spec["K"],
                            alpha=bool(spec.get("alpha", False)), tau=spec.get("tau", 0.0),
                            huber=bool(spec.get("huber", False)),
                            dynamic_lambda=bool(spec.get("dynamic", False)),
                            note=spec["note"], n_iter=fit.n_iter, max_iter=args.max_iter,
                            iteration_cap=iteration_cap,
                            train_status="fixed_epochs" if is_neural else ("达到迭代上限" if iteration_cap else "收敛"),
                            objective=fit.objective)
                metrics.append(metric_row(meta, window, m))
                for dt, row in ser.iterrows():
                    returns.append(dict(split=label, variant=variant, window=window, date=dt,
                                        gross=row["gross"], net=row["net"], fim_cost=row["fim_cost"],
                                        turnover=row["turnover"], ic=row["ic"]))
            del fit, evaluated, train, val, test
        except Exception as exc:
            metrics.append(dict(split=label, variant=variant, K=spec["K"], window="failed",
                                error=f"{type(exc).__name__}: {exc}", note=spec["note"]))
            print(f"    FAILED {variant}: {type(exc).__name__}: {exc}", flush=True)
        gc.collect()

    mdf = pd.DataFrame(metrics)
    rdf = pd.DataFrame(returns)
    ok = mdf[mdf["window"].isin(["val", "test"])].copy()
    eligible = ok[(~ok["iteration_cap"].fillna(False)) | (ok["train_status"] == "fixed_epochs")]
    valid = eligible[eligible["window"] == "val"].set_index("variant")
    test = ok[ok["window"] == "test"].set_index("variant")
    selected = []

    def choose(stage, candidates, rule):
        candidates = [v for v in candidates if v in valid.index]
        if not candidates:
            return
        picked = rule(valid.loc[candidates])
        selected.append(dict(split=label, stage=stage, variant=picked, reason=rule.__name__))

    choose("P1_tau", [v for v in valid.index if v.startswith("P1_")],
           lambda x: x["pred_r2"].idxmax())
    sim_map = {r["K"]: r["stability"] for r in stability_rows}
    p2_candidates = [f"P2_missing_huber_K{k}" for k in K_GRID]
    stable = [k for k in K_GRID if sim_map[k] >= 0.70]
    k_stable = max(stable, key=lambda k: sim_map[k]) if stable else max(K_GRID, key=lambda k: sim_map[k])
    p2_eligible = [f"P2_missing_huber_K{k}" for k in K_GRID if sim_map[k] >= 0.70]
    if not p2_eligible:
        p2_eligible = [f"P2_missing_huber_K{k_stable}"]
    p2_eligible = [v for v in p2_eligible if v in valid.index]
    if p2_eligible:
        p2_picked = valid.loc[p2_eligible, "pred_r2"].idxmax()
        selected.append(dict(split=label, stage="P2_stableK", variant=p2_picked,
                             reason="相似度≥0.70后验证R²；不足则最高相似度"))
    choose("P3_nonlinear", ["P3_spline", "P3_betanet"], lambda x: x["pred_r2"].idxmax())
    choose("overall", [v for v in valid.index if v != "P0_legacy"], lambda x: x["pred_r2"].idxmax())

    sdf = pd.DataFrame(selected)
    if not sdf.empty:
        sdf["test_pred_r2"] = sdf["variant"].map(test["pred_r2"])
        sdf["test_total_r2"] = sdf["variant"].map(test["total_r2"])
        sdf["test_ic"] = sdf["variant"].map(test["ic"])
        sdf["test_net_sharpe"] = sdf["variant"].map(test["net_sharpe"])
        sdf["test_net_mdd"] = sdf["variant"].map(test["net_mdd"])

    dsr_rows = []
    if not sdf.empty:
        trials = (test["net_sharpe"] / np.sqrt(12)).dropna().to_numpy()
        for _, row in sdf.iterrows():
            if row["stage"] not in {"overall", "P1_tau"}:
                continue
            ser = rdf[(rdf["variant"] == row["variant"]) & (rdf["window"] == "test")].set_index("date")["net"].dropna()
            sr_m = float(ser.mean() / ser.std()) if ser.std() else np.nan
            dsr_rows.append(dict(split=label, stage=row["stage"], variant=row["variant"],
                                 **dsr(sr_m, trials, ser)))
    ddf = pd.DataFrame(dsr_rows)

    mdf.to_csv(R / f"ipca_improve_metrics_{label}.csv", index=False)
    rdf.to_csv(R / f"ipca_improve_returns_{label}.csv", index=False)
    sdf.to_csv(R / f"ipca_improve_selected_{label}.csv", index=False)
    pd.DataFrame(stability_rows).to_csv(R / f"ipca_improve_stability_{label}.csv", index=False)
    ddf.to_csv(R / f"ipca_improve_dsr_{label}.csv", index=False)
    meta = pd.Series({"split": label, "start": start or "2000-01-01", "split_date": split,
                      "N_variants": N_VARIANTS, "val_months": args.val,
                      "failed": int((mdf["window"] == "failed").sum()),
                      "coverage_median": float(np.median(list(coverage.values()))),
                      "note": "22预登记变体；val选参，test仅评估；DSR含全部变体"}, name="value")
    meta.to_csv(R / f"ipca_improve_meta_{label}.csv")
    print(f"    已保存 {label}；失败 {meta['failed']}；\n{sdf.to_string(index=False)}", flush=True)
    del mdf, rdf, sdf, ddf, panel_cache, adv, small
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--splits", nargs="+", default=[s[0] for s in SPLITS])
    ap.add_argument("--val", type=int, default=36)
    ap.add_argument("--max-iter", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--hidden", type=int, default=4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lr", type=float, default=0.003)
    args = ap.parse_args()
    R.mkdir(exist_ok=True)
    t0 = time.time()
    for label, start, split in SPLITS:
        if label in args.splits:
            run_split(label, start, split, args)
    print(f"全部窗口完成，总用时 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
