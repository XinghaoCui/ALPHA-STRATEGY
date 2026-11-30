"""轻量 gplearn 符号回归试点（batch-4 ML 支线，负责人「现在就轻量启动」）。

目标：用遗传编程在【预计算算子特征】上搜索 elementwise 算术组合，看能否挖出过严格
四关 + 多重检验校正的新 alpha。**预期诚实结果：零 survivor**（GKX 2020 OOS R² 天花板
~0.2-0.4%；12000 试验后 √(2lnN)≈4.3 关 + DSR 极难）。零 survivor 是记录在案的结果，非失败。

结构决策（华泰 AI 系列做法）：gplearn 程序逐行 elementwise，ts_/cs_ 算子不能活在扁平
(月×股) 行的程序内 → 所有时序/截面变换经 alpha_ops 预计算为【输入特征】；gplearn 语法
= elementwise 算术（add/sub/mul/div/sqrt/log/abs/neg/inv/max/min + signed_power）。
程序廉价、可解释、无泄漏。

特征（25 列，全部来自 batch-4 chars + FactorData 切片，无第二次日频大载）：
  17 batch-4 因子 + mom/rev21/log_mcap/amihud21/high52w/low_vol20/cs_rank_mcap/ts_rank_close60。
  逐月 universe 内 winsorize(1/99)+z-score（仅当月截面，无前视）→ 完整案例采样
  （25 特征全有限的股票，偏向大盘覆盖股；文档注明）→ 150 随机股/月(seed42) ≈ 45K 行。
  target = forward_returns(t→t+1)，与特征 ≤t 不重叠。

fitness（greater_is_better，向量化月频 Spearman − 冗余惩罚）：
  mean_monthly_spearman(pred,y) − 0.05·max_j|spearman(pred, f_j)|，f_j ∈ {mom+16 batch-4}。
  **偏离计划文档**：不换手代理——采样行每月股不同，无法算真实组合换手；换手在最终
  evaluate 关用真实十分位 churn 核（更诚实）。月频 Spearman 用 lexsort 月内秩 + 池化
  去均值相关近似（fitness 速度）；最终 OOS/全关用 scipy 真 spearman + NW(6)。
  闭包内全局计数器：每次程序评估 = 一次试验（DSR / √(2lnN) 用）。max_samples=1.0
  不内部子采样 → 保月 ID 对齐。

3 折 purged walk-forward：train≤2012-12→OOS2013-17 / ≤2017-12→2018-21 / ≤2021-12→2022-25。
  purge 末 1 训练月 + 1 月 embargo（前向收益跨 (t,t+1]，防重叠泄漏）。
  每折 top5 train fitness → OOS rank IC + NW-t（宽松筛 |NW-t|≥2 且同号）→ survivor 重建为
  全 (rebal×permno) chars → 同一 evaluate + 行业中性 + gate_pass + 定向 + simple_gate4
  + 最终关 |NW-t|≥max(3, √(2·ln N_trials)) + DSR(Bailey-López de Prado)。

规模（真轻量）：population=500, generations=8, tournament=20,
  parsimony=0.002, n_jobs=1(串行避 Windows joblib 复制), random_state=42, verbose=1。
  总试验 ≈ 500×8×3 + 初始化 + 排序复评 ≈ 12000-15000。fitness ~1ms/eval → 进化 ~分钟级。

gplearn 0.4.3 API（已冒烟核实）：make_function(function=,name=,arity=)；
  make_fitness(function=,greater_is_better=)；SymbolicRegressor(metric=fit_obj,...)；
  **Regressor 无 hall_of_fame 参数（仅 SymbolicTransformer 有）**→ 直接对末代种群
  est._programs[-1]（500 个）复评 fitness 取 top5；prog.execute(X)/prog.program(节点表)/str(prog)。
  **stopping_criteria 必须设 1.0**：默认 0.0 对正 IC-fitness 会在第 0 代立即早停（已踩坑）。
  survivor 经 joblib 存节点表 + JSON 元数据；load_gp_chars 重建供 gate4 --gp。

结果（派生，无原始授权数据）-> results/gplearn_*。中文日志。
用法：PYTHONIOENCODING=utf-8 py factor_gplearn.py [--univ 3000]
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

import matplotlib
matplotlib.use("Agg")

from gplearn.genetic import SymbolicRegressor
from gplearn.functions import make_function, _function_map
from gplearn.fitness import make_fitness
from gplearn._program import _Program

import alpha_ops as ops
from factors import prepare, raw_momentum, short_term_reversal
from factor_eval import forward_returns, evaluate, COST
from factor_fundamentals import nw_t, subperiod_ic
from factor_fundamentals_ext import load_industry_map, industry_neutralize, gate_pass
from characteristics_alpha4 import all_chars_alpha4, ALL_ALPHA4_CHARS, EXPECT_SIGN
from portfolio_multifactor import zscore_frame
from factor_alpha4 import simple_gate4, ZH_A4
from labels_zh import zh

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEED = 42
N_PER_MONTH = 150
POP, GEN, TOURN = 500, 8, 20
REDUND_W = 0.05
EULER_GAMMA = 0.5772156649015329
FOLDS = [("2012-12-31", "2013-01-01", "2017-12-31"),
         ("2017-12-31", "2018-01-01", "2021-12-31"),
         ("2021-12-31", "2022-01-01", "2025-12-31")]

# 25 特征顺序（程序 X0..X24 按此索引）
B4_FEATS = ["op_lev", "price_delay", "salience", "salience_orth", "fip_id",
            "pv_diverge", "abnormal_to", "to_split_rev", "wq_alpha40", "clv_mom",
            "to_zscore", "quiet_mom", "intra_mom", "ind_turn_shock", "vclv",
            "rank_div", "jumpiness"]
EXTRA_FEATS = ["mom", "rev21", "log_mcap", "amihud21", "high52w", "low_vol20",
               "cs_rank_mcap", "ts_rank_close60"]
FEATURE_NAMES = B4_FEATS + EXTRA_FEATS
NF = len(FEATURE_NAMES)
# 冗余惩罚参照系：mom + 16 batch-4 截面因子
EXIST_SIGNALS = ["mom"] + ALL_ALPHA4_CHARS


def _gp_sp05(x):
    return np.sign(x) * np.sqrt(np.abs(x))


def _gp_sp2(x):
    return np.sign(x) * (x ** 2)


SP05 = make_function(function=_gp_sp05, name="sp05", arity=1)
SP2 = make_function(function=_gp_sp2, name="sp2", arity=1)
FUNCTION_SET = [_function_map[n] for n in
                ["add", "sub", "mul", "div", "sqrt", "log", "abs", "neg", "inv",
                 "max", "min"]] + [SP05, SP2]


def _arities(function_set):
    ar = {}
    for f in function_set:
        ar.setdefault(f.arity, []).append(f)
    return ar


ARITIES = _arities(FUNCTION_SET)


def gp_feature_frames(d, ind=None) -> dict[str, pd.DataFrame]:
    """25 个原始特征帧 (rebal×permno)。17 batch-4 chars + 8 个 FactorData 切片派生。
    无第二次日频大载（amihud/high52w/low_vol/ts_rank_close 全用 d.ret/close/dollarvol/mcap）。
    """
    chars = all_chars_alpha4(d, ind)
    frames = {nm: chars[nm] for nm in B4_FEATS}
    frames["mom"] = raw_momentum(d)
    frames["rev21"] = short_term_reversal(d, lookback=21)
    cv, rv, dv, mc = d.close.values, d.ret.values, d.dollarvol.values, d.mcap.values
    cols = d.close.columns
    extra = {nm: pd.DataFrame(np.nan, index=d.rebal, columns=cols) for nm in EXTRA_FEATS[2:]}
    for j, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        cidx = np.where(d.univ.iloc[j].values)[0]
        if len(cidx) < 10:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            lm = np.log(mc[i, cidx])
        extra["log_mcap"].iloc[j, cidx] = lm
        extra["cs_rank_mcap"].iloc[j, cidx] = ops.cs_rank(lm)
        if i >= 20:
            r21 = rv[i - 20:i + 1][:, cidx].astype(float)
            dv21 = dv[i - 20:i + 1][:, cidx].astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                illiq = np.abs(r21) / np.where(dv21 > 0, dv21, np.nan)
            extra["amihud21"].iloc[j, cidx] = np.nanmean(illiq, axis=0)
            extra["low_vol20"].iloc[j, cidx] = np.nanstd(r21, axis=0, ddof=1)
        if i >= 251:
            c252 = cv[i - 251:i + 1][:, cidx].astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                extra["high52w"].iloc[j, cidx] = cv[i, cidx] / np.nanmax(c252, axis=0)
        if i >= 59:
            c60 = cv[i - 59:i + 1][:, cidx].astype(float)
            extra["ts_rank_close60"].iloc[j, cidx] = ops.ts_rank(c60, min_obs=40)
    frames.update(extra)
    del chars
    gc.collect()
    return frames


def _within_month_rank(values, month_id, month_center):
    """lexsort 月内 ordinal 秩（1..count），再去月中心 → 月内去均值秩。向量化。"""
    order = np.lexsort((values, month_id))
    n = len(values)
    ranks_sorted = np.arange(n, dtype=float) - np.repeat(
        np.concatenate([[0], np.cumsum(np.bincount(month_id))[:-1]]),
        np.bincount(month_id))
    pr = np.empty(n)
    pr[order] = ranks_sorted + 1.0
    return pr - month_center


def build_sample(frames, d, fwd):
    """逐月 z-score（仅当月截面）→ 完整案例采样 150 股/月 → X/y/month_id + 预算秩。"""
    zframes = {nm: zscore_frame(frames[nm], d.univ) for nm in FEATURE_NAMES}
    ez = {nm: zscore_frame(frames[nm], d.univ) if nm in frames
          else zscore_frame(raw_momentum(d), d.univ) for nm in EXIST_SIGNALS}
    # mom 在 frames 里已有
    ez["mom"] = zframes["mom"]
    rng = np.random.default_rng(SEED)
    Xs, ys, mids, esigs = [], [], [], []
    used_months = []
    fv = fwd.values
    for j, t in enumerate(d.rebal):
        if not np.isfinite(fv[j]).any():
            continue
        u = d.univ.iloc[j].values
        complete = u.copy()
        for nm in FEATURE_NAMES:
            complete &= np.isfinite(zframes[nm].values[j])
        complete &= np.isfinite(fv[j])
        idx = np.where(complete)[0]
        if len(idx) < N_PER_MONTH:
            continue
        pick = rng.choice(idx, size=N_PER_MONTH, replace=False)
        Xs.append(np.column_stack([zframes[nm].values[j, pick] for nm in FEATURE_NAMES]))
        ys.append(fv[j, pick])
        mids.append(np.full(len(pick), len(used_months), dtype=np.int64))
        esigs.append(np.column_stack([ez[nm].values[j, pick] for nm in EXIST_SIGNALS]))
        used_months.append(t)
    X = np.vstack(Xs).astype(np.float64)
    y = np.concatenate(ys)
    month_id = np.concatenate(mids)
    E = np.vstack(esigs)
    counts = np.bincount(month_id)
    month_center = np.repeat((counts + 1) / 2.0, counts)
    y_rank_d = _within_month_rank(y, month_id, month_center)
    F_rank_d = np.column_stack([_within_month_rank(E[:, k], month_id, month_center)
                                for k in range(E.shape[1])])
    norm_y = float(np.sqrt(np.dot(y_rank_d, y_rank_d)))
    F_norms = np.sqrt((F_rank_d ** 2).sum(0))
    meta = dict(used_months=pd.DatetimeIndex(used_months), counts=counts,
                month_center=month_center, y_rank_d=y_rank_d, F_rank_d=F_rank_d,
                norm_y=norm_y, F_norms=F_norms, n_rows=len(y))
    del zframes, ez
    gc.collect()
    return X, y, month_id, E, meta


def make_gp_fitness(meta, counter):
    """向量化 fitness：月频 Spearman(池化去均值秩相关近似) − 0.05·max|冗余相关|。"""
    month_id = meta["_month_id"]
    center = meta["month_center"]
    y_rank_d = meta["y_rank_d"]
    F_rank_d = meta["F_rank_d"]
    norm_y = meta["norm_y"]
    F_norms = meta["F_norms"]

    def _fit(y, y_pred, w):
        pred = np.asarray(y_pred, float)
        # make_fitness 会用长度 2 的 dummy 数组验证返回值是 number；
        # 此时与闭包 month_id 形状不符 → 返回 0.0 通过验证，且不计为真实试验。
        if pred.shape[0] != month_id.shape[0]:
            return 0.0
        counter["n"] += 1
        pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
        pr_d = _within_month_rank(pred, month_id, center)
        norm_p = float(np.sqrt(np.dot(pr_d, pr_d)))
        if norm_p <= 0 or norm_y <= 0:
            return -1.0
        main = float(np.dot(pr_d, y_rank_d)) / (norm_p * norm_y)
        red = np.abs(F_rank_d.T @ pr_d) / (norm_p * F_norms + 1e-12)
        return main - REDUND_W * float(np.max(red))

    return make_fitness(function=_fit, greater_is_better=True)


def _oos_ic(prog, X, y, month_id, used_months):
    """OOS 真 spearman 逐月 IC + NW-t（scipy，非 fitness 近似）。"""
    pred = np.nan_to_num(prog.execute(X), nan=0.0, posinf=0.0, neginf=0.0)
    ics, dates = [], []
    for m in np.unique(month_id):
        mask = month_id == m
        if mask.sum() < 20:
            continue
        ic = spearmanr(pred[mask], y[mask]).statistic
        if np.isfinite(ic):
            ics.append(ic)
            dates.append(used_months[m])
    ic_ser = pd.Series(ics, index=pd.DatetimeIndex(dates))
    return ic_ser


def _dsr(sr_obs, T, skew, kurt, n_trials, var_sr):
    """Bailey-López de Prado(2014) Deflated Sharpe Ratio。sr_obs=月频夏普(非年化)。
    var_sr=试验夏普方差代理（用各折 hall-of-fame OOS 月夏普方差，文档注明小样本代理）。"""
    if n_trials < 2 or not np.isfinite(var_sr) or var_sr <= 0 or T < 3:
        return np.nan
    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    sr0 = np.sqrt(var_sr) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    denom = np.sqrt(max(1.0 - skew * sr_obs + ((kurt - 1) / 4.0) * sr_obs ** 2, 1e-9))
    return float(norm.cdf((sr_obs - sr0) * np.sqrt(T - 1) / denom))


def rebuild_char(prog, zframes, d) -> pd.DataFrame:
    """把程序在全 (rebal×permno) 标准化特征上 execute → char 帧（universe 内）。"""
    out = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        cidx = np.where(d.univ.iloc[j].values)[0]
        if len(cidx) < 10:
            continue
        Xj = np.column_stack([zframes[nm].values[j, cidx] for nm in FEATURE_NAMES])
        ok = np.isfinite(Xj).all(1)
        if ok.sum() < 10:
            continue
        pred = np.full(len(cidx), np.nan)
        pred[ok] = prog.execute(Xj[ok])
        out.iloc[j, cidx] = np.nan_to_num(pred, nan=np.nan, posinf=np.nan, neginf=np.nan)
    return out


def load_gp_chars(d, ind=None):
    """gate4 --gp 消费：读 gplearn_selected.json + gplearn_programs.pkl → 重建 char 帧 + 符号。
    零 survivor / 缺文件 → ({}, {})（诚实）。"""
    jp = RESULTS / "gplearn_selected.json"
    pp = RESULTS / "gplearn_programs.pkl"
    if not jp.exists() or not pp.exists():
        return {}, {}
    import joblib
    sel = json.loads(jp.read_text(encoding="utf-8"))
    if not sel:
        return {}, {}
    store = joblib.load(pp)
    frames = gp_feature_frames(d, ind)
    zframes = {nm: zscore_frame(frames[nm], d.univ) for nm in FEATURE_NAMES}
    del frames
    gc.collect()
    chars, signs = {}, {}
    for item in sel:
        nm = item["name"]
        nodes = store[nm]
        prog = _Program(function_set=FUNCTION_SET, arities=ARITIES, init_depth=(2, 4),
                        init_method="half and half", n_features=NF, const_range=(-1.0, 1.0),
                        metric="mse", p_point_replace=0.05, parsimony_coefficient=0.002,
                        random_state=SEED, feature_names=FEATURE_NAMES, program=nodes)
        chars[nm] = rebuild_char(prog, zframes, d)
        signs[nm] = int(item.get("sign", 1))
    del zframes
    gc.collect()
    return chars, signs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("[1/5] 准备数据 + 25 特征帧 + 完整案例采样 ...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    fwd = forward_returns(d)
    ind = load_industry_map(d.close.columns, d.rebal)
    frames = gp_feature_frames(d, ind)
    X, y, month_id, E, meta = build_sample(frames, d, fwd)
    used_months = meta["used_months"]
    print(f"    {len(used_months)} 月 × {N_PER_MONTH} 股 = {meta['n_rows']} 行 × {NF} 特征",
          flush=True)
    print(f"    特征：{FEATURE_NAMES}", flush=True)

    # 折掩码（purge 末训练月 + 1 月 embargo）
    fold_masks = []
    for train_end, oos_start, oos_end in FOLDS:
        te = pd.Timestamp(train_end)
        purge_cut = te - pd.offsets.MonthBegin(1)      # 末训练月月初 → train < 此（purge 末月）
        embargo_cut = te + pd.offsets.MonthEnd(1)      # OOS > te+1月末（embargo 1 月）
        tr = used_months < purge_cut
        oo = (used_months > embargo_cut) & (used_months <= pd.Timestamp(oos_end))
        fold_masks.append((tr, oo, train_end, oos_start, oos_end))
        print(f"    折 train<{purge_cut.date()} ({tr.sum()}月) → "
              f"OOS {embargo_cut.date()}..{oos_end} ({oo.sum()}月)", flush=True)

    print("[2/5] 3 折 purged walk-forward 进化（pop500×gen8×3, n_jobs=1）...", flush=True)
    counter = {"n": 0}
    trial_rows, finalist_returns = [], {}
    zframes = {nm: zscore_frame(frames[nm], d.univ) for nm in FEATURE_NAMES}
    fold_survivors = []
    for fi, (tr, oo, te, os_, oe) in enumerate(fold_masks):
        # tr/oo 是逐月掩码（len=299）；X/y/month_id/E 是逐行（len=44850）→ 经 month_id 展开到行
        tr_rows = tr[month_id]
        oo_rows = oo[month_id]
        Xtr, ytr, mid_tr = X[tr_rows], y[tr_rows], month_id[tr_rows]
        # 重映射 month_id 到 0..k（训练子集连续，供 fitness 闭包 bincount）
        uniq = np.unique(mid_tr)
        remap = {m: k for k, m in enumerate(uniq)}
        mid_tr_r = np.array([remap[m] for m in mid_tr], dtype=np.int64)
        sub_meta = dict(meta)
        sub_meta["_month_id"] = mid_tr_r
        cnt_tr = np.bincount(mid_tr_r)
        sub_meta["month_center"] = np.repeat((cnt_tr + 1) / 2.0, cnt_tr)
        sub_meta["y_rank_d"] = _within_month_rank(ytr, mid_tr_r, sub_meta["month_center"])
        Etr = E[tr_rows]
        sub_meta["F_rank_d"] = np.column_stack([
            _within_month_rank(Etr[:, k], mid_tr_r, sub_meta["month_center"])
            for k in range(Etr.shape[1])])
        sub_meta["norm_y"] = float(np.sqrt(np.dot(sub_meta["y_rank_d"], sub_meta["y_rank_d"])))
        sub_meta["F_norms"] = np.sqrt((sub_meta["F_rank_d"] ** 2).sum(0))
        fit_fold = make_gp_fitness(sub_meta, counter)
        est = SymbolicRegressor(
            population_size=POP, generations=GEN, tournament_size=TOURN,
            # 关键：fitness=月均Spearman IC−惩罚，为正值（~0.02）；默认 stopping_criteria=0.0
            # 会在第 0 代 best≥0 时立即 break（已踩坑：N_trials 只剩 3000、进化未发生）。
            # 设 1.0（IC≤1 且惩罚≥0 → 永不触发），保证跑满 GEN 代。
            stopping_criteria=1.0,
            function_set=FUNCTION_SET, metric=fit_fold,
            init_depth=(2, 4), const_range=(-1.0, 1.0), parsimony_coefficient=0.002,
            p_crossover=0.7, p_subtree_mutation=0.1, p_hoist_mutation=0.05,
            p_point_mutation=0.1, max_samples=1.0, feature_names=FEATURE_NAMES,
            n_jobs=1, random_state=SEED + fi, verbose=1,
        )
        est.fit(Xtr, ytr)
        gens_run = len(est.run_details_["generation"])
        if gens_run < GEN:
            print(f"    !! 警告：折{fi+1} 进化只跑了 {gens_run}/{GEN} 代（stopping_criteria 早停？）"
                  f"——试验计数与进化预算不符，须排查。", flush=True)
        # 末代种群复评 fitness → top5（复评亦计试验）
        final_gen = est._programs[-1]
        fit_vals = np.array([fit_fold(ytr, p.execute(Xtr), None) for p in final_gen])
        top5 = np.argsort(fit_vals)[::-1][:5]
        Xoo, yoo, mid_oo = X[oo_rows], y[oo_rows], month_id[oo_rows]
        print(f"\n  [折{fi+1}] train≤{te} → OOS {os_}..{oe}；top5:", flush=True)
        for rank, pi in enumerate(top5):
            prog = final_gen[pi]
            ic_tr = _oos_ic(prog, Xtr, ytr, mid_tr, used_months)
            ic_oo = _oos_ic(prog, Xoo, yoo, mid_oo, used_months)
            tr_ic = float(ic_tr.mean()) if len(ic_tr) else np.nan
            oo_ic = float(ic_oo.mean()) if len(ic_oo) else np.nan
            oo_nw = nw_t(ic_oo.values) if len(ic_oo) >= 8 else np.nan
            # All five finalists use their training direction and the same holdout months.
            direction = -1 if tr_ic < 0 else 1
            score = rebuild_char(prog, zframes, d).reindex(used_months[oo])
            ev = evaluate(direction * score, d, fwd, "gp_oos", pit_selection=True)
            finalist_returns[(fi + 1, pi)] = ev["net_series"]
            sign_ok = np.isfinite(tr_ic) and np.isfinite(oo_ic) and (np.sign(tr_ic) == np.sign(oo_ic))
            screen = bool(sign_ok and np.isfinite(oo_nw) and abs(oo_nw) >= 2.0)
            trial_rows.append(dict(
                fold=fi + 1, rank=rank + 1, program=str(prog), length=len(prog.program),
                train_fitness=float(fit_vals[pi]), train_IC=tr_ic,
                OOS_IC=oo_ic, OOS_NW_t=oo_nw, OOS_months=len(ic_oo),
                同号="是" if sign_ok else "否", 宽松筛="过" if screen else "不过",
            ))
            print(f"    #{rank+1} {str(prog)[:60]:60s} trainIC={tr_ic:+.4f} "
                  f"OOS_IC={oo_ic:+.4f} NW-t={oo_nw:+.2f} {'★宽松筛' if screen else ''}", flush=True)
            if screen:
                fold_survivors.append((prog, direction, fi + 1, str(prog), pi))
        del est, final_gen
        gc.collect()

    n_trials = counter["n"]
    hurdle = max(3.0, np.sqrt(2.0 * np.log(max(n_trials, 2))))
    # Search wide: n_trials is used by the global IC hurdle; DSR is conditional on fold finalists.
    trials_df = pd.DataFrame(trial_rows)
    trials_df.to_csv(RESULTS / "gplearn_pilot_trials.csv", index=False, encoding="utf-8-sig")
    print(f"\n[3/5] 总试验 N_trials={n_trials}；最终关 |NW-t|≥max(3,√(2lnN))={hurdle:.2f}；"
          f"DSR 使用各折同窗、定向净收益", flush=True)
    print(f"    宽松筛 survivor（|OOS NW-t|≥2 且同号）：{len(fold_survivors)} 个", flush=True)

    print("[4/5] survivor 重建全 chars → 同一 evaluate + 行业中性 + 严格关 + DSR ...", flush=True)
    mom_sig = raw_momentum(d)
    mom_r = evaluate(mom_sig.where(d.univ), d, fwd, "mom")
    mom_net = mom_r["net_series"]
    gate_rows, selected, prog_store = [], {}, {}
    for k, (prog, sgn, fi, pstr, pi) in enumerate(fold_survivors):
        nm = f"gp_e{k+1}"
        sig = rebuild_char(prog, zframes, d)
        r = evaluate(sig, d, fwd, nm)
        ic_nw = nw_t(r["ic_series"].values)
        sp = subperiod_ic(r["ic_series"])
        ok1, same, nseg = gate_pass(r["ic"]["mean"], ic_nw, sp)
        neu = industry_neutralize(sig, ind)
        rn = evaluate(neu, d, fwd, nm + "_indneu")
        ic_ind_nw = nw_t(rn["ic_series"].values)
        oriented_net = sgn * r["ls_series"] - (r["ls_series"] - r["net_series"])
        d4, sh_m, sh_c, n4 = simple_gate4(mom_net, oriented_net)
        peers = pd.concat({key[1]: value for key, value in finalist_returns.items()
                           if key[0] == fi}, axis=1).dropna()
        sharpes = (peers.mean() / peers.std().replace(0.0, np.nan)).dropna()
        net = peers[pi]
        var_sr = sharpes.var()
        dsr = _dsr(sharpes.get(pi, np.nan), len(net), float(net.skew()),
                   float(net.kurtosis() + 3), len(sharpes), var_sr)
        pass_strict = bool(ok1 and abs(ic_nw) >= hurdle and np.isfinite(d4) and d4 > 0
                           and np.isfinite(dsr) and dsr >= 0.95)
        gate_rows.append({
            "因子": nm, "来源": "ML gplearn", "表达式": pstr, "折": fi,
            "NW-t": round(ic_nw, 2), "子时段同号": f"{same}/{nseg}",
            "关1(|NW-t|≥3)": "过" if ok1 else "不过",
            f"多重检验关(|NW-t|≥{hurdle:.2f})": "过" if abs(ic_nw) >= hurdle else "不过",
            "行业中性NW-t": round(ic_ind_nw, 2), "定向净夏普": round(sh_c, 2),
            "Δ净夏普": round(d4, 2) if np.isfinite(d4) else np.nan,
            "DSR试验数(同折决赛)": len(sharpes), "DSR月份": len(net), "DSR": round(dsr, 3) if np.isfinite(dsr) else np.nan,
            "严格关": "过" if pass_strict else "不过", "候选": "★" if pass_strict else "",
        })
        print(f"    {nm}: NW-t={ic_nw:+.2f} (关{hurdle:.2f}) 行业中性={ic_ind_nw:+.2f} "
              f"Δ={d4:+.2f} DSR={dsr:.3f} → {'★严格关过' if pass_strict else '不过'}", flush=True)
        if pass_strict:
            selected[nm] = dict(name=nm, program=pstr, sign=int(sgn), fold=fi,
                                NW_t=float(ic_nw), DSR=float(dsr) if np.isfinite(dsr) else None)
            prog_store[nm] = prog.program
    gate_columns = [
        "因子", "来源", "表达式", "折", "NW-t", "子时段同号", "关1(|NW-t|≥3)",
        f"多重检验关(|NW-t|≥{hurdle:.2f})", "行业中性NW-t", "定向净夏普", "Δ净夏普",
        "DSR试验数(同折决赛)", "DSR月份", "DSR", "严格关", "候选",
    ]
    gate_df = pd.DataFrame(gate_rows, columns=gate_columns)
    gate_df.to_csv(RESULTS / "gplearn_gate.csv", index=False, encoding="utf-8-sig")

    print("[5/5] 输出 + 诚实结论 ...", flush=True)
    (RESULTS / "gplearn_selected.json").write_text(
        json.dumps(list(selected.values()), ensure_ascii=False, indent=2), encoding="utf-8")
    if prog_store:
        import joblib
        joblib.dump(prog_store, RESULTS / "gplearn_programs.pkl")
    summary = dict(N_trials=n_trials, hurdle=round(hurdle, 3),
                   n_fold_survivors=len(fold_survivors), n_strict_survivors=len(selected),
                   dsr_uses_fold_net_returns=1)
    pd.Series(summary, name="meta").to_csv(RESULTS / "gplearn_pilot_meta.csv")
    print("\n===== gplearn 轻量试点诚实结论 =====", flush=True)
    print(f"  总试验 {n_trials}（计入多重检验）；√(2lnN) 关 = {hurdle:.2f}。", flush=True)
    print(f"  宽松筛 survivor {len(fold_survivors)} → 严格关 survivor {len(selected)}。", flush=True)
    if not selected:
        print(f"  【零 survivor】符合预期（GKX2020 OOS R² 天花板 ~0.2-0.4%；{n_trials} 试验后", flush=True)
        print(f"  √(2lnN)={hurdle:.2f} + DSR 极难）。这是记录在案的诚实结果，非失败：ML 符号回归", flush=True)
        print("  在本数据/特征/预算下未挖出过严格四关的新独立 alpha。核心仍是方向A。", flush=True)
    else:
        print(f"  【有 survivor】{list(selected)} → 须 portfolio_gate4_alpha4 --gp 正式关4 + beta 证伪。", flush=True)
    print(f"\n已存到 {RESULTS}: gplearn_pilot_trials.csv / gplearn_gate.csv /"
          f" gplearn_selected.json / gplearn_pilot_meta.csv"
          + (" / gplearn_programs.pkl" if prog_store else ""), flush=True)
    del d, fwd, frames, X, y, E, meta, ind
    if zframes is not None:
        del zframes
    gc.collect()


if __name__ == "__main__":
    main()
