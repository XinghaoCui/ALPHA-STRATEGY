# -*- coding: utf-8 -*-
"""阶段1：同事验证口径的真 IPCA（KPS 2019 restricted）在本地重建（最大忠实度路径）。

预注册：results/ipca_true_20261209/PREREG.md §1–2（2026-12-09 修订：DAta.updated 路径）。

数据忠实度
----------
- DAta.updated/CRSP/CRSP/{crsp_clean_daily,ff_factors_daily}.parquet 与
  DAta.updated/Compustat/clean/{comp_funda,comp_fundq}.parquet 的 sha256 与同事冻结清单
  逐字节一致（独立调研实测，见 output/colleague_research_digest.md A4）。
- link.parquet 用同事原版 02_build_link.py + 逐字节一致的 raw/clean 输入重建
  （data_prep/），目标哈希 42ee788cd8ee306fede7b547805f090ae0bb0311e53f5f6846ca96696c6d991a。
- 面板构造复制她的 phase2_panel.py 分年块口径（top3000/exchcd/原始价≥5/滞后市值、
  基本面中位数插补、1/99 缩尾、总体 z、complete-case、constant 后置）。
- 标签=自然月（phase7_2 口径）：下一自然月全交易日 tot_ret 复利 − 同月 rf 复利；
  接受=全程有限路径 + 退市分量仅在末日且非插补（delret_imputed=False）。
  无外部退市事件文件 → 她的 SAME_MONTH_VERIFIED_TERMINATION 外部核验缺失，披露。
- M1 gvkey 修复链未运行（她的 Panel A 哈希 bf198bdb 不可直接复现）→ 披露；
  忠实度闸门（因子相关性）量化总差异。
- 形成窗扩展到 2025-11（她冻结到 2025-10）：训练窗不变，仅评价因子多 2025-12 一月。

做什么
------
1. 分年块构造 L18+constant 面板与自然月标签（一次一块，防 OOM）。
2. 她的审计估计器（snapshot l18_core.fit）拟合 restricted K5/K6：
   warmup Γ_w（标签月 2001-08..2009-12）/ formal Γ_f（2001-08..2015-01，=同事训练窗）。
3. 逐月实现因子 f_M=(Γ'W_MΓ)⁻¹Γ'Q_M（独立 lstsq 校验），与同事归档因子比对（闸门）。
4. 逐形成月风险输入：cov_f=trailing60 实现因子协方差（min36，病态加岭）；
   D=trailing60 残差方差（min24，缺失→当形成月 complete-case 截面中位数，阶段2托底）。
5. FM b（A1 用）：regime 训练窗逐月截面 OLS 斜率均值。
6. 工件 + manifest + 忠实度报告。不修改任何生产文件。

用法
----
    PYTHONIOENCODING=utf-8 py -B results/ipca_true_20261209/ipca_true_model.py --self-test
    PYTHONIOENCODING=utf-8 py -B results/ipca_true_20261209/ipca_true_model.py --full
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SNAP = ROOT / "research" / "ipca_alpha" / "source_snapshot" / "research" / "ipca_alpha"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SNAP))

NAMES = ['constant'] + 'size mom rev bm gp ag accr lev ep roe roa cfo_at ato pm capx_at issuance accr_bs rd_at'.split()
CHARS18 = NAMES[1:]
K_LIST = (5, 6)
SEEDS = (0, 101, 202)
CUT_FORMAL = pd.Period("2015-01", "M")
CUT_WARMUP = pd.Period("2009-12", "M")
TRAIN_START = pd.Period("2001-08", "M")
FORM_START = pd.Timestamp("2001-07-31")
FORM_END = pd.Timestamp("2025-11-30")     # 扩展一月（她冻结到 2025-10-31）
COVF_WIN, COVF_MIN = 60, 36
D_WIN, D_MIN = 60, 24
D_FLOOR = 0.0025
RIDGE, COND_THRESH = 1e-8, 1e10
UPDATED = ROOT / "DAta.updated"
DATA_PATHS = {
    "crsp": UPDATED / "CRSP" / "CRSP" / "crsp_clean_daily.parquet",
    "ff": UPDATED / "CRSP" / "CRSP" / "ff_factors_daily.parquet",
    "annual": UPDATED / "Compustat" / "clean" / "comp_funda.parquet",
    "quarterly": UPDATED / "Compustat" / "clean" / "comp_fundq.parquet",
    "link": HERE / "data_prep" / "link.parquet",
}
HER_LINK_SHA = "42ee788cd8ee306fede7b547805f090ae0bb0311e53f5f6846ca96696c6d991a"
HER_FACTORS = (ROOT / "research" / "ipca_alpha" / "final_delivery" / "run_001" /
               "IPCA_FINAL_RESEARCH" / "05_Final_Results" / "portfolio" / "ipca_factor_returns.csv")
HER_DIAG = (ROOT / "research" / "ipca_alpha" / "final_delivery" / "run_001" /
            "IPCA_FINAL_RESEARCH" / "05_Final_Results" / "portfolio" / "ipca_training_diagnostics.csv")
HER_SSE = {5: 5162.409206941794, 6: 5138.023415532898}
HER_TRAIN_N = 442272
HER_TRAIN_MONTHS = 162
HER_PANEL_ROWS = 784100
HER_PANEL_LABELS = 783228
HER_FORMATIONS = 292
CORR_PASS, WARN = 0.99, 0.95


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bind_data():
    import data_loader as dl
    dl.CRSP_PATH = DATA_PATHS["crsp"]
    dl.FF_PATH = DATA_PATHS["ff"]
    dl.COMP_FUNDA_PATH = DATA_PATHS["annual"]
    dl.COMP_FUNDQ_PATH = DATA_PATHS["quarterly"]
    dl.COMP_LINK_PATH = DATA_PATHS["link"]
    return dl


# ----------------------------------------------------------------------
# 自然月标签（phase7_2 接受规则的本地近似）
# ----------------------------------------------------------------------
def natural_month_labels(ret: pd.DataFrame, rf_daily: pd.Series,
                         rebal: pd.DatetimeIndex,
                         delret: pd.DataFrame | None = None,
                         delret_imputed: pd.DataFrame | None = None
                         ) -> tuple[pd.DataFrame, pd.Series]:
    """fwd_nat[t,i] = 下一自然月 tot_ret 复利 − 同月 rf 复利。

    接受：月首到月末每个交易日都有有限 tot_ret；delret 只允许出现在末日会话，
    且末日 delret 非插补（delret_imputed=False）。月中退市→路径不完整→NaN。
    无外部事件核验（她的 verified-termination 外部核验缺失，披露）。
    """
    days = ret.index
    if not days.is_monotonic_increasing or not days.is_unique:
        raise ValueError("daily calendar must be strictly increasing unique")
    month_of = days.to_period("M")
    sessions = {m: days[month_of == m] for m in month_of.unique()}
    rf_m = (1.0 + rf_daily.reindex(days)).groupby(month_of).prod() - 1.0
    rv = ret.to_numpy(dtype=np.float64)
    dv = delret.reindex(index=days, columns=ret.columns).to_numpy(float) if delret is not None else None
    iv = (delret_imputed.reindex(index=days, columns=ret.columns)
          .fillna(False).to_numpy(bool)) if delret_imputed is not None else None
    pos = {d: i for i, d in enumerate(days)}
    out = pd.DataFrame(np.nan, index=rebal, columns=ret.columns)
    for t in rebal:
        nxt = t.to_period("M") + 1
        if nxt not in sessions:
            continue
        ss = sessions[nxt]
        idx = [pos[d] for d in ss]
        block = rv[idx, :]
        # P2-5：她的 bad_ret 守卫（非有限或 < -1 拒绝）
        finite = (np.isfinite(block) & (block >= -1.0)).all(axis=0)
        accept = finite.copy()
        if dv is not None:
            db = dv[idx, :]
            has = np.isfinite(db)
            if len(idx) > 1:
                accept &= ~has[:-1, :].any(axis=0)     # 月中不得有退市分量
            last_has = has[-1, :]
            if iv is not None:
                accept &= ~(last_has & iv[idx[-1], :])  # 末日插补退市拒绝
            else:
                accept &= ~last_has                     # 无插补信息时保守拒绝末日退市
        with np.errstate(invalid="ignore"):
            compounded = np.prod(1.0 + np.where(np.isfinite(block), block, 0.0), axis=0) - 1.0
        label = np.where(accept, compounded - float(rf_m.loc[nxt]), np.nan)
        out.loc[t] = label
    return out, rf_m


# ----------------------------------------------------------------------
# 矩 / 因子 / 协方差
# ----------------------------------------------------------------------
def month_moments(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    n = len(y)
    return z.T @ y / n, z.T @ z / n, n


def realized_factor(G: np.ndarray, W: np.ndarray, Q: np.ndarray) -> np.ndarray:
    return np.linalg.solve(G.T @ W @ G, G.T @ Q)


def covf_stable(covf: np.ndarray) -> tuple[np.ndarray, bool]:
    K = covf.shape[0]
    if not np.isfinite(covf).all():
        return covf + RIDGE * np.eye(K), True
    try:
        cond = np.linalg.cond(covf)
    except np.linalg.LinAlgError:
        cond = np.inf
    if not np.isfinite(cond) or cond > COND_THRESH:
        return covf + RIDGE * np.eye(K), True
    return covf, False


def fit_audited(Q, W, N, K, yy):
    from l18_core import fit, diagnostics, coefficients, sse
    rows, candidates = [], []
    for seed in SEEDS:
        f = fit(Q, W, N, K, False, seed=seed, tol=1e-8, max_iter=2000)
        d = diagnostics(f)
        obj = float(sse(Q, W, N, coefficients(f), yy))
        ok = bool(f["converged"] and d["factor_ordered"] and d["factor_means_positive"]
                  and max(d["beta_orth_error"], d["factor_offdiag"],
                          d["ident_fitted_error"]) <= 1e-7)
        rows.append(dict(K=K, seed=seed, accepted=ok, SSE=obj, gap=f["gap"],
                         iterations=f["iterations"], **d))
        if ok:
            candidates.append((obj, seed, f))
    if not candidates:
        raise RuntimeError(f"K{K}: no valid audited restricted fit")
    _, seed, best = min(candidates, key=lambda p: p[:2])
    best = dict(best)
    best["selected_seed"] = seed
    return best, rows


def rolling_covf(factors: pd.DataFrame, formations: pd.DatetimeIndex,
                 win: int = COVF_WIN, min_obs: int = COVF_MIN) -> dict:
    out = {}
    for t in formations:
        M = t.to_period("M")
        hist = factors.loc[(factors.index <= M) & (factors.index > M - win)]
        if len(hist) < min_obs:
            raise ValueError(f"covf history {len(hist)} < {min_obs} at {t}")
        cf = np.atleast_2d(np.cov(hist.to_numpy(dtype=float).T, ddof=1))
        cf, ridged = covf_stable(cf)
        out[t] = (cf, ridged, len(hist))
    return out


def residual_matrix(z_panel: pd.DataFrame, labels: pd.Series, G: np.ndarray,
                    factors: pd.DataFrame) -> pd.DataFrame:
    zp = z_panel.copy()
    zp["label_month"] = zp["formation_date"].dt.to_period("M") + 1
    eps = {}
    for M, grp in zp.groupby("label_month", sort=True):
        if M not in factors.index:
            continue
        key = pd.MultiIndex.from_frame(grp[["formation_date", "permno"]])
        y = labels.reindex(key).to_numpy(dtype=float)
        ok = np.isfinite(y)
        if not ok.any():
            continue
        B = grp[NAMES].to_numpy(dtype=float)[ok] @ G
        f = factors.loc[M].to_numpy(dtype=float)
        eps[M] = pd.Series(y[ok] - B @ f, index=grp["permno"].to_numpy()[ok])
    if not eps:
        raise ValueError("no residuals computed")
    wide = pd.DataFrame(eps).T.sort_index()
    wide.index.name = "label_month"
    return wide


def rolling_D(eps: pd.DataFrame, formations: pd.DatetimeIndex,
              win: int = D_WIN, min_obs: int = D_MIN) -> pd.DataFrame:
    months = eps.index
    rows = {}
    for t in formations:
        M = t.to_period("M")
        sel = months[(months <= M) & (months > M - win)]
        if len(sel) < min_obs:
            raise ValueError(f"D history {len(sel)} < {min_obs} at {t}")
        block = eps.loc[sel]
        cnt = block.notna().sum(axis=0)
        var = block.var(axis=0, ddof=1)
        var[cnt < min_obs] = np.nan
        rows[t] = var
    return pd.DataFrame(rows).T.sort_index()


def fm_b(z_panel: pd.DataFrame, labels: pd.Series, train_months: pd.PeriodIndex) -> tuple[np.ndarray, int]:
    zp = z_panel.copy()
    zp["label_month"] = zp["formation_date"].dt.to_period("M") + 1
    zp = zp[zp["label_month"].isin(train_months)]
    bs = []
    for M, grp in zp.groupby("label_month", sort=True):
        key = pd.MultiIndex.from_frame(grp[["formation_date", "permno"]])
        y = labels.reindex(key).to_numpy(dtype=float)
        ok = np.isfinite(y)
        if ok.sum() < 50:
            continue
        X = np.column_stack([np.ones(ok.sum()), grp[CHARS18].to_numpy(dtype=float)[ok]])
        bs.append(np.linalg.lstsq(X, y[ok], rcond=None)[0][1:])
    if not bs:
        raise ValueError("no FM months")
    return np.mean(bs, axis=0), len(bs)


def fidelity_check(ours: pd.DataFrame, her_path: Path, K: int) -> dict:
    her = pd.read_csv(her_path)
    her = her[her["K"] == K]
    her_w = her.pivot(index="month", columns="factor", values="return_decimal")
    her_w.index = pd.PeriodIndex(her_w.index, freq="M")
    her_w.columns = [f"F{int(c)}" for c in her_w.columns]
    common = ours.index.intersection(her_w.index)
    if len(common) < 120:
        raise RuntimeError(f"K{K}: only {len(common)} common months with her archive")
    a = ours.loc[common].to_numpy(float)
    b = her_w.loc[common].to_numpy(float)
    rows = []
    for j in range(a.shape[1]):
        rows.append(dict(K=K, factor=f"F{j+1}", n=len(common),
                         corr=float(np.corrcoef(a[:, j], b[:, j])[0, 1]),
                         max_abs_diff=float(np.max(np.abs(a[:, j] - b[:, j]))),
                         rms_diff_over_std=float(np.sqrt(np.mean((a[:, j] - b[:, j]) ** 2))
                                                 / np.std(b[:, j], ddof=1)),
                         her_mean=float(b[:, j].mean()), our_mean=float(a[:, j].mean()),
                         her_std=float(b[:, j].std(ddof=1)), our_std=float(a[:, j].std(ddof=1))))
    df = pd.DataFrame(rows)
    min_corr = float(df["corr"].min())
    status = "PASS" if min_corr >= CORR_PASS else ("WARN" if min_corr >= WARN else "FAIL")
    return {"K": K, "min_corr": min_corr, "status": status, "rows": df}


# ----------------------------------------------------------------------
# 分年块面板（她的 phase2_panel.py 口径）
# ----------------------------------------------------------------------
def build_panel_chunked(dl) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    import characteristics as ch
    from factors import prepare
    from data_loader import load_crsp

    fa = dl.load_comp("a", columns=ch.FUND_COLS + ch.EXT_FUND_COLS)
    original_me = dl.crsp_monthend_me
    original_load_comp = ch.load_comp
    z_chunks, lab_chunks, audit_rows = [], [], []
    for year in range(2001, 2026):
        start = "2000-01-03" if year == 2001 else f"{year-1}-01-01"
        end = min(f"{year+1}-02-07", "2025-12-31")
        d = prepare(start=start, end=end, top_univ=3000)
        if d.ff["rf"].isna().any():
            raise RuntimeError(f"FF rf missing on CRSP calendar days in {year}")
        # 她的 stage1 alignment gate：形成快照必须等于 FF 日历当月最后交易日
        from data_loader import load_ff
        ff_raw = load_ff(start=start, end=end)
        ff_end = pd.DatetimeIndex(ff_raw["date"].groupby(
            pd.DatetimeIndex(ff_raw["date"]).to_period("M")).max().values)
        if not d.rebal.isin(ff_end).all():
            raise RuntimeError(f"CRSP rebal != FF calendar month-ends in {year}")
        del ff_raw
        target = d.rebal[(d.rebal >= max(pd.Timestamp(f"{year}-01-01"), FORM_START))
                         & (d.rebal <= min(pd.Timestamp(f"{year}-12-31"), FORM_END))]
        if len(target) == 0:
            del d
            continue
        all_dates = d.rebal
        target_next = all_dates[all_dates > target[-1]][:1]
        d.rebal = target.append(target_next)
        d.univ = d.univ.reindex(d.rebal)

        def bounded_me(start=None, end=None, decisions=None):
            return original_me(start=f"{year}-01-01",
                               end=min(f"{year+1}-02-07", "2025-12-31"),
                               decisions=decisions)
        ch.crsp_monthend_me = bounded_me
        ch.load_comp = lambda *a, columns=None, **k: fa[columns].copy()
        chars = ch.all_chars_ext(d)

        # 自然月标签 + 退市分量
        extra = load_crsp(columns=["permno", "date", "delret", "delret_imputed"],
                          start=start, end=end, float32=True)
        dr = extra.pivot(index="date", columns="permno", values="delret").reindex(
            index=d.ret.index, columns=d.ret.columns)
        di = extra.pivot(index="date", columns="permno", values="delret_imputed").reindex(
            index=d.ret.index, columns=d.ret.columns)
        del extra
        fwd_nat, rf_m = natural_month_labels(d.ret, d.ff["rf"], d.rebal, dr, di)
        del dr, di

        raw, complete, names, coverage = ch.build_panel(d, fwd_nat, chars)
        # P2-12：她的 accounting_available_at 前视审计（future==0）
        me_audit = bounded_me(decisions=target)
        merged_audit = dl.merge_comp_crsp(fa, me_audit)
        matched = merged_audit["avail"].notna()
        accounting_future = int((merged_audit.loc[matched, "avail"]
                                 > merged_audit.loc[matched, "date"]).sum())
        if accounting_future:
            raise RuntimeError(f"accounting look-ahead in {year}: {accounting_future}")
        del merged_audit, me_audit
        z = ch.standardize(complete, names)
        # 她的硬验收：逐月 |mean|<1e-5、|std(ddof=0)-1|<1e-5
        meanerr = float(z.groupby("t")[names].mean().abs().max().max())
        sderr = float((z.groupby("t")[names].std(ddof=0) - 1).abs().max().max())
        if not (meanerr < 1e-5 and sderr < 1e-5):
            raise RuntimeError(f"standardize acceptance failed {year}: {meanerr} {sderr}")
        z["constant"] = 1.0
        z = z.rename(columns={"t": "formation_date", "ret": "natural_excess"})
        z = z[["formation_date", "permno"] + NAMES + ["natural_excess"]]
        # 只保留目标形成月（next formation 仅用于区间定义）
        z = z[z["formation_date"].isin(target)]
        lab = z.set_index(["formation_date", "permno"])["natural_excess"]
        z_chunks.append(z.drop(columns=["natural_excess"]))
        lab_chunks.append(lab)
        audit_rows.append(dict(year=year, formations=len(target), rows=len(z),
                               finite_labels=int(np.isfinite(lab).sum()),
                               mean_error=meanerr, std_error=sderr,
                               accounting_future=accounting_future))
        print(f"    {year}: {len(target)} 形成月 / {len(z):,} 行 / "
              f"有限标签 {int(np.isfinite(lab).sum()):,}", flush=True)
        del d, chars, raw, complete, z, fwd_nat, rf_m, lab
        gc.collect()
    ch.crsp_monthend_me = original_me
    ch.load_comp = original_load_comp
    z_panel = pd.concat(z_chunks, ignore_index=True)
    labels = pd.concat(lab_chunks)
    if z_panel.duplicated(["formation_date", "permno"]).any():
        raise RuntimeError("duplicate panel keys")
    return z_panel, labels, pd.DataFrame(audit_rows)


# ----------------------------------------------------------------------
# 自检
# ----------------------------------------------------------------------
def self_test() -> int:
    rng = np.random.default_rng(7)
    days = pd.to_datetime(["2020-01-31", "2020-02-03", "2020-02-04", "2020-02-28",
                           "2020-03-02", "2020-03-31"])
    ret = pd.DataFrame([[0.01, 0.02, np.nan],
                        [0.02, 0.01, 0.03],
                        [0.01, -0.01, np.nan],
                        [-0.01, 0.02, 0.01],
                        [0.03, 0.01, 0.02],
                        [0.01, 0.02, -0.02]], index=days, columns=[1, 2, 3])
    rf = pd.Series([0.0001] * 6, index=days)
    rebal = pd.DatetimeIndex([days[0], days[3]])
    fwd, _ = natural_month_labels(ret, rf, rebal)
    feb_rf = 1.0001 ** 3 - 1
    assert abs(fwd.iloc[0, 0] - (1.02 * 1.01 * 0.99 - 1 - feb_rf)) < 1e-12
    assert np.isnan(fwd.iloc[0, 2])          # 股3 二月缺 02-04
    mar_rf = 1.0001 ** 2 - 1
    assert abs(fwd.iloc[1, 1] - (1.01 * 1.02 - 1 - mar_rf)) < 1e-12
    # 退市分量：股1 末日(02-28)真实 delret → 接受；股2 月中(02-04) delret → 拒绝
    dr = pd.DataFrame(np.nan, index=days, columns=[1, 2, 3])
    dr.loc[days[3], 1] = -0.5
    dr.loc[days[2], 2] = -0.3
    di = pd.DataFrame(False, index=days, columns=[1, 2, 3])
    fwd2, _ = natural_month_labels(ret, rf, rebal, dr, di)
    assert np.isfinite(fwd2.iloc[0, 0])
    assert np.isnan(fwd2.iloc[0, 1])
    # 末日插补 delret → 拒绝
    di.loc[days[3], 1] = True
    fwd3, _ = natural_month_labels(ret, rf, rebal, dr, di)
    assert np.isnan(fwd3.iloc[0, 0])
    # tot_ret < -1 → 拒绝（她的 bad_ret 守卫）
    ret_bad = ret.copy()
    ret_bad.iloc[1, 0] = -1.5
    fwd4, _ = natural_month_labels(ret_bad, rf, rebal)
    assert np.isnan(fwd4.iloc[0, 0])
    print("[self-test] natural-month labels + delisting acceptance PASS")

    L, K, n = 19, 5, 200
    Z = np.column_stack([np.ones(n), rng.normal(size=(n, L - 1))])
    G = rng.normal(size=(L, K))
    f_true = rng.normal(size=K)
    y = Z @ G @ f_true + rng.normal(scale=0.01, size=n)
    Q, W, N = month_moments(Z, y)
    f_hat = realized_factor(G, W, Q)
    np.testing.assert_allclose(f_hat, np.linalg.lstsq(Z @ G, y, rcond=None)[0],
                               rtol=1e-10, atol=1e-12)
    print("[self-test] realized factor = cross-sectional OLS PASS")

    months = pd.period_range("2010-01", periods=80, freq="M")
    fac = pd.DataFrame(rng.normal(size=(80, 3)), index=months, columns=["F1", "F2", "F3"])
    formations = pd.DatetimeIndex([m.to_timestamp(how="end") for m in months[60:]])
    cf = rolling_covf(fac, formations)
    t = formations[5]
    M = t.to_period("M")
    manual = np.cov(fac.loc[(fac.index <= M) & (fac.index > M - 60)].to_numpy().T, ddof=1)
    np.testing.assert_allclose(cf[t][0], manual, atol=1e-12)
    fac2 = fac.copy()
    fac2.loc[fac2.index > M] += 100.0
    np.testing.assert_allclose(rolling_covf(fac2, formations)[t][0], cf[t][0], atol=1e-12)
    print("[self-test] rolling covf no-lookahead PASS")

    eps = pd.DataFrame(rng.normal(size=(80, 4)), index=months, columns=[1, 2, 3, 4])
    eps.iloc[:50, 3] = np.nan
    Dm = rolling_D(eps, formations)
    t0 = formations[0]
    M0 = t0.to_period("M")
    sel = eps.loc[(eps.index <= M0) & (eps.index > M0 - 60)]
    np.testing.assert_allclose(Dm.loc[t0, 1], sel[1].var(ddof=1), atol=1e-12)
    assert np.isnan(Dm.loc[t0, 4])           # 11 < 24
    print("[self-test] rolling D min-obs PASS")

    bad = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-14]])
    fixed, ridged = covf_stable(bad)
    assert ridged and np.isfinite(np.linalg.cond(fixed))
    print("[self-test] covf ridge PASS")
    print("[self-test] ALL PASS")
    return 0


# ----------------------------------------------------------------------
# 全量
# ----------------------------------------------------------------------
def run_full(outdir: Path, force: bool) -> int:
    from threadpoolctl import threadpool_limits

    outdir.mkdir(parents=True, exist_ok=True)
    manifest_path = outdir / "model_manifest.json"
    if manifest_path.exists() and not force:
        raise FileExistsError(f"{manifest_path} 已存在；用 --force")
    for key, p in DATA_PATHS.items():
        if not p.exists():
            raise FileNotFoundError(f"输入缺失 {key}: {p}")
    link_sha = sha256(DATA_PATHS["link"])
    link_match = link_sha == HER_LINK_SHA
    import pyarrow.parquet as pq
    link_rows = pq.ParquetFile(DATA_PATHS["link"]).metadata.num_rows
    print(f"[0] link 重建哈希 {'==' if link_match else '!='} 同事冻结 "
          f"({link_sha[:16]}…)，行数 {link_rows:,}（同事冻结 60,987）", flush=True)
    if link_rows != 60987:
        raise RuntimeError(f"link 行数 {link_rows} != 同事冻结 60987；停止排查")
    if not link_match:
        print("    警告：link 字节哈希与同事不同（行数一致，疑似 polars 序列化版本差），"
              "披露并继续（因子闸门量化内容差异）", flush=True)

    print("[1/7] 绑定 DAta.updated + 分年块面板 ...", flush=True)
    dl = bind_data()
    z_panel, labels, audit = build_panel_chunked(dl)
    audit.to_csv(outdir / "panel_year_audit.csv", index=False)
    formations_all = pd.DatetimeIndex(sorted(z_panel["formation_date"].unique()))
    print(f"    面板 {len(z_panel):,} 行 / {len(formations_all)} 形成月 / "
          f"有限标签 {int(np.isfinite(labels).sum()):,} "
          f"(同事 phase2: {HER_PANEL_ROWS:,}/{HER_FORMATIONS}/{HER_PANEL_LABELS:,}，"
          f"M1 修复未运行+窗口扩展一月)", flush=True)
    z_panel.to_parquet(outdir / "z_panel.parquet", index=False)
    del dl
    gc.collect()

    print("[2/7] 逐标签月矩 ...", flush=True)
    zp = z_panel.copy()
    zp["label_month"] = zp["formation_date"].dt.to_period("M") + 1
    lab_df = labels.rename("natural_excess").reset_index()
    lab_df["label_month"] = lab_df["formation_date"].dt.to_period("M") + 1
    zp = zp.merge(lab_df[["formation_date", "permno", "label_month", "natural_excess"]],
                  on=["formation_date", "permno", "label_month"], how="left",
                  validate="one_to_one")
    monthly = {}
    for M, grp in zp.groupby("label_month", sort=True):
        g = grp[np.isfinite(grp["natural_excess"])]
        if len(g) < 50:
            continue
        Zm = g[NAMES].to_numpy(dtype=float)
        ym = g["natural_excess"].to_numpy(dtype=float)
        q, w, n = month_moments(Zm, ym)
        if np.linalg.matrix_rank(w) != len(NAMES):
            raise RuntimeError(f"label month {M}: W rank deficient")
        monthly[M] = (q, w, n, float(ym @ ym), Zm, ym)
    all_months = pd.PeriodIndex(sorted(monthly), freq="M")
    train_months = {
        "warmup": all_months[(all_months >= TRAIN_START) & (all_months <= CUT_WARMUP)],
        "formal": all_months[(all_months >= TRAIN_START) & (all_months <= CUT_FORMAL)],
    }
    del zp, lab_df
    gc.collect()

    print("[3/7] 两 regime × K5/K6 审计拟合 ...", flush=True)
    from l18_core import coefficients, sse
    fits, fit_rows = {}, []
    with threadpool_limits(limits=1):
        for regime, tm in train_months.items():
            Q = np.stack([monthly[m][0] for m in tm], axis=1)
            W = np.stack([monthly[m][1] for m in tm], axis=2)
            N = np.array([monthly[m][2] for m in tm], dtype=float)
            yy = sum(monthly[m][3] for m in tm)
            for K in K_LIST:
                best, rows = fit_audited(Q, W, N, K, yy)
                best["SSE"] = float(sse(Q, W, N, coefficients(best), yy))
                fits[(regime, K)] = best
                fit_rows.extend([dict(regime=regime, **r) for r in rows])
                np.savez_compressed(outdir / f"gamma_{regime}_K{K}.npz",
                                    G=best["G"], F=best["F"], SSE=best["SSE"],
                                    selected_seed=best["selected_seed"],
                                    train_months=np.array([str(m) for m in tm]))
                print(f"    {regime} K{K}: seed={best['selected_seed']} "
                      f"SSE={best['SSE']:.6f} iter={best['iterations']} "
                      f"n={int(N.sum()):,} months={len(tm)}", flush=True)
    pd.DataFrame(fit_rows).to_csv(outdir / "training_diagnostics.csv", index=False)

    print("[4/7] 实现因子 + lstsq 校验 ...", flush=True)
    factors = {}
    for (regime, K), best in fits.items():
        G = best["G"]
        rows = []
        for M in all_months:
            q, w, n, _, Zm, ym = monthly[M]
            f = realized_factor(G, w, q)
            np.testing.assert_allclose(f, np.linalg.lstsq(Zm @ G, ym, rcond=None)[0],
                                       rtol=1e-9, atol=1e-11)
            rows.append(dict(label_month=M, **{f"F{j+1}": f[j] for j in range(K)},
                             n=n, condition=float(np.linalg.cond(G.T @ w @ G))))
        fac = pd.DataFrame(rows).set_index("label_month")
        fac.index = pd.PeriodIndex(fac.index, freq="M")
        factors[(regime, K)] = fac
        fac.to_csv(outdir / f"realized_factors_{regime}_K{K}.csv")

    print("[5/7] 忠实度闸门 ...", flush=True)
    fid_rows, fid_status = [], {}
    for K in K_LIST:
        res = fidelity_check(factors[("formal", K)][[f"F{j+1}" for j in range(K)]],
                             HER_FACTORS, K)
        fid_rows.append(res["rows"])
        fid_status[K] = res
        print(f"    K{K}: min_corr={res['min_corr']:.6f} → {res['status']}", flush=True)
    pd.concat(fid_rows, ignore_index=True).to_csv(outdir / "fidelity_report.csv", index=False)
    if any(fid_status[K]["status"] == "FAIL" for K in K_LIST):
        raise RuntimeError("忠实度闸门 FAIL（corr<0.95）；停止排查")

    print("[6/7] 逐形成月风险输入 + FM b ...", flush=True)
    deploy_formations = formations_all[formations_all >= pd.Timestamp("2010-01-01")]
    regime_of = {t: ("warmup" if t.to_period("M") <= pd.Period("2014-12", "M") else "formal")
                 for t in deploy_formations}
    z_by_formation = {t: g["permno"].to_numpy() for t, g in z_panel.groupby("formation_date")}
    covf_rows, d_frames, fm_rows, D_long = [], [], [], []
    for regime in ("warmup", "formal"):
        ts = [t for t in deploy_formations if regime_of[t] == regime]
        if not ts:
            continue
        for K in K_LIST:
            fac = factors[(regime, K)]
            cf = rolling_covf(fac[[f"F{j+1}" for j in range(K)]], pd.DatetimeIndex(ts))
            for t in ts:
                covf_rows.append(dict(regime=regime, K=K, formation_date=t,
                                      n_obs=cf[t][2], ridged=cf[t][1],
                                      **{f"covf_{i}{j}": cf[t][0][i, j]
                                         for i in range(K) for j in range(K)}))
            GK = fits[(regime, K)]["G"]
            eps = residual_matrix(z_panel, labels, GK,
                                  fac[[f"F{j+1}" for j in range(K)]])
            Dm = rolling_D(eps, pd.DatetimeIndex(ts))
            for t in ts:
                s = Dm.loc[t]
                in_z = s.reindex(z_by_formation[t]).dropna()
                med = float(in_z.median()) if len(in_z) else np.nan
                d_frames.append(dict(regime=regime, K=K, formation_date=t,
                                     D_median=med, n_D=int(in_z.shape[0])))
                D_long.append(pd.DataFrame({"regime": regime, "K": K,
                                            "formation_date": t, "permno": s.index,
                                            "D_raw": s.to_numpy()}))
            del eps, Dm
            gc.collect()
        b, nb = fm_b(z_panel, labels, train_months[regime])
        fm_rows.append(dict(regime=regime, n_months=nb,
                            **{nm: b[j] for j, nm in enumerate(CHARS18)}))
    pd.DataFrame(covf_rows).to_csv(outdir / "covf_per_formation.csv", index=False)
    pd.DataFrame(d_frames).to_csv(outdir / "D_median_per_formation.csv", index=False)
    pd.concat(D_long, ignore_index=True).to_parquet(outdir / "D_raw_long.parquet", index=False)
    pd.DataFrame(fm_rows).to_csv(outdir / "fm_b_regime.csv", index=False)

    print("[7/7] manifest ...", flush=True)
    her_diag = pd.read_csv(HER_DIAG)
    her_diag = her_diag[her_diag["accepted"]].groupby("K")["SSE"].first()
    inputs = {str(p): {"sha256": sha256(p), "bytes": p.stat().st_size}
              for p in list(DATA_PATHS.values()) + [SNAP / "l18_core.py", HER_FACTORS]}
    manifest = {
        "version": "ipca-true-model-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(UPDATED),
        "link_rebuilt_sha256": link_sha, "link_matches_her_frozen": link_match,
        "link_rebuilt_rows": int(link_rows), "her_link_rows": 60987,
        "panel_rows": int(len(z_panel)), "formations": int(len(formations_all)),
        "finite_labels": int(np.isfinite(labels).sum()),
        "her_phase2_panel": {"rows": HER_PANEL_ROWS, "formations": HER_FORMATIONS,
                             "labels": HER_PANEL_LABELS,
                             "note": "M1 gvkey 修复未运行；形成窗扩展至 2025-11；标签接受近似"},
        "train_windows": {r: [str(tm.min()), str(tm.max()), len(tm),
                              int(sum(monthly[m][2] for m in tm))]
                          for r, tm in train_months.items()},
        "her_training": {"months": HER_TRAIN_MONTHS, "stock_months": HER_TRAIN_N,
                         "SSE": {str(k): float(v) for k, v in her_diag.items()}},
        "our_SSE": {f"{r}_K{k}": fits[(r, k)]["SSE"] for r in train_months for k in K_LIST},
        "fidelity": {str(K): {"min_corr": fid_status[K]["min_corr"],
                              "status": fid_status[K]["status"]} for K in K_LIST},
        "regime_map": {"warmup_formations": ["2010-01", "2014-12"],
                       "formal_formations": ["2015-01", "2025-11"]},
        "risk_inputs": {"covf_win": COVF_WIN, "covf_min": COVF_MIN,
                        "D_win": D_WIN, "D_min": D_MIN, "D_floor_stage2": D_FLOOR,
                        "ridge": RIDGE, "cond_thresh": COND_THRESH},
        "inputs": inputs,
        "caveats": [
            "CRSP/FF/comp_funda/comp_fundq 与同事冻结逐字节一致；link 重建哈希见上",
            "M1 gvkey 修复链未运行（Panel A bf198bdb 不可直接复现）→ 因子闸门量化差异",
            "自然月标签接受=全程有限路径+末日非插补退市；无外部事件核验（Gate D 披露延续）",
            "RESTATED 财报+固定 6mo 滞后；Gamma 为本地重拟合（她的 npz 未入库）",
            "形成窗扩展 2025-11 一月（训练窗不变）；2025-12 因子为本地新增",
            "月矩 min-50 过滤为本地近似（她无此过滤）；panel_year_audit.csv 核实是否触发",
            "accounting_available_at 前视审计已补（future==0 逐年断言）",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    print(f"[done] 工件在 {outdir}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--outdir", type=Path, default=HERE)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    return run_full(args.outdir, args.force)


if __name__ == "__main__":
    raise SystemExit(main())