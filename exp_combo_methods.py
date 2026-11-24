"""多种组合方法找最佳配比（夜任务3，负责人「风险平价/AP-tree/随机森林都试一试」）。

复用 exp_weight_opt 已验证的 5 腿（core M overlay / small M / WQ40 Q / neiss Q / OLS+IPCA M），
腿本身已扣 flat10bp 成本。本脚本只比较【资本配比方法】，不改动腿构造。

方法分两类，严格区分（防"全样本择优"前视）：
  A. in-sample 锚点（仅参照，不可直接采纳）：
     - equal 等权
     - iv_full 全样本逆波动（用整段 σ → 含前视，只作锚点）
     - grid 网格最优（exp_weight_grid.csv 全样本择优 → 含选择偏差，只作锚点）
  B. 滚动 OOS（可信证据，权重只用 ≤t 数据，每 6 月重估，持有到下次重估）：
     - iv_roll 滚动逆波动风险平价（trailing 36mo σ，shift(1)）
     - erc_roll 真·等风险贡献 ERC（trailing 60mo Ledoit-Wolf 协方差，scipy 解 RC 相等）
     - mv_roll 滚动均值方差（trailing 60mo LW 协方差 + 均值，max-Sharpe 切线，long-only）
     - rf_roll 随机森林（扩展窗训练，预测各腿下月收益 → 正预测归一配比；浅树防过拟合）
     - tree_roll 回归树（AP-tree 代理：浅层 CART 条件配比；注：真 AP-tree 是横截面选股工具，
       此处用作腿配比的条件代理，如实标注，不等同于论文 AP-tree）

OOS 纪律：t 月权重只用 <t 月的腿收益估计；rf/tree 训练样本的目标月必须 <t；
特征全为 trailing（≤t）。热身期（前 60mo）不交易 → OOS 序列从首个有效权重月起。

评价（预登记）：主指标净夏普，全样本/近年2021+/弱段2016-20 三段都报；
另报【共同窗】（所有 OOS 方法都有效的月份）公平对比。采纳判据＝OOS 净夏普>新基线
且配对区块自助 CI 排除 0 且弱段不恶化。in-sample 锚点不参与采纳判定。
腿已净成本；配比再平衡的额外换手单列（固定权重法≈0，滚动法每 6 月一次）。

用法：py exp_combo_methods.py
"""
from __future__ import annotations
import gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import _leg_to
from characteristics_alpha import _monthly_from_daily
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4
from momentum_targetvol import build_ls, realized_vol
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom
from overnight_smallcap_leg import rank_band
from sota_additions import iv3_weights
from execution_capacity import ls_names2
from rerun_fix2_shortside import buyhold_core_monthly
from exp_factor_freq import leg_from_signal
from exp_weight_opt import boot_diff

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010
LEGS = ["core", "small", "wq40Q", "neissQ", "ipca"]


def sh(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 2 and x.std() > 0 else float("nan")


def build_legs():
    """与 exp_weight_opt.main 完全同口径构造 5 腿月净收益（已审计无前视）。"""
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    fos = pd.read_csv(R / "flagship_opt_series_u3000.csv", index_col=0, parse_dates=True)
    wm_iv = fos["wm_iv"]; del fos; gc.collect()
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    neiss = (ES3["net_equity_iss"] * g3["net_equity_iss"]).where(d.univ)
    cand_idio = (ES3["idio_vol"] * g3["idio_vol"]).where(d.univ)
    del g3; gc.collect()
    _, ls_m, _ = build_ls(d, zm); _, ls_i, _ = build_ls(d, zi); _, ls_h, _ = build_ls(d, zh52)
    w3 = iv3_weights({"m": ls_m, "i": ls_i, "h": ls_h}, 36, 0.6)
    compB2 = zm.mul(w3["m"], axis=0) + zi.fillna(0).mul(w3["i"], axis=0) + zh52.fillna(0).mul(w3["h"], axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        on = op / d.close.shift(1) - 1.0
    on_m = _monthly_from_daily(d, on); onv = on_m.values
    on_mom = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        if j < 13:
            continue
        block = onv[j - 12:j]; cnt = (~np.isnan(block)).sum(0)
        cum = np.nanprod(1.0 + block, axis=0) - 1.0; cum[cnt < 8] = np.nan
        on_mom.iloc[j] = np.where(d.univ.iloc[j].values, cum, np.nan)
    band = rank_band(d, d.rebal, 1000, 3000, top=3000)
    sigS = (-on_mom).where(band)
    g4 = all_chars_alpha4(d); w40 = g4["wq_alpha40"].where(d.univ)
    # 新腿候选（夜任务1：近年强势/稳健因子并入主策略）——M 频，符号同生产先验
    from characteristics_alpha4 import EXPECT_SIGN as ES4
    cand_sig = {"pv_diverge": (ES4["pv_diverge"] * g4["pv_diverge"]).where(d.univ),
                "quiet_mom": (ES4["quiet_mom"] * g4["quiet_mom"]).where(d.univ)}
    del g4, on, on_m, onv; gc.collect()
    bh_monthly, bh_to = buyhold_core_monthly(d, compB2)
    mk, beta = hedge_series(bh_monthly, d, args.beta_win)
    _, _, dailyB = ls_names2(d, compB2, with_daily=True)
    sigma = realized_vol(dailyB, bh_monthly.index, args.window)
    lev = (args.target / sigma).clip(upper=args.cap).where(sigma.notna(), 1.0)
    coreM = (bh_monthly - beta * mk) * lev - 2 * C10 * bh_to.reindex(bh_monthly.index).fillna(0) * lev
    me = d.rebal
    qr = me[me.month % 3 == 0]
    sigS_ff = sigS.reindex(d.close.index).ffill()
    w40_ff = w40.reindex(d.close.index).ffill()
    neiss_ff = neiss.reindex(d.close.index).ffill()
    smallM = leg_from_signal(d, lambda t, i: sigS_ff.loc[t].values if t in sigS_ff.index else None, me)
    w40M = leg_from_signal(d, lambda t, i: w40_ff.loc[t].values if t in w40_ff.index else None, me)
    w40Q = leg_from_signal(d, lambda t, i: w40_ff.loc[t].values if t in w40_ff.index else None, qr)
    neissQ = leg_from_signal(d, lambda t, i: neiss_ff.loc[t].values if t in neiss_ff.index else None, qr)
    r10 = pd.read_csv(R / "ipca_full_returns_20100101.csv", index_col=0, parse_dates=True)
    ch10 = pd.read_csv(R / "ipca_full_choice_20100101.csv", index_col=0)
    ipcaM = r10["OLS期望+IPCA协方差"] - 2 * C10 * float(ch10.loc["OLS期望+IPCA协方差", "换手"])
    idx = coreM.dropna().index

    def al_m(x):
        return pd.Series(x).reindex(idx)

    def al_q(x):
        s = pd.Series(x)
        return s.reindex(s.index.union(idx)).ffill().reindex(idx)

    legs = pd.DataFrame({"core": al_m(coreM), "small": al_m(smallM), "wq40Q": al_q(w40Q),
                         "neissQ": al_q(neissQ), "ipca": al_m(ipcaM), "wq40M": al_m(w40M)})
    # 新腿候选（M 频，已扣成本）
    cand = pd.DataFrame({
        "pv_diverge": al_m(leg_from_signal(d, lambda t, i: cand_sig["pv_diverge"].loc[t].values if t in cand_sig["pv_diverge"].index else None, me)),
        "idio_vol": al_m(leg_from_signal(d, lambda t, i: cand_idio.loc[t].values if t in cand_idio.index else None, me)),
        "quiet_mom": al_m(leg_from_signal(d, lambda t, i: cand_sig["quiet_mom"].loc[t].values if t in cand_sig["quiet_mom"].index else None, me)),
    })
    del d, op, compB2, bh_monthly, dailyB; gc.collect()
    return legs, cand


def erc_weights(cov):
    """等风险贡献（真·风险平价）：Spinu 对数障碍公式 min 0.5·w'Σw − (1/n)Σlog w_i，
    梯度 Σw − (1/n)/w 良态；解归一化后 RC_i=w_i(Σw)_i 相等。long-only。"""
    n = cov.shape[0]
    iv = 1.0 / np.sqrt(np.diag(cov)); x0 = iv / iv.sum() * n   # 量级~1，log 障碍良态

    def obj(w):
        return 0.5 * float(w @ cov @ w) - np.log(w).sum() / n

    def grad(w):
        return cov @ w - 1.0 / (n * w)

    res = minimize(obj, x0, jac=grad, method="L-BFGS-B",
                   bounds=[(1e-6, None)] * n, options={"maxiter": 1000, "ftol": 1e-15, "gtol": 1e-12})
    w = np.clip(res.x, 1e-6, None)
    return w / w.sum()


def mv_weights(mu, cov):
    """max-Sharpe 切线组合（long-only）：w ∝ Σ⁻¹μ，截负归一。"""
    try:
        raw = np.linalg.solve(cov, mu)
    except np.linalg.LinAlgError:
        raw = np.linalg.pinv(cov) @ mu
    w = np.clip(raw, 0.0, None)
    return w / w.sum() if w.sum() > 0 else np.ones(len(mu)) / len(mu)


def rolling_alloc(legs, method, warmup=60, reest=6, vol_win=36, cov_win=60):
    """滚动 OOS 配比：t 月权重只用 <t 数据；每 reest 月重估，期间持有。热身期 NaN。"""
    idx = legs.index
    W = pd.DataFrame(np.nan, index=idx, columns=legs.columns)
    cur = None
    for k in range(len(idx)):
        if k < warmup:
            continue
        if cur is None or (k - warmup) % reest == 0:
            hist = legs.iloc[:k]                      # 严格 <t（不含当月）
            if method == "iv":
                sd = hist.tail(vol_win).std()
                inv = 1.0 / sd.replace(0.0, np.nan)
                cur = (inv / inv.sum()).fillna(0.0).values
            elif method in ("erc", "mv"):
                h = hist.tail(cov_win).dropna()
                if len(h) < 24:                    # 样本不足→等权回退（防 LedoitWolf 空样本崩溃）
                    cur = np.ones(len(legs.columns)) / len(legs.columns)
                else:
                    cov = LedoitWolf().fit(h.values).covariance_
                    if method == "erc":
                        cur = erc_weights(cov)
                    else:
                        cur = mv_weights(h.mean().values, cov)
        if cur is not None:
            W.iloc[k] = cur
    return W


def make_xy(legs):
    """特征全 trailing（≤t）；目标 Y.loc[t]=leg.loc[t+1]（下月收益）。"""
    X = pd.DataFrame(index=legs.index)
    for c in legs.columns:
        s = legs[c]
        X[f"{c}_m3"] = s.rolling(3).mean()
        X[f"{c}_m6"] = s.rolling(6).mean()
        X[f"{c}_m12"] = s.rolling(12).mean()
        X[f"{c}_vol"] = s.rolling(12).std()
    Y = legs.shift(-1)
    return X, Y


def rolling_ml(legs, kind, warmup=60, reest=6):
    """扩展窗 ML 配比：训练目标月严格 ≤k-1（不含当月 legs[k]）；预测用 X.iloc[k-1]。"""
    X, Y = make_xy(legs)
    idx = legs.index
    W = pd.DataFrame(np.nan, index=idx, columns=legs.columns)
    model = None
    for k in range(len(idx)):
        if k < warmup:
            continue
        if model is None or (k - warmup) % reest == 0:
            # P0-2 完整修复（第二轮）：Y=legs.shift(-1) 使 Y[j]=legs[j+1]。旧 mask=Y.index<idx[k]
            # 选中 j≤k-1，含 j=k-1 → Y[k-1]=legs[k]＝当月收益进训练标签＝同期前视（即使预测端
            # 已用 X[k-1]，重估月仍用 legs[k] 当标签训练）。改 mask=Y.index<idx[k-1]：j≤k-2，
            # 目标 Y[j]=legs[j+1]≤legs[k-1]，训练完全不含当月 legs[k]。
            mask = Y.index < idx[k - 1]              # 目标月严格 ≤k-1 → 无同期前视
            Xtr = X.loc[mask].dropna()
            Ytr = Y.loc[Xtr.index].dropna()
            common = Xtr.index.intersection(Ytr.index)
            if len(common) >= 36:
                if kind == "rf":
                    model = RandomForestRegressor(n_estimators=120, max_depth=3,
                                                  min_samples_leaf=8, random_state=3, n_jobs=1)
                else:
                    model = DecisionTreeRegressor(max_depth=3, min_samples_leaf=12, random_state=3)
                model.fit(Xtr.loc[common].values, Ytr.loc[common].values)
        if model is not None:
            # P0-2 修复：预测特征改用 X.iloc[k-1]（严格 ≤k-1 月），与 iv/erc/mv 的 hist=legs.iloc[:k]
            # 约定对齐。旧版 X.iloc[k] 的 rolling 特征含当月 legs[k]，而 W[k] 又乘回 legs[k]
            # （apply_w）＝同期前视（权重依赖被加权的当月收益）。k>=warmup>=60 故 k-1 安全。
            xk = X.iloc[k - 1].values
            if np.isfinite(xk).all():
                pred = model.predict(xk.reshape(1, -1))[0]
                pos = np.clip(pred, 0.0, None)
                W.iloc[k] = pos / pos.sum() if pos.sum() > 0 else np.ones(len(legs.columns)) / len(legs.columns)
    return W


def apply_w(legs, W):
    return (legs * W).sum(axis=1).where(W.notna().all(axis=1))


def main():
    print("[1/4] 构造 5 腿（同 exp_weight_opt 口径）...", flush=True)
    legs_all, cand = build_legs()
    legs_all.to_csv(R / "combo_legs.csv")
    # 分析期＝2010+（ipca 腿 2010 起才有数据；与已采纳基线评估窗 191 月一致，
    # 避免早期月 ipca 全 NaN 致 LedoitWolf 空样本崩溃）
    legs_all = legs_all.loc["2010-01-01":]
    cand = cand.loc["2010-01-01":]
    legs = legs_all[LEGS]                          # 配比只用 5 腿；wq40M 仅供基线
    print(f"    腿月数 {len(legs)}，{legs.index.min().date()} → {legs.index.max().date()}", flush=True)
    # 已采纳新基线（旗舰 WQ40 为 M 月频，与 exp_weight_opt 完全一致）——含频率差，作总效应参照
    base = 0.8 * (0.56 * legs["core"] + 0.24 * legs["small"] + 0.20 * legs_all["wq40M"]) + 0.2 * legs["ipca"]
    # P1-2 修复：配比腿含 wq40Q/neissQ（Q频），已采纳基线用 wq40M（M频）→"OOS>基线"混入频率选择效应。
    # 增设【同腿等权基线】（与配比法用完全相同的 Q 腿），CI_vs同腿等权 隔离纯配比法效应（无频率混淆）；
    # CI_vs已采纳基线 保留作总效应（含频率差）参照。两者并报，结论以同腿对比为准。
    base_sameleg = legs.mean(axis=1)

    print("[2/4] in-sample 锚点 ...", flush=True)
    series = {}
    series["equal"] = legs.mean(axis=1)
    sd_full = legs.std()
    iv_full = (1.0 / sd_full) / (1.0 / sd_full).sum()
    series["iv_full(IS锚点)"] = legs.mul(iv_full, axis=1).sum(axis=1)
    grid = pd.read_csv(R / "exp_weight_grid.csv")
    b = grid.iloc[0]
    series["grid(IS锚点)"] = (b["core"] * legs["core"] + b["small"] * legs["small"] + b["wq40Q"] * legs["wq40Q"]
                              + b["neissQ"] * legs["neissQ"] + b["ipca"] * legs["ipca"])

    print("[3/4] 滚动 OOS 配比 ...", flush=True)
    oos = {}
    oos["iv_roll"] = apply_w(legs, rolling_alloc(legs, "iv"))
    oos["erc_roll"] = apply_w(legs, rolling_alloc(legs, "erc"))
    oos["mv_roll"] = apply_w(legs, rolling_alloc(legs, "mv"))
    oos["rf_roll"] = apply_w(legs, rolling_ml(legs, "rf"))
    oos["tree_roll(AP代理)"] = apply_w(legs, rolling_ml(legs, "tree"))
    series.update(oos)

    # 共同窗：所有 OOS 方法都有效的月份（公平对比）
    common = oos["iv_roll"].dropna().index
    for s in oos.values():
        common = common.intersection(s.dropna().index)
    print(f"    OOS 共同窗 {len(common)} 月：{common.min().date()} → {common.max().date()}", flush=True)

    print("[4/4] 评价 + CI ...", flush=True)
    rows = []
    for nm, s in series.items():
        ss = pd.Series(s)
        lo, med, hi = boot_diff(ss, base_sameleg)      # 同腿等权：纯配比法效应（无频率混淆）
        lo2, med2, hi2 = boot_diff(ss, base)           # 已采纳基线：总效应（含Q/M频率差）
        rows.append(dict(方法=nm, 全样本=sh(ss), 近年=sh(ss.loc["2021-01-01":]),
                         弱段=sh(ss.loc["2016-01-01":"2020-12-31"]),
                         共同窗=sh(ss.loc[common]),
                         CI同腿_lo=lo, CI同腿_hi=hi,
                         CI采纳_lo=lo2, CI采纳_hi=hi2,
                         月数=int(ss.dropna().shape[0])))
    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / "exp_combo_methods.csv", index=False)
    print(tbl.round(4).to_string(index=False), flush=True)
    print("    注：CI同腿=vs同腿等权（纯配比效应，无频率混淆，采纳判据以此为准）；"
          "CI采纳=vs已采纳基线（含Q/M频率差，总效应参照）", flush=True)

    # 逐一移除（固定 grid 锚点上做，量各腿边际；OOS 采纳另判）
    print("    逐一移除（grid 锚点）:", flush=True)
    loo = []
    gseries = series["grid(IS锚点)"]
    for c in LEGS:
        others = [x for x in LEGS if x != c]
        w = b[others] / b[others].sum()
        s = legs[others].mul(w, axis=1).sum(axis=1)
        loo.append(dict(移除=c, 全样本=sh(s), Δvs含该腿=sh(s) - sh(gseries)))
    pd.DataFrame(loo).to_csv(R / "exp_combo_loo.csv", index=False)
    print(pd.DataFrame(loo).round(4).to_string(index=False), flush=True)

    # 夜任务1：近年强势/稳健新腿并入基线增量（w=10%/20%，其余腿按基线比例缩放）
    # P2-1 修复：列名"单独全样本"误导——+w% 行实为【组合】序列且窗为 2010+。改"全样本2010+"＋"类型"列。
    print("    新腿并入基线增量:", flush=True)
    add_rows = []
    for c in cand.columns:
        cs = cand[c]
        add_rows.append(dict(新腿=c, 类型="单独腿", 全样本2010=sh(cs), 近年=sh(cs.loc["2021-01-01":]),
                             弱段=sh(cs.loc["2016-01-01":"2020-12-31"]),
                             与基线相关=float(cs.corr(base))))
        for w in [0.10, 0.20]:
            s = (1 - w) * base + w * cs
            lo, med, hi = boot_diff(s, base)
            add_rows.append(dict(新腿=f"{c}+{int(w*100)}%", 类型="组合", 全样本2010=sh(s),
                                 近年=sh(s.loc["2021-01-01":]), 弱段=sh(s.loc["2016-01-01":"2020-12-31"]),
                                 与基线相关=np.nan, CI_lo=lo, CI_hi=hi))
    add = pd.DataFrame(add_rows)
    add.to_csv(R / "exp_combo_addleg.csv", index=False)
    print(add.round(4).to_string(index=False), flush=True)
    print("已存 results/exp_combo_methods.csv / exp_combo_loo.csv / exp_combo_addleg.csv / combo_legs.csv", flush=True)


if __name__ == "__main__":
    main()