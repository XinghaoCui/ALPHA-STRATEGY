"""第 0 步：按 rerun_new_baseline.py 的同一流程重建动量组合 core 与小盘隔夜反转，
与 results/new_baseline_components.csv 逐月核对，并把面板缓存到 scratch/mech_cache。

只调用同学模块里的纯函数，不写 work_legacy。high52w 用同一公式单独计算（只需 adjhigh），
是否可用由核对结果决定。
输出：mechanism/rebuild_monthly.csv（重建的月度序列）、mechanism/rebuild_check.csv（核对表）、
      mech_cache/*.pkl、mech_cache/BUILD_DONE（完成标记）。
"""
from __future__ import annotations
import gc
import resource
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd

from common import OUT, CACHE, COMPONENTS, C10, save_panel
from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import forward_returns, _leg_to
from characteristics_alpha import _monthly_from_daily
from momentum_targetvol import build_ls, realized_vol
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom
from overnight_smallcap_leg import rank_band, raw_price_panel
from sota_additions import iv3_weights
from execution_capacity import ls_names2
from rerun_fix2_shortside import buyhold_core_monthly

T0 = time.time()


def log(msg):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:7.0f}s, 峰值RSS {rss:5.1f}GB] {msg}", flush=True)


def high52w(d, ah):
    """characteristics_alpha3 的 high52w：adjclose_t / 过去 252 日 adjhigh 最大值。"""
    cv = d.close.values
    out = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        cidx = np.where(d.univ.iloc[j].values)[0]
        if len(cidx) < 10 or i < 251:
            continue
        u = d.univ.iloc[j].values
        hmax = np.nanmax(ah[i - 251:i + 1][:, cidx], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            h = cv[i, cidx] / hmax
        h[~np.isfinite(h)] = np.nan
        out.iloc[j, cidx] = np.where(u[cidx], h, np.nan)
    return out


def main():
    log("prepare(top_univ=3000)")
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    gc.collect()
    args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)
    log(f"股票数 {len(act)}，交易日 {len(d.close)}，调仓月 {len(d.rebal)}")
    px = load_crsp(columns=["permno", "date", "adjopen", "adjhigh", "turnover"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index().reindex(index=d.close.index, columns=d.close.columns)
    ah = px.pivot(index="date", columns="permno", values="adjhigh").sort_index().reindex(index=d.close.index, columns=d.close.columns)
    to = px.pivot(index="date", columns="permno", values="turnover").sort_index().reindex(index=d.close.index, columns=d.close.columns)
    del px; gc.collect()
    log("开盘/最高/换手面板就绪")

    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    h52 = high52w(d, ah.values)
    del ah; gc.collect()
    zh52 = zscore_frame(1 * h52.where(d.univ), d.univ)       # EXPECT_SIGN["high52w"] = +1
    _, ls_m, _ = build_ls(d, zm); _, ls_i, _ = build_ls(d, zi); _, ls_h, _ = build_ls(d, zh52)
    w3 = iv3_weights({"m": ls_m, "i": ls_i, "h": ls_h}, 36, 0.6)
    compB2 = zm.mul(w3["m"], axis=0) + zi.fillna(0).mul(w3["i"], axis=0) + zh52.fillna(0).mul(w3["h"], axis=0)
    log("compB2 就绪")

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
    rpos = [d.close.index.get_loc(t) for t in d.rebal]; opv = op.values
    fo_arr = np.full((len(d.rebal), opv.shape[1]), np.nan, dtype=np.float32)
    for k in range(len(d.rebal) - 1):
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        if b >= opv.shape[0]:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            fo_arr[k] = opv[b] / opv[a] - 1.0
    fwd_open = pd.DataFrame(fo_arr, index=d.rebal, columns=d.close.columns)
    fwd40 = forward_returns(d)
    prc = raw_price_panel(d)
    del on, on_m, onv, fo_arr; gc.collect()
    log("小盘隔夜反转信号就绪")

    bh_monthly, bh_to = buyhold_core_monthly(d, compB2)
    mk, beta = hedge_series(bh_monthly, d, args.beta_win)
    _, _, dailyB = ls_names2(d, compB2, with_daily=True)
    sigma = realized_vol(dailyB, bh_monthly.index, args.window)
    lev = (args.target / sigma).clip(upper=args.cap).where(sigma.notna(), 1.0)
    core_net = (bh_monthly - beta * mk) * lev - 2 * C10 * bh_to.reindex(bh_monthly.index).fillna(0) * lev
    res = ls_names2(d, sigS, stock_monthly=fwd_open, pit_selection=True, fallback_monthly=fwd40)
    gS = res[0]
    toS = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in res[1]], index=gS.index)
    nS = gS - 2 * C10 * toS
    log("组合收益就绪")

    rb = pd.DataFrame({"core_gross_unhedged": bh_monthly, "core_turnover": bh_to, "core_beta": beta,
                       "mkt_fwd": mk, "core_lev": lev, "core_net": core_net,
                       "smallcap_gross": gS, "smallcap_turnover": toS, "smallcap_net": nS})
    rb.to_csv(OUT / "rebuild_monthly.csv")
    ref = pd.read_csv(COMPONENTS, index_col=0, parse_dates=True)
    rows = []
    for mine, theirs in [("core_gross_unhedged", "core_gross_unhedged"), ("core_net", "core_net"),
                         ("core_beta", "core_beta"), ("core_lev", "core_lev"), ("core_turnover", "core_turnover"),
                         ("mkt_fwd", "mkt_fwd"), ("smallcap_net", "smallcap_on_rev_net")]:
        a = rb[mine].reindex(ref.index); b = ref[theirs]
        ok = a.notna() & b.notna()
        rows.append(dict(重建列=mine, 参照列=theirs, 参照月数=int(b.notna().sum()), 共同月数=int(ok.sum()),
                         最大绝对误差=float((a - b)[ok].abs().max()), 相关=float(a[ok].corr(b[ok])),
                         重建起始月=str(rb[mine].first_valid_index().date())))
    chk = pd.DataFrame(rows)
    chk.to_csv(OUT / "rebuild_check.csv", index=False)
    print(chk.to_string(index=False), flush=True)

    for nm, obj in [("close", d.close), ("ret", d.ret), ("mcap", d.mcap), ("dollarvol", d.dollarvol), ("ff", d.ff),
                    ("rebal", d.rebal), ("univ", d.univ), ("op", op), ("turnover", to), ("prc", prc),
                    ("compB2", compB2), ("zm", zm), ("zi", zi), ("zh52", zh52), ("w3", w3), ("sigS", sigS), ("band", band),
                    ("fwd_open", fwd_open), ("fwd40", fwd40)]:
        save_panel(nm, obj)
    (CACHE / "BUILD_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("缓存写完")


if __name__ == "__main__":
    main()
