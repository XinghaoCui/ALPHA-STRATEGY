# -*- coding: utf-8 -*-
"""B+C：IBES正交μ第五腿（go/no-go闸门+变体+bootstrap/分段）与容量/AUM冲击诊断。

PREREG_extensions.md §B/§C；审查 code_review_ext.md（BLOCK→修复见 code_review_ext_fixes.md）。
单进程串行多次列式读取（非"一次加载"）。
P0-1修复：mu4/zib 信号通道用 prepare(None,None)+active列过滤（与ipca_true/生产同口径）；
signal_books/容量/orth_book 执行用2010-2025面板。两面板串行del+gc。
P1-1残差含截距；P1-2闸门FAIL停车；P1-3加收益相关闸门；P1-4 bootstrap+分段；
P1-5 base_new对冻结采纳复算闸门；P1-6 breakeven用FF6 alpha双口径；P1-7参与率标AUM+小盘对照+AUM-Sharpe曲线。
用法：PYTHONIOENCODING=utf-8 py -B results/ibes6_baseline_20261209/orth_ibes_capacity.py
"""
from __future__ import annotations
import gc
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIVE = ROOT / "results" / "fiveleg_improvement_20261201"
IPCATRUE = ROOT / "results" / "ipca_true_20261209"
H8DIR = ROOT / "results" / "new_data_alpha_20261208"
COREWIN = ROOT / "results" / "core_window_20261203"
for p in (ROOT, FIVE, IPCATRUE, H8DIR, COREWIN, HERE):
    sys.path.insert(0, str(p))

import exp_combo_methods as ecm
from factors import FactorData, prepare, raw_momentum
from portfolio_multifactor import zscore_frame
from portfolio_multifactor_strategy import build_intra_mom
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4
from characteristics_alpha import _monthly_from_daily
from overnight_smallcap_leg import rank_band
from holdings_ledger import target_book
from ipca_portfolio import tangency_ls
from ipca_true_model import NAMES
from capacity_trade_utils import trade_deltas
import p01_baseline as p01
import p03_capital_ledger as p03
import c1_capital_efficient as c1
from core_window_experiment import block_bootstrap
from research_ibes_small_replacement_h8 import signal_books
from research_ibes_alpha import build_ibes_monthly
from research_new_data_alpha import _signal_matrix

COST = 0.001
BEGIN, END = pd.Timestamp("2015-01-01"), pd.Timestamp("2025-10-31")
LEGS = tuple(p01.LEGS)
SEED, NBOOT, BLOCK = 20261209, 2000, 12
ADOPT_SUM = HERE / "adoption_summary.csv"
ADOPT_MON = HERE / "adoption_monthly_ibes6.csv"
ADOPT_FF6 = HERE / "adoption_ff6.csv"


def sh(e): return float(np.sqrt(12) * e.mean() / e.std(ddof=1))
def cagr(r): return float(np.prod(1 + r) ** (12 / len(r)) - 1)
def mdd(r):
    nav = np.concatenate([[1.0], np.cumprod(1 + r)]); return float((nav / np.maximum.accumulate(nav) - 1).min())


def signal_panel():
    """P0-1：与 ipca_true/生产同口径的全历史 active 过滤面板，供 mu4/zib。"""
    d = prepare(None, None, top_univ=3000)
    active = d.close.columns[d.univ.any(axis=0).values]
    return FactorData(d.close[active], d.ret[active], d.mcap[active], d.dollarvol[active],
                      d.ff, d.rebal, d.univ[active])


def build_mu4_zib(d):
    from data_loader import load_crsp
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    opn = px.pivot(index="date", columns="permno", values="adjopen").sort_index().reindex(index=d.close.index, columns=d.close.columns)
    del px
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, opn, d.close), d.univ)
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    neiss = (ES3["net_equity_iss"] * g3["net_equity_iss"]).where(d.univ)
    del g3
    with np.errstate(divide="ignore", invalid="ignore"):
        overnight = opn / d.close.shift(1) - 1.0
    om = _monthly_from_daily(d, overnight); vals = om.values
    on_mom = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        if j < 13: continue
        blk = vals[j-12:j]; cnt = (~np.isnan(blk)).sum(0)
        cum = np.nanprod(1.0 + blk, axis=0) - 1.0; cum[cnt < 8] = np.nan
        on_mom.iloc[j] = np.where(d.univ.iloc[j].values, cum, np.nan)
    del overnight, om, vals, opn
    g4 = all_chars_alpha4(d); w40 = g4["wq_alpha40"].where(d.univ); del g4
    me = d.rebal; qset = set(me[me.month % 3 == 0])
    comp_ret = {}
    for nm, sig in {"m": zm, "i": zi, "h": zh52}.items():
        ct = ecm._targets(d, sig, me, "equal")
        cb = ecm._target_sleeve(d, ct, me, d.close, "next_close", cost=0.0)
        comp_ret[nm] = ecm._natural_book_series(cb, cost=0.0)["net"]
    sw = ecm._core_signal_weights(pd.DataFrame(comp_ret), me, 36, 0.60, "iv")
    composite = zm.mul(sw["m"], axis=0) + zi.fillna(0).mul(sw["i"], axis=0) + zh52.fillna(0).mul(sw["h"], axis=0)
    band = rank_band(d, me, 1000, 3000, top=3000)
    zsmall = zscore_frame((-on_mom).where(band), band)
    zwq = zscore_frame(w40, d.univ); zneiss = zscore_frame(neiss, d.univ)
    zwq_c = pd.DataFrame(np.nan, index=me, columns=d.close.columns); zne_c = zwq_c.copy()
    lastq = None
    for t in me:
        if t in qset: lastq = t
        if lastq is not None:
            zwq_c.loc[t] = zwq.loc[lastq]; zne_c.loc[t] = zneiss.loc[lastq]
    mu4 = 0.25 * (composite.fillna(0) + zsmall.fillna(0) + zwq_c.fillna(0) + zne_c.fillna(0))
    src = build_ibes_monthly(d.rebal)
    raw_ib = _signal_matrix(src, "revision_breadth", d.rebal, d.close.columns)
    ib6 = raw_ib.rolling(6, min_periods=3).mean().where(raw_ib.notna())
    zib = zscore_frame(ib6, d.univ)
    del src, raw_ib, ib6
    return mu4, zib


def leg_participation(book, wgt, adv20, dates):
    prev, rows, skipped, trade_count = {}, [], 0, 0
    for t in dates:
        m = book.get(t)
        if m is None: continue
        cur = {p: v * wgt.loc[t] for p, v in m.target.items()}
        a = adv20.loc[t]
        for p, delta in trade_deltas(cur, prev).items():
            trade = abs(delta)
            if trade <= 1e-9: continue
            trade_count += 1
            av = a.get(p, np.nan)
            if np.isfinite(av) and av > 0:
                rows.append(trade / av)
            else:
                skipped += 1
        prev = cur
    if trade_count == 0:
        raise RuntimeError("leg capacity calculation produced no trades")
    if not rows:
        raise RuntimeError("leg capacity calculation has no trades with valid ADV20")
    return np.array(rows), skipped / trade_count


def _capacity_weights(legs_all, old_books):
    books4 = {lg: old_books[lg] for lg in ("core", "small", "wq40Q", "neissQ")}
    small_book = old_books["small"]
    ipca_old_book = old_books["ipca"]
    l5 = legs_all[list(LEGS)].loc[p01.LEG_START:].dropna()
    w5 = ecm.rolling_alloc(l5, "iv", warmup=p01.WARMUP, reest=p01.REEST, vol_win=36).loc[BEGIN:END]
    if len(w5) != 130 or w5.isna().any().any():
        raise RuntimeError("invalid 130-month weights")
    W = w5.assign(ibes=w5["small"]).assign(small=0.0)
    if list(W.columns) != list(LEGS) + ["ibes"]:
        raise AssertionError("capacity weight columns changed")
    if not (W.sum(axis=1) <= 1 + 1e-10).all() or not (W >= -1e-12).all().all():
        raise AssertionError("invalid capacity budget weights")
    for lg in LEGS:
        if lg != "small" and not np.array_equal(W[lg].values, w5[lg].values):
            raise AssertionError(f"non-small allocation changed: {lg}")
    return W, books4, small_book, ipca_old_book, w5["small"].copy()


def _capacity_adv20(d, W, use_base, small_book, ibes6_book):
    target_names = set()
    for t in W.index:
        for book in (*use_base.values(), small_book, ibes6_book):
            m = book.get(t)
            if m is not None:
                target_names.update(m.target.index)
    crsp_names = set(d.close.columns)
    names = sorted(target_names & crsp_names)
    if not names:
        raise RuntimeError("capacity books contain no CRSP securities")
    dv = d.dollarvol.reindex(columns=names)
    adv20 = dv.rolling(20, min_periods=10).median().reindex(index=W.index)
    del dv
    return adv20


def _write_capacity(W, small_book, small_wgt, ibes6_book, use_base, adv20, net, rf):
    if len(net) != len(W) or len(rf) != len(W):
        raise RuntimeError("capacity returns do not match the 130-month weight window")
    if isinstance(net, pd.Series) and isinstance(rf, pd.Series) and not net.index.equals(rf.index):
        raise RuntimeError("capacity net and RF return dates do not align")
    if not np.isfinite(np.asarray(net, dtype=float)).all() or not np.isfinite(np.asarray(rf, dtype=float)).all():
        raise RuntimeError("capacity return series contains non-finite values")
    adv_names = set(adv20.columns)
    prev, rows = {}, []
    skipped_count, equity_trade_count = 0, 0
    all_trade, non_adv_trade, equity_trade, skipped_trade = 0.0, 0.0, 0.0, 0.0
    for t in W.index:
        cur = {}
        for lg, wgt in W.loc[t].items():
            if wgt == 0 or lg not in use_base: continue
            m = use_base[lg].get(t)
            if m is None: continue
            for p, v in (m.target * wgt).items(): cur[p] = cur.get(p, 0.0) + v
        a = adv20.loc[t]
        for p, delta in trade_deltas(cur, prev).items():
            trade = abs(delta)
            if trade <= 1e-9: continue
            all_trade += trade
            if p not in adv_names:
                non_adv_trade += trade
                continue
            equity_trade_count += 1
            equity_trade += trade
            av = a.get(p, np.nan)
            if np.isfinite(av) and av > 0: rows.append(dict(date=t, trade_frac=trade, part=trade / av))
            else:
                skipped_count += 1
                skipped_trade += trade
        prev = cur
    part = pd.DataFrame(rows)
    if part.empty:
        raise RuntimeError("capacity calculation produced no priced trades")
    adv_med = float(np.nanmedian(adv20.values))
    ff6a = pd.read_csv(ADOPT_FF6)
    alpha_ff6 = float(ff6a[(ff6a.variant == "ibes6") & (ff6a.lag == 5)].iloc[0]["alpha_annual_arith"])
    asu = pd.read_csv(ADOPT_SUM)
    asu = asu[asu.variant == "ibes6"].iloc[0]
    alpha_tot = float(asu["arith_excess_annual"]) if "arith_excess_annual" in asu else cagr(net) - cagr(rf)
    summary = dict(
        skipped_trade_count_frac=skipped_count / max(equity_trade_count, 1),
        skipped_trade_notional_frac=skipped_trade / max(equity_trade, 1e-12),
        non_adv_instrument_trade_notional_frac=non_adv_trade / max(all_trade, 1e-12),
        adv_median=adv_med,
    )
    curves = []
    for c in (10, 20, 30):
        imp = part.trade_frac * (c * np.sqrt(part.part)) / 1e4
        imp0 = float(imp.groupby(part.date).sum().mean() * 12)
        aum_star_ff6 = (alpha_ff6 / imp0) ** 2 if imp0 > 0 else np.inf
        aum_star_tot = (alpha_tot / imp0) ** 2 if imp0 > 0 else np.inf
        summary[f"c{c}_imp0"] = imp0
        summary[f"c{c}_AUMstar_ff6"] = aum_star_ff6
        summary[f"c{c}_AUMstar_tot"] = aum_star_tot
        for A in (1e7, 5e7, 1e8, 3e8, 1e9, aum_star_ff6):
            drag = imp0 * np.sqrt(A) / 12
            eA = net.values - rf.values - drag
            curves.append(dict(c=c, AUM=A, sharpe_after=sh(eA)))
    for A in (1e8, summary["c20_AUMstar_ff6"]):
        parts = part.part * A
        summary[f"part_mean_A{A:.0e}"] = float(parts.mean())
        summary[f"part_p95_A{A:.0e}"] = float(parts.quantile(.95))
        summary[f"part_max_A{A:.0e}"] = float(parts.max())
    sp, sp_skipped = leg_participation(small_book, small_wgt, adv20, W.index)
    ip, ip_skipped = leg_participation(ibes6_book, W["ibes"], adv20, W.index)
    summary["small_skipped_trade_frac"] = sp_skipped
    summary["ibes6_skipped_trade_frac"] = ip_skipped
    summary["small_part_mean_A1e8"] = float(sp.mean() * 1e8)
    summary["ibes6_part_mean_A1e8"] = float(ip.mean() * 1e8)
    summary["small_part_p95_A1e8"] = float(np.quantile(sp, .95) * 1e8)
    summary["ibes6_part_p95_A1e8"] = float(np.quantile(ip, .95) * 1e8)
    summary["small_part_max_A1e8"] = float(np.max(sp) * 1e8)
    summary["ibes6_part_max_A1e8"] = float(np.max(ip) * 1e8)
    pd.DataFrame([summary]).to_csv(HERE / "capacity_summary.csv", index=False)
    pd.DataFrame(curves).to_csv(HERE / "capacity_aum_sharpe.csv", index=False)
    print("=== C 容量 ===", {k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()}, flush=True)


def _capacity_only():
    print("[capacity-only] 生产五腿 books + 冻结权重 ...", flush=True)
    legs_all, _, old_books = ecm.build_legs(books=True)
    W, books4, small_book, ipca_old_book, small_wgt = _capacity_weights(legs_all, old_books)
    del legs_all, old_books
    gc.collect()
    print("[capacity-only] IBES6 book + ADV20 ...", flush=True)
    d = prepare(start="2010-01-01", end="2025-12-31", top_univ=3000)
    ibes_books, _ = signal_books(d)
    ibes6_book = ibes_books["ibes6"]
    use_base = {**books4, "ibes": ibes6_book, "ipca": ipca_old_book}
    adv20 = _capacity_adv20(d, W, use_base, small_book, ibes6_book)
    rf_m = p01.rf_monthly(p01.load_rf_daily())
    cfg = c1.load_cap_configs()["PB"]
    exp, details = p03.exposure_from_books(use_base, W, cost=COST, return_details=True)
    if not exp.index.equals(W.index):
        raise RuntimeError("capacity ledger formation dates do not match frozen weights")
    mix = c1.measured_short_mix(use_base, W, d.mcap, d.univ, dates=exp.index)
    exp = c1.attach_measured_mix(exp, mix)
    led_base, checks = p03.build_ledger(exp, rf_m, cfg)
    if checks["n_margin_violations"] != 0:
        raise RuntimeError("capacity ledger has margin violations")
    if not np.allclose(details.net, led_base.ls_net, rtol=0, atol=1e-12):
        raise RuntimeError("capacity ledger long-short P&L does not reconcile")
    monthly = pd.read_csv(ADOPT_MON, parse_dates=["formation_date", "realized_month"])
    monthly = monthly.sort_values("realized_month").reset_index(drop=True)
    if len(monthly) != len(led_base):
        raise RuntimeError("adoption monthly returns do not match rebuilt capacity ledger length")
    formation_months = pd.PeriodIndex(monthly["formation_date"].dt.to_period("M"))
    realized_months = pd.PeriodIndex(monthly["realized_month"].dt.to_period("M"))
    if not formation_months.equals(W.index.to_period("M")):
        raise RuntimeError("adoption formation months do not match rebuilt capacity weights")
    if not realized_months.equals(W.index.to_period("M") + 1):
        raise RuntimeError("adoption realized months do not follow rebuilt capacity weights")
    if not np.array_equal(led_base["total_net"].to_numpy(), monthly["net"].to_numpy()):
        if not np.allclose(led_base["total_net"], monthly["net"], rtol=0, atol=1e-10):
            raise RuntimeError("rebuilt capacity ledger net does not match adoption monthly output")
    if not np.allclose(led_base["rf"], monthly["rf"], rtol=0, atol=1e-12):
        raise RuntimeError("rebuilt capacity ledger RF does not match adoption monthly output")
    del d, ibes_books
    gc.collect()
    _write_capacity(W, small_book, small_wgt, ibes6_book, use_base, adv20,
                    led_base["total_net"], led_base["rf"])


def main():
    print("[1] 生产四腿+旧ipca books + 冻结权重 ...", flush=True)
    legs_all, _, old_books = ecm.build_legs(books=True)
    W, books4, small_book, ipca_old_book, small_wgt = _capacity_weights(legs_all, old_books)
    del legs_all, old_books
    gc.collect()

    print("[2] 2010-2025面板: ibes6 book + base_new 闸门 ...", flush=True)
    dB = prepare(start="2010-01-01", end="2025-12-31", top_univ=3000)
    ibes_books, _ = signal_books(dB)
    ibes6_book = ibes_books["ibes6"]
    rf_m = p01.rf_monthly(p01.load_rf_daily())
    cfg = c1.load_cap_configs()["PB"]
    mcap, univ = dB.mcap, dB.univ

    def ledger(use):
        exp, det = p03.exposure_from_books(use, W, cost=COST, return_details=True)
        assert exp.index.equals(W.index)
        mix = c1.measured_short_mix(use, W, mcap, univ, dates=exp.index)
        exp = c1.attach_measured_mix(exp, mix)
        led, chk = p03.build_ledger(exp, rf_m, cfg)
        assert chk["n_margin_violations"] == 0
        assert np.allclose(det.net, led.ls_net, rtol=0, atol=1e-12)
        return led

    use_base = {**books4, "ibes": ibes6_book, "ipca": ipca_old_book}
    led_base = ledger(use_base)
    # P1-5 对冻结采纳复算闸门
    asu = pd.read_csv(ADOPT_SUM); asu = asu[asu.variant == "ibes6"].iloc[0]
    eb = led_base["total_net"] - led_base["rf"]
    got = dict(sharpe=sh(eb), cagr=cagr(led_base["total_net"]), mdd=mdd(led_base["total_net"]))
    for k, ref in [("sharpe", asu["sharpe_rf_excess_STANDARD"]), ("cagr", asu["port_cagr"]), ("mdd", asu["mdd"])]:
        if abs(got[k] - float(ref)) > 1e-6: raise RuntimeError(f"base_new 闸门不符 {k}: {got[k]} vs {ref}")
    am = pd.read_csv(ADOPT_MON, parse_dates=["realized_month"]).sort_values("realized_month")
    if not np.allclose(led_base["total_net"].values, am["net"].values, rtol=0, atol=1e-10):
        raise RuntimeError("base_new 月度 net 与采纳不符")
    print(f"    base_new 闸门 PASS sharpe={got['sharpe']:.6f}", flush=True)

    print("[3] 全历史active面板: mu4/zib + 正交闸门 ...", flush=True)
    dA = signal_panel()
    mu4, zib = build_mu4_zib(dA)
    meA = dA.rebal
    cors, n_eff = [], 0
    for t in meA:
        a = zib.loc[t].dropna(); b = mu4.loc[t].reindex(a.index).dropna()
        common = a.index.intersection(b.index)
        if len(common) > 100:
            xa, xb = a.loc[common].values, b.loc[common].values
            if xa.std() > 0 and xb.std() > 0:
                c = np.corrcoef(xa, xb)[0, 1]
                if np.isfinite(c): cors.append(c); n_eff += 1
    sig_corr = float(np.mean(cors)) if cors else np.nan
    # P1-3 收益相关闸门
    ib_net = ecm._natural_book_series(ibes6_book)["net"]
    four_net = pd.DataFrame({lg: ecm._natural_book_series(books4[lg])["net"] for lg in books4}).mean(axis=1)
    jj = pd.concat([ib_net.rename("ib"), four_net.rename("f4")], axis=1).loc[BEGIN:END].dropna()
    ret_corr = float(jj["ib"].corr(jj["f4"]))
    gate_pass = (abs(sig_corr) < 0.30) and (abs(ret_corr) < 0.30)
    print(f"    信号相关={sig_corr:.3f}(n={n_eff}) 收益相关={ret_corr:.3f} -> {'PASS' if gate_pass else 'FAIL'}", flush=True)
    pd.DataFrame([dict(sig_corr=sig_corr, n_eff=n_eff, ret_corr=ret_corr, gate_pass=gate_pass)]).to_csv(HERE / "orth_gate.csv", index=False)
    if not gate_pass:
        print("    闸门FAIL：IBES不够正交，停止B变体（预注册）。", flush=True)
        del dA, mu4, zib
        gc.collect()
        return 0
    # P1-1 含截距残差
    orth = pd.DataFrame(np.nan, index=meA, columns=dA.close.columns)
    for t in meA:
        a = zib.loc[t]; b = mu4.loc[t]
        ok = a.notna() & b.notna()
        if ok.sum() < 100: continue
        x = b[ok].values; y = a[ok].values
        xm, ym = x.mean(), y.mean()
        beta = np.dot(x - xm, y - ym) / max(np.dot(x - xm, x - xm), 1e-12)
        orth.loc[t, ok[ok].index] = (y - ym) - beta * (x - xm)
    del dA, mu4, zib
    gc.collect()

    print("[4] orth第五腿 book + ledger + bootstrap/分段 ...", flush=True)
    zp = pd.read_parquet(IPCATRUE / "z_panel.parquet")
    z_by = {t: (g["permno"].to_numpy(), g[NAMES].to_numpy(float)) for t, g in zp.groupby("formation_date")}
    # P2-5 跨源断言
    model_perm = set()
    for t in W.index:
        if t in z_by: model_perm.update(z_by[t][0].tolist())
    assert model_perm <= set(dB.close.columns), "z_panel permno 超出生产列"
    G = np.load(IPCATRUE / "gamma_formal_K5.npz")["G"]; Gw = np.load(IPCATRUE / "gamma_warmup_K5.npz")["G"]
    cf = pd.read_csv(IPCATRUE / "covf_per_formation.csv", parse_dates=["formation_date"])
    covf = {(r.regime, pd.Timestamp(r.formation_date)): np.array([[getattr(r, f"covf_{i}{j}") for j in range(5)] for i in range(5)]) for r in cf[cf.K == 5].itertuples()}
    dm = pd.read_csv(IPCATRUE / "D_median_per_formation.csv", parse_dates=["formation_date"])
    dmed = {(r.regime, pd.Timestamp(r.formation_date)): r.D_median for r in dm[dm.K == 5].itertuples()}
    dl = pd.read_parquet(IPCATRUE / "D_raw_long.parquet")
    draw = {(r, pd.Timestamp(t)): pd.Series(g.D_raw.values, index=g.permno.values) for (r, t), g in dl[dl.K == 5].groupby(["regime", "formation_date"])}
    orth_targets = {}
    for t in sorted(orth.index):
        if t not in z_by or t < pd.Timestamp("2010-01-01") or t not in set(dB.rebal): continue
        regime = "warmup" if t.to_period("M") <= pd.Period("2014-12", "M") else "formal"
        perm, Z = z_by[t]; Gk = Gw if regime == "warmup" else G
        B = Z @ Gk
        mu = orth.loc[t].reindex(perm).fillna(0).values
        med = dmed[(regime, t)]; raw = draw[(regime, t)]
        D = np.array([raw.get(p, med) for p in perm]); D = np.maximum(np.where(np.isfinite(D), D, med), 0.0025)
        orth_targets[t] = pd.Series(tangency_ls(mu, B, covf[(regime, t)], D), index=perm)
    orth_book = target_book(dB, lambda t, i: orth_targets.get(t, pd.Series(dtype=float)),
                            pd.DatetimeIndex(sorted(orth_targets)), COST, execution_prices=dB.close, execution_clock="next_close")
    led_orth = ledger({**books4, "ibes": ibes6_book, "ipca": orth_book})
    eo = led_orth["total_net"] - led_orth["rf"]
    bt = block_bootstrap(eo.values, eb.values, led_orth["total_net"].values, led_base["total_net"].values, nboot=NBOOT, block=BLOCK, seed=SEED)
    perB = led_base.index.to_period("M")
    segs = {}
    for nm, (a, b) in {"early": ("2015-02", "2020-01"), "late": ("2020-02", "2025-11")}.items():
        m = (perB >= pd.Period(a, "M")) & (perB <= pd.Period(b, "M"))
        segs[nm] = dict(orth=sh(eo.values[m]), base=sh(eb.values[m]))
    pd.DataFrame([dict(sharpe_orth=sh(eo), cagr_orth=cagr(led_orth["total_net"]), mdd_orth=mdd(led_orth["total_net"]),
                       sharpe_base=sh(eb), **bt, early_orth=segs["early"]["orth"], early_base=segs["early"]["base"],
                       late_orth=segs["late"]["orth"], late_base=segs["late"]["base"])]).to_csv(HERE / "orth_summary.csv", index=False)
    led_orth.to_csv(HERE / "orth_monthly_orth_ibes.csv"); led_base.to_csv(HERE / "orth_monthly_base_new.csv")
    print(f"    orth sharpe={sh(eo):.4f} vs base {sh(eb):.4f}; ΔCI[{bt['d_sharpe_ci_lo']:+.3f},{bt['d_sharpe_ci_hi']:+.3f}]", flush=True)

    print("[5] C 容量 ...", flush=True)
    adv20 = _capacity_adv20(dB, W, use_base, small_book, ibes6_book)
    _write_capacity(W, small_book, small_wgt, ibes6_book, use_base, adv20, led_base["total_net"], led_base["rf"])
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capacity-only", action="store_true")
    args = parser.parse_args()
    if args.capacity_only:
        _capacity_only()
        raise SystemExit(0)
    raise SystemExit(main())
