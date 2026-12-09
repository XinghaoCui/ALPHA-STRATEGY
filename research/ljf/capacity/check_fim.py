"""检查 2：直接调用同学的 rerun_sota_costv2.cost_series（FIM 两档 × 参与率平方根），
在当前结构（买入持有动量组合 + 小盘隔夜反转）上、K=$1M"每个部分单边名义本金"口径下逐月计算；
再用本文的向量化重写逐月复现，确认理解了他的公式。最后给出他口径下的当前结构数字（对照 AGENT.md 第 28 节）。
输出：check2_fim.csv（逐月）、check2_fim_summary.csv
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from common_cap import load_d, load_c, OUTC, C10
from rerun_sota_costv2 import cost_series, adv_median, core_cost_inputs
from overnight_smallcap_leg import rank_band
from cost_model import FIM_MI_BP, OPEN_PREMIUM_BP


def changed_from(C, cols):
    ch = []; pL = pS = None
    for (t, L, wL), (t2, S, wS) in zip(C["longs"], [(t, S, w) for t, S, w in C["shorts_all"]]):
        nl, ns = set(cols[L].tolist()), set(cols[S].tolist())
        ch.append((nl, pL if pL is not None else set(), ns, pS if pS is not None else set()))
        pL, pS = nl, ns
    return ch


def replica(changed, dates, adv, small, K, open_premium, lev=None, dw=None, dwbeta=None):
    out = []
    for k, (newL, prevL, newS, prevS) in enumerate(changed):
        row = adv.loc[dates[k]]; fin = row.values[np.isfinite(row.values)]
        med = float(np.nanmedian(fin)) if len(fin) else 1e6
        sm = small.loc[dates[k]]
        lv = 1.0 if lev is None else float(lev.iloc[k]); lo = 1.0 if lev is None or k == 0 else float(lev.iloc[k - 1])
        dwk = 0.0 if dw is None else float(dw.iloc[k]); dbk = 0.0 if dwbeta is None else float(dwbeta.iloc[k])
        c = 0.0

        def ch(names, aw):
            if aw <= 0 or not names:
                return 0.0
            nm = list(names)
            a = row.reindex(nm).values.astype(float); a = np.where(np.isfinite(a) & (a > 0), a, med)
            mi = np.where(sm.reindex(nm).values.astype(bool), FIM_MI_BP["small"], FIM_MI_BP["large"])
            part = np.minimum(K * aw / a, 1.0)
            return float((aw * mi * np.sqrt(part / 0.01)).sum() * 1e-4 + (aw * OPEN_PREMIUM_BP * 1e-4 * len(nm) if open_premium else 0.0))
        for new, prev in ((newL, prevL), (newS, prevS)):
            nn, np_ = len(new), len(prev)
            wn = 1.0 / nn if nn else 0.0; wo = 1.0 / np_ if np_ else 0.0
            c += ch(new - prev, lv * wn) + ch(prev - new, lo * wo) + ch(new & prev, lv * abs(wn - wo))
            if dwk > 0 and nn:
                c += ch(new, dwk / nn)
        c += C10 * dbk
        out.append(c)
    return pd.Series(out, index=dates)


def main():
    d = load_d()
    cols = d.close.columns.values
    adv = adv_median(d)
    small = rank_band(d, d.rebal, 1000, 3000, top=3000)
    res = {}
    for nm in ["core_ew", "sc_ew"]:
        C = load_c(f"comp_{nm}")
        C["shorts_all"] = C["shorts_full"]
        res[nm] = C
    rows = {}
    summ = []
    for nm, op in [("core_ew", False), ("sc_ew", True)]:
        C = res[nm]
        dates = pd.DatetimeIndex([t for t, _, _ in C["longs"]])
        ch = changed_from(C, cols)
        if nm == "core_ew":
            lev = C["lev"].reindex(dates).fillna(1.0)
            beta = C["beta"].reindex(dates)
            lv, dwv, dbv = core_cost_inputs(lev, beta)
            theirs, to = cost_series(d, ch, 1e6, False, dates=dates, lev=lv, dw=dwv, dwbeta=dbv)
            mine = replica(ch, dates, adv, small, 1e6, False, lv, dwv, dbv)
        else:
            theirs, to = cost_series(d, ch, 1e6, True, dates=dates)
            mine = replica(ch, dates, adv, small, 1e6, True)
        rows[f"{nm}_theirs"] = theirs; rows[f"{nm}_replica"] = mine; rows[f"{nm}_to"] = to
        err = float((theirs - mine).abs().max())
        for w, a in [("全样本", None), ("2010+", "2010-01-01")]:
            th = theirs if a is None else theirs.loc[a:]
            if nm == "core_ew":
                th = th.reindex(C["comp"].dropna().index).dropna() if a is None else th.reindex(C["comp"].dropna().loc[a:].index)
            summ.append(dict(部分=nm, 窗口=w, 逐月最大误差=err, 同学口径月均成本bp=float(th.mean() * 1e4),
                             同学口径换手均值=float(to.reindex(th.index).mean())))
        print(nm, "最大误差", err, flush=True)
    pd.DataFrame(rows).to_csv(OUTC / "check2_fim.csv")
    S = pd.DataFrame(summ)
    S.to_csv(OUTC / "check2_fim_summary.csv", index=False)
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
