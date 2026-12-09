"""E2 组合引擎与成本封装。

组合：(a) 等权十分组全池；(b) 市值权 + 纽交所 10/90 断点；(c) 前 1000 大等权十分组；
      buffer=True 时用"进 10% / 出 20%"缓冲（纽交所断点版为 90/80、10/20 分位）。
成本：直接调用 capacity/costs.py 的 month_arrays / sqrt_model_terms / sqrt_cost，
      以及 capacity/borrow.py 的 fee_series 与 SCEN（只读 import，不写 capacity 目录）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import e2_common  # noqa: F401  （设置 sys.path、禁止写 .pyc）
from e2_common import CAPDIR

import sys
if str(CAPDIR) not in sys.path:
    sys.path.insert(0, str(CAPDIR))
import costs as K          # noqa: E402  capacity 成本引擎
import borrow as B         # noqa: E402  capacity 借券费

NQ = 10
COST10 = 0.0010
SCEN_MID = "中：大0.35%/中1%/小2%"
SCEN_HTB = "中+难借代理：另价格<$10且排名>2000按10%"
assert SCEN_MID in B.SCEN and SCEN_HTB in B.SCEN


def smooth_scores(df: pd.DataFrame, col: str) -> pd.Series:
    """p_t = 当月池内百分位秩 (rank average / n)；s_t = 0.5 p_t + 0.5 p_(t-1)，上月缺失则 s_t = p_t。
    df 需含连续月份（含暖启动年）。返回与 df 对齐的 Series。"""
    p = df.groupby("t")[col].rank(method="average") / df.groupby("t")[col].transform("count")
    tmp = pd.DataFrame({"t": df["t"].values, "permno": df["permno"].values, "p": p.values})
    months = np.sort(tmp["t"].unique())
    nxt = dict(zip(months[:-1], months[1:]))
    prev = tmp.assign(t=tmp["t"].map(nxt)).dropna(subset=["t"]).rename(columns={"p": "p_prev"})
    prev["t"] = prev["t"].astype(tmp["t"].dtype)
    m = tmp.merge(prev, on=["t", "permno"], how="left")
    s = np.where(m["p_prev"].notna(), 0.5 * m["p"] + 0.5 * m["p_prev"], m["p"])
    return pd.Series(s, index=df.index)


def _select(g: pd.DataFrame, score: str, kind: str):
    """返回 (enterL, keepL, enterS, keepS) 布尔数组。"""
    s = g[score].to_numpy()
    if kind == "b":
        ny = s[g["nyse"].to_numpy()]
        if len(ny) < 50:
            return None
        p10, p20, p80, p90 = np.percentile(ny, [10, 20, 80, 90])
        return s >= p90, s >= p80, s <= p10, s <= p20
    r = g[score].rank(method="first")
    q10 = pd.qcut(r, NQ, labels=False).to_numpy()
    q5 = pd.qcut(r, 5, labels=False).to_numpy()
    return q10 == NQ - 1, q5 == 4, q10 == 0, q5 == 0


def run_construction(df: pd.DataFrame, score: str, kind: str, buffer: bool, keep_trades: bool):
    """df：t, permno, me, fwd, nyse, alive_next, score；已按 (t, permno) 排序，含暖启动月份。
    kind ∈ {a, b, c}；(d) = kind a + buffer。
    返回逐月 DataFrame 与（可选）逐月交易/空头权重，用于 capacity 成本。"""
    rows, trades_L, trades_S, shorts = [], [], [], []
    tgtL = tgtS = None          # 上月目标权重（pd.Series，index=permno）
    drL = drS = None            # 上月持仓按当月收益漂移后的权重
    heldL, heldS = set(), set()
    for t, g in df.groupby("t", sort=True):
        g = g[(g["me"] > 0) & g[score].notna()]
        if kind == "c":
            g = g[g["me"].rank(ascending=False, method="first") <= 1000]
        sel = _select(g, score, kind) if len(g) >= NQ * 5 else None
        if sel is None:
            tgtL = tgtS = drL = drS = None; heldL, heldS = set(), set()
            continue
        eL, kL, eS, kS = sel
        pm = g["permno"].to_numpy()
        if buffer:
            hL = np.isin(pm, list(heldL)); hS = np.isin(pm, list(heldS))
            mL = eL | (kL & hL); mS = eS | (kS & hS)
        else:
            mL, mS = eL, eS
        assert not (mL & mS).any()
        me = g["me"].to_numpy().astype(float)
        if kind == "b":
            wL = me[mL] / me[mL].sum(); wS = me[mS] / me[mS].sum()
        else:
            wL = np.full(mL.sum(), 1.0 / mL.sum()); wS = np.full(mS.sum(), 1.0 / mS.sum())
        WL = pd.Series(wL, index=pm[mL]); WS = pd.Series(wS, index=pm[mS])
        f = g["fwd"].fillna(0.0).to_numpy()
        fL, fS = f[mL], f[mS]
        RL, RS = float(wL @ fL), float(wS @ fS)
        gross = RL - RS

        def tdiff(new, old):
            return 0.5 * float(new.abs().sum()) if old is None else 0.5 * float(new.sub(old, fill_value=0.0).abs().sum())
        to = tdiff(WL, tgtL) + tdiff(WS, tgtS)
        dwL = WL if drL is None else WL.sub(drL, fill_value=0.0)
        dwS = (-WS) if drS is None else (-WS).sub(drS, fill_value=0.0)
        dwL = dwL[dwL.abs() > 1e-12]; dwS = dwS[dwS.abs() > 1e-12]
        if keep_trades:
            trades_L.append((t, dwL.index.to_numpy(np.int64), dwL.to_numpy()))
            trades_S.append((t, dwS.index.to_numpy(np.int64), dwS.to_numpy()))
            shorts.append((t, WS.index.to_numpy(np.int64), WS.to_numpy()))
        rows.append(dict(t=t, gross=gross, RL=RL, RS=RS, to=to,
                         dw_to=0.5 * float(dwL.abs().sum() + dwS.abs().sum()),
                         nL=int(mL.sum()), nS=int(mS.sum())))
        # 漂移到下一个调仓日（capacity build_holdings.trades 的口径：w(1+r)/(1+多空毛收益)，退市者现金了结）
        al = g["alive_next"].to_numpy()
        cap = 1.0 + gross
        drL = pd.Series(wL * (1 + fL) / cap, index=pm[mL])[al[mL]]
        drS = pd.Series(-wS * (1 + fS) / cap, index=pm[mS])[al[mS]]
        tgtL, tgtS = WL, WS
        heldL, heldS = set(pm[mL].tolist()), set(pm[mS].tolist())
    out = pd.DataFrame(rows).set_index("t")
    return out, (trades_L, trades_S, shorts)


# ------------------------------------------------------------------ capacity 成本封装
_ATTRS = None


def attrs():
    global _ATTRS
    if _ATTRS is None:
        _ATTRS = K.attrs()
    return _ATTRS


def _to_ix(trades):
    """permno -> attrs 列号；不在 attrs 里的 permno 丢弃并计数。"""
    A = attrs()
    cols = pd.Index(A["columns"])
    idx = pd.DatetimeIndex(A["index"])
    out, dropped = [], 0
    for t, pm, dw in trades:
        if t not in idx:
            continue
        j = cols.get_indexer(pm)
        ok = j >= 0
        dropped += int((~ok).sum())
        out.append((t, j[ok].astype(np.int32), dw[ok]))
    return out, dropped


def capacity_cost(trades, aum: float, Y: float = 0.5):
    """trades: [(t, permno 数组, dw 数组)]，dw 占资金比例。返回逐月成本（占资金比例）与丢弃数。
    通过临时替换 costs.load_c 把交易喂给 costs.month_arrays，ADV/σ 缺失填补沿用其规则。"""
    tr, dropped = _to_ix(trades)
    orig = K.load_c
    K.load_c = lambda name: {"trades": tr} if name == "comp___e2__" else orig(name)
    try:
        _, rows = K.month_arrays("__e2__")
    finally:
        K.load_c = orig
    S0, S1, _ = K.sqrt_model_terms(rows)
    return K.sqrt_cost(S0, S1, aum, Y), dropped


def borrow_fee(shorts, scen_name: str):
    """shorts: [(t, permno, |w|)]；用 capacity attrs 的池内市值排名与价格，调用 borrow.fee_series。"""
    A = attrs()
    cols = pd.Index(A["columns"]); idx = pd.DatetimeIndex(A["index"])
    fr = []
    for t, pm, w in shorts:
        if t not in idx:
            continue
        k = idx.get_loc(t); j = cols.get_indexer(pm); ok = j >= 0
        fr.append(pd.DataFrame({"t": t, "w": w[ok], "rank": A["rank_u"][k, j[ok]].astype(float),
                                "prc": A["prc"][k, j[ok]].astype(float)}))
    df = pd.concat(fr, ignore_index=True)
    fee, _ = B.fee_series(df, B.SCEN[scen_name])
    return fee
