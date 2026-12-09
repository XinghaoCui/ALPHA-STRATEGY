"""缓冲持仓检验的公用部分：路径、只读复用 capacity/mechanism 的引擎、带状态的选股函数、成本与统计。

复用方式（只读 import，不改任何原文件，不调用 capacity 的 save_c）：
  - capacity/build_holdings.py 的 build_component / overlay / trades / classmate_to：逐月持仓、
    对冲（36 月 beta）、目标波动率缩放（126 日 σ̂，lev=min(12%/σ̂,1.5)）、逐月 dw、同学口径名单换手。
    唯一替换的是模块级的 pick（选股）：换成本文件的 Picker 实例，每个组成部分、每个变体各用一个新实例。
  - capacity/costs.py 的 month_arrays / sqrt_model_terms / sqrt_cost / hedge_cost：主口径成本。
    通过在进程内临时替换 costs.load_c，把本目录算出的持仓喂给它（与 ml_combo_e2 的做法相同）。
  - capacity/borrow.py 的 short_frame / fee_series / SCEN：借券费（中档）。
  - mechanism/common.py（经 capacity/common_cap.py）的 stats_row / ff6：FF5+UMD，因子 (t,t+1] 复利，NW 4。
缓存：本目录自己的中间结果放 scratch 的 buffer_cache/；cap_cache/、mech_cache/ 只读。
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
CAPDIR = Path("/path/to/quant_lab/class/analysis/capacity")
if str(CAPDIR) not in sys.path:
    sys.path.insert(0, str(CAPDIR))

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

import common_cap as CC       # noqa: E402
from common_cap import COMPONENTS, C10, SHARE, load_d, load_panel, stats_row, ff6, win   # noqa: E402,F401
import build_holdings as BH   # noqa: E402
import costs as K             # noqa: E402
import borrow as B            # noqa: E402

OUT = Path(__file__).resolve().parent
BCC = Path("/tmp/ljf/scratchpad/buffer_cache")
BCC.mkdir(parents=True, exist_ok=True)

NQ = 10
AUM_TOTAL = 1e7                       # 主口径：总资金 1000 万美元，按占比分给各部分
Y_MAIN = 0.5
SCEN_MID = "中：大0.35%/中1%/小2%"
assert SCEN_MID in B.SCEN
GROUP = {"core": "core", "sc": "smallcap"}
SUBPERIODS = [("2010-15", "2010-01-01", "2015-12-31"), ("2016-20", "2016-01-01", "2020-12-31"),
              ("2021-25", "2021-01-01", "2025-12-31")]


# ------------------------------------------------------------------ 选股
class Picker:
    """替换 build_holdings.pick 的带状态选股。

    buffer=False：与 build_holdings.pick(nyse_mask=None) 完全相同（池内 rank(first)+qcut 十分位，多第 10 组、空第 1 组）。
    buffer=True ：多头 = 本月最高 10% ∪（上月多头 ∩ 本月最高 20%）；空头对称（最低 10% ∪（上月空头 ∩ 最低 20%））。
                  "最高 20%" = 同一 rank(first) 上 qcut 5 组的最高组（与 qcut 10 组的第 9、10 组相同，运行时断言）。
                  上月持有但本月不在池内（无信号、出股票池或出小盘市值带）的股票不会被选中，即卖出。
                  持有名单内等权，持仓只数随月变化。
    build_component 在池子不足 50 只时跳过当月且不调用 pick；调用方须断言 recs 的 k 连续（无跳月），
    否则状态跨越了空档。
    """

    def __init__(self, buffer: bool):
        self.buffer = buffer
        self.prevL: set = set()
        self.prevS: set = set()
        self.ncall = 0

    def __call__(self, s, idx, nyse_mask=None):
        assert nyse_mask is None
        r = pd.Series(s[idx]).rank(method="first")
        q10 = pd.qcut(r, NQ, labels=False).values
        if self.buffer:
            q5 = pd.qcut(r, 5, labels=False).values
            assert np.array_equal(q5 == 4, q10 >= 8) and np.array_equal(q5 == 0, q10 <= 1)
            hL = np.isin(idx, np.fromiter(self.prevL, dtype=np.int64, count=len(self.prevL)))
            hS = np.isin(idx, np.fromiter(self.prevS, dtype=np.int64, count=len(self.prevS)))
            mL = (q10 == NQ - 1) | ((q5 == 4) & hL)
            mS = (q10 == 0) | ((q5 == 0) & hS)
        else:
            mL, mS = q10 == NQ - 1, q10 == 0
        assert not (mL & mS).any()
        L, S = idx[mL], idx[mS]
        self.prevL, self.prevS = set(L.tolist()), set(S.tolist())
        self.ncall += 1
        return L, S


def build_arm(d, comp: str, buffer: bool, panels: dict):
    """comp ∈ {core, sc}。返回与 capacity comp_*.pkl 同结构的 dict（另加 recs 摘要）。"""
    orig = BH.pick
    BH.pick = Picker(buffer)
    try:
        if comp == "core":
            recs, ls, daily = BH.build_component(d, panels["compB2"], "close", "ew", mask=d.univ)
            hedge, first_zero = True, True
        else:
            recs, ls, daily = BH.build_component(d, panels["sigS"], "open", "ew", stock_monthly=panels["fwd_open"],
                                                 fallback=panels["fwd40"])
            hedge, first_zero = False, False
        assert BH.pick.ncall == len(recs)
    finally:
        BH.pick = orig
    ks = np.array([r["k"] for r in recs])
    assert np.all(np.diff(ks) == 1), f"{comp}: recs 有跳月，缓冲状态会跨越空档"
    lev, beta, mk, comp_s = BH.overlay(d, ls, daily, hedge)
    tr, sh, H = BH.trades(recs, lev, beta, mk, comp_s)
    cto = BH.classmate_to(recs, first_zero=first_zero)
    nL = pd.Series([len(r["L"]) for r in recs], index=ls.index)
    nS = pd.Series([len(r["S"]) for r in recs], index=ls.index)
    C = dict(trades=tr, shorts=sh, longs=[(r["t"], r["L"], r["wL"]) for r in recs],
             shorts_full=[(r["t"], r["S"], r["wS"]) for r in recs],
             H=H, ls=ls, lev=lev, beta=beta, mk=mk, comp=comp_s, cto=cto, nL=nL, nS=nS, daily=daily,
             first_k=int(ks[0]), n_recs=len(recs))
    return C, recs


def load_panels():
    return {k: load_panel(k) for k in ["compB2", "sigS", "fwd_open", "fwd40"]}


# ------------------------------------------------------------------ 成本（全部调用 capacity 的函数）
def _with_store(store: dict, fn, *a, **kw):
    """临时替换 costs.load_c 与 borrow.load_c，使 'comp_<name>' 从 store 取；其余（attrs）照旧只读 cap_cache。"""
    oK, oB = K.load_c, B.load_c
    K.load_c = lambda name: store[name] if name in store else oK(name)
    B.load_c = lambda name: store[name] if name in store else oB(name)
    try:
        return fn(*a, **kw)
    finally:
        K.load_c, B.load_c = oK, oB


def net_series(C: dict, comp: str, tag: str) -> dict:
    """返回 gross 与三档净收益（均为月度、占该部分资金），以及月度成本分项。
    (i)   gross − 10bp×Σ|dw| − 期货成本                    （capacity vw_table 的 net_flat10 口径）
    (ii)  gross − 主口径成本(总资金 1000 万×占比, Y=0.5) − 期货成本（capacity.py 的 nets_dense 口径）
    (iii) (ii) − 中档借券费（borrow.fee_series, SCEN 中档）
    """
    name = f"__bc_{tag}__"
    store = {f"comp_{name}": C}
    gross = C["comp"].dropna()
    sdw = pd.Series({t: float(np.abs(dw).sum()) for t, _, dw in C["trades"]}).reindex(gross.index)
    hc = K.hedge_cost(C).reindex(gross.index).fillna(0.0)
    _, rows = _with_store(store, K.month_arrays, name)
    S0, S1, _T = K.sqrt_model_terms(rows)
    A_comp = AUM_TOTAL * SHARE[GROUP[comp]]
    cost_main = K.sqrt_cost(S0, S1, A_comp, Y_MAIN).reindex(gross.index).fillna(0.0)
    Sf, _Lf, _ = _with_store(store, B.short_frame, name)
    fee, _f = B.fee_series(Sf, B.SCEN[SCEN_MID])
    fee = fee.reindex(gross.index).fillna(0.0)
    n1 = gross - C10 * sdw - hc
    n2 = gross - cost_main - hc
    n3 = n2 - fee
    return dict(gross=gross, net_i=n1, net_ii=n2, net_iii=n3, sum_abs_dw=sdw, hedge_cost=hc,
                cost_main=cost_main, borrow_fee=fee)


def sharpe(y: pd.Series) -> float:
    y = y.dropna()
    return float(y.mean() / y.std() * np.sqrt(12))


def combine_total(core: pd.Series, sc: pd.Series, ref: pd.DataFrame) -> pd.Series:
    """整体策略 2010+：0.448 动量 + 0.192 小盘 + 0.16 wq40(CSV) + 0.20 IPCA(CSV)。与 capacity/summary.combine 同式。"""
    wq, ip = ref["wq40_net"], ref["ipca_olsmu_net"]
    idx = core.dropna().index.intersection(sc.dropna().index).intersection(wq.dropna().index)
    new = (SHARE["core"] * core + SHARE["smallcap"] * sc + SHARE["wq40"] * wq).reindex(idx) + SHARE["ipca"] * ip.reindex(idx)
    return new.dropna().loc["2010-01-01":]
