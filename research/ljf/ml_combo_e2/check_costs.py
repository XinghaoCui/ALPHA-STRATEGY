"""E2 第 3 步：成本封装核对。把 capacity 缓存里动量组合等权版的交易（comp_core_ew.pkl）经
portfolio_e2.capacity_cost 计费，必须逐月复现 capacity/cap_net_10m_monthly.csv 的
`core_ew|主口径Y=0.5|1e7`（净 = 无成本收益 − 股票成本(总资金 1e7 × 0.448) − 期货成本）。
另核对 borrow_fee 与 capacity/borrow_fee_monthly.csv 的 `core_ew|中：...`。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from e2_common import CAPDIR, LOGS
import portfolio_e2 as P


def main():
    C = P.K.load_c("comp_core_ew")
    A = P.attrs()
    cols = np.asarray(A["columns"])
    trades = [(t, cols[ix].astype(np.int64), dw) for t, ix, dw in C["trades"]]
    cost, dropped = P.capacity_cost(trades, 1e7 * 0.448, 0.5)
    gross = C["comp"].dropna()
    net = gross - cost.reindex(gross.index).fillna(0.0) - P.K.hedge_cost(C).reindex(gross.index).fillna(0.0)
    ref = pd.read_csv(CAPDIR / "cap_net_10m_monthly.csv", index_col=0, parse_dates=True)["core_ew|主口径Y=0.5|1e7"].dropna()
    j = pd.concat([net.rename("mine"), ref.rename("ref")], axis=1).dropna()
    d1 = float((j["mine"] - j["ref"]).abs().max())
    shorts = [(t, cols[S].astype(np.int64), np.asarray(w)) for t, S, w in C["shorts"]]
    fee = P.borrow_fee(shorts, P.SCEN_MID)
    rf = pd.read_csv(CAPDIR / "borrow_fee_monthly.csv", index_col=0, parse_dates=True)[f"core_ew|{P.SCEN_MID}"].dropna()
    j2 = pd.concat([fee.rename("mine"), rf.rename("ref")], axis=1).dropna()
    d2 = float((j2["mine"] - j2["ref"]).abs().max())
    msg = (f"core_ew 1e7 主口径净收益：共同月 {len(j)}，最大绝对差 {d1:.2e}，丢弃 permno {dropped}，"
           f"月均成本 {cost.loc['2010':].mean() * 1e4:.1f}bp（2010+，capacity README 为 39.2bp）\n"
           f"core_ew 中档借券费：共同月 {len(j2)}，最大绝对差 {d2:.2e}\n")
    print(msg)
    (LOGS / "check_costs.txt").write_text(msg)
    assert d1 < 1e-12 and d2 < 1e-12


if __name__ == "__main__":
    main()
