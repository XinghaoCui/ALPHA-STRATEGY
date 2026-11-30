"""示例回测：12-1 动量因子（美股全市场，2000–2025）

策略规则（经典 Jegadeesh-Titman 动量的简化版）：
  - 股票池：每月末按滞后市值 mvel1 取前 1000 只（流动性代理），原始价 |prc| >= $5，
    仅限 NYSE/AMEX/NASDAQ 普通股（exchcd 1/2/3）
  - 因子：过去 12 个月收益跳过最近 1 个月，mom = P(t-21)/P(t-252) - 1（adjclose）
  - 组合：每月末选动量最高的 100 只，等权（各 1%），持有到下月末
  - 成本：手续费 10bp + 滑点 5bp（单边），vectorbt 按实际换手扣除
  - 基准：Fama-French 市场因子 mkt（含分红的市场总收益）

防前视：t 日收盘的信号只用 <= t 的数据（动量用 shift，市值用滞后的 mvel1）；
价格门槛用原始 |prc|（adjclose 含未来调整因子，不可用于资格过滤，审计 P1-M）。
退市处理（审计 P0-3 修复）：回测价格用 tot_ret 复利总收益指数（含退市收益 dlret）；
旧版误称"退市收益已含在 adjclose 末端"为假（adj* 仅拆股分红）。
目标权重（审计 P0-3 修复）：调仓日未入选股票权重=0（卖出）；旧版 NaN 在 vectorbt
targetpercent 下=不下单→永不卖出，策略退化为首月买入持有（运行时反例证实）。

运行：py backtest_momentum.py
输出：控制台绩效对比 + output/momentum_equity.png + output/momentum_daily_returns.csv
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import vectorbt as vbt

from data_loader import load_crsp, load_ff

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"

TOP_UNIV = 1000     # 股票池：滞后市值前 1000
TOP_HOLD = 100      # 持仓：动量前 100
MIN_PRICE = 5.0     # 最低价格（美元）
FEES = 0.001        # 手续费 10bp
SLIPPAGE = 0.0005   # 滑点 5bp
INIT_CASH = 1_000_000.0


def build_matrices():
    """长表 -> 宽矩阵（date x permno）。返回 (信号价adjclose, 总收益指数tri, 市值, 原始价)。"""
    df = load_crsp(columns=["permno", "date", "adjclose", "tot_ret", "mvel1", "exchcd", "prc"],
                   float32=True)
    df = df[df["exchcd"].isin([1, 2, 3])]
    close = df.pivot(index="date", columns="permno", values="adjclose").sort_index()
    mcap = df.pivot(index="date", columns="permno", values="mvel1").sort_index()
    prc = df.pivot(index="date", columns="permno", values="prc").sort_index()
    ret = df.pivot(index="date", columns="permno", values="tot_ret").sort_index()
    # 总收益指数（含分红+退市收益）：退市后 tot_ret 缺失→填0→价值冻结，
    # 但退市当期损失已由最后一个 tot_ret（含 dlret）计入（审计 P0-3）。
    tri = (1.0 + ret.fillna(0.0)).cumprod()
    tri = tri.where(ret.notna().cumsum() > 0)     # 上市前无数据→NaN
    # 退市归零（tot_ret=−1）→tri=0；vectorbt 要求价格>0，下限 epsilon（持仓价值≈0）
    tri = tri.clip(lower=1e-8)
    return close, tri, mcap, prc


def target_weights(close: pd.DataFrame, mcap: pd.DataFrame, prc: pd.DataFrame) -> pd.DataFrame:
    """月末目标权重矩阵：调仓日 100 只各 1%、其余 0（卖出），非调仓日 NaN（持有不动）。"""
    # 12-1 动量：只用 t-21 与 t-252 的价格，无未来信息
    mom = close.shift(21) / close.shift(252) - 1.0

    # 每月最后一个交易日
    s = close.index.to_series()
    rebal = s.groupby([s.index.year, s.index.month]).max()

    # 价格门槛用原始 |prc|（adjclose 含未来调整因子→前视，审计 P1-M）
    elig = (prc.abs() >= MIN_PRICE) & close.notna() & mcap.notna() & mom.notna()
    elig_r = elig.loc[rebal]

    # 池：滞后市值前 1000；仓：池内动量前 100
    mcap_r = mcap.loc[rebal].where(elig_r)
    univ = mcap_r.rank(axis=1, ascending=False, method="first") <= TOP_UNIV
    mom_r = mom.loc[rebal].where(univ)
    sel = mom_r.rank(axis=1, ascending=False, method="first") <= TOP_HOLD

    W = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    # False→0→卖出（审计 P0-3：旧版 sel.where(sel) 把未入选置 NaN，vectorbt
    # targetpercent 下 NaN=不下单→旧持仓永不卖出，策略退化为首月买入持有）。
    W.loc[rebal] = sel.astype(float) / TOP_HOLD
    return W


def perf(x: pd.Series) -> dict:
    """年化口径统一用 252 个交易日。"""
    x = x.dropna()
    cum = (1.0 + x).cumprod()
    years = len(x) / 252.0
    return {
        "累计收益": f"{cum.iloc[-1] - 1:+.1%}",
        "年化收益": f"{cum.iloc[-1] ** (1 / years) - 1:+.2%}",
        "年化波动": f"{x.std() * np.sqrt(252):.2%}",
        "夏普(rf=0)": f"{x.mean() / x.std() * np.sqrt(252):.2f}",
        "最大回撤": f"{(cum / cum.cummax().clip(lower=1.0) - 1).min():.2%}",
    }


def main():
    t0 = time.perf_counter()
    close, tri, mcap, prc = build_matrices()
    print(f"[1/4] 宽矩阵 {close.shape[0]} 天 x {close.shape[1]} 只股票 "
          f"({time.perf_counter() - t0:.1f}s)")

    t1 = time.perf_counter()
    W = target_weights(close, mcap, prc)
    # 只保留曾经【入选】的股票（权重>0）；调仓日未入选=0 而非 NaN，
    # 不能用 notna 筛列（否则含全部从未持仓股票，价格无效且模拟爆炸）
    cols = W.columns[(W > 0).any(axis=0)]
    n_rebal = int(W.notna().any(axis=1).sum())
    print(f"[2/4] 信号完成：{n_rebal} 个调仓月，累计入选 {len(cols)} 只股票 "
          f"({time.perf_counter() - t1:.1f}s)")

    t2 = time.perf_counter()
    pf = vbt.Portfolio.from_orders(
        close=tri[cols].ffill(),               # 总收益指数（含分红+退市收益；退市后冻结）
        size=W[cols],
        size_type="targetpercent",             # 目标权重下单（调仓日未入选=0→卖出）
        group_by=True, cash_sharing=True,      # 所有股票共享一个账户
        call_seq="auto",                       # 先卖后买，保证现金够用
        fees=FEES, slippage=SLIPPAGE,
        init_cash=INIT_CASH, freq="D",
    )
    print(f"[3/4] 回测完成 ({time.perf_counter() - t2:.1f}s)")

    r = pf.returns()
    bench = load_ff().set_index("date")["mkt"].reindex(r.index).fillna(0.0)

    table = pd.DataFrame({"动量策略": perf(r), "市场基准": perf(bench)})
    print("\n===== 绩效对比（252 交易日年化，成本后） =====")
    print(table.to_string())
    print(f"\n期末净值: ${pf.value().iloc[-1]:,.0f}（初始 ${INIT_CASH:,.0f}）")

    OUT.mkdir(exist_ok=True)
    pd.DataFrame({"strategy": r, "benchmark": bench}).to_csv(
        OUT / "momentum_daily_returns.csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5.5))
    (1 + r).cumprod().plot(ax=ax, label="Momentum (top 100, monthly, after costs)", lw=1.2)
    (1 + bench).cumprod().plot(ax=ax, label="Market (FF mkt)", lw=1.2, alpha=0.8)
    ax.set_yscale("log")
    ax.set_title("12-1 Momentum vs Market, 2000-2025 (log scale)")
    ax.set_ylabel("Growth of $1")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "momentum_equity.png", dpi=130)
    print(f"\n[4/4] 净值图与日收益已存到 {OUT}")
    print(f"总耗时 {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
