"""示例回测：12-1 动量因子（美股全市场，2000–2025）

策略规则（经典 Jegadeesh-Titman 动量的简化版）：
  - 股票池：每月末按滞后市值 mvel1 取前 1000 只（流动性代理），价格 >= $5，
    仅限 NYSE/AMEX/NASDAQ 普通股（exchcd 1/2/3）
  - 因子：过去 12 个月收益跳过最近 1 个月，mom = P(t-21)/P(t-252) - 1
  - 组合：每月末选动量最高的 100 只，等权（各 1%），持有到下月末
  - 成本：手续费 10bp + 滑点 5bp（单边），vectorbt 按实际换手扣除
  - 基准：Fama-French 市场因子 mkt（含分红的市场总收益）

防前视：t 日收盘的信号只用 <= t 的数据（动量用 shift，市值用滞后的 mvel1），
成交价即 t 日收盘复权价 adjclose（已含拆股分红，分红自动再投资）。
退市处理：CRSP 退市收益已含在价格序列末端；退市后价格前向填充，持仓价值冻结。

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
    """长表 -> 宽矩阵（date x permno）。"""
    df = load_crsp(columns=["permno", "date", "adjclose", "mvel1", "exchcd"],
                   float32=True)
    df = df[df["exchcd"].isin([1, 2, 3])]
    close = df.pivot(index="date", columns="permno", values="adjclose")
    mcap = df.pivot(index="date", columns="permno", values="mvel1")
    return close, mcap


def target_weights(close: pd.DataFrame, mcap: pd.DataFrame) -> pd.DataFrame:
    """月末目标权重矩阵：调仓日 100 只各 1%，其余日期 NaN（= 不下单，持有不动）。"""
    # 12-1 动量：只用 t-21 与 t-252 的价格，无未来信息
    mom = close.shift(21) / close.shift(252) - 1.0

    # 每月最后一个交易日
    s = close.index.to_series()
    rebal = s.groupby([s.index.year, s.index.month]).max()

    elig = (close >= MIN_PRICE) & close.notna() & mcap.notna() & mom.notna()
    elig_r = elig.loc[rebal]

    # 池：滞后市值前 1000；仓：池内动量前 100
    mcap_r = mcap.loc[rebal].where(elig_r)
    univ = mcap_r.rank(axis=1, ascending=False, method="first") <= TOP_UNIV
    mom_r = mom.loc[rebal].where(univ)
    sel = mom_r.rank(axis=1, ascending=False, method="first") <= TOP_HOLD

    W = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    W.loc[rebal] = sel.where(sel).astype(float) / TOP_HOLD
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
        "最大回撤": f"{(cum / cum.cummax() - 1).min():.2%}",
    }


def main():
    t0 = time.perf_counter()
    close, mcap = build_matrices()
    print(f"[1/4] 宽矩阵 {close.shape[0]} 天 x {close.shape[1]} 只股票 "
          f"({time.perf_counter() - t0:.1f}s)")

    t1 = time.perf_counter()
    W = target_weights(close, mcap)
    cols = W.columns[W.notna().any()]          # 只保留曾经持仓的股票，加速模拟
    n_rebal = int(W.notna().any(axis=1).sum())
    print(f"[2/4] 信号完成：{n_rebal} 个调仓月，累计入选 {len(cols)} 只股票 "
          f"({time.perf_counter() - t1:.1f}s)")

    t2 = time.perf_counter()
    pf = vbt.Portfolio.from_orders(
        close=close[cols].ffill(),             # 退市后价值冻结（损失已含在末端价格）
        size=W[cols],
        size_type="targetpercent",             # 目标权重下单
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