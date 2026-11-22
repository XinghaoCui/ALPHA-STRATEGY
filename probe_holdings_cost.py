"""独立探针：收益与成本是否对应同一套持仓（提示词 Section 二·2）。

手算两只初始等权、随后涨跌分化的股票，比较三种口径（同一价格路径）：
  (a) 月内买入持有（股数固定、权重漂移）：月初等权建仓，月内不动，月末再平衡。
      收益=买入持有组合收益；换手只在月度再平衡（名替换+权重恢复）。
  (b) 每日恢复等权、逐笔计费：每日把权重拉回等权，收益=日等权收益复利；
      换手=每日漂移恢复的 Σ|Δw|/2 累加。
  (c) 当前核心口径：收益用 (b) 的日等权复利，成本却只按月度名替换计（月内漂移免费）。
      → 内置「再平衡溢价」未付费 = 收益/成本持仓错配。

往返例：A 先 +10% 再 −9.09%（回原价），B 不动。买入持有月收益=0；
日等权复利=+0.227%（波动泵浦/rebalancing bonus），且每日产生恢复换手。
用法：py probe_holdings_cost.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def buy_hold_monthly(prices: np.ndarray):
    """prices: (T+1, n) 价格路径，月初等权。返回 (月收益, 月内换手=0)。"""
    p0 = prices[0]
    w0 = np.ones(prices.shape[1]) / prices.shape[1]
    val = (w0 * prices[-1] / p0).sum()
    return float(val - 1.0), 0.0   # 月内股数固定，无换手


def daily_ew(prices: np.ndarray):
    """每日恢复等权。返回 (月收益复利, 月内累计换手 Σ|Δw|/2)。"""
    rets = prices[1:] / prices[:-1] - 1.0      # (T, n) 日收益
    n = prices.shape[1]
    w = np.ones(n) / n
    val = 1.0
    to = 0.0
    for r in rets:
        val *= (1.0 + float(w @ r))            # 日等权收益
        w_drift = w * (1.0 + r) / (1.0 + float(w @ r))
        to += float(np.abs(w_drift - w).sum() / 2.0)   # 恢复等权的换手
        w = np.ones(n) / n
    return float(val - 1.0), to


def main():
    # 往返例：A 100→110→100，B 100→100→100
    prices = np.array([[100.0, 100.0],
                       [110.0, 100.0],
                       [100.0, 100.0]])
    bh_ret, bh_to = buy_hold_monthly(prices)
    ew_ret, ew_to = daily_ew(prices)
    print("=== 手算：A +10%→−9.09%（回原价），B 不动，月初等权 ===")
    print(f"(a) 月内买入持有：月收益 {bh_ret*100:.4f}%，月内换手 {bh_to:.4f}")
    print(f"(b) 每日恢复等权：月收益 {ew_ret*100:.4f}%，月内累计换手 {ew_to:.4f}")
    print(f"(c) 当前核心：收益取 (b)={ew_ret*100:.4f}%，成本按月度名替换=0（A/B 名单未变）")
    print(f"    → 免费拿到再平衡溢价 {(ew_ret-bh_ret)*100:.4f}%，未付换手 {ew_to:.4f}")

    # 闸门断言
    assert abs(bh_ret - 0.0) < 1e-12, "买入持有往返应=0"
    assert ew_ret > bh_ret + 1e-4, "日等权应有正再平衡溢价"
    assert ew_to > 1e-4, "日等权应产生恢复换手"
    assert bh_to == 0.0, "买入持有月内无换手"

    # 一般化：随机路径下 (a) 与 (b) 收益差 + 换手差
    rng = np.random.default_rng(20261119)
    diffs, tos = [], []
    for _ in range(200):
        n = 5
        p = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, (22, n)), axis=0))
        p = np.vstack([np.ones((1, n)) * 100.0, p])
        br, _ = buy_hold_monthly(p)
        er, et = daily_ew(p)
        diffs.append(er - br)
        tos.append(et)
    print(f"\n=== 200 条随机 5 股 22 日路径 ===")
    print(f"日等权−买入持有 月收益差：均值 {np.mean(diffs)*100:+.4f}%，"
          f"范围 [{np.min(diffs)*100:+.4f}%, {np.max(diffs)*100:+.4f}%]")
    print(f"日等权月内累计换手：均值 {np.mean(tos):.4f}（当前核心未计费）")
    print("\nPASS：核心日等权收益内置未付费再平衡溢价；"
          "修正须 (a) 改月内买入持有收益匹配月度成本，或 (b) 逐日计恢复换手。")
    print("（旗舰按月持有→经济意图是 (a)；两版都要重跑对照，见四组消融。）")


if __name__ == "__main__":
    main()