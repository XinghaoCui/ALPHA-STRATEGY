"""batch-10 成本模型 v2：FIM 冲击按市值档 × Kissell 参与率平方根缩放（负责人「滑点
假设是否准确？查文献给不同股票合理估计，不乐观不保守，按合理估计重跑原策略」）。

模型（单边，按名）：
  c_i(K) = MI_decile(i) · sqrt( (K/k) / ADV_i / 0.01 )
    MI_decile：Frazzini-Israel-Moskowitz(2018) 机构级市场冲击（含价差+永久冲击，
      1998–2013 执行数据）：大盘(秩0-1000) 10.25bp / 小盘(秩1000-3000) 21bp。
      FIM 显示 ~85% 冲击为永久成分，VWAP 执行仅 2.68bp（暂态部分可忽略）。
    K：组合单腿名义本金（美元）；k：腿内名数 → Q=K/k 为每名单笔名义。
    ADV_i：21日 dollarvol 中位（缺失回退当月全截面中位）。
    缩放：参与率 Q/ADV 相对 1% 的平方根（Kissell 2013；Y·σ·sqrt 与 FIM 数字自洽：
      Q/ADV=1%、σ=2% → ~10bp ≈ FIM 大盘；σ=4% → ~20bp ≈ FIM 小盘）。
    隔夜小盘腿另加开盘执行溢价 +2bp（Berkman et al. 2012 开盘注意力溢价）。
  月成本 = Σ_变动名 |Δw_i|·c_i（统一口径 to=Σ|Δw|/2 → 全成本 c·Σ|Δw| = 2c·to，
    与平价恒等；R2-E1-9：旧句"c·(tl+ts)"漏了因子 2）。
  参与率截断至 100%（极端小ADV防 inf）。

自洽性 sanity（R2-E1-9 校准：区分【单名单边 MI】与【组合月有效成本】两个量）：
  单名单边 MI（K=$1M、小盘腿 k≈190 名/腿、ADV 中位 $2.14M，overnight_meta 实测）：
    part≈0.25% → 21·sqrt(0.25)≈10.4bp；大盘 ADV$50M → ~0.08bp ≈ 0。
  组合月有效成本 = Σ|Δw|·(单名 MI+开盘溢价)（全权重差换手；sota_costv2_stats 实测）：
    小盘腿 K=$1M → 28.09bp/月；K=$10M → 65.17bp；K=$100M → 120.07bp（参与率帽截断）。
    反推 Σ|Δw|≈2.3（to≈1.13，隔夜反转高换手）；平价 10bp 同腿收 2·10bp·to≈22.6bp/月
    → 小资金下 FIM 与平价同量级（默认 10bp 合理，FIM 高 ~24%），大资金 FIM 显著超平价。
  旧版"8.8bp≈10bp 默认"是范畴错误：把单名单边 MI（且 k=300/ADV$1.9M 假设与实际
    小盘带不符）直接对到月有效成本，已作废。
"""
from __future__ import annotations

FIM_MI_BP = {"large": 10.25, "small": 21.0}
OPEN_PREMIUM_BP = 2.0


def fim_cost_bp(decile: str, part: float) -> float:
    """单边成本(bp)：FIM 冲击按参与率平方根缩放。part=Q/ADV（小数）。"""
    import numpy as np
    part = min(max(part, 0.0), 1.0)
    return FIM_MI_BP[decile] * float(np.sqrt(part / 0.01))
