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
  月成本 = Σ_变动名 |Δw_i|·c_i（与平价 2c·to 恒等：c·(tl+ts)）。
  参与率截断至 100%（极端小ADV防 inf）。

自洽性 sanity（K=$1M、k=300、ADV小盘$1.9M）：part=0.175% → 小盘成本 21·0.419=8.8bp
  ≈10bp 默认（验证默认在小资金下对小盘腿合理）；大盘 ADV$50M → ~0.08bp ≈ 0。
"""
from __future__ import annotations

FIM_MI_BP = {"large": 10.25, "small": 21.0}
OPEN_PREMIUM_BP = 2.0


def fim_cost_bp(decile: str, part: float) -> float:
    """单边成本(bp)：FIM 冲击按参与率平方根缩放。part=Q/ADV（小数）。"""
    import numpy as np
    part = min(max(part, 0.0), 1.0)
    return FIM_MI_BP[decile] * float(np.sqrt(part / 0.01))
