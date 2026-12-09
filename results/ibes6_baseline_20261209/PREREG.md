# 预注册：采纳 IBES6 替代小盘腿为新生产基线（2026-12-09）

## 决策与正当理由（诚实定性）

负责人 2026-12-09 拍板：用 6 月平滑 IBES 预期修正腿（ibes6）替代小盘隔夜反转腿（small），
沿用 10bp flat 交易成本，H8 冻结预算法（原小盘外层权重逐月转移给 ibes，其余四腿权重逐位不变）。

**采纳动机 = 成本真实性 + 去昂贵借券 + 降回撤，不是「经验证的 alpha 升级」。**
- 小盘腿交易市值秩 1001–3000 小盘股（日成交额中位 ~$2.1M），10bp flat 冲击假设对其偏乐观；
  ibes6 腿为分析师覆盖大中盘（~880 名，流动性好），10bp 更可信。
- 小盘腿实测借券 2.78%/年（最贵）；ibes6 腿借券显著更低。
- **H8 证据并不支持它是统计验证的业绩升级**：ibes6 vs base5 ΔSharpe +0.290 CI [−0.123,+0.567] 跨零；
  早段 2015–19 更差（1.326<1.451）、晚段才好；增益几乎全靠 2021+2024 两年；且大部分来自「删小盘」
  而非 IBES 纯 alpha（vs 删小盘留现金仅 +0.104 CI 含 0）。本采纳是负责人在知情下的判断决策，文档不得宣称验证升级。

## 基线定义

- 新五腿 = core / **ibes6** / wq40Q / neissQ / ipca（small → ibes6）。
- ibes6 信号 = IBES revision_breadth 的 6 月滚动均值（min_periods=3），20/80 分位多空等权，
  next_close 成交，10bp；PIT：只用 statpers<形成月的预测快照，**不加载未来 actual**（H8 已审）。
- 外层 = H8 冻结预算转移（原 base5 rolling iv 权重，small 预算→ibes，其余逐位不变）。
- 资本账本 = PB（c1 实测逐股借券 mix）；rf 实现月。
- **窗口 = 130 月（2015-02..2025-11）**：IBES 快照覆盖到 2025-10 形成月，**无 2025-12**，
  故无法对齐旧 131 月正式窗；披露。

## 口径与可比性（关键）

- 采纳基线用**实测借券**（更真实，契合动机）。同口径同窗对照 = 旧 base5 实测借券 130 月 = **1.285491**。
- 旧正式头条 1.366248 = **统一借券估计 + 131 月**，口径不同，**不得与 1.575 直接比**。
- 多口径夏普必标口径：新基线 1.575（实测/130）vs 旧 1.285（实测/130）vs 旧 1.366（统一/131）。

## 本脚本做什么（不重跑回测）

H8 replace_small_ibes6 回测已完成且经独立审查/复算（残差 2.2e-16）。本脚本从**已落盘**
`results/new_data_alpha_20261208/h8_replacement_monthly.csv` 独立复算并补齐展示统计：
1. ibes6 与 base5（同窗同口径）：p01 全指标 + 分段（早/晚/P1P2P3/弱段/近年）+ 逐年 + 净值。
2. FF6 NW3/4/5（复用 ff6_fiveleg_exposure.regress_ff6，expected_n=130）。
3. IPCA K5/K6 定价 alpha（同事归档因子，HAC4/6/12，复用 ipca_true_experiment.hac_regression）+ FF6+AP10_B。
4. 配对 12 月区块 bootstrap（复用 core_window.block_bootstrap，seed 20261209）ibes6 vs base5。
5. 独立复算闸门：Sharpe/CAGR/MDD 与 H8 summary 差 ≤1e-6；账本 net 与 ls_net+已知分项一致性抽查。
6. 落盘 adoption_summary/monthly/ff6/ipca_alpha/bootstrap/nav + manifest + ADOPTION 报告。

## 边界

- 130 月、实测借券估计、10bp flat（非实测冲击）、IBES 链接/调整版本严格 PIT 待终验、
  81/130 月借券市值档 fallback 标记待查、2015+ 伪 OOS、容量未验证。
- 早段损失小盘腿正贡献是真实代价；晚段改善行情依赖（2021/2024）。
- 本采纳不改变「无 pristine holdout」事实；真正样本外确认仍待。