# 汇报主策略 · 评分细则映射与代码/数据溯源（2026-12-10）

> **历史归档。** 下文为当时的版本与评分材料，所列收益、容量及归因不适用于现行 V0/V10。请从[五腿完整说明](../../五腿交易策略完整说明.md)和[修正版正式汇总](../core_choice_20261215/out/current_summary.csv)取数。

**主策略候选两版本**（负责人：若无新 alpha，汇报主策略=新五腿+10%市场）：
- **V0** = 新五腿（core / **ibes6** / wq40Q / neissQ / ipca旧K9μ），0% 市场。H8 冻结预算转移、PB 实测借券、10bp、130月 2015-02..2025-11。
- **V10** = V0 + 10% 市场总收益（资本闭合加权 0.9·V0 + 0.1·mkt）。

> 口径统一：PB 实测借券、130月、total_net−实现月rf。**旧正式1.366=统一借券131月，勿混。**
> 本文只做映射/溯源/排查，不打包 PPT。

## 0. 两版本核心数字

| 指标 | V0 | V10 |
|---|---:|---:|
| 超额Sharpe | 1.5751 | 1.7500 |
| CAGR | 6.38% | 7.24% |
| 年化波动 | 2.71% | 2.89% |
| MDD | −2.35% | −1.91% |
| 市场β | 0.00 | 0.10 |
| FF6 NW5 alpha(t) | 3.43%(4.40) | 3.08%(4.40) |
| FF6+AP10_B alpha(t) | 3.41%(4.47) | 3.07%(4.47) |
| IPCA K5 alpha(t) | 3.33%(3.51) | 3.57%(4.08) |
| vs V0 ΔSharpe CI | — | +0.175 [−0.216,+0.507] 跨零 |

V10 危机条件性：市场最差月/同跌月混合更差（2020-03 纯−0.66% vs V10−1.91%）；MDD 改善是窗口运气。
V10 的 IPCA alpha 更高（市场溢价不被 IPCA 特征因子解释）但 FF6/AP alpha 更低（市场被 FF6 解释）。

## 1. 评分10项 → 代码/数据/结果 映射

| # | 评分项 | 代码位置 | 数据来源 | 结果/工件 | 状态 |
|---|---|---|---|---|---|
| 1 | 投资思路 | 五腿交易策略完整说明.md §1/2/12；ANALYSIS.md | — | 市场中性多源alpha+风险管理 | ✅ |
| 2 | 数据来源 | data_loader.py；characteristics.py；research_ibes_alpha.py | CRSP/Compustat/IBES/FF（见§2） | PREREG/manifest 哈希 | ✅ |
| 3 | 策略定义 | exp_combo_methods.py；research_ibes_small_replacement_h8.py(signal_books)；holdings_ledger.py；p03_capital_ledger.py | 同§2 | 五腿说明§3-7；PARAMETERS.md | ✅ |
| 4 | 累计收益vs基准 | blend_analysis.py；adopt_ibes6_baseline.py(nav) | adoption_monthly_ibes6.csv(net/mkt/rf) | adoption_nav.png/csv；blend_summary.csv | ✅ |
| 5 | FF6 | ff6_fiveleg_exposure.py(regress_ff6 NW3/4/5)；blend_analysis.py | DAta.updated/Compustat/raw/ff_fivefactors.parquet(日度→月) | adoption_ff6.csv；blend_ff6.csv | ✅ |
| 6 | IPCA/AP-tree alpha | ipca_true_experiment.py(hac_regression)；colleague_code_alpha.py(同事baseline.regression)；blend_pricing_alpha.csv | 同事归档 ipca_factor_returns.csv / LEVEL3_REBUILT_AP_FACTORS.csv | adoption_ipca_alpha.csv；colleague_code_alpha.csv；blend_pricing_alpha.csv | ✅ |
| 7 | 机制与理论 | ANALYSIS.md §4；五腿说明§12 | — | 相关孪生/误差最大化/风险引擎叙事 | ⚠️ IBES修正机制需成文 |
| 8 | 容量/AUM | orth_ibes_capacity.py(§C, `--capacity-only`) | CRSP dollarvol→20日中位ADV | capacity_summary.csv；capacity_aum_sharpe.csv | ⚠️ 模型外推：c=20时FF6 alpha耗尽AUM约$18.17B；尾部成交远超ADV，不能称为可执行容量 |
| 9 | 结论与局限 | PARAMETERS.md；ANALYSIS.md；code_review*_fixes.md | — | 过拟合分层/口径/CI跨零/危机条件性 | ✅ |
| 10 | 附录 | PARAMETERS.md(参数+选择窗)；PREREG*.md；manifest | — | 变量定义/数据处理/稳健性 | ✅ |

## 2. 数据溯源（vintage + PIT）

| 数据 | 路径 | vintage/哈希 | PIT/用途 |
|---|---|---|---|
| CRSP 日频（生产/信号/账本） | Data/crsp_clean_daily.parquet | 1.68GB `1b2441f2…`（2000-2025，28列） | tot_ret含退市；adj*复权；mvel1滞后市值 |
| CRSP 长历史（同事冻结同源） | DAta.updated/CRSP/CRSP/crsp_clean_daily.parquet | 3.26GB `2ba30be0…`=同事冻结（1958-2025，33列含delret_imputed） | ipca_true 模型拟合用 |
| Compustat 年报 | Data/Compustat/clean/comp_funda.parquet | `62001667…`；RESTATED | +6mo固定滞后PIT；中位数插补 |
| Compustat（同事同源） | DAta.updated/Compustat/clean/comp_funda.parquet | `657b3cdb…`=同事冻结 | ipca_true 用 |
| link | Data/Compustat/link.parquet `34e2a457…`；重建 link=data_prep/link.parquet(60987行=同事) | 同事冻结`42ee788c…`字节差=polars序列化 | gvkey↔permno |
| IBES 预测快照 | AlphaLAB_US_Data/（ibes_eps） | 14M行；**不加载未来actual** | statpers<形成月；revision_breadth 6mo |
| FF 日频 | Data/ff_factors_daily.parquet `88f99bb0…` | rf/mktrf | rf实现月复利；mkt=mktrf+rf |
| FF6 日度 | DAta.updated/Compustat/raw/ff_fivefactors.parquet `37cb4747…` | mktrf/smb/hml/rmw/cma/umd | FF6回归（本地vintage，同事用官方月频zip，差异披露） |
| IPCA/AP 因子 | 同事归档 research/ipca_alpha/…/ipca_factor_returns.csv；research/aptree_alpha/…/LEVEL3_REBUILT_AP_FACTORS.csv | 同事冻结 | 事后定价基准（非可交易信号） |

## 3. 代码地图（谁产出什么）

- 生产五腿 books/信号：`exp_combo_methods.py`(build_legs/build_leg_variants/rolling_alloc/_targets/_target_sleeve/_core_signal_weights)。
- ibes6 腿：`research_ibes_small_replacement_h8.py`(signal_books/ibes_target) + `research_ibes_alpha.py`(build_ibes_monthly) + `research_new_data_alpha.py`(_signal_matrix)。
- 账本/资本：`holdings_ledger.py`(target_book/combined_net/scaled_core) + `results/fiveleg_improvement_20261201/p03_capital_ledger.py` + `c1_capital_efficient.py`(measured_short_mix)。
- 采纳基线复算：`results/ibes6_baseline_20261209/adopt_ibes6_baseline.py` → adoption_*。
- 市场混合：`blend_analysis.py` → blend_*。
- 同事代码alpha：`colleague_code_alpha.py` → colleague_code_alpha.csv。
- 真IPCA模型/工件：`results/ipca_true_20261209/ipca_true_model.py` → z_panel/gamma/covf/D/realized_factors。
- B正交μ：`orth_ibes_capacity.py` → orth_*；C容量已修复退出成交漏计并重算 → capacity_*。
- 审查/修复：code_review.md/_fixes.md、code_review_ext.md/_fixes.md、code_review_r1.md/_fixes.md。

## 4. 排查问题清单（已知/待查）

1. **伪OOS**：2015-2025 反复用于选择+评价；无 pristine holdout。所有CI/点估限开发窗。
2. **V10 不显著+危机更差**：ΔSharpe CI跨零；同跌月混合更差→10%是权衡非升级。汇报须披露。
3. **借券全估计**：50/150/350bp+2%不可借为估计；小盘费率±200bp→夏普±0.15；实测mix已用但费率仍估计。
4. **IBES PIT 待终验**：原始链接/调整版本未终验；81/130月借券市值档 fallback 标记待查。
5. **wq40Q 非原式**：Modified（删波动乘子+改秩相关），来源忠实度已披露（F-H10）。
6. **ipca 第五腿 K9 选择偏差**：验证网格择优+65月训练；真IPCA重建未跑赢（相关孪生）。
7. **容量仍未验证**：退出卖单已计入并重算；平方根冲击仍是一阶外推。$100M组合平均/95分位参与率为31.3%/14.4% ADV，但最大单笔为15,714倍ADV；因此模型给出的AUM阈值不能当成可执行容量。约0.64%的股票成交名义缺有效ADV，另约0.65%总成交名义属于无股票ADV的工具（如指数期货），未估其冲击。
8. **FF6 vintage**：本地日度复利 vs 同事官方月频zip，alpha 微差披露。
9. **pandas3 陷阱**：Series.equals(Index)恒假、tuple作列键、us/ns索引——已修（见fixes日志），新代码须防。
10. **MCP断开**：扩展批次修复后无法派独立复审；以内置闸门(base_new对冻结采纳逐位)自证，已披露。

## 5. 汇报建议

- **B/C 结论（2026-12-10）**：IBES正交μ第五腿 **无alpha且显著更差**（Sharpe 1.0346 vs 1.5751，ΔCI[−0.996,−0.183]，早/晚全负）→ 不采纳；**主策略=V10（新五腿+10%市场）**。
- 容量：修复退出成交漏计后，c=20bp 模型在 $100M/$1B 下 Sharpe 为1.481/1.277；若把成本外推到耗尽 FF6 alpha，对应 AUM约$18.17B（耗尽总算术超额的模型值约$27.94B）。这些只是平方根冲击外推，不是可执行容量：$100M 下组合参与率均值/95分位/最大值为31.3%/14.4%/15,714倍ADV；均值被极端右尾拉高。原小盘腿为69.2%/87.2%/8,387倍，IBES6腿为0.58%/1.51%/16.5倍。IBES6的典型成交流动性较好，但尾部订单与未计的期货冲击仍需单独处理，当前不能称容量非约束。
- 主策略=**V10**：高夏普1.75+绝对收益7.24%，但须披露CI跨零/危机条件性/纯alpha稀释/伪OOS。
- 备选 V0（纯市场中性高alpha）作对照页。
- 第7项IBES机制成文待补（IBES修正=信息缓慢扩散，但增量不显著，叙事须诚实）。

## 6. 基准对比图（给组员先看）

两个合适基准：**基准1=现金RF**（主基准/超额夏普口径）；**基准2=同β被动组合**（V10 用 10%市场+90%现金，剥离beta看纯技能）。另画**市场总收益**作机会成本参考线（非超额主基准）。

![基准对比净值与回撤](bench_nav.png)

| 序列 | 期末净值 | CAGR | 超额Sharpe(vs RF) | MDD |
|---|---:|---:|---:|---:|
| V0 新五腿 | 1.955 | 6.38% | 1.575 | −2.35% |
| V10 新五腿+10%市场 | 2.133 | 7.24% | 1.750 | −1.91% |
| 基准1 现金RF | 1.240 | 2.01% | — | 0 |
| 基准2 同β被动(10%市场+90%现金) | 1.416 | 3.26% | 0.792 | −2.33% |
| 参考 市场总收益 | 4.121 | 13.97% | 0.792 | −24.90% |

**读图要点（给组员）**：
- V0/V10 明显跑赢**基准1 RF**和**基准2 同β被动**→ 真技能，不是蹭 beta。
- **V10 相对同β被动的技能 Sharpe = 1.575 = V0 相对 RF**→ 加10%市场没稀释技能，只是加了 beta 和绝对收益。
- 但 V0/V10 **绝对复利跑输市场**（1.96/2.13 vs 4.12）→ 市场中性定位代价；**不能宣称跑赢大盘**。
- V10 回撤(−1.91%)小于基准2(−2.33%)和市场(−24.9%)，但**危机月/同跌月比 V0 差**（条件性，见§4）。
- 数据/口径：PB实测借券、130月、total_net−实现月rf；市场=FF mkt 总收益（S&P500 TR 作补充对照时另披露 vintage）。
