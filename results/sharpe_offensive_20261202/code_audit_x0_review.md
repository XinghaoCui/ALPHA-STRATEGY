# AlphaLab 指增 X0 执行时钟独立代码审查

审查日期：2026-12-02  
范围：`results/market_outperformance_20261127/` 的 X0 执行时钟、标签、调用覆盖与轻量回归；根目录 `factor_eval.py`、`test_timing_ledger.py` 作为 IPCA/五腿语义参照。  
约束：只读审查，未改项目代码，未跑 CRSP 重活；仅写本报告。

## 1. 总裁决

**核心 `long_only_ledger` 的 lag1 成交时钟通过；X0 整体尚不可作为正式指增基线重跑。**

通过项：

- 信号在 t 收盘形成，t+1 收盘成交；新仓从 t+2 首次获益。
- 旧仓赚到 t→t+1 的收益，成交日损益归旧库存。
- 调仓相对成交日漂移后的库存计算，成本只扣一次，单边 turnover = `Σ|Δw|/2`。
- `forward_returns_next_close` 的新仓持有窗为 t+2..下月末；`forward_returns_delayed` 未改，IPCA/五腿时序回归通过。
- 三项必做测试全部通过。

阻塞项：

- **2 个 P0**：`fast_net` 把“新仓持有窗标签”误当作“完整账本期收益”，并进入顶因子选择链；共享面板缓存仍是 X0 前旧版本，默认 `run_paths.py` 的路径 C 会继续消费 lag0 标签。
- **5 个 P1**：归因未包含旧仓 carry/漂移；全零目标会跳过整期并丢失旧仓损益；测试存在两个可存活的重大变异；`ledger_lag` 默认仍为 lag0；全 NaN 收益在账本与标签间口径不一致。

结论：可重跑“直接调用精确账本”的子集，但在 P0/P1 修复、缓存版本化并补回归前，不应发布或重跑完整正式基线。

## 2. P0 / P1 / P2 清单

### P0-1：`fast_net` 并非 next-close 完整月收益，却用于正式因子选择

- 位置：`results/market_outperformance_20261127/factor_screen.py:36-41,48,89`；`factor_crossperiod.py:18`；`factor_exact_top.py:29-34`。
- 问题：`gross = Σ w_t · forward_returns_next_close_t` 只计算新目标从 t+2 到下月末的收益，遗漏旧仓 t→t+1 的 carry，也没有连续净值路径。lag0 时代该恒等式成立，lag1 后不再成立。
- 影响：因子大筛排名、跨期稳健筛选和 Top8 选择均基于错误完整期收益；后续只对选中的 8 个做精确复核，无法找回被错误排名排除的因子。
- 独立反例：1 月目标 A、2 月目标 B；3 月 2 日 A+10%、B+50%，3 月 3 日 B+20%，零成本。精确账本 2 月期毛收益为 `1.10×1.20−1=32%`；`fast_net` 为 20%。
- 修法：筛选阶段改用完整连续持仓账本，或先对全部候选做精确重筛再选 TopN；若保留 `fast_net`，只能标为探索性近似，不得进入正式选择链。换手也须用成交日漂移库存，或明确仅作粗筛。

### P0-2：共享面板缓存未版本化，默认入口仍消费 X0 前 lag0 标签

- 位置：`results/market_outperformance_20261127/research_panel.py:31-38,55-61`；`run_paths.py:15-19`；`path_c.py:103`。
- 证据：`panel_cache.pkl` mtime 为 2026-11-27 00:39:52，`research_panel.py` 修改时间为 2026-12-02 19:10:37。`build()` 只要缓存存在就直接返回，不校验标签时钟。
- 影响：默认 `run_paths.py` 的路径 C 仍读旧 `panel.fwd`，实际继续使用 lag0 的 t→下月末标签；X0 的 `research_panel` 修改在默认入口上不生效。其他只消费 `panel.ret` 的精确账本脚本不受此缓存影响。
- 修法：缓存加入 schema/clock 版本与构建时间校验；不匹配自动重建。路径 C 显式请求 next-close 标签，漂移诊断显式请求连续 lag0 标签，避免共享一个含义不明的 `fwd`。

### P1-1：归因用目标主动权重×新仓标签，无法对账精确主动净收益

- 位置：`results/market_outperformance_20261127/attribution.py:82-105`；`index_enhance.py:111-119`。
- 问题：`a=(w−b)` 是形成日目标主动权重，`fwd` 是新仓持有窗；归因遗漏旧仓在成交日的主动 carry，也未使用成交后的实际漂移权重。
- 影响：多侧/空侧/行业配置/行业内选股贡献不等于精确账本的主动毛收益，成本拖累又是近似，归因表不能作为正式归因验收。
- 修法：由精确账本输出逐股美元 P&L，分别拆旧仓 carry、新仓持有、交易成本，再汇总行业/选股；强制检验“归因分项−精确主动净收益=0（容差内）”。

### P1-2：全零目标被 `continue` 跳过，丢失整期旧仓损益

- 位置：`results/market_outperformance_20261127/benchmark.py:68-71,92`。
- 问题：目标权重和为 0 时直接跳过，不记录该期、不更新 `prev`。下一期只从本期 t+1 开始漂移，中间整期收益与旧仓 carry 永久丢失。
- 独立反例：1 月目标 A、2 月目标全零、3 月目标 A；3 月 2 日 A+10%。当前输出没有 2 月行，+10% 旧仓 carry 消失。
- 影响：空仓、无可投标的或权重全 NaN 的月份会产生错误净值和月度缺口。
- 修法：明确全零语义。若表示空仓，应在执行日相对漂移旧仓清仓、扣费、记现金期并返回零权重状态；若表示不调仓，应显式实现“保持旧仓”，不能静默跳过。

### P1-3：8 个 X0 测试存在可存活的重大变异

- 位置：`results/market_outperformance_20261127/test_x0_execution.py:33-127`。
- 已证明能抓：
  - “新仓赚成交日”：内存变异后 3/8 失败。
  - “旧仓漏成交日”：内存变异后 2/8 失败。
- 已证明不能抓：
  - 将换手基准改为成交前库存、而非成交日漂移库存：8/8 仍通过。`test_turnover_uses_drifted_inventory` 只有一只股票，漂移前后权重都为 100%，无法区分。
  - 将 next-close 标签末尾停止日提前一天：对应标签测试仍通过；测试没有在下一形成日放置非零收益。
- 其他缺口：首月建仓成本、成本只扣一次、`gross/net` 恒等式、多股漂移换手、全零目标、全 NaN/退市、执行日不足、重复索引、非法 cost、缓存时钟、`fast_net` 与精确账本对账、归因 reconcile。
- 修法：增加多股漂移+非零成本的手算 oracle；在标签窗最后一天放置非零收益；补边界与入口级测试。

### P1-4：`ledger_lag` 默认仍为 lag0，与“正式默认 next-close”相反

- 位置：`results/market_outperformance_20261127/next_day.py:23-28`。
- 问题：函数签名 `lag=0`，文档却写 lag1 为正式默认。当前正式调用大多显式传 1，但兼容入口本身仍可意外产生 lag0 正式绩效。
- 修法：默认改为 `lag=1`；lag0 必须由诊断入口显式开启，并加默认值回归测试。

### P1-5：全 NaN 收益在账本中被当作 0，在标签中却被标记 NaN

- 位置：`results/market_outperformance_20261127/benchmark.py:77,85`；`factor_eval.py:76-78`。
- 独立探针：整个持有窗全 NaN 时，账本毛收益为 0，next-close 标签为 NaN。
- 影响：停牌、退市后缺失或数据缺口可能被静默当成零收益，账本与标签/覆盖检查失去一致性。
- 修法：统一缺失语义；至少对“持有期全 NaN”报警、剔除或按明确退市/停牌规则处理，不能静默 fillna(0)。`tot_ret` 已含退市收益，应保留并测试退市日桥接。

### P2-1：输入与执行边界校验不足，超大 lag 会被静默截断

- 位置：`results/market_outperformance_20261127/benchmark.py:48-58,67`；`factor_eval.py:64-69`。
- 问题：未校验 weights 索引唯一/单调、columns 唯一、有限非负权重、cost 范围、收益不低于 −100%；`exec_i=min(i0+lag,i1)` 会在 lag 超过下一形成日时静默提前成交。`exec_i==i1` 时新仓持有窗为空，账本仍可能产生只有成本/carry 的行，而标签为 NaN。
- 修法：增加完整校验；执行日不足时显式报错或定义空持有期语义；统一账本与标签边界。

### P2-2：首月现金未按协议计 rf

- 位置：`results/market_outperformance_20261127/benchmark.py:73-80`；`PRE_REGISTRATION.md:22,28`。
- 问题：首月 `nav_exec=1.0`，t→t+1 的现金利息未入账。影响仅首期一天，量级小，但与“现金利息入账一次”的协议不一致。
- 修法：向账本传日度 rf，首期及任何全空仓期按现金计息；否则在正式结果中明确披露未计。

### P2-3：`drift_check` 的买入持有标签与执行时钟可能混排

- 位置：`results/market_outperformance_20261127/drift_check.py:40,48,63,68`。
- 问题：买入持有不调仓，应使用连续 t→下月末收益；共享 `panel.fwd` 一旦重建为 next-close，会漏掉每期 t+1。当前旧缓存又恰好是 lag0，导致该诊断与新缓存行为不一致。脚本还显式跑 lag0 作为对照。
- 修法：为买入持有单独构造连续 lag0 标签；所有 lag0 输出明确标诊断，不与正式 lag1 基线混排。

### P2-4：重复引擎与无用导入降低 X0 覆盖可信度

- 位置：`results/market_outperformance_20261127/task2_quality.py:21,45-74`；`profit_composite.py:19`；`benchmark.py:118`；`factor_exact_top.py:40,76`；`task3_discriminate.py:59`。
- 问题：`buffered_ledger` 复制了成交逻辑但不受 X0 测试覆盖，且全零目标语义与主账本不同；若干 `forward_returns`/`fwd` 导入或变量未使用，容易误以为已统一。
- 修法：缓冲引擎委托同一核心账本，只生成有效目标；删除死导入/死变量，或补独立回归。

## 3. 无前视与成交专项

| 检查项 | 结论 | 证据 |
|---|---|---|
| t 收盘信号，t+1 收盘成交 | 通过 | `benchmark.py:67,77,85`；新仓窗从 `exec_i+1` 开始 |
| 新仓 t+2 首次获益 | 通过 | `test_default_first_earns_t2_not_execution_day`；变异后失败 |
| 旧仓赚 t→t+1 | 通过 | `benchmark.py:77-80`；`test_old_inventory_earns_execution_day_before_switch` |
| 跨月与下一执行日 carry 归属 | 通过 | 每期先漂移旧仓再调仓；实现月平移逻辑不变 |
| trade 相对成交日漂移库存 | 核心账本通过 | `benchmark.py:81-83`；独立多股探针吻合 |
| 单边 turnover=trade/2 | 通过 | `benchmark.py:91` |
| 成本只入一次 | 通过 | `nav_after=nav_exec*(1-cost*trade)`，仅执行日扣一次 |
| gross 恒等式 | 通过 | `gross=end_nav/(1-cost*trade)-1` 精确还原无成本 end_nav |
| next-close 标签窗 | 通过 | `factor_eval.py:71-79`，t+lag+1..下一形成日 |
| IPCA delayed 标签未改 | 通过 | diff 仅在 `forward_returns_delayed` 前新增函数；根目录时序测试通过 |
| 未来扰动不污染过去 | 通过 | `test_future_perturbation_past_invariant` |
| 全零/全 NaN/不足执行日 | 不通过 | 见 P1-2、P1-5、P2-1 |

## 4. 独立手算反例

### 反例 A：成交日 carry 与 `fast_net` 缺口

条件：1 月目标 A，2 月目标 B；3 月 2 日 A+10%、B+50%，3 月 3 日 B+20%，其余为 0，成本 0。

- 2 月期成交日：旧 A 必须先赚 10%，`nav_exec=1.10`。
- 新 B 不赚成交日 50%，从下一交易日赚 20%。
- 精确毛收益：`1.10×1.20−1=32%`。
- next-close 标签（B 的新仓窗）：20%。
- `fast_net`：20%，漏掉 12 个百分点旧仓 carry。

实际代码输出：账本 32%，标签 20%，`fast_net` 20%。

### 反例 B：漂移库存、换手与成本

条件：旧仓 A/B 各 50%；成交日 A+10%、B 0%；目标仍为 A/B 各 50%；单边成本 1%。

- 成交日漂移：A=0.55，B=0.45，`nav_exec=1.05`。
- 漂移权重：A=11/21，B=9/21。
- `trade=|0.5−11/21|+|0.5−9/21|=1/21`。
- 单边 turnover=`trade/2=1/42≈2.38095%`。
- 毛收益=`1.05−1=5%`。
- 净收益=`1.05×(1−0.01/21)−1=4.95%`。

实际代码输出：gross=5%，net=4.95%，turnover=2.38095%。若错误地按目标 50/50 对目标 50/50 计算，会得到 trade=0、net=5%。

### 反例 C：全零目标丢期

条件：1 月 A、2 月全零、3 月 A；3 月 2 日 A+10%。当前输出只有 1 月和 3 月两行，2 月旧仓 +10% carry 丢失。见 P1-2。

## 5. 测试评价

必做命令实测：

```text
py -3.14 -B -m unittest test_x0_execution -v
Ran 8 tests ... OK

py -3.14 -B test_research_gates.py
G1-G8 全部 PASS

py -3.14 -B test_timing_ledger.py
PASS deferred target execution, natural-month carry and scaled hedge carry
```

内存变异实测：

| 变异 | 结果 | 评价 |
|---|---|---|
| 新仓从成交日开始获益 | 3/8 失败 | 能抓 |
| 旧仓漏成交日收益 | 2/8 失败 | 能抓 |
| 换手用成交前库存而非成交日漂移库存 | 8/8 通过 | 不能抓，P1 |
| 标签窗末尾少一天 | 对应标签测试通过 | 不能抓，P1 |

总体评价：核心成交时点测试有效，但成本、漂移换手、边界和正式调用链覆盖不足，不能以 8/8 作为 X0 放行依据。

## 6. 静态调用覆盖

### 6.1 X0 指增目录

| 入口 | 当前时钟 | 评价 |
|---|---|---|
| `benchmark.py:126,131` | lag0 对账 + lag1 正式 | 适当；lag0 仅诊断 |
| `index_enhance.py:86` | 默认 lag1 | 正式账本正确；归因不完整 |
| `factor_screen.py:48,89` | next-close 标签 + `fast_net` | P0：非完整期收益 |
| `factor_exact_top.py:102,113` | 默认 lag1 | 精确复核正确；上游选择受 P0-1 影响 |
| `combine_exact.py:43` | 默认 lag1 | 正确 |
| `path_b.py:124` | 默认 lag1 | 正确 |
| `profit_composite.py:55` | 默认 lag1 | 正确；有死导入 |
| `task2_quality.py:103-108` | 显式 lag1 | 主调用正确；缓冲引擎重复且缺测试 |
| `task3_discriminate.py:85-99` | 显式 lag1 | 正确；`fwd` 未使用 |
| `attribution.py:77,101` | 显式 lag1 | 净收益正确；归因缺 carry |
| `next_day.py:50-51` | lag0/1/2 稳健性 | lag0 诊断性质合理；包装默认值有问题 |
| `drift_check.py:68` | 显式 lag0 | 诊断入口，不是正式基线；标签混排见 P2-3 |
| `run_paths.py` → `path_c.py:103` | 旧缓存实际为 lag0 | P0：默认正式入口仍消费旧时钟 |

### 6.2 仍使用 lag0 的入口

- **实际影响正式路径**：`run_paths.py:15-19` → `path_c.py:103`，原因是旧缓存未失效。
- **显式诊断**：`benchmark.py:126`、`drift_check.py:68`、`next_day.py:50-51` 中的 lag0/lag2 稳健性。
- **默认值隐患**：`next_day.py:23` 的 `ledger_lag(..., lag=0)`。

### 6.3 `forward_returns` 与 `forward_returns_delayed`

- X0 目录仍直接调用旧 `forward_returns(d)` 的正式脚本：无。`benchmark.py:117` 仅 lag0 诊断；`profit_composite.py:19`、`task2_quality.py:21` 是未使用导入。
- `forward_returns_delayed` 调用保持：`ipca_full.py:348`、`ipca_kselect.py:377`、`ipca_window_compare.py:403`、`results/fiveleg_improvement_20261201/p02_ipca_reconnect.py:1056`、`test_timing_ledger.py:65`。语义未改，回归通过。
- 根目录仍有大量非 X0 研究脚本调用旧 `forward_returns(d)`，包括 `aptree.py`、`backtest_behavioral.py`、`backtest_longshort.py`、`execution_capacity.py`、`exp_*.py`、`factor_alpha*.py`、`factor_fundamentals*.py`、`factor_gplearn.py`、`factor_pead.py`、`flagship_*.py`、`ipca_improve.py`、`ipca_portfolio.py`、`ipca_recent.py`、`ipca_run.py`、`momentum_targetvol.py`、`on_mom_verify.py`、`overnight_smallcap_leg.py`、`pead_smallcap_sleeve.py`、`phase6_table.py`、`portfolio_*.py`、`probe_lookahead_impact.py`、`quiet_sensitivity.py`、`recent_window_reeval.py`、`regime_analysis.py`、`rerun_*.py`、`slippage_sensitivity.py`、`sota_*.py`、`test_cost_convention.py`。这些不属于本次指增 X0 基线，但若复用其标签做指增正式绩效，必须显式切换到 next-close 完整账本。

## 7. 是否可重跑基线

- **可以**：直接调用 `long_only_ledger` 默认 lag1 的精确账本脚本，其核心成交、carry、漂移换手和成本口径已通过本次审查。
- **暂不可以**：完整正式基线、因子筛选/顶因子选择、路径 C 和归因发布。
- 放行前至少完成：修复 P0-1/P0-2；修复 P1-1/P1-2；提升 `ledger_lag` 默认；统一 NaN 语义；补 P1-3 测试；重建并版本化缓存。随后按轻量回归 → 缓存重建 → 串行 CRSP 基线的顺序执行。
