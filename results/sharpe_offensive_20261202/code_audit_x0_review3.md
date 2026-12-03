# AlphaLab 指增 X0 第三轮独立放行审查

审查日期：2026-12-02  
范围：`results/market_outperformance_20261127/` 第三轮修复；根目录 `factor_eval.py`、`test_timing_ledger.py` 作为标签与时序参照。  
约束：只读审查，未改项目代码，未跑 CRSP；仅新增本报告。独立探针位于 `C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\x0_review3_probe.py`。

## 1. 总裁决

**可放行（仅限串行重跑）：可串行重跑，P2披露后采纳。**

本轮裁决为 **P0=0、P1=0、P2=6**。前两轮阻塞项均已真实闭合：

- `factor_exact_top` 已删除 `fwd` 返回/解包，`build_signals()` 与 `main()` 的合成入口 smoke 均通过。
- 默认 `missing_policy="bridge"` 不再误杀“有效退市收益→后续 NaN→下期零目标”；现金 proceeds、月度收益与逐股归因恒等均通过独立探针。
- `weight_band` 及缓冲变体已移除，X0 正式代码无残留调用；`task2_quality` 以两个无缓冲对照可运行。
- 缓存改为临时文件 + `os.replace`，元数据记录 bytes/SHA256；0 字节、截断 pickle、错 hash 在 `build()` 层均会重建，残留 `.tmp` 不污染正式缓存。
- 新状态模型未发现现金期多算 trade、`prev_cash` 重复计、`bridge_new` 现金重复计、归因不恒等、全零 hold 语义错误或首月现金状态错误。
- 正式入口未发现 `fast_net`、旧 `panel_cache.pkl` 引用、默认 lag0 或未定义变量；归因输出已改称“正贡献股/负贡献股”。

边界：现有 CSV、`RESULTS.md`、`RESEARCH_LOG.md` 及旧 1.25GB `panel_cache.pkl` 均不是本轮修复后的证据；正式数字必须在串行重跑后重新生成。

## 2. 前两轮问题闭合表

| 来源 | 问题 | 第三轮结论 | 证据 / 残留 |
|---|---|---|---|
| R1 P0-1 | `fast_net` 非完整期收益却进入选择链 | **闭合** | `factor_screen.py:80-90` 全候选直接精确账本；全仓无 `fast_net` 调用 |
| R1 P0-2 | 默认入口消费旧 lag0 缓存 | **闭合** | `research_panel.py:31-34,61-73` 使用版本化 next-close 缓存；旧文件无代码引用 |
| R1 P1-1 | 归因不能对账精确主动净收益 | **数值闭合** | 逐股 `old_carry/new_holding/cost` 硬对账；现金/退市探针最大差 `8.67e-18` |
| R1 P1-2 | 全零目标丢期 | **闭合** | `benchmark.py:124-139,179-185` 明确 cash/hold，保留月份与现金状态 |
| R1 P1-3 | 测试存在重大存活变异 | **部分闭合** | 旧变异已捕获；24 项通过，但关键交互尚未全部入库，见 P2-5 |
| R1 P1-4 | `ledger_lag` 默认 lag0 | **闭合** | `next_day.py:21` 默认 lag1；lag0 仅显式诊断 |
| R1 P1-5 | 全 NaN 口径不一致、退市误杀 | **闭合** | 标签 nan/bridge/raise 与账本 bridge/zero/raise 分离；退市探针通过 |
| R1 P2-1 | 输入/执行边界校验不足 | **实质闭合** | 负权重、inf、成本后 NAV、重复索引、执行日不足均已校验；无 P0/P1 残留 |
| R1 P2-2 | 首月/现金期未计 rf | **未闭合，P2** | 账本仍无日度 rf 参数，见 P2-1 |
| R1 P2-3 | 漂移诊断标签混排 | **闭合** | `drift_check.py:42-43` 买入持有用连续 `forward_returns`；lag0/lag1 分列 |
| R1 P2-4 | 重复引擎/死导入 | **实质闭合** | 缓冲引擎移除；仅有注释/打印文字残留，见 P2-4 |
| R2 P0-1 | `factor_exact_top` 未定义 `fwd` | **闭合** | `factor_exact_top.py:36-74` 返回/解包均为 7 项；合成 `main()` 通过 |
| R2 P0-2 | 默认全 NaN 守卫误杀退市 | **闭合** | `benchmark.py:101-122,141-155` 旧仓/新仓桥接转现金；退市→现金→再入场通过 |
| R2 P1-1 | `weight_band` 破坏零目标/行业/逐股语义 | **闭合** | 函数签名与 X0 代码均无 `weight_band`；`task2_quality` 两个无缓冲变体 smoke 通过 |
| R2 P1-2 | 缓存不防半成品/并发写 | **串行闭合** | 原子发布、bytes/SHA256、损坏重建均通过；并发/异常类型防腐为 P2-2 |
| R2 P1-3 | 测试漏正式入口与关键交互 | **部分闭合** | 新增入口/退市/缓存/归因测试；完整交互由本轮独立探针验证，尚未固化为测试 |
| R2 P2-1 | 归因侧别/行业语义误导 | **大部分闭合** | 输出列已改正；残留 docstring 与 top10 gross 标签，见 P2-4 |
| R2 P2-2 | 现金本金与 rf 未入账 | **未闭合，P2** | 见 P2-1 |
| R2 P2-3 | 负权重/inf/NAV/标签边界缺口 | **闭合** | 对应校验与回归均已补齐 |
| R2 P2-4 | 文档/死代码残留 | **部分闭合** | 死代码已清；少量过时注释/打印仍存，见 P2-4 |

## 3. 残留 P0 / P1 / P2

### P0 / P1

**无。** 本轮未发现会中断正式链、错误成交时钟、丢失本金、重复计现金或破坏归因恒等的 P0/P1。

### P2-1：现金 rf 仍未入账

- 位置：`results/market_outperformance_20261127/benchmark.py:40-54,81-185`。
- 首月形成日至成交日、全现金期、退市后现金均只保留本金，不计日度 rf；函数也没有 rf 参数。
- 影响：与项目“total_net 含现金利息后再减 rf”的统一口径不完全一致。量级通常小，但正式报告必须明确披露；若后续补 rf，应同时补现金归因行。

### P2-2：缓存串行正确，并发与异常类型防腐仍可加固

- 位置：`results/market_outperformance_20261127/research_panel.py:46-58,61-108`。
- `_cache_valid()` 只验证版本、时钟、bytes、SHA256；哈希自洽的 0 字节/截断 pickle 会返回 `True`，但 `build()` 随后因 `EOFError`/`UnpicklingError` 自动重建，实际加载链闭合。
- `pickle.load` 仅捕获 `OSError/EOFError/UnpicklingError`；若损坏触发其他异常类型，仍可能中断。固定 `.tmp` 文件名无锁，`os.replace` 前无 fsync，并发写不是本轮保证范围。
- 结论：**串行重跑安全**；并发构建、异常 pickle 类型和断电 durability 属于 P2 加固项。

### P2-3：缺失语义有边界披露项

- 位置：`results/market_outperformance_20261127/benchmark.py:108-120,141-154`。
- `missing_policy="zero"` 当前与 `"bridge"` 同样转现金，名称容易被理解为“仅缺失收益填零但继续持股”。
- 部分 NaN 窗口按有效日复利、缺失日零收益处理，但不进入 `n_bridge`；逐股 `bridge` 仅布尔值，不区分旧仓桥接/新仓桥接。
- 正常退市“有效退市收益 + 后续全 NaN”路径正确；上述为披露与可观测性问题，不构成 P0/P1。

### P2-4：归因与注释仍有少量误导残留

- 列名已改为“正贡献股/负贡献股”，数值恒等成立；但 `attribution.py:4` 仍写“多侧/空侧”，`index_enhance.py:9` 仍写“增配端/低配端/行业配置”。
- `attribution.py:103-123` 的 `剔top10后gross年化` 实际使用含成本的 `active["total"]`，应改为“净贡献”或明确口径。
- `task2_quality.py:5-6` 仍描述 band/4 对照，`factor_screen.py:73` 仍打印“快速账本”；代码行为已正确，属于文档/日志 P2。

### P2-5：24 项测试尚未覆盖全部关键交互

- 已覆盖：成交时钟、漂移换手、首月成本、基础退市桥接、全零现金、缓存版本/hash、标签边界、基础现金期归因、`build_signals` smoke。
- 未固化：退市→现金→再入场、部分现金 + `bridge_new` + 清仓成本、`build()` 级 0 字节/截断/错 hash 重建、`factor_exact_top.main()`、`task2_quality.main()`、退市情形下的组合 vs 基准归因。
- 本轮已用独立探针全部验证通过；建议在正式重跑前或重跑同时补入回归套件。

### P2-6：旧产物仍陈旧

- `results/market_outperformance_20261127/` 下现有 CSV、`RESULTS.md`、`RESEARCH_LOG.md` 早于本轮代码，不能作为修复后证据。
- 旧 `panel_cache.pkl`（1.25GB）仍在目录中，但已无代码引用；版本化 `panel_cache_x0-next-close-v1.pkl` 当前尚未构建。首次正式运行会触发重活重建。

## 4. 独立反例与动态探针

### 反例 A：退市收益 → 现金 → 再入场

条件：1 月持有 A；A 在首个可获利日 `tot_ret=-50%`，随后 NaN；2 月目标全零；3 月入场 B，B 在首个可获利日 +10%；单边成本 1%。

实测：

| 月份 | gross | net | turnover | n_bridge |
|---|---:|---:|---:|---:|
| 1 月 | -50% | -50.5% | 50% | 0 |
| 2 月 | 0% | 0% | 0% | 1 |
| 3 月 | +10% | +8.9% | 50% | 0 |

- 3 月成本恰为 `-1%`，没有重复 deploy cash 或重复计本金。
- 累计财富 `0.539055 = 0.99 × 0.50 × 1 × 0.99 × 1.10`。
- 逐股归因月度合计与 net 最大差 `1.39e-17`。
- `missing_policy="raise"` 仍在 2 月旧仓全 NaN 窗显式报错，严格模式保留。

### 反例 B：部分现金 + `bridge_new` + 清仓

条件：1 月 A/B 各 50%；A 新仓窗全 NaN 转现金，B +20%；2 月全零清仓；3 月再入场 B +10%；成本 1%。

实测：

- 1 月：gross +10%、net +8.9%、`n_bridge=1`；现金与本股票市值共同进入下期状态。
- 2 月：毛收益 0；只清仓股票腿，trade=`66/121`，turnover=`33/121`，成本=`-66/12100`，net=`-0.5454545%`。
- 3 月：再入场 net +8.9%。
- 归因最大差 `3.56e-17`。该探针直接排除 `prev_cash` 重复计、`bridge_new` 现金重复计和现金期 trade 多算。

### 反例 C：退市/现金情形下的组合 vs 基准归因

条件：基准全程持有 B；组合 1 月 A、2 月现金、3 月 B；A 退市 -50%，B 在 3 月 +10%；成本 1%。

实测主动净收益：`[-49.5%, 0%, -1.1%]`；主动成本：`[0, 0, -1.0%]`；逐股差额归因与 `portfolio_net - benchmark_net` 最大差 `8.67e-18`。

### 反例 D：缓存损坏重建

使用合成面板替换所有 CRSP/重信号依赖，在临时目录实测：

| 场景 | `_cache_valid()` 前 | `build()` 结果 |
|---|---|---|
| 0 字节 + 自洽元数据 | `True` | 捕获 EOFError，重建成功 |
| 截断 pickle + 自洽元数据 | `True` | 捕获 UnpicklingError，重建成功 |
| 错 SHA256 | `False` | 加载前拒绝，重建成功 |
| 正式缓存完好 + 残留 `.tmp` | `True` | 正式缓存字节不变，正常加载 |

### 反例 E：正式入口合成 smoke

- `factor_exact_top.main()`：替换 `select_top/build_signals/ff_monthly` 后完成 3 次 CSV 写出调用，无 `fwd`/未定义变量。
- `task2_quality.main()`：合成面板完成两个无缓冲变体，函数签名已无 `weight_band`。

## 5. 测试评价

必做命令实测：

```text
py -3.14 -B -m unittest test_x0_execution -v
Ran 24 tests in 1.276s
OK

py -3.14 -B test_research_gates.py
G1-G8 全部 PASS

py -3.14 -B test_timing_ledger.py
PASS deferred target execution, natural-month carry and scaled hedge carry
```

附加验证：

- 14 个修改模块 import smoke：`IMPORT_OK 14`。
- X0 目录 29 个 Python 文件 AST 解析：`AST_OK 29`。
- `git diff --check`：通过。
- 独立探针：5 组全部通过，未加载 CRSP、未写项目产物。

评价：24/24 已具备核心执行地基的回归价值，但单看测试数量仍不足以覆盖现金状态与缓存损坏的全部交互。本轮独立探针补齐了当前放行证据；将这些探针固化进测试套件是 P2-5，而不是隐藏的 P0/P1。

## 6. 正式入口静态核验

| 入口 | 结论 |
|---|---|
| `run_paths.py:15` → `research_panel.build()` | 只读版本化 next-close 缓存；旧 `panel_cache.pkl` 无引用 |
| `path_c.py:103` | 使用 `panel.fwd` 的 next-close 新仓持有窗，注释与实现一致 |
| `factor_screen.py:80-90` | 全候选精确账本，无 `fast_net` |
| `factor_exact_top.py:36-74` | 无 `fwd`；合成 `main()` 通过 |
| `next_day.py:21,48-49` | 默认 lag1；lag0/lag2 为显式稳健性诊断 |
| `drift_check.py:42-43,70-72` | 买入持有连续 lag0 标签；月调 lag0 诊断/lag1 正式分列 |
| `task2_quality.py:67-88` | 无 band/缓冲调用；两个无缓冲对照可运行 |
| `attribution.py:90-123` | 正/负贡献股列名已改正，逐股差额归因硬对账 |
| `index_enhance.py:119-135` | 中文归因列名与精确主动净收益恒等 |

## 7. 正式基线重跑建议

**可串行重跑，P2披露后采纳。** 建议顺序：

1. 先在本报告或正式结果说明中披露 P2-1（现金 rf 未计）、P2-3（部分 NaN/zero 语义）与 P2-6（旧产物作废）。
2. 串行重建版本化缓存：`py -3.14 -B results/market_outperformance_20261127/research_panel.py --force`。此步会触发 CRSP 重活，本轮未执行。
3. 串行重跑 `benchmark.py` 与 `factor_screen.py`，重新生成精确账本和因子大筛统计。
4. 再跑 `factor_crossperiod.py` → `factor_exact_top.py` → `run_followups.py`，确保顶因子链消费新统计。
5. 串行重跑 `run_paths.py`、`index_enhance.py`、`task2_quality.py`、`attribution.py`、`profit_composite.py`、`task3_discriminate.py`、`next_day.py`、`drift_check.py` 中需要发布的入口。
6. 重跑后验收：产物 mtime 晚于代码；无旧 `panel_cache.pkl` 消费；归因 maxdiff `<1e-10`；退市/现金月份有 `n_bridge`；正/负贡献股列名正确；旧 CSV 不再被报告引用。
7. 若要达到“正式采纳”而不仅是“串行重跑”，建议优先补现金 rf，或将未计现金利息作为明确口径限制写入结果首页。
