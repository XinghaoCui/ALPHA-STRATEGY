# I-H10 基础换手率水平因子：独立代码审查

审查日期：2026-12-02  
范围：`results/sharpe_offensive_20261202/i_turnover_factor.py`、`test_i_turnover.py`、`PRE_REGISTRATION.md` §7、`trial_registry.csv` I-H10，以及 `benchmark.long_only_ledger`、`index_enhance.within_group_z/tilt_weights`、`characteristics.fundamental_chars_ext`、`factor_fundamentals_ext.load_industry_map`、`c1.paired_block_bootstrap`。  
约束：只读审查；未运行 CRSP；除本报告外未修改项目文件。

## 1. 总裁决

**当前不可跑全量。**

指定轻量验证均通过：

- `py -3.14 -B -m unittest test_i_turnover -v`：6/6，OK。
- `py -3.14 -B i_turnover_factor.py --dry-run`：通过。
- 独立手算：20 日累计、60 日累计、20 日均值、低换手高打分、未来扰动、min_count 边界、tilt 方向均符合实现意图。

但存在两个确定性 P0：

1. **残差版在生产 permno 标签下全部为 NaN**；即使改用位置标签，逐组赋值还会互相覆盖，最终只剩最后一组。`tilt_weights` 会把 NaN 分数当作 0，于是残差版静默退化为基准。
2. **指增主基准账本缺失**。代码没有运行 `b` 的 next-close 账本，`metrics(..., bench_net=...)` 参数未使用；当前 `active_ir/TE/sharpe_diff` 实际相对 FF 市场，而不是预注册的 CRSP 指增基准，无法完成零主动对账和同窗主动验收。

此外，预注册与实现的均值/累计、idio_vol/total_vol 口径不一致，试验登记 CSV 无法解析，容量代理量纲不完整，bootstrap 与主指标不同窗。上述问题清理前，全量结果不能作为 I-H10 的正式证据。

## 2. P0 清单

### P0-1 残差回归索引错位并逐组覆盖，生产环境会静默退化为基准

- 位置：`i_turnover_factor.py:83-85`、`94-98`；静默回退点 `index_enhance.py:46-51`。
- 问题：
  - `X` 的索引被设为整数位置 `cidx`，但 `logme/logam/vol21` 是保留 permno 标签的 Series。Pandas 构造 `X` 时按标签对齐，生产 permno（如 10001…10040）全部对不上，控制变量全部变成 NaN。
  - 即使标签恰好是 0…N−1，循环中每组都新建 `full` 并执行 `out.loc[t, full.index] = full.values`，后一组会把前一组已写位置以 NaN 覆盖。
- 独立证据：
  - 生产样式列 `10001…10040`：残差矩阵有限值总数 **0**。
  - 位置列 `0…39`：每月 40 只中仅最后一组 **13/40** 有限。
- 影响：`zresid` 全 NaN 或严重缺组；`tilt_weights` 的 `score.fillna(0)` 将其变成基准权重。所谓“残差版/防低波 BAB”结论无效，且输出不会报错。
- 修法：
  1. 控制变量统一用 `.to_numpy()`，或把 `X.index` 设为 `mcc.index`，全程只用一种索引语义；
  2. 在组循环外维护一个 `full`，循环结束后一次性赋值；或每组只写 `out.loc[t, full.index[gi]] = resid`；
  3. 增加生产样式非位置标签测试，断言三组均有限、每组数量正确、手算 OLS 残差一致；
  4. 全量入口增加 `zresid.notna()` 覆盖率和组数硬断言，禁止静默回退。

### P0-2 缺少 CRSP 指增基准账本，主主动指标口径错误

- 位置：`i_turnover_factor.py:102-112`、`174-194`。
- 问题：
  - `metrics` 的 `bench_net` 参数从未使用；
  - `active = s - w["mkt"]`，因此 `active_ir`、`te` 是相对 FF 市场的主动 IR/TE，不是相对 `b` 的指增主动 IR/TE；
  - 全量只跑信号权重 `w`，没有跑 `b` 的 next-close 账本，也没有零主动恒等、同窗基准月收益或基准夏普差。
- 影响：无法回答“相对指增基准是否改善”，也无法排除收益完全来自市场 beta、基准漂移或成本口径差异。预注册 §0/§4 的指增主验收不成立。
- 修法：
  1. 在相同成本档运行 `long_only_ledger(b, ...)`，映射到相同实现月；
  2. 同时输出相对 FF 市场和相对 CRSP 基准的 CAGR 差、IR、TE、夏普差；
  3. 将现有字段改名为 `market_ir/market_te/sharpe_diff_vs_ff_mkt`，新增 `active_ir_vs_bench/te_vs_bench/sharpe_diff_vs_bench`；
  4. 增加 λ=0 时 `tilt_weights(b, 0, λ)=b`、账本逐月恒等和共同索引断言。

## 3. P1 清单

| 编号 | 文件:行号 | 问题与影响 | 修法 |
|---|---|---|---|
| P1-1 | `PRE_REGISTRATION.md:75-77`；`i_turnover_factor.py:66-95,158-165`；`trial_registry.csv:10` | 预注册写“20/60 日均值、idio_vol”，实现是“20 日累计主、60 日累计、20 日均值、total vol21”。试验登记第 10 行 `λ0.5,1.0` 未加引号，Pandas 读取直接报 `Expected 9 fields, saw 10`。主规格未冻结，登记不可机器读取。 | 以负责人本次指定为准，但须在预注册中增加带日期的修订记录；统一残差控制变量定义；给 CSV 字段加引号或改分隔符，并增加 CSV 解析测试。 |
| P1-2 | `i_turnover_factor.py:43-59,158-165,237`；`factors.py:71-77`；`Data/preview.csv:2-5`；`Data/CRSP_Daily_Manual_v2.pdf` p.7 | 代码直接加载 CRSP `turnover` 列，数值路径正确；但配置/预注册把公式写成通用 `vol/(shrout×1000)`。手册显示 2000–2003 年 NASDAQ 有 `κ=2.0/1.8/1.6` 去重调整，预览 200 行 `(vol/shrout)/turnover` 恒为 2000。实现又没有有限/非负校验，且零成交日被计为有效低换手；`prepare` 只要求 `abs(prc)>=5`，未排除负价中点/无成交名。合成反例中，一个 `inf` 使所在 14 股规模组 z 全为 0，一个负值会降低累计换手并提高分数。 | 文档改为 `turnover=vol/(κ·shrout·1000)`，说明代码使用存储字段；全量前断言 turnover 有限且非负，或显式丢弃异常日并报告数量；明确零成交/stale 政策，增加 `vol>0` 或 stale 阈值敏感性。 |
| P1-3 | `i_turnover_factor.py:54-59,238` | 20 日 `min_count=15`、60 日 `min_count=40` 未预注册/未披露；`mean20=sum/cnt` 按每股实际有效日归一。配置声称“固定窗 sum 与 mean 横截面 rank 相同”在缺失天数不同时不成立。手算反例：A 15 日×0.10→sum1.5/mean0.10，B 20 日×0.08→sum1.6/mean0.08；sum 与 mean 排名相反。 | 冻结并披露 min_count；明确 mean 是“有效日均值”还是“20 日固定分母均值”；输出有效日数分布；修正 config 文案并补排名翻转测试。 |
| P1-4 | `i_turnover_factor.py:76-95` | Amihud21/vol21 虽严格 ≤t，但无每股最小有效日、无秩/条件数检查、无 winsorize；`vol21` 是总波动而非预注册的 idio_vol，也没有市场 beta/BAB 对照。极端 Amihud/波动可主导 OLS，不能证明不是低波/BAB 换皮。 | 明确 total-vol 或实现市场残差 idio-vol；增加最小有效日、`rank(X)=4`/条件数守卫和控制变量 winsorize；补 size-only、low-vol/BAB、beta 对照。 |
| P1-5 | `i_turnover_factor.py:169-172` | CFO 复合使用 `zcfo.notna() | z20.notna()`，CFO 缺失但换手有效的股票仍以 `0+0.25*z20` 入池。手算 `zcfo=NaN,z20=1` 得复合分数 0.25，违背“CFO 为锚”。 | 至少要求 `zcfo.notna()`；明确换手缺失时是 CFO-only 还是剔股；输出 CFO/换手覆盖率和复合样本变化。 |
| P1-6 | `i_turnover_factor.py:188-194,203,209-224`；`c1_capital_efficient.py:348-349` | 主指标限定 2015–2025 的 131 月，但换手、ADV、bridge 和 bootstrap 使用全样本约 311 月；同一统计行混窗。bootstrap 的 `d_cagr` 是对“超额收益序列”复利，不等于 `CAGR(strategy)-CAGR(rf/mkt)`，与 `metrics["cagr_diff"]` 不同口径。 | 主表所有诊断统一限制到 `WIN_A:WIN_B`，或增加明确 `window/n` 字段；bootstrap 使用同窗策略/基准总收益并按同一 CAGR 定义计算，或改名为 `compounded_excess_diff`。 |
| P1-7 | `i_turnover_factor.py:179-193` | `part=(2*turnover/21)/port_dv` 缺少本金 K。`turnover` 是组合资本比例，`port_dv` 是美元成交额，二者相除量纲为 1/美元；只有隐含“$1 组合”时才数值上无量纲。乘 2 又变成买卖双边口径，且 `port_dv` 是形成日单日成交额，不是 21 日 ADV。当前不能称 ADV 参与率或真实容量。 | 指定资金规模 K，按名计算 `Q_i=K|Δw_i|`、`ADV21_i` 和 `Q_i/ADV21_i`，报中位/P90/最大；若保留组合代理，明确 K、双边/单边和 ADV 窗口，并改名为 proxy。 |
| P1-8 | `i_turnover_factor.py:199-224`；`PRE_REGISTRATION.md:44-51` | 缺少年/滚动 36 月符号一致性、CVaR、信号覆盖率、随机同换手安慰剂、最近邻换手因子相关，也没有 DSR/BH/Bonferroni。5 信号×2 λ×3 成本是 30 个变体，不能只报赢家。 | 全量前冻结统计方案；补多重比较校正、子期/滚动符号、覆盖率和安慰剂；若暂不做，明确结果仅为描述性，不得采纳。 |
| P1-9 | `i_turnover_factor.py:235-244` | config 未披露 min_count、universe、基准定义、残差控制、bootstrap 次数/块长/种子、参与率公式、CFO 缺失政策、数据/代码哈希和样本窗；可复算性不足。 | 扩展 config，至少写入上述字段及 CRSP/Compustat/行业映射来源和哈希。 |
| P1-10 | `test_i_turnover.py:24-77`；`i_turnover_factor.py:115-135` | 6 项测试未覆盖残差函数、账本集成、基准同窗、bootstrap、容量、异常值、输出守卫和 CSV 登记；dry-run 文案声称 mean 通过，但 `toy_turnover` 没有断言 mean。P0-1/P0-2 因此完全漏检。 | 增加生产标签残差手算、三组覆盖、NaN/inf/负值、<30 回退、λ0 恒等、基准同窗、bootstrap 窗口/定义、容量量纲和 registry 解析测试。 |

## 4. P2 清单

| 编号 | 文件:行号 | 问题与影响 | 修法 |
|---|---|---|---|
| P2-1 | `i_turnover_factor.py:225-244` | 单文件 `.tmp + os.replace` 是原子的，但多文件整体不是事务；固定 `.tmp` 名也无并发锁。`--force` 中途失败会留下新旧混合结果。 | 写临时子目录后逐文件替换并记录 manifest，或增加进程锁/运行 ID；失败时清理临时文件。 |
| P2-2 | `i_turnover_factor.py:145-175` | `prepare` 后再全量加载 turnover 并 pivot，内存峰值高；`to20/to60/mean20/s20/s60/smean/resid` 与多个 z 帧长期共存，未及时释放。 | 复用同一 CRSP 扫描或仅加载所需 permno；z 化后及时 `del` 原始帧并 `gc.collect()`；保持串行。 |
| P2-3 | `i_turnover_factor.py:106-112` | IR/TE 只在 std>0 时保护，beta 未检查市场方差为 0；字段名称为主动口径但实际是市场口径。 | 增加有限/方差守卫；按 P0-2 拆分市场与基准字段名。 |
| P2-4 | `i_turnover_factor.py:36-38,51-59,76-95` | `WINDOWS/LAMBDAS/COSTS` 与窗口/分组/回归参数没有完全驱动实现，改配置容易产生文档与代码漂移。 | 参数化窗口、min_count、分组数、回归窗和阈值，config 从实际参数生成。 |
| P2-5 | `i_turnover_factor.py:194` | `n_bridge` 是“股票-月 bridge 次数”之和，不是 bridge 月份数，名称易误读。 | 改名为 `n_stock_month_bridges`，另报 `n_bridge_months`。 |

## 5. 定义 / 前视 / 容量专项

### 5.1 换手率定义与单位

- 代码加载的是 CRSP 已调整的 `turnover` 列，**没有**用当日 `shrout` 重算全窗，因此股本每日变化是通过每日 turnover 正确处理的。
- 项目手册 p.7 的完整公式为 `vol/(κ·shrout×1000)`；2000–2003 年 NASDAQ 的 κ 并非常数 1。预览数据前 200 行 ratio=2000，正是 2000 年 NASDAQ κ=2.0 的结果。
- 因此：**存储字段的数值路径正确，配置/预注册的公式声明不完整**。若按字面公式重算，反而会引入早期 NASDAQ 与 NYSE/AMEX 的横截面偏差。
- 20 日累计主规格符合负责人本次指定；但预注册 §7 仍写均值，必须留下修订记录。
- sum 与 mean 只有在各股有效日数相同时才有相同横截面 rank；当前 mean 按实际有效日数归一，配置声明错误。

### 5.2 前视

- `turnover_panels` 窗口为 `[i-19, i]` / `[i-59, i]`，严格 ≤t；独立未来扰动探针通过。
- `residual_score` 的 ret/dollarvol 窗口也严格 ≤t；在可计算的位置标签探针中，扰动 t 之后数据，t 及以前输出不变。但输出本身受 P0-1 影响，不能作为残差有效性的证据。
- CFO 走 `fundamental_chars_ext → merge_comp_crsp`，年报 `datadate+6mo`、`avail<=t`、stale 置 NaN；没有发现新增前视。数据仍是 **RESTATED**，必须保留条件性结论标签。
- 行业映射按 `secinfostartdt<=t` as-of；市值用 `mvel1` 滞后市值；next-close 账本沿用 `long_only_ledger(execution_lag=1)`，执行时钟正确。
- 子期与相关使用已实现收益，不构成信号前视；问题是窗口标签和口径，不是未来泄漏。

### 5.3 容量

当前公式不是可直接解释的参与率：

- `book["turnover"]` 是单边组合换手比例；
- `2*turnover/21` 是双边日均交易比例；
- `port_dv` 是形成日单日加权美元成交额；
- 二者相除缺少本金 K，量纲为 1/美元，且不是 21 日 ADV。

所以当前只能作为未定义尺度 diagnostic，不能据此宣称真实容量或可投入规模。修复前不得把低 p90 参与率当作容量通过。

## 6. 测试评价

已执行：

1. `py -3.14 -B -m unittest test_i_turnover -v`：6/6，通过。
2. `py -3.14 -B i_turnover_factor.py --dry-run`：通过。
3. 独立手算/探针：
   - 20 日 sum=0.20，60 日 sum=0.60，20 日 mean=0.01；
   - 低换手 score `-log1p(0.20)=-0.1823` 高于高换手 `-log1p(1.00)=-0.6931`；
   - 20 日 14 个有效→NaN，15 个有效→0.15；60 日 39 个有效→NaN，40 个有效→0.40；
   - turnover 与残差控制窗口的未来扰动前缀不变；
   - <30 股时 z 全 NaN，tilt 恒等基准；正常样本高分股票权重更高、非负、权重和为 1；
   - sum/mean 缺失反例排名翻转；
   - 生产 permno 残差全 NaN、位置标签只剩最后一组；
   - inf 使所在规模组 z 归零、负异常值被奖励；
   - CFO 缺失锚定反例得到 0.25；
   - 容量公式因子 2 与本金缺失反例；
   - `trial_registry.csv` 解析失败。

现有测试覆盖基础玩具路径，但**不足以放行**：最关键的生产标签残差、基准账本和统计同窗均无测试。

## 7. 是否可跑全量

**不可。** 先修 P0-1、P0-2，并处理 P1-1/P1-2/P1-6/P1-7 后再审。最低新增闸门应包括：

- 生产样式 permno 残差三组有限值与手算 OLS 一致；
- λ=0 基准账本恒等、主动指标同窗；
- turnover 非负有限/零成交政策与覆盖率断言；
- 预注册修订、trial registry 可解析；
- 主表、bootstrap、容量和子期窗口/口径一致。

修复后全量可作为“宽 CRSP  universe、RESTATED CFO、容量代理未完成”条件下的描述性研究；正式采纳仍需多重比较、子期符号、CI 和真实容量证据。

## 8. 零修改核验

审查前后对目标代码、测试、预注册、登记表及主要依赖做了 SHA-256 核验，审查对象未被修改；唯一新增项目文件为本报告。未运行 CRSP 全量加载或回测。
