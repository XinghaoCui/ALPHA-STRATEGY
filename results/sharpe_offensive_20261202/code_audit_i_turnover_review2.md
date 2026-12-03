# I-H10 基础换手率水平因子：独立放行复审（Review 2）

审查日期：2026-12-02  
范围：`results/sharpe_offensive_20261202/i_turnover_factor.py`、`test_i_turnover.py`、`PRE_REGISTRATION.md` §7、`trial_registry.csv` I-H10，以及 `benchmark.long_only_ledger/ff_monthly/cagr/sharpe_excess`、`index_enhance.within_group_z/tilt_weights`、`factors.prepare`、`factor_fundamentals_ext.load_industry_map`、`characteristics.fundamental_chars_ext`、`c1_capital_efficient.paired_block_bootstrap`。  
约束：只读复审；未运行 CRSP 全量加载或回测；未修改项目代码、测试、预注册、登记表或配置；唯一项目内写入文件为本报告。

## 1. 总裁决

**P0 = 0。可有条件放行全量，但仅限“内部描述性/机制筛查”；正式预注册采纳线不可放行。**

- 指定轻量验证通过：`py -3.14 -B -m unittest test_i_turnover -v` **12/12 OK**；`py -3.14 -B i_turnover_factor.py --dry-run` 通过。
- 上轮两项 P0 已真实闭合：
  1. 残差计算已统一为 numpy 位置语义，组外统一赋值；生产式 permno 标签下三组均有限，独立 OLS 重构差为 0。
  2. 指增基准已按同成本运行 next-close 账本；FF 市场与 CRSP 基准指标已拆分；λ=0 权重、账本和零主动指标恒等。
- turnover 的 κ、零成交、min_count、sum/mean 口径已在实现、预注册修订和 config 中统一。
- bootstrap 已同窗，ΔSharpe 用超额收益、ΔCAGR 用总收益；窗外极端值不影响全部输出。
- 容量代理已具备明确本金 K、21 日 ADV 和逐股目标权重订单量纲，并明确不是实际漂移订单或认证容量。

但仍有 4 项 P1，均不构成新的全样本 P0，却限制正式采纳：

1. 残差覆盖率只对“全样本月均值”设 50% 闸门，单月或单组仍可能静默退化为基准。
2. 36 个变体的多重检验、随机安慰剂显著性、逐年符号和换手族对照未完整实现。
3. 产物 schema 不足以独立复算基准主动指标、bootstrap、覆盖率和容量代理。
4. config/registry 仍缺数据哈希、universe/样本窗字段和逐变体 trial ID。

因此，若“跑全量”指正式预注册证据，当前仍不可；若指负责人接受下列限定的内部描述性实验，则有条件可跑。

> 建议定位：I-H10 descriptive broad-CRSP turnover experiment; stored CRSP turnover with κ adjustment; RESTATED CFO composite; residual coverage guard is average-only; 36-trial multiplicity is uncorrected; capacity is a target-weight/21d-ADV proxy, not certified capacity; not adoption evidence.

## 2. 必做验证与独立探针

| 验证 | 结果 |
|---|---|
| 指定 unittest | 12/12，通过 |
| 指定 dry-run | 通过 |
| 生产式 permno 残差 | 90 股 × 5 月 = 450/450 有限；三组 `0_0/1_1/2_2` 各 30；独立 OLS 残差最大绝对差 **0.0** |
| λ=0 恒等 | 非零且含 NaN 的 score 下，权重最大差 **1.11e-16**；0/10/30bp 账本最大差均 **4.44e-16** |
| 零主动指标 | `n=131`；CAGR 差、Sharpe 差、TE 均为 0；零方差主动 IR 为 NaN，符合定义 |
| 异常 turnover | `+inf/-inf/负值`均拒绝；0 置缺失；原 NaN 保留 |
| min_count 边界 | 20 日 14 有效→NaN、15 有效→0.15；60 日 39 有效→NaN、40 有效→0.40 |
| K 缩放 | K 从 $1M 到 $10M，逐股订单额、p90 和 max 参与率均 ×10；`>1%` 订单比例按阈值非线性变化，符合定义 |
| bootstrap 窗外极端值 | 主窗外改为 +100/−50 后，点估和 95% CI 全部输出最大差 **0.0**；`n=131` |
| bootstrap 定义一致性 | ΔCAGR 与 `metrics.cagr_diff_vs_bench` 差 **0.0**；ΔSharpe 与 `sharpe_diff_vs_bench` 差 **0.0** |
| CFO 锚定 | CFO 缺失+换手有效→NaN；CFO 有效+换手缺失→CFO-only；两者有效→`zcfo+0.25*z20` |
| 随机安慰剂 | 同行业×规模组内边际分布完全保留，仅组内置换 |
| 覆盖率闸门边界 | `[0,0,1,1]` 的均值 0.50 不触发硬报错，但包含 2 个零覆盖月；证明月级静默回退仍存在 |

## 3. 上轮问题闭合表

| 上轮编号 | 结论 | 证据与残留 |
|---|---|---|
| P0-1 残差全 NaN/组覆盖 | **已闭合** | `i_turnover_factor.py:95-133` 全程位置语义，`resid_full` 在组外统一写回；生产式 permno 探针 450/450 有限、三组各 30、OLS 差 0。月/组级覆盖守卫仍列 P1。 |
| P0-2 基准账本缺失 | **已闭合** | `281-300` 对每个成本档运行 `long_only_ledger(b, execution_lag=1)`；`157-178` 拆分 FF 市场与 CRSP 基准指标；λ=0 探针恒等。 |
| P1-1 预注册/CSV 不一致 | **实质闭合，文档清理留 P2** | `PRE_REGISTRATION.md:83-89` 已增加带日期修订；CSV 可解析。原 `75-77` 的 mean/idio_vol 文字仍在，易误读。 |
| P1-2 κ/零成交/异常值 | **已闭合** | `68-73` 拒绝 inf/负值、零成交置缺失；`361-365` 与预注册修订明确使用存储字段及 κ 差异。 |
| P1-3 min_count/sum-mean | **已闭合** | `43-65` 为 20/60 日 15/40 最小有效日；mean=sum/有效日数；`362-364` 明确 sum/mean 在缺失不同时排名可不同。 |
| P1-4 残差控制不足 | **部分闭合** | `88-133` 明确 total-vol21、1/99 winsorize、min_obs=15、满秩/条件数守卫；但无 size-only/low-vol/BAB 实证对照，且覆盖仅月均闸门。 |
| P1-5 CFO 缺失锚定 | **已闭合** | `267` 使用 `.where(zcfo.notna())`；独立探针确认 CFO 缺失即剔股、换手缺失则 CFO-only。 |
| P1-6 bootstrap/主指标混窗 | **主指标与 bootstrap 已闭合** | `181-203` 同窗且定义一致；`300-307` CVaR 限主窗。滚动 36 月仍覆盖全样本，且缺 start/n 字段，列 P2。 |
| P1-7 容量量纲 | **核心闭合** | `76-85,280-291,374-375` 使用 `K*|Δw|/ADV21`，明确非真实容量；缺中位数和 ADV 有限性守卫，列 P2。 |
| P1-8 稳健性/多重试验 | **部分闭合** | 已有随机同组安慰剂、滚动 36 月、CVaR、覆盖率、36 试验计数；无 DSR/BH/Bonferroni、单一随机种子无 p 值、无逐年符号汇总、无换手族相关。 |
| P1-9 config 不足 | **部分闭合** | `359-379` 已补参数、min_count、政策、试验数和代码哈希；仍缺数据/依赖哈希、universe、样本窗和逐变体登记。 |
| P1-10 测试覆盖 | **大部分闭合** | 12 项测试已覆盖生产标签、λ=0 账本、bootstrap 窗外点估、容量缩放、CSV；CFO、覆盖闸门、bench 指标、bootstrap CI、config/schema 尚未固化。 |
| P2-1 多文件原子性 | **未闭合** | `346-382` 仍为单文件 `.tmp + os.replace`，无运行锁/manifest。 |
| P2-2 内存峰值 | **未闭合** | `237-248` 仍二次全量加载并 pivot turnover；多个日/月面板与 z 帧长期共存。 |
| P2-3 beta/IR 守卫 | **基本闭合** | `169` 已检查市场方差；字段已拆为 `market_*` 与 `*_vs_bench`。bench 缺失时的共同窗守卫仍列 P2。 |
| P2-4 配置驱动 | **部分闭合** | config 从常量生成，但窗口、分组、回归参数仍未完全参数化。 |
| P2-5 bridge 名称 | **已闭合** | `307` 已改为 `n_stock_month_bridges`。 |

## 4. 专项核验

### 4.1 Turnover 定义

实现直接使用 CRSP 存储 `turnover` 字段，不按 `vol/(shrout*1000)` 重算，因此保留 2000–2003 NASDAQ 的 κ 调整。`clean_turnover` 在全量入口先拒绝 inf/负值，再将 0 置缺失；`turnover_panels` 对清洗后的数据做严格 ≤t 的 20/60 日累计与 20 日有效日均值。20/60 日最小有效日 15/40 与预注册修订、config 一致。未发现前视或 sum/mean 口径混用。

### 4.2 残差控制与静默基准化

`residual_score` 已修复上轮标签错位和组覆盖问题：控制变量、信号、返回和成交额均按位置切片，`resid_full` 在组循环外一次性赋值。total-vol21 已明确替代 idio_vol；组内对控制变量和信号做 1/99 winsorize，并要求 min_obs、满秩和有限条件数。

但全局 P0 闭合不等于局部不会静默基准化：

- `271-275` 只检查 `resid_month_cov.mean() < 0.50`；均值达标时，单月或单组低覆盖不会报错。
- `index_enhance.py:46-51` 会将 NaN score 填 0，使这些月份/股票精确保持基准权重。
- `turnover_coverage.csv` 只输出全样本均值，没有逐月、逐组覆盖率和最小覆盖率。

因此残差版在全量后必须额外检查逐月/逐组覆盖；不能仅凭全量入口不报错就认定残差信号全程有效。

### 4.3 基准、FF 市场与 bootstrap

基准与策略在每个成本档使用同一 `b`、同一 `d.ret`、同一 `execution_lag=1` 和同一成本参数。FF 市场指标与 CRSP 基准主动指标已分开命名；两者夏普差均使用同一实现月 rf。λ=0 探针在 0/10/30bp 下均只存在浮点舍入差。

`paired_bootstrap_total` 先取 `WIN_A:WIN_B` 共同非 NaN 样本，再对配对序列做 12 月圆块自助；ΔSharpe 用 `r-rf`，ΔCAGR 用总收益复利。独立探针确认其点估与 `metrics` 的基准差逐值一致，窗外极端值不影响点估或 CI。

### 4.4 容量代理

`capacity_proxy` 的口径为 `K*|w_t-w_{t-1}|/ADV21_i`，首月从 0 权重起算，量纲为美元订单/美元 ADV，参与率无量纲。K 缩放正确。代码和 config 已明确这是目标权重变化代理，不是按实际漂移库存生成的订单，也不是认证容量。

残留只是输出与守卫细节：缺中位数；ADV 仅把 0 换 NaN，未拒绝 inf/负值；缺失 ADV 在 `>1%` 比例中会被计为 False。上述问题影响代理诊断质量，不改变主收益账本。

### 4.5 统计、CFO、配置与产物

CFO 复合已正确要求 CFO 有效。随机安慰剂保持组内边际分布，但只有一个固定种子，未输出安慰剂分布或经验 p 值。滚动 36 月有原始序列，但无逐年符号汇总和显著性摘要。36 个变体仅披露数量，没有多重比较校正。

产物方面，`turnover_monthly.csv` 只写 COST 档策略序列，不写基准序列；没有权重、逐股订单或 ADV21。因此基准主动指标、bootstrap 和容量代理无法仅从落盘产物独立复算。`turnover_correlations.csv` 仅在找到引用序列时写出，schema 不稳定。

config 已有代码哈希、参数、政策和试验数，但缺 CRSP/FF/Compustat/行业映射数据哈希，也未记录 universe、min_price、top_univ、样本起止、rebal/permno 数量。registry 虽可解析，但 I-H10 只有一行汇总，没有 36 个变体的唯一 trial ID。

## 5. 残留 P0/P1/P2

### P0

**无。**

### P1

1. **残差月/组级静默基准化仍未关闭**：只设全样本平均覆盖率 50% 闸门；低覆盖月/组会经 `fillna(0)` 回到基准，且产物无逐月/逐组覆盖率。全量后必须检查并对受影响期间作废或显式披露。
2. **正式统计纪律未闭合**：无 DSR/BH/Bonferroni；随机安慰剂仅单种子、无显著性分布；无逐年符号汇总；无 size-only/low-vol/BAB 及既有换手族对照。36 个变体不能据此选赢家采纳。
3. **输出 schema 不足以独立复算**：缺基准逐月序列、逐月/逐组覆盖率、权重/订单/ADV；相关文件可选写出。当前 CSV 只能作为内部汇总，不能独立验收主动指标、bootstrap 或容量。
4. **config/registry 复算信息不完整**：缺数据与依赖哈希、universe/样本窗字段和逐变体 trial ID；不满足预注册 §3 的完整登记要求。

### P2

1. `metrics` 的共同窗 `dropna` 未包含 `bench`；探针中 `n=131` 但基准仅 130 个非 NaN。生产基准正常应有限，仍建议加硬断言。滚动 36 月也未先取策略/基准共同非 NaN 索引。
2. Amihud 的 `cnt` 只数有限 ret，不要求同时有限 dollarvol；dollarvol/ADV21 缺有限正数守卫，inf/负 ADV 会被接受并扭曲参与率。
3. `PRE_REGISTRATION.md:75-77` 仍保留 mean/idio_vol 旧文字，与 `83-89` 修订并列；建议在原处标注“已被下方修订取代”。
4. 容量代理缺中位数；CVaR 只输出 `cvar95_active_vs_bench`，没有策略自身 CVaR；滚动输出缺 `window_start/n` 与符号一致性摘要。
5. 内存峰值和多文件事务原子性未改善；全量仍应串行、单进程，失败后需检查新旧产物混合风险。
6. 12 项测试尚未固化 CFO 锚定、平均覆盖边界、bench 指标恒等、bootstrap CI 窗外不变、config/schema 和 ADV 异常；本次独立探针证据尚未进入回归套件。
7. `version="i-h10-v1"` 未随本轮重大修复升版；窗口/分组/回归参数仍未完全配置驱动。

## 6. 是否可跑全量

**可条件跑全量，定位仅为内部描述性/机制筛查；不可作为正式预注册采纳证据。**

放行条件：

1. 重活串行、单进程，避免与其它 CRSP/Compustat 重任务并发。
2. 接受并携带上述描述性限定；容量只能称 K/ADV21 目标权重代理，真实容量未完成。
3. 全量后首先检查残差逐月/逐组覆盖率；任何低覆盖期间必须标记、剔险或作废，不能用全窗均值掩盖。
4. 为独立验收补出基准逐月序列、逐月/逐组覆盖率；否则结果不得脱离本审查单独发布。
5. P1 多重检验、逐年/滚动符号、安慰剂显著性和真实容量完成前，不采纳、不宣称新 alpha。

若严格执行 `PRE_REGISTRATION.md` §6 的“P0/P1 未清不得跑重活”，则当前 P1 仍构成正式线阻断；本结论的“可跑”仅适用于负责人明确接受的描述性线。

## 7. 零修改核验

复审前后对 10 个对象文件做 SHA-256 核验：I-H10 代码、测试、预注册、登记表、`benchmark.py`、`index_enhance.py`、`factors.py`、`factor_fundamentals_ext.py`、`characteristics.py`、`c1_capital_efficient.py`，全部一致。未运行 CRSP，未修改项目代码或配置；唯一新增项目文件为本报告。
