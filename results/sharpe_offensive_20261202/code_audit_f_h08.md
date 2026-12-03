# F-H08 CFO＋低换手多空腿替换 neissQ：独立代码审查

审查日期：2026-12-03  
范围：`results/sharpe_offensive_20261202/f_h08_cfo_turnover_leg.py`、`PRE_REGISTRATION.md` §8、`trial_registry.csv` F-H08，以及 `i_turnover_factor.py`、`exp_combo_methods.py`、`b4_quality_core.py`、`p03_capital_ledger.py`、`c1_capital_efficient.py`、`fiveleg_variant_utils.py`、`holdings_ledger.py`、`characteristics.py`、`data_loader.py`、`factor_fundamentals_ext.py`、`index_enhance.py`。  
约束：只读审查；未运行 CRSP 全量加载或回测；未修改生产代码、测试、预注册、登记表或配置；唯一项目内写入为本报告。

## 1. 总裁决

**P0 = 0；P1 = 4；P2 = 5。当前不可跑全量。**

主路径未发现信号前视、十分位权重、next-close 成交、季度 carry、一对一替换或正式资本口径的 P0 错误；指定 dry-run 也通过。但按 `PRE_REGISTRATION.md` §3/§6“P0/P1 未清不得跑重活”，仍有 4 项 P1 阻断正式全量：

1. 调仓日中性守卫不充分：后续调仓可被全部置零并通过断言。
2. 落盘 schema 不足以支持预注册要求的独立验收，尤其缺 standalone β、借券 mix、相关性及非主口径逐月序列。
3. config 只有目标脚本哈希，缺数据、依赖、输入产物、种子和 trial 登记哈希。
4. `trial_registry.csv` 第 3、10 行未正确 quoting，机器解析失败，既有测试因此 1 项报错。

修复上述 P1 后，可串行、单进程跑内部描述性全量；正式采纳仍需完成配对 CI、子期、随机安慰剂分布、多重检验和真实容量/借券数据。

## 2. 必做验证与独立探针

| 验证 | 结果 |
|---|---|
| `py -3.14 -B f_h08_cfo_turnover_leg.py --dry-run` | **PASS**；三本 book 中性最大差 `1.11e-16` |
| `py -3.14 -B test_timing_ledger.py` | **PASS**；next-close 首收益 t+2、旧仓 boundary carry、scaled hedge carry 均通过 |
| `py -3.14 -B test_i_turnover.py` | **11/12 通过，1 ERROR**；`test_registry_parse` 因登记表第 3 行字段数 11≠9 失败 |
| CFO 缺失锚定手算 | `zcfo=[1,NaN,0]`、`zto=[2,99,NaN]` → `[1.5,NaN,0]`，**PASS** |
| turnover 20 日累计/min15/无前视 | 手算首形成日 `[2.0,3.0,0.19]`；15 有效边界通过；扰动 t 后数据不改变 t 行，**PASS** |
| LS 中性手算 | 100 股 → 多 10、空 10，每侧权重 ±0.1，两侧各 $1，净额 `2.78e-17`，**PASS** |
| 随机同组安慰剂 | 捕获生产 `build_legs` 的真实随机复合；NaN 掩码不变，行业×规模组内排序边际完全一致，6 个组实际发生置换，**PASS** |
| measured mix 新腿空头手算 | 合成两腿净空头 S=0.65；large/mid/small=`0.307692/0.307692/0.384615`，与生产函数一致，**PASS** |
| 中性守卫反例 | 第二次调仓所有执行价缺失，生产 `target_book` 将多空目标置为 0，`assert_dollar_neutral` 仍返回 0，**漏洞复现** |

未运行 CRSP；所有数值探针均为内存合成数据或既有轻量测试。

## 3. P0/P1/P2 清单

### P0

**无。**

### P1

1. **中性守卫可放行全零腿**  
   位置：`f_h08_cfo_turnover_leg.py:101-117`；相关 `holdings_ledger.py:102-105`。  
   影响：`assert_dollar_neutral` 只遍历已有 book，不要求每个计划调仓日存在；首个 book 之外只检查净额，且 `abs(target.sum())` 与 `abs(long_sum+short_sum)` 数学上重复。后续调仓若因执行价缺失或空目标使多空两侧全为 0，仍会通过。独立反例已复现。  
   修法：强制每个计划调仓日存在有限、非空、两侧非零的目标；检查 `long_sum>0`、`short_sum<0`、`long_sum≈-short_sum`，并核对两侧名义与执行前权益/缩放因子；拒绝全零和单侧为空。

2. **全量输出不足以支持预注册独立验收**  
   位置：`f_h08_cfo_turnover_leg.py:217-250,265-286`。  
   影响：`h08_fiveleg.csv` 只落 PB×measured 的逐月总资本序列；uniform/regT、pure diagnostic 只有汇总行。`h08_leg_monthly.csv` 只有 standalone net，缺 β、成本、换手、借券 mix、与既有腿相关；config 也未保留 measured mix/fallback 诊断。因此无法仅凭产物完成 §8 的 standalone β/借券 mix/相关性验收，也无法对非主口径做配对 CI/子期。  
   修法：落盘全 level×caliber 的长表逐月序列；补 standalone 的 mkt/rf/β/cost/turnover、mix 与 fallback、腿间相关、W/exposure 或可独立复算的充分统计量。

3. **config/hash 不满足预注册登记要求**  
   位置：`f_h08_cfo_turnover_leg.py:273-283`。  
   影响：只记录目标脚本 SHA-256；缺 CRSP/FF/Compustat/行业映射数据哈希、依赖脚本哈希、IPCA holdings 输入哈希、预注册/登记表哈希、随机种子、trial_id、universe/样本窗和运行命令。无法复现或证明结果对应同一输入快照。  
   修法：增加完整 manifest，记录上述哈希、`random_seed=20261203`、参数、软件版本和唯一 trial ID；代码哈希应在开跑前固定。

4. **trial registry CSV 格式损坏**  
   位置：`results/sharpe_offensive_20261202/trial_registry.csv:3,10`。  
   影响：第 3 行 F-H03、第 10 行 I-H10 的 decision 文本含未加引号的逗号，实际字段数分别为 11、10，表头为 9；`pandas.read_csv` 失败，`test_i_turnover.py` 的 registry 测试报错。F-H08 行本身可读，但整表机器治理失效。  
   修法：给含逗号字段加双引号，或移除字段内逗号；增加 CSV 解析回归测试。

### P2

1. **随机安慰剂只有单种子、单条随机序列**：`f_h08_cfo_turnover_leg.py:80-97`。同组边际正确，但无安慰剂分布/经验 p 值，也无法执行一般纪律中的同换手/同集中度对照。建议预注册多次置换并落盘分布。
2. **多文件输出不是集合原子写**：`f_h08_cfo_turnover_leg.py:265-286`。每个文件单独 `.tmp + os.replace`，中途失败会留下新旧混合 vintage；也无进程锁。建议临时目录+manifest 统一发布或失败清理。
3. **turnover 全量加载内存偏高**：`f_h08_cfo_turnover_leg.py:53-55`。读取全 CRSP 全 permno 后再 reindex 到 active top3000，pivot 峰值不必要。建议 `load_crsp(permnos=active)` 下推并分块/缩小日期范围。
4. **窗口常量未真正参数化**：`f_h08_cfo_turnover_leg.py:40-41,58`。`TO_WINDOW/TO_MIN` 只进入 config，实际计算由 `i_turnover_factor.turnover_panels` 硬编码 20/15；未来改常量会造成 config 与结果不一致。建议把窗口/min_count 显式传入。
5. **缺 F-H08 专属回归与运行时 identity 闸门**：`f_h08_cfo_turnover_leg.py:120-155,186-191`。dry-run 未覆盖 CFO-only、随机边际、未来扰动、其他四腿 identity、共同窗、资本口径和全零目标反例；替换虽静态同对象引用，但无运行时恒等断言。建议新增 `test_f_h08.py` 固化本次探针。

## 4. 专项审查

### 4.1 信号与前视

**通过，附 RESTATED 条件。**

- turnover：`i_turnover_factor.py:43-65` 使用 `i-19:i+1`，严格 ≤t；`min_count=15`。`clean_turnover` 在 `68-73` 拒绝 inf/负值、把 0 置缺失。独立手算与未来扰动探针通过。
- CFO：`f_h08_cfo_turnover_leg.py:60-67` 使用生产 `fundamental_chars_ext(d)["cfo_at"]` 并 mask universe。`characteristics.py:113-162` 以年报 `oancf/at` 构造；`data_loader.py:224-243,272-293` 使用年报 +6 月、`avail<=t` 的月末 as-of merge。该口径只能称“固定滞后 PIT”，数据仍是 RESTATED，后续修订仍可能泄漏，预注册已正确降级。
- 行业：`factor_fundamentals_ext.py:61-87` 用 `secinfostartdt<=t` 的 as-of SIC，历史重分类不回填。
- 复合缺失：`composite_score` 在 CFO 缺失时返回 NaN；turnover 缺失时填 0，即 CFO-only。手算通过。
- 随机安慰剂：`f_h08_cfo_turnover_leg.py:80-97` 在 CFO 有效的行业×市值组内置换复合值，组内边际与 NaN 掩码精确保持；未发现前视。

### 4.2 LS 构造、next-close 与季度 carry

**主构造通过；守卫有 P1。**

- `fiveleg_variant_utils.py:19-50` 的生产 `decile_target` 要求至少 50 个有效信号，按 rank-first 分十组，多空各 10%，等权时每侧精确 $1。
- `exp_combo_methods.py:65-80` 将其接入 `target_book(..., execution_clock="next_close")`。`holdings_ledger.py:54-149` 的 deferred 账本首收益在 t+2，旧仓 t→执行日收益通过 boundary carry 归下一自然月；`test_timing_ledger.py` 已独立验证。
- 季度 book 是月度目标的季度子集，`target_book` 在非季度月继续 carry，未发现跳月或重复换仓错误。
- 但 `assert_dollar_neutral` 的覆盖范围与非零守卫不足，见 P1-1。

### 4.3 一对一替换与共同窗

**静态通过。**

- `f_h08_cfo_turnover_leg.py:166-191` 中 base/no_neiss/replace_q/replace_m/random_q 的其他四腿均来自同一组 `base_books` 对象引用；新变体仅移除并以新 book 替换 `neissQ`。
- `leg_names` 统一按 `b4.LEGS` 顺序提取，避免字典插入顺序改变列序；下游 `leg_natural_frame`、`combined_net`、`exposure_from_books` 未修改原 book。
- `204-215` 对所有变体逐月 dropna 索引求交，再 reindex 并拒绝 NaN，确实是共同日历窗；rolling iv 也在该共同窗上逐变体重算，历史只取 `<t` 行（`exp_combo_methods.py:303-332`）。
- 建议补运行时 identity 断言，但当前未发现“偷偷改其他四腿”。

### 4.4 资本口径

**通过。**

- `f_h08_cfo_turnover_leg.py:220-243` 中 pure P&L 明确标为 `pure_pnl_DIAGNOSTIC`，正式行只来自 P03 `total_capital`。
- measured mix 每次都用当前变体的完整 `hold` 和 `W` 调用 `c1.measured_short_mix`，新腿空头参与跨腿净额与市值档分类；`attach_measured_mix` 对净空头名义和 mix 求和做硬对账。合成手算确认新腿空头确实进入 mix。
- `p03.build_ledger` 在 `p03_capital_ledger.py:318-375` 将实现月 rf 入账一次，并由 `b4.capital_metrics` 统一减 rf 计算标准夏普；P03 本层不重复扣交易成本。
- 输出缺少 mix/fallback 诊断和 standalone β，是验收透明度问题，不是当前资本公式错误。

### 4.5 统计、OOS 与诚实性

- 脚本没有全窗选参：季度为主、月频为敏感性、随机同组为对照，参数 0.25 来自 I-H10 预注册移植。
- 2015–2025 已明确是开发历史/伪 OOS，config caveat 也保留该限定；当前代码没有把全窗最优称为独立 OOS。
- 但单种子安慰剂、缺安慰剂分布、缺 standalone β/相关、缺多重检验，意味着即使全量跑完也只能是候选，不能直接采纳。
- 若增益主要来自 β 或去风险，当前产物不足以自动判定；必须补 β 与风险渠道分解。

### 4.6 实现与工程

- dry-run 入口有效，且不会触碰 CRSP 或写产物。
- 全量重活串行、关键对象删除后 `gc.collect()`，符合项目资源纪律。
- 主要工程残留为全 CRSP turnover pivot 内存、逐文件原子性、无运行锁、config 字段不完整和专属测试缺失。

## 5. 测试评价

现有验证足以证明“核心公式与账本主路径没有 P0”，但不足以放行全量：

- dry-run 只证明 60 股合成样本能建 book 且中性，未证明生产标签、缺失执行价、替换 identity、共同窗和资本输出。
- `test_timing_ledger.py` 对 next-close/carry 的覆盖有效。
- `test_i_turnover.py` 的 11 个数值/行为测试通过；registry 测试因 CSV 格式失败，属于真实可复现的治理缺陷。
- 本次独立探针发现的 neutral-guard 反例尚未进入任何回归套件。

## 6. 是否可跑全量

**当前不可。** 按项目预注册纪律，先关闭 4 项 P1：

1. 修复并测试中性守卫，确保所有计划调仓日非空、两侧非零、两侧相等。
2. 补齐全量逐月输出与 standalone/mix/相关诊断，使 CI、子期和验收可独立复算。
3. 补全 config manifest 与随机种子、数据/依赖/输入哈希。
4. 修复 registry CSV 并恢复 `test_i_turnover.py` 12/12。

P1 关闭后，可串行单进程跑全量；结果仍只能标为“RESTATED、估计借券、2015–2025 开发历史条件下的描述性候选”。在配对 CI、子期、安慰剂分布、多重检验及 β/风险渠道完成前，不采纳、不宣称新 alpha。

## 7. 零修改核验

审查前后对 8 个生产/登记对象做 SHA-256，全部一致：

- `f_h08_cfo_turnover_leg.py`：`a0446fefde192865b2da3c7248f1283e9ab5d531f9e5ade4219e2f8d1e1f3a5f`
- `PRE_REGISTRATION.md`：`9fc6288737056a8f72d370ce581ce1a1bb2a76bb6a960716ff1494af6ce55ea4`
- `trial_registry.csv`：`9b9dc98e4733f5256496604d72bf19ef344bf2b07e7ef8afefcb11ebf79f1238`
- `i_turnover_factor.py`：`44d4f95a6dfa9fcbc3b8129e1c7a409d14c27e920630cc82c776ff6b881bf7ab`
- `exp_combo_methods.py`：`575926918662a0d2c20ef36ff3fb678eef3f4381970eddd199f4e1a8fcbe504e`
- `b4_quality_core.py`：`6e2adb93875fcc8bc2bfb018cc2751911a2919c1125e0507fe3b39a3e955c9e7`
- `p03_capital_ledger.py`：`c98865df04bf43ebb3c832d8811aa236c674f34d4224c929be4a016369df8adb`
- `c1_capital_efficient.py`：`f35d204a27c96468b336fd2c9e871b8356e08cf61f1ed04fe3e8a29926eeabb6`

未运行 CRSP；唯一新增项目文件为本报告。
