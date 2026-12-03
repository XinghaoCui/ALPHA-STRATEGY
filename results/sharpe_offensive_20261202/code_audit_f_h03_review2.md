# F-H03 修复独立复审（Review 2）

审查日期：2026-12-02  
范围：`results/sharpe_offensive_20261202/f_h03_small_split.py`、`test_f_h03.py`、`memo_fiveleg.md` H03、`PRE_REGISTRATION.md`，以及 `exp_combo_methods.py`、`holdings_ledger.py`、`b4_quality_core.py`、`c1_capital_efficient.py`、`p03_capital_ledger.py`、`p01_baseline.py`、`fiveleg_variant_utils.py`。  
约束：只读复审；未运行 CRSP；未修改项目代码或配置；唯一写入文件为本报告。

## 1. 总裁决

**P0 = 0。可有条件放行全量，但仅限“描述性、冻结全窗 C1 借券情景（NOT PIT）”。**

- 指定回归通过：`py -3.14 -B -m unittest test_f_h03 -v` **12/12 OK**；`py -3.14 -B f_h03_small_split.py --dry-run` 通过。
- 上轮两项 P0 已真实闭合：split→production 恒等闸门不再漏掉单边 NaN、end_value 索引或 clock 差异；recent 缺失/非有限时 gamma 精确回退 1。
- 每侧 $1、`B_L + γB_S`、借券扣除、共同窗、压缩后 measured mix、长偏资本映射均一致；未发现 `combined_net` 双重计借券或双重计 rf。
- 独立直接账本探针确认：时变 γ 下“拆分 Month 后线性缩放”与“直接用 `L + γS` 重跑 `target_book`”的 net/cost/turnover 最大差约 **9.54e-16**，Month 缩放正确。
- **不可宣称严格 PIT 或严格因果 gamma**：C1 借券率由全窗估计，虽已在 config 明确标为 `FROZEN FULL-WINDOW C1 SCENARIO, NOT PIT`，但它仍会改变早期 gamma；memo 与 CSV 尚未同等醒目地继承该限定。
- **不可单独发布 CSV 或据此采纳策略**：当前输出 schema 不足以独立复算借券、融资、保证金、mix、敞口与 beta 桥；配对 CI、子期和安慰剂也仍未实现。

因此：按“内部描述性/条件性情景”线可跑；按“严格 PIT、正式预注册采纳”线不可放行。

## 2. 必做验证与独立反例

| 验证 | 结果 |
|---|---|
| 指定 unittest | 12/12，通过 |
| 指定 dry-run | 通过；identity=0，half-short 与 gamma causal 探针通过 |
| NaN target 单边污染 | 拒绝：`NaN mask mismatch` |
| clock 篡改 | 拒绝：`execution clock mismatch` |
| end_value 索引差异 | 指定测试拒绝 |
| recent 缺失 | 40 月常数序列第 21 月 NaN 后，受影响 12 个 gamma 全部精确等于 1，全部 gamma 有限 |
| shift(2) 精确边界 | 扰动 s[k] 后，`gamma[:k+2]` 完全不变；首个变化在 `gamma[k+2]`，手算值 1.0→0.5 |
| gamma=1 自然月恒等 | 非零 gross/cost/turnover/carry 玩具，`check_natural=True` 最大差 0 |
| 时变 γ Month 缩放 | 直接 `target_book(L+γS)` vs 拆分后缩放，自然月恒等最大差 9.54e-16 |
| 缺 gamma 日期 | `combine_small_books` 拒绝 |
| 压缩后 measured mix | γ=1：S=2.0、mix_small=0.5；γ=0.5：S=1.5、mix_small=1/3；mix 与 exposure 净空头对账残差 0 |
| 长偏资本映射 | γ=1：L=1/S=1、borrowing=0.5；γ=0.5：L=1/S=0.5、borrowing=0.25；借券与融资成本同步减半 |
| 全窗借券未来信息探针 | 将年借券率从 2.7797% 改为 5%，2015 前已有 32 个 gamma 改变；证明不是严格 PIT |

## 3. 上轮问题闭合表

| 上轮编号 | 结论 | 证据与残留 |
|---|---|---|
| P0-1 恒等闸门不充分 | **已闭合** | `f_h03_small_split.py:80-123` 已检查 target/end_value 索引、NaN mask、有限值、clock、自然月 net/cost/turnover；全量调用 `check_natural=True`（196-197）。matched NaN 同时存在仍可通过，列 P2。 |
| P0-2 recent 缺失 gamma 传播 | **已闭合** | `126-136` 统一 `valid` 回退；`53-63` 拒绝缺日期/非有限 gamma。独立探针确认 12 个污染窗口精确为 1。 |
| P1-1 借券口径/PIT | **情景口径闭合；严格 PIT 未闭合** | `205-208`、`300-302` 明确全窗冻结情景且按 1.0×年费率/12；但该参数仍含未来信息，memo/CSV 标注不完整。 |
| P1-2 名义口径文档不一致 | **已闭合** | memo 127-134 已改为每侧 $1、`B_L+γB_S`；代码 8、69-75、207 一致。 |
| P1-3 三变体未强制同窗 | **已闭合** | `225-236` 先取共同非 NaN 索引，再 reindex 后强制无 NaN；rolling 与 COST 参数相同。 |
| P1-4 P03 静态 mix | **已闭合** | `244-246` 用压缩后的 `hold` 调用 `measured_short_mix`；`attach_measured_mix` 硬对账净空头。独立探针确认压缩后 mix 真变化。 |
| P1-5 未来扰动测试弱 | **已闭合** | `test_f_h03.py:95-103` 为精确 k+2 边界；独立探针复算一致。dry-run 的旧弱探针仍保留，列 P2。 |
| P1-6 配对 CI/子期/安慰剂 | **未闭合** | 当前脚本无 ≥2000 次配对区块 bootstrap、早/晚段、逐年/滚动符号或随机打乱/size-only 安慰剂。 |
| P2-1 base/fixed 误写 dynamic gamma | **已闭合** | `247-248` 按变体分别写 1/0.5/dynamic 统计。 |
| P2-2 输出守卫/原子性 | **部分闭合** | 入口预检已前移（167-169）；单文件 `.tmp + os.replace`（294-312）。但四文件不是事务原子，失败仍可能留下新旧混合集合。 |
| P2-3 配置白名单/输入哈希 | **部分闭合** | 已记录 common window、资本配置、C1 borrow 与代码哈希；仍用 `setattr` 接受未知键，且未哈希 CRSP、FF/rf、资本 JSON、memo/预注册。 |
| P2-4 beta 守卫 | **基本闭合** | `255` 已检查 mkt 有限与方差正；ddof=0 的比值无偏。建议明确 `total_return_beta_DIAGNOSTIC`，并保留“不另对冲”的限定。 |
| P2-5 重复 prepare/pivot | **未闭合** | `build_legs` 已准备一次，`182-190` 再次 prepare 并全量 pivot adjopen；内存与重复计算仍在。 |

## 4. 专项核验

### 4.1 Identity、自然月与 Month 缩放

正常有限路径下，恒等闸门覆盖了split 后所有 Month 分量，并通过 `leg_natural` 覆盖订单净额、carry 归一、成本与换手，足以证明 γ=1 的 small 腿复现生产。

时变 γ 不是简单“收益率乘系数”的黑箱：独立探针用同一执行价直接构造 `L_t + γ_t S_t` 并重跑 `target_book`，与 `combine_small_books` 的 target/end_value/gross/cost/turnover/carry 全部对齐到浮点误差。故未发现 Month 缩放 P0/P1。

唯一边界是：若 replica 与 production 在同一位置同时为 NaN，当前闸门会接受；生产 `target_book` 会过滤非有限 target，正常路径不应触发，但闸门文案“有限值全检查”略过强。

### 4.2 每侧 $1、借券、combined_net 与 beta

- `fiveleg_variant_utils.py:19-50` 明确多/空各 $1；memo 与代码已统一。
- gamma 信号使用 `short_nat - 1.0×borrow_annual/12`，是目标名义口径；P03 measured 账本使用压缩后的实际净空头 S，二者用途不同但已分开。
- `combined_net` 只扣交易成本，不扣借券；借券仅在 P03 `ledger_month` 扣一次。独立资本桥残差为 0，未发现双重成本。
- 空头压缩提高净敞口，P03 从缩放后 target 重算 L/S/F；long bias 会进入融资、保证金和借券。market beta 仅诊断，未新增对冲，config caveat 已说明。

### 4.3 共同窗与 measured mix

三变体在 rolling 前取共同日期交集，之后无 NaN；`COST=0.001`、`WARMUP/REEST/VOL_WIN=60/6/36` 同源。measured mix 使用压缩后的 `hold` 和同一 W，按 `(clock, permno)` 净空头名义重算，并与 exposure 的 S 硬对账。独立探针确认 γ 从 1 降至 0.5 后 S 与 mix_small 同步变化。

下游 `combined_net(...).dropna()` 未再显式断言三变体 index/n_months 完全相等；在当前同 W、同 book 日期构造下不会分叉，但建议补硬断言。

### 4.4 因果性与非 PIT 借券

`shift(2)` 本身严格：形成月 t 只用到 t-2 及以前的 short net，精确扰动边界通过。但借券率来自 C1 全窗，不是 t 时点可得参数；改变该参数会改变早期 gamma。因此只能称“**条件于冻结全窗借券参数的时序因果**”，不能称“所有输入严格 PIT”。

config 的 `borrow_assumption` 标注正确；memo H03 仍写“过去 12 月净贡献（扣借券与成本）”，CSV 也没有 scenario/NOT PIT 列，存在单独流转时被误读的风险。

### 4.5 输出 schema

当前落盘：

- `h03_variants.csv`：三变体 × pure diagnostic / PB/regT × uniform/measured 的汇总指标；无逐月成本分项、敞口、mix、weights。
- `h03_gamma.csv`：gamma 与 borrow-adjusted short_net；无借券率/情景列。
- `h03_fiveleg.csv`：仅 PB + measured 的 `total_net/rf/excess`；无 `ls_net`、borrow/financing/margin/futures 分项，也无 uniform/regT 逐月路径。
- `h03_config.json`：有 NOT PIT 借券声明、共同窗、资本参数和少量哈希。

因此现有 schema 可做描述性汇总，但不足以让独立验收者从产物重算“借券只扣一次、mix 随压缩变化、长偏资本与 beta 桥”。这是正式发布/采纳线的 P1，不是计算路径的 P0。

## 5. 残留 P0/P1/P2

### P0

**无。**

### P1

1. **严格 PIT/因果声明未闭合**：全窗 C1 借券率改变过去 gamma。仅接受条件性情景，不得宣传为实时成本或严格无前视。
2. **输出 schema 与情景标注不足**：CSV 不带 NOT PIT/借券假设，也缺成本、敞口、mix、权重等验收字段；CSV 不得脱离 config 单独发布。
3. **预注册统计未实现**：配对 12 月区块 bootstrap、子期、逐年/滚动一致性、随机打乱与 size-only 安慰剂缺失，禁止据此采纳。

### P2

1. `assert_book_identity` 接受双方同位置 NaN；建议生产路径直接断言全有限，或明确允许 matched NaN 的政策。
2. `combine_small_books` 只校验 book 日期覆盖的 gamma；gamma Series 中 book 外额外非有限值会被忽略。
3. 共同窗下游未再断言 `port.index`、`exp.index`、`led.index` 与 n_months 完全一致。
4. 资本配置仍用 `setattr` 接受未知键；输入哈希不完整。
5. 单文件原子写不等于四文件事务原子；固定 `.tmp` 名也不适合并发运行。
6. beta 字段建议改名为总收益 beta 诊断，并在 CSV 明示不另对冲；当前仅为 market beta。
7. 12 个测试未覆盖 `check_natural=True`、共同窗、measured mix 与精确 12 月 fallback 窗口；本次独立探针已补证据，但尚未固化回归。
8. 重复 prepare/pivot 的内存问题仍存在。

## 6. 是否可跑全量

**可有条件跑全量，定位必须写为：**

> F-H03 descriptive experiment under a frozen full-window C1 borrow scenario; borrow rate and gamma are NOT PIT; results are not real-time implementable performance.

放行条件：

1. 仅用于内部描述性/机制筛选，不作为严格 PIT 回测、实时成本或正式采纳证据。
2. 四个输出必须与 `h03_config.json` 捆绑；任何 CSV 单独摘录都必须同时携带 NOT PIT 借券情景说明。
3. 全量后需补独立结果验收；当前产物 schema 不足，应在验收时保留或另行导出逐月 P03 分项、exposure、measured mix 与 W。
4. P1 统计项完成前，不得升级为预注册采纳结论。

若严格执行 `PRE_REGISTRATION.md` 的“P0/P1 未清不得跑重活”，则当前 schema/统计 P1 仍构成阻断；本结论的“可跑”仅适用于负责人明确接受的描述性/条件性情景线。

## 7. 零修改核验

复审前后对 11 个对象文件做 SHA-256，全部一致：F-H03 代码、测试、memo、预注册、`exp_combo_methods.py`、`holdings_ledger.py`、`b4_quality_core.py`、`p03_capital_ledger.py`、`c1_capital_efficient.py`、`c1_leg_borrow.csv`、`p01_baseline.py`。未运行 CRSP，未修改项目代码或配置；唯一新增文件为本报告。
