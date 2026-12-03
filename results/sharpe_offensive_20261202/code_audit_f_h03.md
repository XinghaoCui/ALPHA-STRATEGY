# F-H03 small 多空拆分变体：独立代码审查

审查日期：2026-12-02  
范围：`results/sharpe_offensive_20261202/f_h03_small_split.py`、`test_f_h03.py`、`PRE_REGISTRATION.md` §2 F-H03、`memo_fiveleg.md` H03，以及 `exp_combo_methods.py`、`holdings_ledger.py`、`b4_quality_core.py`、`p03_capital_ledger.py`、`p01_baseline.py`。  
约束：只读审查；未运行 CRSP；除本报告外未修改项目文件。

## 1. 总裁决

**暂不放行全量运行。** 指定轻量验证通过：`unittest` 5/5、`--dry-run` 通过；独立合成探针也确认正常有限数据下 gamma=1 的 P&L/成本/换手恒等、gamma=0.5 的空侧缩放、恶化时 gamma<1、shift(2) 的未来扰动边界均正确。

但独立探针发现两个 P0 闸门缺口：

1. split→production 恒等检查会被 NaN、end_value 索引差异和 execution_clock 差异“放过”，不足以承担预注册要求的 P0 证明。
2. `causal_gamma` 在 recent 为 NaN/nonfinite 时不会回退到 1，会把 NaN 传入 dynamic book；单个缺失月即可产生连续 12 个 NaN gamma。

因此当前状态是“玩具恒等通过、生产正确性闸门未通过”。修复 P0 并补反例测试后可再跑全量；正式采纳还需补齐借券口径、短仓 mix、同窗断言和配对统计。

## 2. P0 清单

### P0-1 恒等闸门不充分，可对错误副本假通过

- 位置：`results/sharpe_offensive_20261202/f_h03_small_split.py:68-84`，重点 74-80。
- 问题：
  - 只显式比较 `target.index`，没有比较 `end_value.index`；
  - `(a-b).abs().max()` 会跳过 NaN，Python `max(worst, nan)` 也不会把 worst 变成 NaN；
  - 不检查 NaN 位置、有限性、空 Series 或 `execution_clock`。
- 实证：构造“target 中 a=NaN”“end_value 多一个 NaN 索引”“clock=close 而生产为 next_open”，`assert_book_identity` 均返回 `0.0` 并通过。
- 影响：该闸门不能证明多空 P&L、carry、cost、turnover 在缺失/索引/时钟异常下无遗漏，也不能证明 next-open 执行时钟未被改变。
- 修法：
  1. 同时断言 target/end_value 索引完全相等、NaN mask 相等、所有应有限值有限、clock 完全相同；
  2. 增加 production 与 replica 的 `leg_natural` 或 `combined_net` 对照，直接比较 net/cost/turnover，并核对 carry bridge；
  3. 增加上述三个反例必须失败的测试。

### P0-2 recent 缺失时 gamma 不回退，NaN 会传播

- 位置：`results/sharpe_offensive_20261202/f_h03_small_split.py:90-96`，重点 95；传播点 54-63。
- 问题：第 95 行只根据 baseline 是否有效回退，未检查 recent。rolling(12, min_periods=12) 在窗口内出现一个缺失就会让 recent 为 NaN，而 expanding baseline 仍可有效，于是 gamma 为 NaN。
- 实证：40 个月常数序列，仅把第 21 个月设为 NaN，`causal_gamma` 产生 12 个连续 NaN。
- 影响：dynamic book 的 target/end_value/gross/carry 被污染；后续 `dropna()` 可能悄悄改变窗口，P03 账本也可能直接失败。违反 memo“估计不可靠时 gamma=1”。
- 修法：
  - 用 `valid = np.isfinite(recent) & np.isfinite(baseline) & (baseline.abs() > eps)`，统一 `g.where(valid, 1.0)`；
  - 在 `combine_small_books` 中拒绝非有限 gamma，并断言 gamma 索引与 book 日期一致；
  - 补 missing、inf、near-zero baseline、warmup 测试。

## 3. P1 清单

### P1-1 借券成本口径与严格 PIT 声明不一致

- 位置：`f_h03_small_split.py:157-161`；`results/fiveleg_improvement_20261201/c1_leg_borrow.csv:3`；`c1_capital_efficient.py:374-400`。
- 问题：代码把 C1 主窗（131 个月）估计的 `borrow_fee_annual=0.027797...` 作为固定系数，按 `0.5 * fee / 12` 扣到所有历史月份。该系数不是逐月、过去时点估计；同时 standalone short book 的空侧名义约为 $1（`fiveleg_variant_utils.py:19-25`，C1 实测 mean_short_notional=0.992），0.5 系数相对该 book 明显偏小。
- 影响：gamma 的“扣借券净贡献”只是条件性估计，不能宣称所有输入严格 ≤t；成本调整强度也可能不足。
- 修法：用逐月实际 short notional × 过去可得借券率/12；或把 2.78% 明确冻结为情景假设，并在所有输出标注“非 PIT、全窗校准 ESTIMATE”，同时与 P03 的借券 mix 对账。

### P1-2 memo 的名义口径与代码不一致

- 位置：`memo_fiveleg.md:127-134` 写“多空各 $0.5”及 `0.5B_L + gamma*0.5B_S`；`f_h03_small_split.py:57-63` 实际是 `B_L + gamma*B_S`；`fiveleg_variant_utils.py:19-25` 明确每侧 $1。
- 影响：文档、借券 0.5 系数和资本口径容易混淆，可能误导后续复现。
- 修法：统一改成 `B_L + gamma*B_S`；若确实要每侧 $0.5，则必须同步缩放 book、P03 敞口和所有资本指标。

### P1-3 三变体没有强制同窗

- 位置：`f_h03_small_split.py:180-190`。
- 问题：每个变体分别 `leg_natural_frame(...).dropna()` 后再 rolling。一旦 dynamic 出现 NaN/缺月，三者的样本和重估日历可能不同，delta 不再配对。
- 影响：base/fixed05/dynamic 不能保证同窗同成本，尤其会放大 P0-2 的危害。
- 修法：先构造三套 l5，取共同日期交集，再在共同索引上 rolling；显式断言三变体索引、n_months、成本参数一致。

### P1-4 P03 使用静态默认 short_mix，没有重算压缩后的借券结构

- 位置：`f_h03_small_split.py:187-190`；`p03_capital_ledger.py:335-346`；默认 mix 在 `p03_capital_ledger.py:120-124`。
- 问题：`exposure_from_books` 未带逐月 `mix_large/mix_mid/mix_small`，`build_ledger` 回退到 0.4/0.3/0.3。C1 实测 small 腿约 68% 空头在小盘档，H03 gamma 也使用 C1 借券估计，但正式 P03 资本化仍用统一默认 mix。
- 影响：PB/regT 借券费与 H03 自身成本机制不一致；压缩 small 空头后，五腿总 short mix 本应变化，代码未重算。
- 修法：接入 C1 `measured_short_mix`，逐月附到 exposures；或明确输出“static uniform mix 情景”，并补 measured-mix 敏感性。

### P1-5 未来扰动测试弱，不能证明因果性

- 位置：`test_f_h03.py:35-41`；`f_h03_small_split.py:117-119`。
- 问题：测试只改最后 5 个值并比较前 n-5 个输出；即使完全去掉 shift，该断言也通过。dry-run 只改最后一个值并比较倒数第二个之前，同样无法区分 lag0/lag2。
- 实证：用 no-lag 实现复刻 shipped assertion，结果为 `True`。
- 影响：测试给虚假的防前视信心。
- 修法：改中间某月 s[k]，断言 gamma[0:k+2] 不变、gamma[k+2] 起变化；并补 exact-value 手算。

### P1-6 缺配对 CI、子期和安慰剂

- 位置：`PRE_REGISTRATION.md:44-51`；`f_h03_small_split.py` 无对应实现。
- 问题：未输出 base/fixed05/dynamic 的配对 12 月区块 bootstrap CI、早/晚段、逐年/滚动符号一致性，也未实现 memo 要求的随机打乱、size-only 对照。
- 影响：当前只能做描述性筛选，不能按预注册采纳。
- 修法：全量前先固定统计方案；全量后补 ≥2000 次配对区块 bootstrap、子期和安慰剂。

## 4. P2 清单

| 编号 | 位置 | 问题与影响 | 修法 |
|---|---|---|---|
| P2-1 | `f_h03_small_split.py:195-205` | base/fixed05 行也写入 dynamic 的 gamma_mean/min，打印亦如此，容易被误读为各变体自身 gamma | 按变体写 gamma 统计，或改名为 dynamic_gamma_* |
| P2-2 | `f_h03_small_split.py:220-237` | 输出守卫在重计算之后才检查；CSV/JSON 顺序写入，失败可能留半成品 | 入口先检查；临时文件写完后原子替换 |
| P2-3 | `f_h03_small_split.py:168-176` | fallback 用 `setattr` 接受未知键，未记录配置/数据哈希 | 白名单校验字段，记录 JSON、C1 CSV、代码哈希 |
| P2-4 | `f_h03_small_split.py:191-193` | market beta 用 ddof=0；分子分母同 ddof，比例本身无偏，但 NaN 未显式守卫 | 增加有限值/方差守卫并注明 ddof |
| P2-5 | `f_h03_small_split.py:130-145` | `build_legs` 已 prepare 一次，随后又 prepare 并全量 pivot adjopen，内存/重复计算较重 | 复用面板或分批 pivot；保持串行和 gc |

## 5. 专项审查

### 5.1 Identity / Month 字段 / 索引

正常有限路径下，拆分在线性代数上是正确的：

- long/short target 来自同一生产 target 的正负 clip，二者索引并集应等于生产 target；
- `Month.gross/internal_cost/internal_turnover/overnight_carry/target/end_value` 均按 gamma 线性缩放；
- gamma=1 时 long+short 应还原生产；
- combined_net 仍按 `(clock, permno)` 净额化订单，并承接 gamma 变化产生的换手和 carry 归一。

独立非零玩具探针结果：target/end_value 最大差 0；`leg_natural` 的 net/cost/turnover 最大差均为 0。gamma=0.5 时，long target 不变，short target/end_value/gross/internal_cost/internal_turnover/carry 均精确减半。

但当前实现是“对 standalone short book 做逐月资本缩放”，不是用 gamma 递归重跑 `target_book`。按 memo 的 `B_L + gamma*B_S` 读法可以成立；应在文档中明确这一解释。恒等闸门本身仍有 P0-1 缺口。

### 5.2 前视 / gamma 公式

- `short_net[t]` 是形成月 t 的自然月净贡献，在 t+1 形成日收盘完整实现；`shift(2)` 使 gamma[t] 只用到 t-2 及以前、最晚 t-1 收盘已完整的数值，因此运行时时钟是保守无前视的。
- 独立扰动探针：改 s[24] 后，gamma[0:26] 完全不变，首个变化在 gamma[26]，符合 shift(2)。
- 加号正确：baseline 为正时 recent 恶化会使 gamma<1；baseline 为负时 recent 更负也会使 gamma<1。clip 保证 gamma∈[0.5,1]。
- warmup 和 baseline≈0 回退为 1 合理；缺 recent 回退不合理，见 P0-2。
- 借券系数来自 C1 全窗估计，不是过去时点数据；因此只能称“条件性因果”，不能称“所有输入严格 PIT”，见 P1-1。

### 5.3 资本口径 / beta

- pure P&L 行标为 `pure_pnl_DIAGNOSTIC`，没有冒充总资本净收益；正式行使用 P03 `total_net - realized_month rf`，未重复减 rf。
- `exposure_from_books` 从缩放后的 target 重算 L/S/F；fixed05/dynamic 的长偏会进入自由现金、保证金和融资账本。
- 独立资本探针：base 为 L=1、S=1、F=0；fixed05 为 L=1、S=0.5、F=0，净敞口 0.5；PB 借款由 0.15 降至 0.075，符合公式。
- H03 没有为 small 长偏新增 beta 对冲；market beta 仅诊断。现有 core 腿自带期货对冲保持不变。
- 主要资本口径缺口是 static short_mix，不是把纯 P&L 当总资本，见 P1-4。

### 5.4 统计与实现

三变体静态上使用相同 COST、rolling iv 参数和 P03 主窗，但代码没有强制共同索引，见 P1-3。输出缺少配对 CI/子期/安慰剂，见 P1-6。NaN、空 book、gamma 日期缺失和输出原子性仍需加固。

## 6. 测试评价

已执行：

- `py -3.14 -B -m unittest test_f_h03 -v`：5/5，通过。
- `py -3.14 -B f_h03_small_split.py --dry-run`：通过。
- 独立合成探针：gamma=1 恒等、gamma=0.5 空侧缩放、恶化 gamma<1、shift(2) 精确扰动边界、NaN 反例、P03 长偏资本映射，均完成。

现有测试覆盖了基础玩具路径，但未覆盖非零 cost/carry/turnover 的恒等反例、NaN mask、end_value 索引、clock、dynamic gamma 日期对齐、共同窗口、P03 measured mix 和 long-bias 资本。尤其是未来扰动测试不能区分 lag0 与 lag2，不能作为防前视证据。

## 7. 是否可跑全量

**当前不可。** 先修复 P0-1/P0-2，并把对应反例加入测试；复跑 5/5 与 dry-run 后再审。P0 修复后，可把全量定位为“描述性、条件性借券情景”；若要满足预注册采纳标准，还必须处理 P1-1/P1-4，并补 P1-3/P1-5/P1-6。

## 8. 零修改核验

审查前后对 9 个对象文件做了 SHA-256 核验，生产/依赖文件均未改变：`exp_combo_methods.py`、`holdings_ledger.py`、`b4_quality_core.py`、`p03_capital_ledger.py`、`p01_baseline.py`，以及 F-H03 代码、测试、预注册和 memo。唯一新增文件为本报告。
