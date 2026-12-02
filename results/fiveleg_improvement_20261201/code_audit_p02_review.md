# P0-2 独立代码审查判定（code_audit_p02_review.md）

审查者：独立审查子智能体（未参与编写）。日期：2026-12（HEAD 756324697ee952147c528784730c44dd74be1318，与审查包声称一致）。
对象：`results/fiveleg_improvement_20261201/p02_ipca_reconnect.py`（1095行）+ `test_p02.py`（21例）+ `code_audit_p02.md`。
方法：逐行核读 + 独立合成探针 + 实际运行复核。未改任何被审文件；未跑全量IPCA拟合/全量回测。
参照已核：`ipca_window_compare.py`（choose_k:159 / targets_for_model:203 / fixed_nested_once:270 / exact_book:333 / fully_realized_common:341）、`holdings_ledger.py`（target_book:54 / book_series:164 / combined_net:206）、`exp_combo_methods.py`（_natural_book_series:83 / IPCA接线:187-193 / rolling_alloc:303）、`walkforward_protocol.py`（refit_window:87 / return_realization_dates:44）、`p01_baseline.py`（align_realized:85 / sharpe_excess:121 / stats_block:165）、`ipca_portfolio.py`（tangency_ls:63 / fm_ols_b:93）、`ipca_full.py:216`、PRE_REGISTRATION.md §1/§3 P0-2/§6/§7/§9/§11。

## 总判定：**通过（PASS）——无 P0 / 无 P1；7 项 P2 记录在案，不阻止全量。**

允许按预注册§6流程跑全量（`py -3.14 -B results/fiveleg_improvement_20261201/p02_ipca_reconnect.py`，**串行**，禁与其他全量CRSP/IPCA/Compustat任务并行；输出守卫已就位，无需 --force）。

## 实际运行复核（审查者独立重跑，全部退出码0）

| 命令 | 结果 |
|---|---|
| `test_p02.py` | **Ran 21 tests … OK**（0.371s） |
| `p02_ipca_reconnect.py --self-test` | PASS（rf超额目标/已实现闸门/无收益目标/Woodbury/次日成交/实现月rf/末完整期） |
| `p02_ipca_reconnect.py --dry-run --outdir <临时探针目录>` | ALL PASS（Woodbury vs 直接求逆、次日成交手算、实现月rf、标准夏普手算、select_k） |
| `test_p01.py`（回归） | Ran 17 tests … OK |
| `test_timing_ledger.py`（回归） | PASS deferred target execution, natural-month carry and scaled hedge carry |
| `git status --short` / `git diff --stat` | 仅 untracked 研究目录；**零生产文件改动**，与审查包§2声称一致 |
| 发布版事实 | `ipca_full_meta_20100101.csv` Kstar_valsharpe=**9** ✓；`ipca_full_ols_holdings_20100101.csv` **191**形成月 2010-01-29→2025-11-28，(date,permno) 无重复 ✓；`ipca_full.py:216` `w=tangency_ls(z_t@b_ols, beta, cf, D_master[it])` → 发布版确为 OLS mu + IPCA cov ✓ |

dry-run 探针写入审查者临时目录（未触碰编码者 dryrun_p02/ 产物，未覆盖任何文件）。

## 逐项判定（审查重点1-8）

### 1. rf超额选K —— **正确，无P0/P1**
- `rf_excess_sharpe`（p02:119-122）= `align_realized`（p01:85-110，形成月label→实现月label+1，缺rf直接ValueError）+ `sharpe_excess`（p01:121-126，√12·mean(e)/std(e,ddof=1)）。口径与预注册§1逐字一致。
- `choose_k_rf_excess`（p02:148-197）与生产 `choose_k`（iwc:159-200）逐行对照：样本切分（refit_window:87-118，eligible=realized_at≤decision）、inner/val构造、`net=val_ret−2·COST·val_to`、弱识别排除、平手取小K（rtol=1e-12/atol=1e-14）**完全同规则**；唯一差异=评分目标（p02:175 vs iwc:174）。另**新增** `assert_realized` 硬闸门（p02:125-134，inner_train+validation双检，NaT/晚于决策均ValueError）——比原实现更严，非削弱。
- `fixed_nested_rf`（p02:203-255）：2010首个决策一次选K后冻结；`assert_realized(window.refit)`（:216）+ `refit_end<decision` 显式检查（:217-218）；audit落 `latest_realized_at`（:244）。部署月=formations≥decision（:232），**绝不参与选K**。
- 无测试期选参：K冻结于2010；(e)收缩权重0.5固定（p02:91）；(f)无参数；rolling iv为trailing OOS（见第4项）；6变体同窗比较本身是预注册§3 P0-2明文要求的对照，非事后调参。
- 每K失败→score=NaN+weak=True+error落表（p02:178-182）；全失败→显式ValueError（p02:141-142），禁静默 ✓。
- **独立探针**：审查者自写脚本重放合成桩并手算全部5个K的两口径分数，与表逐位一致（10位小数）：rf超额 K2=0.0 / K4=6.1715 / K6=**8.4971** / K8=73.79(weak排除) / K10=−3.0 → 新选**6**；旧mean/std K2=6.7082 / K4=**9.3915** / K6=8.0498 / K8=NaN(sd=0) / K10=9.0 → 旧选**4**。**"新6旧4"对照真实成立**，非空断言（test_p02.py:132-161）。

### 2. 目标PIT —— **正确，无P0/P1**
- `targets_for_model`（iwc:203-218）只读 t/permno/names 特征列，**不读 ret**；月守卫≥100股+特征全有限。本地 `_formation_groups`（p02:280-291）同守卫、同样不读 ret；`targets_diag/minvar/invvol`（p02:294-335）只用冻结参数（gamma/covf/d_master/b_ols）与形成月特征。
- 模型参数来源PIT：gamma/covf/d_master/b_ols 全部拟合于 refit 窗（realized_at≤decision，p02:228-231）；(e) `b_shrunk=0.5·b_ols+0.5·Γλ`（p02:357）中 Γλ 为训练窗低秩隐含b，无未来信息。
- 扰动测试真实有效：全部ret×100+5扰动→targets_for_model与三个本地构造器目标**逐位不变（atol=0,rtol=0）**（test_p02.py:197-219）；未来月特征×7+3扰动→过去月目标逐位不变、当月目标必变（:221-232，含反向断言 assertFalse，非空真）。

### 3. RESTATED风险 —— **已如实标注，无P0/P1；P2-5建议补证据等级上限句**
- 脚本docstring（p02:38-42）、config `ipca_panel.RESTATED`（p02:1017）、审查包§4 三处明确"Compustat RESTATED非严格as-reported PIT、与生产发布版同源同风险、不引入新前视、结论受RESTATED限制"，并引预注册§7（仅RESTATED不能单独放弃）/§11（禁冒充）。合规。
- 缺口（P2）：未显式写"证据等级上限"句（如"RESTATED口径下至多时序确认/预注册挑战者，并入旗舰前需as-reported复核"）。不影响正确性，建议落盘后在RESEARCH_LOG/验收包补一句。

### 4. 账本时点 —— **与生产逐函数一致，无P0/P1**
- `ipca_leg_book`（p02:384-389）= `target_book(d, …, execution_prices=d.close, execution_clock="next_close")`，与生产 `exp_combo_methods.py:193` 及 iwc.exact_book:333-338 **同一调用形态**：形成收盘信号→次一交易日收盘成交；缺失入场价→不分配（holdings_ledger:102-105）。
- 旧仓等待期收益：target_book 在边界日先换仓，旧仓 close(t)→close(t+1) 收益作为上月 carry（holdings_ledger:139-140）经 combined_net `realized_carry=carry/(1+net)` 归本月（:227-248）——与生产完全同路径，test_timing_ledger 回归PASS。
- `leg_natural`（p02:392-398）= 单腿 combined_net(details=True)，与生产 `_natural_book_series`（exp_combo:83-89）等价；自然月net=标签月+1日历月P&L，与rf实现月匹配（p01:85-110）自洽。
- 跨月carry归下月 ✓；组合级 `composite_series`（p02:407-418）用生产 rolling_alloc+combined_net，跨腿同session订单净额化继承生产。
- rolling iv 的 PIT：`hist=legs.iloc[:k]`（exp_combo:315）含第k-1行——在自然月carry约定下，标签k-1行=日历月k的P&L，恰在形成月k收盘（=日历月k月末）完整可知，代码注释（exp_combo:312-314）论证成立；与已采纳基线/p01同口径。test_rolling_alloc_past_only（test_p02:330-341）验证未来扰动不改过去权重。
- 手算验证：toy gross=Σw·(Π rows i0+2..i1+1 (1+ret)−1) 独立复利 vs book_series 逐位一致（atol 1e-12，self-test#6/dry-run）；**同日成交变异必抓**（self-test#6 / test_same_close_mutation_detected，真实反向断言）。

### 5. 6变体定义与归因隔离 —— **设计合理、解释假设已如实披露，无P0/P1**
- 变体表（p02:338-378 + config:1026-1035）与审查包§7一致：a=发布版历史目标(K9旧口径)；b=rf超额选K冻结(mu=OLS b, cov=IPCA)；c=剔IPCA四腿且rolling iv在4腿重估（p02:899, LEGS4:87）；d=**同refit窗**K9重拟合；e=0.5固定收缩mu；f_minvar/f_invvol长-only；aux_ipca_mu/aux_diag_cov辅助腿。
- **(d)解释假设接受**：预注册把"OLS预期+IPCA协方差"单列，但发布版/新固定本身即该构造（ipca_full.py:216已核）——审查包§7/§11如实披露歧义并取 d=K9同窗refit。此取法使 b vs d **干净隔离K值效应**（同窗、同构造、仅K不同），b vs a=口径+K+vintage总效应，d vs a=历史规则/vintage效应；aux_ipca_mu（mu通道）与aux_diag_cov（协方差因子结构通道）直接回答预注册"边际价值来自收益预测/协方差/低波分散/风格"之问。隔离逻辑成立，属预注册允许的研究对照，不阻止。
- **f_minvar裁剪代理如实标注**：p02:308-323 docstring"非精确约束QP（截断+重归一为代理）"、config:1032、审查包§7/§11三处一致。数学上 Σ⁻¹1 为无约束最小方差方向，clip≥0+renorm≠约束QP解——标注诚实。等权回退分支（:320）在Σ正定时不可达（1'Σ⁻¹1>0），无害。
- f变体长-only净多头与L/S腿混合：exposure_stats（p02:520-524）报net/gross敞口、审查包§7明示性质差异——如实。作为研究对照可接受；若未来采纳须另做约束QP复验（预注册§5已列高优先）。
- Woodbury vs 直接求逆独立手算（self-test#5 / test_woodbury / dry-run逐月）atol 1e-10 ✓；对角/逆波动构造器手算 ✓。

### 6. 窗口右删失 —— **处理正确、标注如实，无P0/P1；接受130 vs 131**
- 末形成月2025-11的延迟退出=2026年首个交易日，超出CRSP日历→realized_at=NaT（walkforward:44-56 shift(-1)机制）；`settled_only`（p02:401-404）剔除；组合级/腿级/P01窗全部经过该过滤（p02:415, 865, 983）。
- 审查者探针确认：toy账本在末目标月后存在旧仓漂移持有月（有限net但延迟退出不可观测），settled_only正确剔除——**不把部分期年化成整月** ✓。2025-11行net只覆盖入场12-01收盘→12-31收盘（缺末日边界），剔除正确。
- 口径：腿级190完整结算月（191发布形成月−1右删失；变体共同窗取交集，p02:869-875）；组合级 rolling iv warmup60 → 2015-01形成/2015-02实现起，至2025-10形成/2025-11实现 ≈**130月**。P0-1的131月窗含部分期2025-12实现月，本脚本更严——**接受130 vs 131**，config windows（p02:1036-1047）与审查包§11.3已如实标注两口径。

### 7. 跨面板一致性硬校验 —— **方向正确，存在覆盖盲区（P2-1），无P0/P1**
- p02:887-893：发布版IPCA book（build_leg_variants内部d2）natural net vs 本地d1重建 a_hist，max abs diff>1e-10 → **RuntimeError**（硬失败，非静默）✓。两通道均 prepare(top_univ=3000)+active过滤（p02:830-833 vs exp_combo:135-138），默认参数下日历/宇宙应逐位一致；发布版目标permno若不在d1宇宙→target_book直接ValueError（holdings_ledger:98-100），亦硬失败。
- **盲区（P2-1，探针已证）**：diff只在 `common_idx=intersection` 上计算（p02:889-890）。审查者合成探针：ref含3个月、local缺末月但重叠月逐位相等 → diff=0.0，校验**通过**，尽管索引集不同。即覆盖缺失可静默过关（收益值不一致仍会被抓）。建议补 `ref_nat.index.equals(local_nat.index)`（或对称差为空）断言。**不构成P1**：两通道同参数同函数构造，实际覆盖不一致的先验概率极低，且任何真实数值分歧仍硬失败；属校验器防御深度缺口，非收益计算错误。
- 措辞不一致（P2-4）：p02:886注释写"软校验"，代码与审查包§8均为硬校验——改注释即可。

### 8. 测试质量 —— **21例全部真实断言，关键路径覆盖充分，无P0/P1；P2-6列补充建议**
- 实跑21例OK（见上表）。逐例核读：无空真断言；含多个**反向/变异断言**（同日成交必抓:296-304、未来特征扰动当月必变:232、旧口径选不同K:158-161、rolling iv末行权重必变:341、严格四腿≠含IPCA:356）。
- rf超额选6 vs 旧选4对照stub：**审查者独立手算复核成立**（见第1项探针），确实证明目标口径改变而非沿用旧口径。
- 覆盖：公式手算(ddof=1/实现月/标签月错配必抓)、rf缺失报错、argmax/平手/弱识别、未结算val/inner闸门、全K失败报错、ret/未来特征扰动、小月跳过、Woodbury/对角/minvar/invvol手算、次日成交gross/net/turnover手算、实现月rf、末完整期、rolling iv过去-only、四腿剔除、换book生效。
- 缺口（P2-6，不阻止）：`paired_block_ci_excess`（确定性/ddof/超额口径）、`composite_series`端到端、`fixed_nested_rf`全路径（窗口守卫仅经assert_realized单测）、跨面板校验本身无单测。CI函数与生产paired_block_ci同构（后者已有iwc.self_test确定性检验），风险低。

## P2 清单（记录后可跑；建议全量落盘后/验收前处理）

| 编号 | 位置 | 问题 | 建议 |
|---|---|---|---|
| P2-1 | p02:889-890 | 跨面板校验只比交集，覆盖缺失可静默通过（探针已证diff=0） | 加索引集相等断言（对称差为空），与1e-10数值闸门并列 |
| P2-2 | p02:968, 501-517 | `style_betas` 用未过滤 `leg_nat`（含右删失部分期2025-11行）；主指标已settled-only而FF3 β归因含部分期月 | 归因回归前同样 settled_only，或在attribution/config注明含末部分期 |
| P2-3 | p02:1080 vs exp_combo:135 | `--univ` 自由但 build_leg_variants 硬编码3000；非默认univ时d1/d2宇宙混用（跨面板校验大概率拦截，但无显式守卫） | run_full开头断言 univ==3000（或把univ传入两通道） |
| P2-4 | p02:886 | 注释"软校验"与硬RuntimeError行为/审查包"硬校验"措辞不一致 | 改注释为"硬校验" |
| P2-5 | 审查包§4 / config:1017 | RESTATED已标注，但未显式写证据等级上限句 | 补"RESTATED口径证据等级至多时序确认/预注册挑战者，as-reported复核前不并入旗舰"（预注册§7等级表） |
| P2-6 | test_p02.py | CI超额函数/composite_series/fixed_nested_rf全路径/跨面板校验无单测 | 补4例合成测试（不阻止本次全量） |
| P2-7 | p02:294 | targets_diag 的 gamma 形参未使用（纯装饰性）；f_minvar等权回退不可达 | 可清理，可不处理 |

## 结论

8项审查重点全部核实：**rf超额选K口径正确且闸门比生产更严；目标构造不读未来收益（扰动逐位不变）；RESTATED如实标注；账本时点/等待期/carry与生产逐函数一致；6变体隔离设计合理、(d)解释假设与f代理均已披露；右删失剔除正确、130 vs 131接受；跨面板硬校验方向正确（留P2-1覆盖盲区）；21例测试真实有效、新6旧4对照经独立手算证实。** 未发现未来函数、标签穿越、错误成交时点、rf重复扣减、训练测试污染、部分期年化、维度错位等任何P0/P1。

**判定：通过，可跑全量。** 条件：串行运行（预注册§9）；输出守卫已验证（_guard_outputs:796-801，产物不存在，无需--force）；落盘后按§6派独立验收，并优先处理P2-1/P2-2（校验器与归因口径），其余P2随验收记录。

—— 独立审查子智能体（只读审查；本文件为唯一新增产物；探针临时输出位于审查者临时工作目录，未写入仓库）