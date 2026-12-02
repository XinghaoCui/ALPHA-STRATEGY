# B4 独立代码审查报告（code_audit_b4_review.md）

审查者：独立子智能体（未参与编写）　日期：2026-12-02　HEAD：7563246（git 核实生产文件零改动）
对象：`results/fiveleg_improvement_20261201/b4_quality_core.py`（1125行）+ `test_b4.py`（517行）+ `code_audit_b4.md`
方法：逐行核读生产参照 + 独立合成探针（纯Python参照实现，不复用b4内部）+ 内存变异测试。只读，未改任何仓库文件，未跑全量。

## 裁决摘要

**通过（PASS），可跑全量。P0=0，P1=0，P2=5（记录后可跑，预注册§6）。**

核心结论：b4 对生产口径的复刻是忠实的——base 重构链路（prepare/active列/zm·zi·zh52/iv3/_targets/_target_sleeve/hedge_series/scaled_core/leg_natural）与 `exp_combo_methods.build_leg_variants` 逐行同构；独立探针证实 `realized_vol_past`、`leverage_from_sigma`、`leg_natural` 与生产实现逐位差=0；555 次变体选择对独立纯Python参照零失配；PIT as-of 用真实决策日（非日历月末）无前视；43 测试全过、7/7 植入变异必抓、dry-run（UTF-8+原生GBK）ALL PASS。无未来函数、无标签穿越、无成交时点错误、无现金重复入账、无维度错位。

5 项 P2 均为稳健性/文档加固，不阻断回测；其中恒等闸门 skipna/索引缺口为理论弱点（确定性构造下实际 diff=0），建议全量前廉价加固。

## 验证执行记录（本次实测）

| 命令 | 结果 |
|---|---|
| `py -3.14 -B test_b4.py` | Ran 43 tests, OK（0.40s） |
| `py -3.14 -B b4_quality_core.py --dry-run --outdir <temp>` | ALL PASS（不触仓库产物） |
| 原生 GBK 控制台 dry-run | ALL PASS exit=0 |
| 独立探针 probe_b4_main.py | 全部 PASS（555变体/PIT/风险复刻/carry/CVaR手算） |
| 内存变异 probe_b4_mut.py | 7/7 CAUGHT，0 ESCAPED |
| `git status --porcelain` 生产文件 | 空（零改动）；HEAD=7563246 |
| p03_config_regt.json / p03_config_pb.json | 存在 |
| 顶层 b4_variants/core_monthly/fiveleg/config | 不存在（全量将新建，不覆盖） |

探针脚本置于 `C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\b4_review\`（临时目录，非仓库）。

## 逐项审查（9 焦点）

### 1. base 恒等硬闸门 —— PASS（P2 加固建议）
- 重构链路 `b4_quality_core.py:834-903` 与生产 `exp_combo_methods.py:135-245` 逐行同构：
  - prepare(None,None,top_univ=3000)+active列限制（b4:835-838 ≡ ecm:135-138）；
  - zm/zi/zh52（b4:847-851 ≡ ecm:146-149），composite=zm.mul(w_m)+zi.fillna(0).mul(w_i)+zh52.fillna(0).mul(w_h)（b4:861-863 ≡ ecm:229-231，zm 不 fillna 保留缺失动量剔除）；
  - iv3_weights(component_returns,36,0.60).reindex(me)（b4:860 ≡ ecm:227-228）；
  - _targets/_target_sleeve(next_close)/leg_natural(cost=0)（b4:856-858,881-883 ≡ ecm:201-204,232-234）；
  - hedge_series(gross,d,36)+daily_returns_from_targets(lag=1)+realized_vol+leverage+scaled_core（b4:884-896 ≡ ecm:239-245）。
- 探针证实：`realized_vol_past` vs `momentum_targetvol.realized_vol`（110-120，min_obs=60/tail(window).std()*√252）maxdiff=0；`leverage_from_sigma` vs 生产 `(0.12/σ).clip(1.5).where(notna,1)` maxdiff=0；`leg_natural` vs `ecm._natural_book_series`（83-89）maxdiff=0。
- 闸门：diff_vol≥1e-12 raise（b4:891-892）；diff_core≥1e-10 raise（b4:900-901）；core_index_equal（b4:971-975）；base五腿 vs p01 Sharpe<1e-8 软校验（b4:1071-1079）。
- **P2-1（闸门稳健性）**：`diff_core=float((base_core_nat - prod_core_nat.reindex(base_core_nat.index)).abs().max())`（b4:898）用 `.max()` 默认 skipna=True 且 reindex 到 base 索引。探针证实：①base 索引为 prod 真子集（丢月）→ diff=0 静默通过；②部分月 NaN 失配 → 被 skipna 跳过 → diff=0 通过；仅全 NaN 或共同有限月 ≥1e-10 漂移才 raise。diff_vol（b4:889）同语义。
  - 影响评级 P2（非 P1）：重构与生产为同一确定性构造，实际索引/值逐位相同（探针 diff=0），丢月/NaN 在真实运行不可能发生；且 core_index_equal + 五腿软校验下游兜底。建议全量前廉价加固：断言 `base_core_nat.index.equals(prod_core_nat.index)` + `.abs().max(skipna=False)`，使闸门名实相符。

### 2. 质量信号 PIT —— PASS
- gp=(sale−cogs)/at 来自 `characteristics.fundamental_chars`（90，at>0掩码）；cfo_at=oancf/at、accr_bs（Sloan/Richardson，at_lag>0）来自 `fundamental_chars_ext`（142,154）。b4:869-878 调用并 `.where(d.univ)`。
- 全部走生产 `merge_comp_crsp`（data_loader:272-293）：`crsp_monthend_me(decisions=d.rebal)`（261-269）用**真实决策日**（最后交易日），merge_asof backward avail<=t；`add_avail`（224-243）年报 datadate+6mo（COMP_AVAIL_LAG_MONTHS=6）；stale age>549（COMP_MAX_AGE_DAYS）置 NaN。`_to_rebal_frame`（characteristics:69-71）reindex 到 d.rebal 精确对齐。
- 探针证实：形成日 2015-05-29（周五）、avail 2015-05-30（周六）→ 决策日不可见（NaN），06-30 可见；stale age=549 保留 / 550 NaN。**日历月末≠交易日的边界无前视**（关键：as-of 用决策日而非日历月末，避免 05-30/31 公告泄露到 05-29 形成）。
- 质量分位=当月 universe 内截面 rank(pct=True)（b4:151-165），Q=mean(q_cfo,q_gp,1−q_accr) skipna=False 要求三项齐全。未来扰动不变过去目标（test_b4:230-240 + dry-run + 探针）。
- RESTATED 非 as-reported 如实标注（b4:35-36,586-587,619-620；characteristics:18-20 docstring 同源）。未冒充 as-reported（预注册§11 合规）。

### 3. 变体逻辑 —— PASS（P2 tie-break）
- 名数 n_long/n_short 取自生产 decile 目标正/负名数（b4:283），base 直接复用生产目标（b4:277-282，恒等）。每侧名义$1等权（b4:260-261）。
- (a) short_filter（b4:221-225）：坏空头=q_accr≥1−θ 或 q_cfo≤θ，从 asc 最差端跳过坏质量顺延补足 n_short，多头=base。缺失=保留（_mask NaN→False）。
- (b) long_boost（b4:226-230）：坏多头=q_cfo≤θ 或 q_gp≤θ，从 desc 最优端跳过顺延，空头=base。
- (c) cfo_double_sort（b4:231-243）：动量扩展池 desc/asc[:2n] 内按 cfo 分位重排（多降序/空升序），缺失 cfo flag=1 排最后、同分位按 composite 原序（pos_d/pos_a）确定性顺延。依赖式双重排序，名数不变。
- (d) asymmetric（b4:244-256）：多池 Q≥0.70 & h52raw≥0.80；空池 Q≤0.30 & h52raw≤0.50。存活不足→持有全部存活（名义仍$1，集中度上升）；零存活→回退 base 端 + fallback 计数。h52raw=all_chars_alpha3 原始比率 adjclose/252日adjhigh最大（characteristics_alpha3:226-231，EXPECT_SIGN+1），阈值作用于原始比率，含形成日收盘≤t。
- **独立探针**：300 新合成面板（N=12/20/55/60/100，含 NaN 质量/universe掩码/并列）×5变体=555 次，对纯Python参照实现（average-rank分位、独立排序/掩码/回退）**零失配**。手算玩具名单/权重（toy_hand_targets:407-426）独立复核正确：base多{a,b}空{g,h}；short_filter空{g,e}；long_boost多{a,c}；double_sort多{a,c}空{f,h}；asymmetric多{a}(w=1.0)空{h,f}。core gross t1 手算 .07/.04/.075/.07/.075 逐位验证。
- 缺失三政策（过滤保留/二维排最后/不对称不满足掩码）探针+测试覆盖。零存活回退（test_b4:143-152）验证。
- **P2-2（tie-break）**：b4 用 `rank(method="first",ascending=False/True)` 排序（b4:203-204），生产 decile_target 用 `qcut(rank(method="first",ascending=True),10)`（fiveleg_variant_utils:39）。并列值时 desc-first 取先出现者、qcut group9 取后出现者 → 边界并列处成员可差。探针 N=60 整数化 composite：多头对称差=10名（空头差=0）。
  - 影响评级 P2：**全量 base 复用生产目标不受影响**；仅变体扩展池边界/不对称回退 base 端的成员在重并列时与生产 qcut 差数名。composite 为连续 z 加权和，精确并列罕见；非前视/口径错误，属研究细节。建议：若需池成员与生产十分位严格一致，可改用生产 qcut 分组定池；否则文档标注即可。
- **P2-3（文档nit）**：toy_hand_targets docstring（b4:411-412）坏空头集合列 {f,h,b}，实际 d 的 q_accr=.75≥.70 亦为坏，应含 d。但 asc=h,g,f,e,d… 前两个非坏为 g,e，d 不影响选中名单，手算目标正确。仅 docstring 枚举不全。

### 4. 总风险可比 —— PASS
- 每侧$1名义（b4:260-261，test_b4:154-157,335-342 含少名数）；iv3 信号权重用基准成分收益算一次全变体共享（b4:854-863）；同生产 target-vol（σ̂=过去126日已实现波动仅≤t，lev=min(0.12/σ̂,1.5)，热身NaN→1）+ rolling36 past-only β 对冲（hedge_series:103-110，cov/var.shift(1)）+ 同 _delayed_market（ecm:92-105）。
- 逐变体自估 sigma_v/beta_v/lev_v（b4:931-936）用同公式 → 各变体缩放到同 12% 目标波动，ex-ante 风险可比由构造保证。诊断 mean_sigma_hat/mean_leverage/mean_beta/名数/fallback（b4:946-953）+ core 年化波动比 vs base，信息带[0.80,1.25]超出标记不否决（b4:976-983）。
- freeze_base_W 诊断（b4:1009）冻结基准 iv 权重路径，隔离选股效应 vs 配比反馈；test_b4:506-514 验证不同 W 路径必不同。
- 探针：realized_vol past-only（追加未来极端日不改过去σ̂）、lev cap/NaN、scaled_core 杠杆+期货手算 gross=.0192/carry=.00024/期货−0.48 逐位一致。隔离选股效应设计成立。

### 5. 成交时点 —— PASS
- core 用 `ecm._target_sleeve(d,targets,me,d.close,"next_close")`（b4:857,882,928）→ `target_book(execution_prices=close,execution_clock="next_close")`（holdings_ledger:54-149）：形成日收盘信号→次一交易日收盘成交（i+1），首收益 i+2，旧仓等待期继续 earning，跨月 carry 归下月。
- 质量信号形成日可知：composite（zm 12-1=cv[i-21]/cv[i-252]，factors:116-127；zi intra=(i-126,i-21]，portfolio_multifactor_strategy:77-99；zh52 含形成日收盘）+ 质量 avail<=t as-of + h52raw≤t，全部≤形成日收盘。
- 探针/测试：首收益形成日+2（test_b4:346-361）；**故意把收益放形成日+1（同日成交口径）→ next_close 账本赚不到（变异必抓，test_b4:363-378 + M6 内存变异 CAUGHT）**。

### 6. 五腿接入 —— PASS
- 增强 core 替换原 core，其余四腿取生产 book（b4:828,1003）；l5=leg_natural_frame.loc[2010:].dropna()（b4:1004）→ rolling_alloc("iv",warmup60/reest6/vol_win36)（b4:1005 ≡ ecm:303-332，t月权重只用<t腿收益）→ combined_net（b4:1010）→ p01 实现月 rf 超额 → p03 资本账本 regT/PB（b4:1030-1048）。
- rf 超额 ddof=1 实现月：align_realized（p01:85-110，real=label+1，缺rf raise）+ sharpe_excess（p01:121-126，√12·mean(e)/std(e,ddof=1)）+ stats_block（p01:165-194）。探针：rf 实现月=.002/.003/.004、ddof=1手算一致且≠ddof=0、≠旧mean/std口径。
- p03 exposure_from_books（242-281，(clock,name)净额化+index_future单列F）+ build_ledger（287-338，realized_month/excess_total/margin_violation列齐全，硬对账残差<1e-10 raise）+ ledger_month（151-214，rf各现金池入账一次不重复）。test_b4:464-504 敞口L/S/F手算+总资本恒等式+rf实现月验证。ESTIMATE 费率 _estimate_flags 标注（b4:1092）。
- base 五腿 vs p01 baseline_stats.csv 软校验（b4:1071-1079）；p01 run_full 路径（legs_all[LEGS].loc[2010:].dropna→rolling_alloc iv→combined_net）与 b4 base 同构。

### 7. 崩溃/CVaR —— PASS
- 反弹窗（实现月）2009-03..12 / 2020-04..12（b4:140-141）；crash_window_stats（b4:360-375）用 window_mask（Period比较，b4:338-346）取最差月/CVaR95/均值/月数；不覆盖→NaN如实标注。core 全窗+主窗两行（b4:943-955）。
- cvar（p01:142-147）=≤q分位尾部均值。探针：20值worst=-0.20，5%阈值=-0.0195尾部1月→cvar=-0.20手算一致；2020窗合成 worst=-0.15/n=9（实现04..12）；2009玩具 worst=-0.08/n=5/cvar95=-0.08；窗前月2009-02不入窗（test_b4:440-445）。
- CVaR99 在10月窗尾部仅1月统计噪声大，audit §11 如实报n。core 2009覆盖取决于CRSP起点，不覆盖→NaN（dryrun_b4/b4_variants.csv base worst_2009空值证实）。
- **P2-4（冗余标注）**：core_mainwin 行附 crash  stats 来自 mon_full（全窗，b4:955），rebound_2009 在主窗2015+外却仍附全窗2009值。信息项冗余/轻微标签不一致，非计算错误（core_full 行同值）。建议 mainwin 行仅附主窗内崩溃窗（2020）或注明全窗来源。

### 8. 测试质量 —— PASS
- 43 例实测全过（0.40s），覆盖：手算5变体名单/权重、base vs 生产decile(60股)、σ̂封闭形式/min_obs/past-only、lev公式/cap/NaN、scaled_core手算、combined_net五腿手算、CVaR/标准夏普ddof1手算且≠旧口径、PIT未来扰动不变过去、merge_comp_crsp avail边界/stale/+6mo（生产本体合成link）、next_close首收益t+2+同日变异必抓、崩溃窗手算/无覆盖NaN、p03敞口LSF/恒等式/rf实现月、freeze vs 重估必不同、缺失三政策、未知变体/缺质量/名数不足报错、Q三项齐全、universe掩码、December纳秒末边界。
- **非空真证实**：7/7 内存变异必抓（M1 short_filter no-op、M2 Q skipna插补、M3 realized_vol未来泄露、M4 window_mask时间戳边界、M5 rf标签月匹配、M6 同日成交、M7 lev热身NaN→0），0 逃逸。
- 覆盖缺口（P2，不阻断）：未测 build_variant_targets 全量逐月包装（base复用/n从prod/空目标处理）；未测 long_boost 缺失保留与 double_sort 空头侧缺失排最后（仅测 short_filter 缺失/多头侧缺失）；未测 asymmetric 缺失Q→掩码False；realized_vol 复刻 vs 生产交叉校验仅全量模式（dry-run 不触生产）。建议补少量边界例，但现有手算+变异已覆盖主要风险。

### 9. 裁决项（NEEDS_ADJUDICATION）—— 研究设计，非代码缺陷，不阻断
按预注册§6「研究分歧不阻止（做对照）」「审查者不得因预期效果差/理论不时髦/现实约束不完美/个人偏好阻止运行」+§7「仅RESTATED不能单独放弃」：
- θ=0.30 未扫参（b4:127,573-574）：§8 粗网格先行。首批只测机制可跑 θ=0.30；建议后续补邻域{0.2,0.3,0.4}网格报性能曲面，非阻断。
- 依赖式二维排序 vs 独立2×3（b4:575-577）：设计选择，已标注未实现独立排序。建议作对照补，非阻断。
- 不对称阈值/零存活回退（b4:578-579）：已标注，回退策略需裁决。非阻断。
- 缺失质量三政策不一致（b4:580-581）：有意设计（防覆盖偏差 vs 严格掩码），审查确认经济合理。非阻断。
- 风险可比判据（波动比信息带不否决，b4:582-583）：缩放路线合理，可比性需裁决。非阻断。
- RESTATED 降级（b4:586-587）：如实标注，结论等级受限（§7），未冒充as-reported（§11合规）。非阻断。
- 资本配置 regT(warn)/PB(raise) + ESTIMATE 费率（b4:584-585）：沿用 p03 JSON，需实测。非阻断。

## P2 清单（记录后可跑，建议全量前/后加固）

| 编号 | 位置 | 问题 | 建议 | 阻断? |
|---|---|---|---|---|
| P2-1 | b4:889,898 | 恒等/波动闸门 `.max()` skipna=True + reindex到base索引 → 丢月/部分NaN静默通过 | 断言索引相等 + `.max(skipna=False)` | 否（确定性构造实际diff=0，下游兜底） |
| P2-2 | b4:203-204 | desc-first/asc-first 与生产 qcut asc-first 边界并列成员差（探针N=60多头差10名） | 池成员改用生产qcut分组，或文档标注；全量base复用prod不受影响 | 否 |
| P2-3 | b4:411-412 | toy docstring 坏空头集合漏 d（q_accr=.75≥.7），选中名单{g,e}不受影响 | 补全 docstring 枚举 | 否 |
| P2-4 | b4:955 | core_mainwin 行附全窗 crash stats（2009在主窗外） | mainwin 仅附主窗内崩溃窗或注明来源 | 否 |
| P2-5 | b4:827,835 | 两次 CRSP 面板串行（重内存） | 已 del/gc 串行，符合§9；全量不得与其他面板任务并行 | 否 |

## 探针证据附录（独立合成，不复用 b4 内部）

- 变体选择：300 面板×5=555 次 vs 纯Python参照（average-rank分位/独立排序/掩码/回退）→ 0 失配。
- tie N=60 整数composite：prod qcut 多头 vs b4 desc-first 对称差=10名，空头=0 → P2-2 证据。
- PIT：决策日2015-05-29、avail2015-05-30→NaN；06-30→可见；stale age549保留/550NaN。
- 风险复刻：realized_vol_past vs momentum_targetvol.realized_vol maxdiff=0；leverage vs 生产表达式 maxdiff=0；σ=0→cap1.5、NaN→1.0。
- leg_natural vs ecm._natural_book_series maxdiff=0，索引一致。
- 闸门缺口：子集索引 diff=0 通过；部分NaN skipna diff=0 通过；全NaN→raise；1e-9漂移→raise（≥1e-10）。
- carry归下月+漂移换手 纯Python手算 vs leg_natural maxdiff=0。
- CVaR95手算（20值尾部1月=-0.20）；window_mask 2015-02含/2015-01剔/2016-12纳秒末含；crash2020 worst=-0.15/n=9；ddof1≠ddof0；rf实现月+1。
- 变异：7/7 CAUGHT（no-op/插补/未来泄露/时间戳边界/标签月/同日成交/热身NaN→0）。

## 最终意见

代码忠实复刻生产口径，PIT/成交时点/风险缩放/五腿/p03/rf超额全部正确，测试非空真且变异必抓。**无 P0/P1，通过审查，可跑全量**（预注册§6 P2记录后可跑）。建议全量前对 P2-1 恒等闸门做廉价加固（索引相等断言+skipna=False）使硬闸门名实相符；P2-2~P2-5 记录即可。裁决项属研究设计对照，按§6/§7不阻断运行。全量须串行（§9），落盘后派独立子智能体验收（§6）。