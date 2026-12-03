# F-H10（WQ40 来源忠实度对照）独立代码审查报告

- 审查对象：`results/sharpe_offensive_20261202/f_h10_wq40_fidelity.py`（641 行）及其测试、预注册 §10、manifest、所依赖的生产链路。
- 审查性质：**只读独立复核**。未修改任何生产代码 / 测试 / 预注册；未运行 CRSP 重活或 `--force` 全量。
- 审查者：任务总控智能体（本会话无 Agent 子智能体工具，采用主对话自审 + 后台 Bash 探针，已如实披露）。
- 日期：2026-12-02。

---

## 0. 总裁决

**放行全量回测（RELEASE）。P0 = 0，P1 = 0，P2 = 7。**

十项强制检查全部通过，未发现改变信号 / 账本 / 资金口径正确性的代码缺陷。用户已修正的两处测试期望经独立判定**均正确**（属测试期望错误，非代码缺陷）。7 项 P2 均为披露 / 纵深防御 / 流程口径类，不阻断重活；其中 P2(c)（bootstrap 等预注册推断统计）与 P2(g)（覆盖率差异披露）须在**采纳结论前**完成，而非放行回测前。

纪律核对：P0/P1 已清零 → 满足“P0/P1 未清不得放行重活”。所有结论附 file:line / 探针数值 / 命令输出证据；无法证伪者标“未证实”，不计 P0。

---

## 1. 审查边界、方法与可复现性

### 1.1 运行环境（实测）
```
python 3.14.4 | numpy 2.4.6 | pandas 3.0.3 | scipy 1.17.1 | statsmodels 0.15.0 | pyarrow 26.0.0
```
命令统一 `py -3.14 -B`，控制台 GBK → `2>&1 | iconv -f GBK -t UTF-8`。

### 1.2 已执行命令与输出（逐字）
**单元测试**（`py -3.14 -B -m unittest test_f_h10 -v`）：
```
Ran 27 tests in 6.144s
OK
UNITTEST_EXIT=0
```
27/27 通过。`test_v0_matches_independent_full_crosssection` 中 numpy `corrcoef` 对常数数组发出 `RuntimeWarning: invalid value encountered in divide` —— 该警告来自**独立参照自身**（scipy/numpy 路径），非生产代码，测试仍 ok。

**Dry-run**（`py -3.14 -B f_h10_wq40_fidelity.py --dry-run`，合成数据，非 CRSP 重活）：
```
[dry] F-H10 PASS: variants=['V0_prod','V1_faithful','V2_mult_rank','V3_pearson','V4_data_ctrl','V5_placebo'], neutral_max=1.11e-16, windows=8, split_frac=0.0042
[dry] coverage={'V0_prod':0.9708,'V1_faithful':1.0,'V2_mult_rank':0.9708,'V3_pearson':1.0,'V4_data_ctrl':0.9771,'V5_placebo':1.0}
DRY_EXIT=0
```

### 1.3 独立探针（系统临时目录，非项目内）
位置：`C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\`
- `probe_f_h10.py`（A–G 段，终态 `==== 探针汇总: ALL PASS ====`）
- `debug_d2.py`、`probe_manifest.py`、`unittest_out.txt`、`sha_before.txt`、`sha_after.txt`

探针汇总（关键数值）：
| 段 | 内容 | 结果 |
|---|---|---|
| A | 原式 `(-1*rank(stddev(high,10)))*corr(high,volume,10)` 手算参照 | max\|diff\| = 1.11e-16 |
| B1–B9 | PIT 拆股/分红手算 + 方向反证 + 未来扰动 | 全过；错误方向公式给 500 vs 正确 2000；扰动 cutoff 后数据 → 3 个换仓日信号逐位不变 |
| D | V0 vs 生产 `characteristics_alpha4` 合成面板 | max\|diff\| = 0.0，NaN 位置一致 |
| D2 | V0 独立参照（scipy.rankdata/numpy.std/corrcoef） | max\|diff\| = 0.0；继承浮点噪声边界计数 = 4 |
| E | build_books vs 生产 `_targets/_target_sleeve` | max target diff = 0.0；E2：5 个账本自然月 vs 2 个季末决策日 |
| F1–F3 | manifest 闭合 / 闸门变异 | 全过 |
| G | dry-run V0 的 NaN 归因 | reasons = {'rank_high_const': 14}（全部为秩恒定守卫） |

### 1.4 真实数据轻量切片（佐证复权约定，非重活）
`permno=14593`（AAPL），2020-08-20～09-10，pyarrow 过滤读取 7 列：
```
拆股前(08-20..08-28): cfacpr=4.0 cfacshr=4.0 high=473.568 adjhigh=118.392 vol≈31.7M
拆股后(08-31..09-10): cfacpr=1.0 cfacshr=1.0 high=131.0   adjhigh=131.0   vol≈225M
max|adjhigh*cfacpr/high - 1| = 0.0
```
独立确认：`adjhigh = high/cfacpr`（恒等精确）；因子历史 >1、末端 →1；成交量拆股后 ≈4×（符合 4:1）；`cfacshr` 跟踪拆股。PIT 价格 `adjhigh_t*cfacpr_i` 与 PIT 量 `vol_t*cfacshr_t/cfacshr_i` 方向均得真实数据印证。

### 1.5 只读证明
审查前后对 10 个关键文件取 SHA256，`diff sha_before.txt sha_after.txt` → **完全一致**（见 §4 哈希表）。唯一项目内写入为本报告。

---

## 2. 十项强制检查：逐项结论 + 证据

### 项 1 — V1_faithful 等于原式 ✅ 通过
原式：`(-1*rank(stddev(high,10)))*correlation(high,volume,10)`。
- 符号：`f_h10:169` `corr_pearson = -ops.ts_corr(ph,pv,min_obs=8)`；`f_h10:172` `mult_pit = ops.cs_rank(ops.ts_std(ph,ddof=1,min_obs=8))`；V1 = mult × corr（`:179-184` vecs）。负号在 corr 上，与 `-1*rank(stddev)*corr` 等价（rank(stddev)≥0，乘 −corr）。✅
- 横截面百分位秩：`alpha_ops.cs_rank:166-175` = `rankdata(average)/n_finite` ∈ (0,1]，全活跃截面。`f_h10:120-125 rank_rows` 对全截面（含非 universe）求秩后再 `.where(univ)`，与生产一致。✅
- stddev 窗口/ddof：WINDOW=10、DDOF=1（`f_h10:57-60`）；`ts_std:55-61` 用 `nanstd(ddof)`，cnt<min_obs→NaN。✅
- Pearson 作用于水平值：`ts_corr(ph,pv)` 对 PIT 价格/量水平值求 Pearson（`alpha_ops:105-126` pairwise-complete），非秩。✅
- 乘子价格序列一致性：mult 用 `ph`（PIT high），corr 用 `ph,pv`（同源 PIT），乘子与被乘序列同口径。✅
- 证据：探针 A 手算 max\|diff\|=1.11e-16；测试 `test_faithful_matches_original_formula_by_hand` ok（无公司行动时 PIT=raw）。

### 项 2 — PIT 调整方向与未来函数 ✅ 通过
公式：`pit_high_t = high_t*cfacpr_i/cfacpr_t = adjhigh_t*cfacpr_i`；`pit_vol_t = vol_t*cfacshr_t/cfacshr_i`（价格与股本因子方向相反）。
- `f_h10:94-117 pit_window`：守卫 `okp/oks` 有限且 >0，`np.where`→NaN，**无 fillna**（不静默填充）。✅
- 方向反证（探针 B）：2:1 拆股、i 在拆股后，错误方向公式给 500，正确给 2000；PIT 量 pre-split ×2 正确。✅
- 未来扰动（探针 B / 测试 `test_no_lookahead_perturbation`）：扰动 cutoff 之后所有日频数据 → cutoff 当日及之前信号**逐位不变**，3 个换仓日 bit-identical。✅ 无未来函数。
- 窗口内拆股：测试 `test_pit_hand_computation_split`（1:5 反向拆股 cfacpr 0.2→1.0）ok。✅
- 真实数据佐证（§1.4）：AAPL 4:1，`adjhigh*cfacpr/high−1`=0.0，cfacshr 4→1，vol ≈4×。✅

### 项 3 — V0 恒等闸门真正端到端 ✅ 通过
静态逐行同构核对：
- 生产 `characteristics_alpha4.py:284-298`：`ah10=raw_high[s10]`；逐日 `ops.cs_rank`；`c40=-ops.ts_corr(rh,rvol,min_obs=8)`；`out["wq_alpha40"].iloc[j,cidx]=c40[cidx]`。面板加载 `:133-143`（8 列，float32=True，pivot/reindex）；循环守卫 `len(cidx)<10: continue`（`:153`）、`if i>=9`（`:285`）。`EXPECT_SIGN["wq_alpha40"]=-1`（`:60`）存在但**未在 w40 路径施加**。
- F-H10 V0：`f_h10:165` `corr_rank_raw=-ops.ts_corr(rank_rows(hi_raw),rank_rows(vo_raw),min_obs=8)`；`:188` `out[nm].iloc[j,cidx]=vec[cidx]`。与生产同构（无乘子、秩相关、raw）。✅
- float32 平价：`data_loader.load_crsp:79-102` + `_to_pandas:65-76` 对**所有** float64 Arrow 列转 float32，与列子集无关 → F-H10 与生产加载同精度；float32→float64 加宽精确 → cs_rank 并列判定一致；窗口算术在 float64。✅
- cs_rank 全活跃截面、min_obs=8、`.where(d.univ)` 时机：`f_h10:212-223 build_books` 先 `sig.where(d.univ)` 再 `ecm._targets`，与 `exp_combo_methods:171` `w40=g4["wq_alpha40"].where(d.univ)` 一致。✅
- 月→季 `_targets`：`f_h10:212-223` 月度 targets → 季末子集 → `ecm._target_sleeve(...,"next_close")`，与 `exp_combo_methods:206-211` 同构。✅
- weighting="equal"、cost 默认：`ecm._targets:65-74`（weighted_decile_target）、`_target_sleeve:77-80` 默认 cost=C10=0.0010（`:56`）。✅
- 恒等闸门 `f_h10:247-266 assert_v0_identity`：比较日期集 / 时钟 / 名集 / target max diff ≤ IDENTITY_TOL=1e-12（`:65-67`）。
- 证据：探针 D（V0 vs 生产合成面板）max\|diff\|=0.0、NaN 位置一致；D2 独立参照 max\|diff\|=0.0；测试 4 个恒等变异（日期集/名集/权重扰动/副本）全部被闸门捕获。✅
- 注：闸门字段覆盖见 P2(e)（未比 gross/end_value/carry，由 standalone Sharpe 闸门 1e-10 + 确定性兜底）。

### 项 4 — 干净 2×2 归因 ✅ 通过
| 对比 | 隔离因子 | 覆盖率先验 | 判定 |
|---|---|---|---|
| V2−V0 | 仅乘子（mult/rank/raw vs no-mult/rank/raw） | 0.9708 = 0.9708 | 覆盖干净 ✅ |
| V1−V3 | 仅乘子（mult/Pearson/PIT vs no-mult/Pearson/PIT） | 1.0 = 1.0 | 覆盖干净 ✅ |
| V3−V4 | 仅相关类型（Pearson vs rank，均 PIT） | 1.0 vs 0.9771 | 含 intended 覆盖差（秩恒定守卫）→ 须披露 P2(g) |
| V4−V0 | 仅数据（PIT vs raw，均 rank-corr） | 0.9771 vs 0.9708 | 含 intended 覆盖差（PIT 因子守卫）→ 须披露 P2(g) |
| V5 | 仅置换乘子（Pearson/PIT，seed 20261203） | 1.0 = V3 | 安慰剂隔离正确 ✅ |

- 乘子隔离恒等式（测试 `test_multiplier_isolation_identities`）：V2 = V0 × cs_rank(ts_std(raw_high))；V1 = V3 × cs_rank(ts_std(pit_high))。ok。✅
- 覆盖蕴含关系：corr 有限 ⇒ 乘子有限（pairwise n≥8 ⇒ ≥8 个有限价格 ⇒ ts_std 有限），故 V2 覆盖==V0、V1==V3、V5==V3。两条乘子归因对覆盖干净。✅
- V5 置换：`f_h10:174-177` `mp[ok]=rng.permutation(mp[ok])`，固定 seed=20261203（`:60`），仅在有效（ok）截面上置换，全有效截面。测试 `test_placebo_is_permutation_and_seed_reproducible` ok。✅

### 项 5 — 组合层 ✅ 通过
- 其余四腿逐位不变：`f_h10:438-449` 变体字典替换后对四腿断言。注：该断言为同对象复用（tautological），见 P2(e)；`holdings_ledger.combined_net:206-252` 经核对**不修改 books**（非 mutate），故复用安全。✅
- 公共窗口交集：`f_h10:454-493` 对各腿自然月序列取交集后 rolling_alloc。✅
- no_wq40 rolling_alloc：`ecm.rolling_alloc:303-332`（iv 权重，trailing vol_win，hist=legs.iloc[:k] 无 shift 泄漏）；warmup=60/reest=6/vol_win=36（b4:116-119）。✅
- 基线闸门 1.366248 / n131 位置：`f_h10:533-549`，`abs(bsh−BASE_SHARPE)>1e-8 or bn!=131 → raise`；BASE_SHARPE=1.3662483821428273、EXPECTED_N=131（`:65-67`）。闸门在 publish 之前、但在全部变体重活之后 → P2(a)。✅（功能正确，位置可优化）
- 腿名接线：静态确认 `"wq40Q" ∈ b4.LEGS`（b4:117）、`ecm:211,258`。✅

### 项 6 — 资金口径 ✅ 通过
- standalone 与 FF6 同口径：`f_h10:495-531` 用 `p04.capital_ledger_frame({nm:book}, W=1.0, rf_m, pb_cfg)`，与 `ff6_fiveleg_exposure.py:179-180` 完全一致。✅
- 纯 P&L 标注：`b4.series_metrics:368-384` = `pure_pnl_DIAGNOSTIC`（无 rf）；正式 rf 超额仅来自资金行 `b4.capital_metrics:387-394`（`sharpe_rf_excess_STANDARD = √12·mean(e)/std(e,ddof=1)`，e=total_net−rf）。✅
- 无重复 rf/cost：`p03.build_ledger:318-375` realized=formation+1，rf 按月复利，`excess_total=total_net−rf` **仅一次**；COST=0.0010 已含在 ls_net（`p03:101` 注释“已含在 ls_net，本层不再扣”），ecm/b4/p03/p04 四处 COST 一致。✅
- 窗口：WIN_START/WIN_END="2015-02-01"/"2025-12-31"（b4:120），EXPECTED_N=131（b4:121）。✅
- standalone V0 vs prod Sharpe diff ≤1e-10（`f_h10:533-549`）。✅

### 项 7 — 缺失/静默丢弃守卫 ✅ 通过（含 intended 覆盖差，须披露）
- ts_corr 零方差→NaN：`alpha_ops:105-126` `bad=(n<min_obs)|(vx<=0)|(vy<=0)`→NaN。✅
- min_obs：ts_std/ts_corr 均 min_obs=8。✅
- 坏因子→NaN：`f_h10:94-117` okp/oks 非有限或 ≤0 → NaN，无 fillna。✅
- 无静默 dropna：build_books 经 `.where(univ)` + decile_target（`fiveleg_variant_utils:19-50` 要求 ≥50 有效名，NaN 信号排除），非全局 dropna。✅
- 覆盖诊断持久化：dry-run 输出 coverage 字典；config json 含 coverage（`f_h10:562-622`）。✅
- **用户发现的 0.97 vs 1.0 覆盖差 = intended 秩恒定守卫**：探针 G 证实 dry-run V0 全部 14 个 NaN 均为 `rank_high_const`；Pearson 变体有限。独立判定：该守卫与生产 `characteristics_alpha4` 同款（同用 ops.ts_corr），**非缺陷**。✅
- 可比性判定：乘子归因对（V2−V0、V1−V3）覆盖干净；相关类型/数据对（V3−V4、V4−V0）含 intended 覆盖差 → **须在结果报告披露**（P2(g)），否则归因可能被误读。不构成变体不可比，但需明示。

### 项 8 — manifest 完整性 ✅ 通过
- `f_h10:286-314 required_inputs` = 40 项（含传递依赖），缺失即 raise；`f_h10:325-348 publish_files` 备份 + 回滚，集合原子发布。✅
- 对照 FF6 38 项（`ff6:39-63`）：F-H10 增列自身脚本/测试相关项，覆盖生产链。✅
- BFS 闭包调查：遍历模块级 + 函数内 import 得 31 个本地 .py 依赖；两处 BFS 标记“缺失”经核实**不在运行路径**：
  - `characteristics_pead.py`：仅 `characteristics_alpha.py:93` 函数内惰性 import，`sue_chars` 仅在 SUE 函数（`:94`）内委托；build_legs 链（all_chars_alpha3/alpha4）不调用 SUE。
  - `PS_PATH`：`ps_liquidity_beta` 仅在 `factor_eval.py:322 main()` 内调用；ecm 仅导入纯函数 `_leg_to`（`:133`）。
  → 二者均 OFF runtime path，manifest 对实际运行路径**闭合**。✅
- 测试 `test_required_inputs_exist` ok。✅

### 项 9 — 测试质量 ✅ 通过
- 27 测试覆盖：TestPIT(7)、TestSignals(11)、TestGates(8)、TestManifest(2)。覆盖生产入口/命名（variants 与 port_variants 一致性测试）。✅
- 闸门变异测试：4 个恒等变异（日期集/名集/权重/副本）+ 2 个中性变异（单边/两侧不等）均被捕获。✅
- 独立参照：`test_v0_matches_independent_full_crosssection` 用 scipy.rankdata/numpy.corrcoef；`test_faithful_matches_original_formula_by_hand` 用 np.std/rankdata/corrcoef —— **不经 alpha_ops**，独立。✅
- 自然月出账测试（TestGates）+ 秩恒定 intended guard 测试（TestSignals）均 ok。✅
- 缺口：无 run_full 入口级腿替换端到端测试 → P2(f)（静态证据 + dry-run 兜底）。

### 项 10 — 预注册 §10 一致性 ✅ 通过
`PRE_REGISTRATION.md:120-187`（§10）核对：
- 变体表（§10.2）6 个 V0–V5 与脚本 vecs 一致；窗口 10 / min_obs 8 / ddof 1 / seed 20261203 / 季末 / cost 0.0010 全部对齐（§10.6 固定 ddof=1 与百分位约定）。✅
- 主指标（§10.4）= 资金口径 rf 超额 Sharpe；与 b4.capital_metrics 一致。✅
- 试验计数（§10.5）6×2×2=24 + 6 standalone + 1 剔腿参照，BH-FDR，bootstrap≥2000。`trial_registry.csv` 末行 F-H10 与设计一致。✅
- 口径偏差：no_wq40 在 registry/§10.5 记“1 剔腿参照”，但脚本产 4 资金行（2mix×2cfg）→ P2(b) 计数口径披露。
- 未注册试验：未发现脚本含预注册之外的变体/试验。✅
- bootstrap≥2000 / 子期 / rolling36 统计未在脚本内计算 → P2(c)（月度 CSV 已持久化，可下游计算；采纳前必须完成）。

---

## 3. 两处测试期望修正的独立判定（不默认接受）

### 修正 1 — “账本按自然月出账而非仅季末” → **判定：正确**
- 生产语义：`holdings_ledger.target_book:54-149` 对 out[left]…me[:-1] 每对**逐自然月**出账；Month.target 仅在决策日（季末）为新鲜 $1/side，其余为漂移库存；next_close 执行（i+1 收盘成交，t+2 起赚）。
- 独立证据：探针 E2 合成面板得 **5 个账本自然月 vs 2 个季末决策日**，与 target_book 语义吻合。
- 结论：测试期望“自然月出账”匹配生产，修正正确。属**测试期望错误**（原期望误设仅季末），非代码缺陷。

### 修正 2 — “秩恒定→NaN 是 intended guard” → **判定：正确**
- 生产语义：`alpha_ops.ts_corr:105-126` `vx<=0|vy<=0→NaN`；`characteristics_alpha4:284-298` 同用 ops.ts_corr，故生产对秩恒定同样产 NaN。
- 独立证据：探针 G dry-run V0 全部 14 个 NaN 归因 `rank_high_const`；Pearson 变体（水平值）仍有限。测试 `test_constant_rank_nan_is_intended_guard` 断言 NaN 且 Pearson 有限，ok。
- 结论：该 NaN 为生产同款 intended 守卫，修正正确。属**测试期望错误**（原期望误设有限值），非代码缺陷。
- 边界注： truly-constant 秩偶因 sum/n 舍入一个 ulp 致 vx~1e-31>0 → ~1e-16 有限垃圾而非 NaN（探针 D2 计 4 例），为**继承生产**的浮点噪声边界，V0/生产同款，量级可忽略 → P2(d)，非 F-H10 引入。

---

## 4. 只读边界 + SHA256 哈希表（审查前 = 审查后）

`diff sha_before.txt sha_after.txt` → 无差异。10/10 一致，证明零生产改动。

| 文件 | SHA256（前=后） |
|---|---|
| results/sharpe_offensive_20261202/f_h10_wq40_fidelity.py | c810b638539cee15d39b02862662f766bdcaafbcadb968fc2c28688bf54e0e71 |
| results/sharpe_offensive_20261202/test_f_h10.py | 829d809e1d154cf6848a720a015013540753f79ba91b670421d59cc85f4bc228 |
| results/sharpe_offensive_20261202/PRE_REGISTRATION.md | 28979abdaff7f9a7e8e917c1f1c05a31ff53ddb9ff4a88f4bc69a95626fcd54b |
| results/sharpe_offensive_20261202/trial_registry.csv | 041e67899816ff10d31f7842c00cee8e48dafea73e353355fb0215bc509300aa |
| characteristics_alpha4.py | 8f4699067d521d32bae9349c720827c203fe6dda595426144ae873778a78b20f |
| exp_combo_methods.py | 575926918662a0d2c20ef36ff3fb678eef3f4381970eddd199f4e1a8fcbe504e |
| alpha_ops.py | 6389befc7a7f406570b1d25827ba8c5f120fc7d51f8613c0c9c1a381f8030779 |
| data_loader.py | cf3ebf8aefb0fdebc61328a1e8668a67823ccb14f83bf992e1295c542a7d715b |
| results/sharpe_offensive_20261202/ff6_fiveleg_exposure.py | adec67554a96953e46d93fee3b41be42aa662bb823be87cdead41c02fabcab80 |
| fiveleg_variant_utils.py | 222d3acee410a276ad2d0a519cd3a24d33b9a8d4c276987a04cb842ec5f290a1 |

临时探针（系统临时目录，未触碰项目）：`C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\{probe_f_h10.py, debug_d2.py, probe_manifest.py, unittest_out.txt, sha_before.txt, sha_after.txt}`。
唯一项目内写入：本报告 `results/sharpe_offensive_20261202/code_audit_f_h10.md`。

---

## 5. P2 清单（7 项；均不阻断放行）

> 区分：**无代码缺陷（P0/P1=0）**。下列 P2 为披露 / 纵深防御 / 流程口径类。用户两处修正属测试期望错误（已正确），不在 P2 之列。

### P2(a) 基线闸门置于重活之后
- 位置：`f_h10_wq40_fidelity.py:533-541`（闸门）vs `:414`（build_legs 重活）。
- 影响：基线复现本身需 build_legs 重活；若基线漂移，全部变体计算已耗尽算力才 raise。非正确性问题。
- 证据：run_full 流程 [1/7]build_legs → … → [6/7]基线闸门 → [7/7]publish。
- 建议：先对冻结账本 CSV 做廉价预检（n=131 / Sharpe≈1.366248），或先算 base 变体并闸门，再展开其余变体。

### P2(b) no_wq40 试验计数口径
- 位置：`trial_registry.csv` / `PRE_REGISTRATION.md §10.5`（“1 剔腿参照”）vs `f_h10:439-493`（no_wq40 产 4 资金行：2mix×2cfg）。
- 影响：多重检验计数口径不清（24 主试验 + 6 standalone + 4 剔腿行 vs 文案“1 参照”）。非信号正确性。
- 建议：registry/§10.5 明示 no_wq40 实际产 4 行，BH-FDR 族大小据实登记。

### P2(c) 预注册推断统计后置（采纳前必须完成）
- 位置：`PRE_REGISTRATION.md §10.5`（bootstrap≥2000 / 子期 / rolling36）；脚本仅持久化月度 CSV（`f_h10:562-622`），未计算这些统计。
- 影响：预注册推断尚未执行；为**采纳结论**的闸门，非放行回测的闸门。
- 建议：全量回测后、采纳前，基于月度 CSV 计算 bootstrap≥2000 置信区间、子期稳健性、rolling36，并做 BH-FDR。

### P2(d) 继承 ts_corr 浮点噪声边界
- 位置：`alpha_ops.py:105-126`（vx<=0 守卫）。
- 影响：truly-constant 秩偶因 sum/n 一个 ulp 舍入 → vx~1e-31>0 → ~1e-16 有限垃圾而非 NaN。量级可忽略，**继承生产**，V0/生产同款，非 F-H10 引入。
- 证据：探针 D2 计 4 例（如 stock 10013 @2020-04-30 got=1.3774e-16）；参照改用 np.ptp==0 后 max\|diff\|=0.0。
- 建议：结果报告脚注披露；如需根治可在 ts_corr 加 `vx<=eps` 容差（属生产改动，须另立任务，不在本审查范围）。

### P2(e) 恒等闸门字段覆盖 + 四腿同对象复用
- 位置：`f_h10:247-266`（assert_v0_identity 仅比 dates/clock/names/target）；`:438-449`（四腿断言为同对象引用，tautological）。
- 影响：纵深防御缺口，非活跃缺陷。gross/end_value/carry 未直接比对；四腿“不变”断言因复用同对象而恒真。
- 证据：`holdings_ledger.combined_net:206-252` 经核对非 mutate books → 复用安全；standalone V0 vs prod Sharpe diff≤1e-10（`:533-549`）+ 确定性兜底。
- 建议：恒等闸门增比 gross/end_value/carry；四腿断言改为深拷贝快照比对（防未来引入 mutate）。

### P2(f) run_full 入口级腿替换测试缺失
- 位置：`test_f_h10.py`（27 测试覆盖 signal/PIT/gates/manifest，无 run_full 变体字典替换端到端测试）。
- 影响：入口接线回归风险；由静态证据 + dry-run 兜底。
- 证据：静态确认 `"wq40Q" ∈ b4.LEGS:117`、`ecm:211,258`；dry-run PASS。
- 建议：增一个轻量入口测试（合成面板跑 run_full 至变体替换 + 四腿断言，不触 CRSP 重活）。

### P2(g) 覆盖率差异披露（结果报告必须）
- 位置：结果报告（待产）；dry-run coverage V0=V2=0.9708、V4=0.9771、V1=V3=V5=1.0。
- 影响：V3−V4（1.0 vs 0.9771）与 V4−V0（0.9771 vs 0.9708）含 intended 覆盖差（秩恒定守卫 + PIT 因子守卫）；若不明示，归因可能被误读为信号效应。乘子对 V2−V0 / V1−V3 覆盖干净。
- 证据：探针 G（V0 NaN 全为 rank_high_const）；覆盖蕴含 corr 有限⇒乘子有限。
- 建议：结果报告明列各变体覆盖率与归因对覆盖差来源，标注 intended guard，非缺陷。

---

## 6. 代码缺陷 vs 测试期望错误（明确区分）

- **代码缺陷**：未发现（P0=0，P1=0）。十项检查中信号公式、PIT 方向、V0 恒等、2×2 归因、组合层、资金口径、缺失守卫、manifest、预注册一致性均与生产/设计吻合，探针与真实数据佐证。
- **测试期望错误（用户已修正，独立判定均正确）**：
  1. 自然月出账（原期望误设仅季末）→ 修正正确，匹配 `target_book:54-149`。
  2. 秩恒定→NaN intended guard（原期望误设有限值）→ 修正正确，匹配 `ts_corr:105-126` 生产同款守卫。
- **P2（7 项）**：披露 / 纵深防御 / 流程口径类，非活跃代码缺陷，不改变信号/账本/资金数值。

---

## 7. 复现命令附录

```bash
# 环境
py -3.14 -B -c "import sys,numpy,pandas,scipy,statsmodels,pyarrow;print(sys.version.split()[0],numpy.__version__,pandas.__version__,scipy.__version__,statsmodels.__version__,pyarrow.__version__)"

# 单测（27/27）
cd "results/sharpe_offensive_20261202" && py -3.14 -B -m unittest test_f_h10 -v 2>&1 | iconv -f GBK -t UTF-8

# Dry-run（合成，非重活）
py -3.14 -B f_h10_wq40_fidelity.py --dry-run 2>&1 | iconv -f GBK -t UTF-8

# 独立探针（临时目录）
py -3.14 -B "C:/Users/21696/AppData/Local/Temp/alphalab_audit_verify/probe_f_h10.py"

# 真实数据轻量切片（AAPL 2020 拆股，佐证复权约定）
py -3.14 -B -c "import pyarrow.dataset as ds,pyarrow.compute as pc,pandas as pd;t=ds.dataset('Data/crsp_clean_daily.parquet',format='parquet').to_table(columns=['permno','date','high','adjhigh','vol','cfacpr','cfacshr'],filter=(pc.field('permno')==14593)&(pc.field('date')>=pd.Timestamp('2020-08-20').to_pydatetime())&(pc.field('date')<=pd.Timestamp('2020-09-10').to_pydatetime()));df=t.to_pandas().sort_values('date');print(df.to_string(index=False));print('max|adjhigh*cfacpr/high-1|=',float((df['adjhigh']*df['cfacpr']/df['high']-1).abs().max()))"

# 只读证明
sha256sum <10 files> > sha_after.txt && diff sha_before.txt sha_after.txt
```

---

## 8. 放行条件小结

- **立即放行全量回测**：P0/P1 清零，十项通过，只读边界完好。
- **采纳结论前须完成**：P2(c) bootstrap≥2000 / 子期 / rolling36 + BH-FDR；P2(g) 覆盖率差异披露。
- **建议改进（不阻断）**：P2(a) 基线廉价预检、P2(b) 计数口径登记、P2(d) 浮点边界脚注、P2(e) 闸门字段扩充 + 四腿深拷贝断言、P2(f) 入口级测试。

（报告完）