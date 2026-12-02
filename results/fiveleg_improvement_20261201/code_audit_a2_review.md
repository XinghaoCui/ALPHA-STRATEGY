# A2 独立代码审查复核（code_audit_a2_review.md）

审查者：独立子智能体（未参与编写）。日期：2026-12-01。HEAD：7563246。
对象：`a2_minvar.py` + `test_a2.py` + `code_audit_a2.md`。
参照：`exp_combo_methods.py:275-302`（rolling_alloc/erc/mv）、`p01_baseline.py`、`p03_capital_ledger.py`、`holdings_ledger.py`、`PRE_REGISTRATION.md` §4/§5/§6/§8/§11。
方法：逐行核 + 独立合成探针（纯 numpy/scipy，内存执行，未改任何仓库文件）+ 复跑 test_a2 与 --dry-run（dry-run 产物落授权临时目录，仓库只读）。

## 总判定：**PASS — 可跑全量**（无 P0 / 无 P1；6 项 P2/信息级备注，均不阻止回测）

- `py -3.14 -B test_a2.py`：**Ran 50 tests … OK（exit 0）**，scipy 已安装 → SLSQP 交叉核对真实执行（非 skip）。
- `a2_minvar.py --dry-run`（复跑至临时目录）：**ALL PASS（exit 0）**；选中 MV_D1_M0.25 仅按 val；test 段扰动后 val 夏普逐位不变（−1.287542）、test 夏普显著变、选中不变。
- 独立探针 108 例随机 PD（n=2/3/5 × m{0.10,0.25,0.50}，含 cond=1e4 病态）vs scipy SLSQP：worst|Δw|=4.2e-08、worst 目标差=1.0e-14、0 失败。
- `git status --porcelain` 仅 `?? results/fiveleg_improvement_20261201/`；`git diff --check` exit 0；`git diff HEAD -- holdings_ledger.py exp_combo_methods.py data_loader.py` 空 → 生产零改动。
- PB 锚点核实：`p03_pb/p03_stats.csv` total_capital sharpe=1.3662483821428273、cagr=0.06244440393676953，与 `PB_ANCHOR`（a2_minvar.py:132-133）逐位一致；`p03_config_pb.json` 覆盖键与 `pb_capital_config`（176-183）等价（其余字段同 p03 默认）→ 锚点可复现。
- 旧实验锚点核实：`组合优化研究.md:21` +0.248 / CI[0.086,0.433] / Bonferroni[0.031,0.487]、50% 对角收缩、75–125%、6 月块、mean/std、"整个窗口已用于研究，尚需独立验证" 全部属实；`OLD_EXPERIMENT`（136-138）标注"不可与新口径直接比较"。

## 逐项核查（file:line + 判定）

### 1. 约束最小方差求解 — **PASS（P2 防御性备注）**
- 精确活跃集枚举 `itertools.product((0,1,2),repeat=n)`（a2_minvar.py:271），n=5→243 态。封闭形式 `wf=α·u−v, α=(1−sb+1'v)/(1'u)`（279-294）经独立推导核对：Lagrangian `2Qff·wf+2Qfb·wb−λ1=0 → wf=(λ/2)u−v`，约束 `1'wf=1−sb → λ/2=α`，与代码一致。
- KKT 校验（302-310）：free 梯度相等=λ（tol 1e-7）；lo 处 `g_i≥λ`、hi 处 `g_i≤λ`，符号约定正确（凸问题 KKT 点即全局最优）。全边界顶点（free 空，295-299）仅查 sum=1+边界、未查 KKT——**无害**：真实最优的活跃集必被枚举且过 KKT，额外可行顶点的目标不可能低于全局最优，取 min 仍得最优（独立 SLSQP 108 例佐证）。
- 硬校验失败 raise 不静默回退：无候选 RuntimeError（316）、sum≠1（318）、越界（320）、目标劣于先验（322）。探针 I 确认坏输入（先验和≠1/负先验/m=0/零对角）均 raise。
- 约束 `lo=(1−m)prior, hi=(1+m)prior`（263-264），m∈{0.10,0.25,0.50}（125），m=0.25→75–125% 复刻旧实验；`0<m<1` + `prior≥0`（259）→ long-only 自动满足；prior 和=1 → sum(lo)=1−m<1<1+m=sum(hi) 恒可行。权重和=1/边界/long-only/目标≤先验经随机 PD 全验。
- 2 资产解析闭式（binding/interior/上界/宽约束 w1=(b−c)/(a+b−2c)）+ scipy SLSQP 交叉（test_a2.py:63-131）独立复核通过。
- **P2-1（防御性，非生产风险）**：`minvar_weights` 仅查 cov 有限/方阵/正对角（255-262），未显式查 PSD/对称。调用方经 δ≥0.25 对角收缩保证 PD（S1=0.75S+0.25diag(S) 最小特征值≥0.25·min diag>0），故生产无虞；建议补 PSD 断言以防未来误用。

### 2. 协方差收缩 — **PASS**
- `shrink_cov=(1−δ)S+δ·diag(diag(S))`（189-198），δ∈{0.25,0.5,0.75,1.0}（124）。公式正确，δ=1 纯对角、δ=0 样本，对角保持。
- 两级：S=tail(cov_win=36) 样本协方差 ddof=1（210-213）；S1=shrink(S,δ)；L=expanding 全历史 hist.dropna() 样本协方差（216-217）；L1=shrink(L,δ)；Σ=(1−γ)S1+γL1（219），γ 默认 0.5（127）变体 0。除以 mean diag 正标量缩放（222-225）不改 argmin（缩放不变性 test_a2.py:88-93 + 探针）。
- `cov_win=36`（115）沿用旧实验；探针 D 对 δ×γ 全网格独立 numpy 重算逐位一致（atol 1e-12）。
- PIT：hist=legs.iloc[:k] 由 rolling_minvar 传入（355），expanding 项严格 <t。样本不足 tail 有效行<min_cov_obs=24 → None → 回退先验（211-212, 358）。

### 3. 紧约束退化披露 — **PASS（披露如实，且未过度声称）**
- 审查包 §4.2（code_audit_a2.md:38）/§10.2（:96）如实披露："m=0.25 时若 n−1 权重钉边界，剩余自由权重由 sum=1 决定、与协方差无关"，并明示紧约束 cell 协方差信息价值天然受限。
- 变异测试用宽约束 m=0.9 保证内点解判别力（test_a2.py:233-246，注释明示）。探针 C 证实 m=0.9 强 cov 敏感（max|Δw|=0.342）。
- **独立发现（佐证披露准确）**：探针 C 在 m=0.10 下 4/5 权重钉边界，但换 cov 后 max|Δw|=0.06≠0——因**活跃集本身随 cov 翻转**。故"退化为先验确定性函数"仅在活跃集固定时成立；文档用"**可能**退化"（§10.2）措辞恰当，未过度声称。无问题。

### 4. 选参 PIT — **PASS**
- val 2015-02..2020-12（71 月）/ test 2021-01..2025-12（60 月）（120-121），合 131=EXPECTED_N。run_cell 硬校验 val+test 恰好划分主窗（重叠/缺口 raise，514）、主窗月数（517-518）。
- 权重只用 legs.iloc[:k]（355），与生产 rolling_alloc 同可观测性约定（行 k−1 在行 k 形成日收盘已完整含 carry）。探针 E：未来腿扰动 → 过去权重逐位不变（atol=0）、未来权重变。
- 选参仅 val 总资本 rf 超额标准夏普（select_params 473-484，sort [sharpe_val↓, delta↓, range_mult↑]），平手 δ 大→m 小（test_a2.py:335-346）；仅 family="grid"（变体/对照/IS 锚点不参与）。run_grid 先选参（608）后算 CI，selected 唯一（624）。
- 禁测试期选参：test 扰动 → 全部 val 夏普逐位不变、选中不变、test 夏普变（test_a2.py:311-322 + dry-run 复跑实证）。全窗标 `sharpe_full_MIXED`/`ci_full…REFERENCE`（645/648/650）。

### 5. 历史切片 — **PASS（口径差异如实标注）**
- 新 `iloc[:k]`（355/381）= 生产 rolling_alloc 约定（exp_combo_methods.py:283-289 注释 "Row k-1 is complete at the decision close for row k"）。
- 旧 `alloc_study.py:37` `history=legs.iloc[:k-int("small" in legs.columns)]` → 五腿含 small → iloc[:k−1]（额外滞后 1 月）。差异在 docstring（27-29）、审查包 §4.1/§9/§10.7、estimate_flags.history_slice（745）多处如实标注。
- small 腿 open 时钟是否需额外滞后列为审查者裁决项（§10.7），影响所有滚动法非 A2 独有；IV_ROLL 基准与生产逐位对账保证内部一致。

### 6. rf 超额口径 / 资本账本 / iv 对账 — **PASS**
- 标准夏普 √12·mean(total−rf)/std(total−rf,ddof=1)（p01.sharpe_excess:121-126 / stats_block:165-194），实现月 rf（形成月+1，p03.build_ledger:298-302 缺 rf raise）。test_a2.py:386-402 手算 ddof=1 逐位 + 与 deprecated mean/std 不同。
- PB 主口径：pb_capital_config（176-183）15/15/10、三利息开关开、violation raise，与 p03_pb 等价；total_net=ls_net+现金rf+proceeds rf+保证金利息−融资−借券−不可借−基差（p03.ledger_month:207-209），rf 入账一次（净基数 E−N），本层不重复扣 rf/股息/10bp。long-only 玩具 L=1→B=0,C=0→total=ls 逐 cell 验证（test_a2.py:370-378）；独立库存循环重构 combined_net（380-384，atol 1e-12）。
- iv 对照与生产 rolling_alloc 逐位硬对账 atol=0（run_full:941-944，equal_nan=True）；探针 H 以独立内联生产 iv 分支在合成腿上逐位一致。rolling_iv_local（381-383）与生产 iv 分支逐行相同（sd=tail.std()、inv=1/sd.replace(0,nan)、(inv/inv.sum()).fillna(0)，无重归一）。IV_ROLL 复现 p03_pb 锚点软校验 1e-6（965-971）。

### 7. 缓冲 — **PASS**
- apply_buffer（326-333）：max|desired−cur|≤buffer（绝对权重单位，默认 0.01=1pp，128）→ 持有 cur；否则采纳；cur=None 首月无条件采纳。比较对象=上期**目标**权重（非漂移实际），docstring/flags（746）明示。
- 重估间隔内持有目标（364），漂移再平衡费已含 ls_net（combined_net 库存漂移订单收 10bp）。敏感性变体 buffer 0/0.02（436-437）。meta 逐月 reest/adjusted/max_dw（363）。test_a2.py:254-298 手算持有/采纳/边界相等（2^-6 二进制精确）/首月/恒定 desired 不交易/max_dw。

### 8. CI — **PASS**
- 配对区块 bootstrap（boot_sharpe_diff_excess:444-470）：同一重抽索引作用于两条总资本 rf 超额序列，统计量=标准夏普差（ddof=1），block=6/B=2000/seed=3（129），n<2·block→NaN。非旧 mean/std boot_diff。
- 每 cell ci_test_*（主结论）/ci_full_*（参考）vs IV_ROLL（610-619）。IV_ROLL 自比 CI=0（test_a2.py:449-453/481-483 + 探针 G）；分位有序、seed 可复现、短窗 NaN。

### 9. 测试质量 — **PASS**
- 实测 50 例全过（exit 0），覆盖手算 2 资产/收缩两级/SLSQP 交叉/PIT 变异/缓冲/选参 val-only/账本独立重构/rf 实现月/ddof=1/CAGR-MDD/CI/配置拒坏/网格 23=3+12+8/曲面/IS 锚点。无空真断言（抽查均含判别力：未来扰动必变、变异必抓、deprecated≠标准、test 扰动必变）。
- 独立探针另验：病态 PD（cond 1e4）求解稳健、δ×γ 收缩网格、iv 复刻逐位、CI 性质、坏输入 raise——均 PASS。

### 10. 旧实验映射 — **PASS（映射表如实）**
- 审查包 §9 映射表逐行核实：旧 mean/std 无 rf / 旧成交腿 / 全窗伪 OOS 无内层切分 / iloc[:k−1] / 单级 50% 对角收缩（alloc_study.py:46 `(cov+diag(diag(cov)))/2`）/ 75–125% SLSQP / 36 月 6 月重估无缓冲 / 旧净夏普差区块 CI。
- 旧先验 `inverse_risk(var)=1/sqrt(var)=1/std`（alloc_study.py:21-26）= 新 iv 先验（1/std），无隐藏先验定义差异。
- 旧 +0.248 CI[0.086,0.433] 明确标"不可与新口径直接比较"，config old_experiment_anchor 仅作差异说明（752）。

## P2 / 信息级备注（记录后可跑，不阻止）

- **P2-1** 求解器未显式查 cov PSD/对称（255-262）；调用方 δ≥0.25 收缩保证 PD，生产无风险。建议补断言。
- **P2-2** 样本不足回退目标=先验 iv（358），而生产 erc/mv 回退=等权（exp_combo_methods.py:291-293）；阈值 24 一致，审查包 §4.1 "回退约定一致"指阈值。全量 warmup60→tail36≥24 恒不触发，无实际影响；措辞可更精确。
- **P2-3** `prior_weights`（228-238）含 w/w.sum() 重归一 + 全零波动回退等权；生产 iv 无重归一、全零波动给零权。仅在**所有腿 std=0** 的病态情形有别（真实数据不可能）；正常情形两者逐位相同，rolling_iv_local 复刻精确。信息级。
- **P2-4** `weight_turnover_annual`（556）用 W.diff() 首有效月为 NaN → 不计首月建仓；账本 turnover（555）含建仓。两口径已分别披露，跨 cell 一致。信息级。
- **P2-5（结果解读提醒）** IV_ROLL 基准无缓冲，MV 主网格 buffer=0.01 → MV 换手/净收益优势部分来自缓冲而非协方差信息。已经 buffer 0/0.02 敏感性变体 + §10.4 披露；result_audit 归因时须区分。非代码缺陷。
- **P2-6（裁决项）** iloc[:k] vs 旧 iloc[:k−1] 的 small 腿 open 时钟可观测性（§10.7）：本实现选生产约定并与 IV_ROLL 逐位对账，内部一致；是否需额外滞后影响所有滚动法，留审查者/总控裁决，不阻止 A2。

## 结论

A2 实现与预注册 §1/§4/§5/§6/§8/§11 及审查包声明一致：约束最小方差精确求解+KKT+硬 raise、两级 PIT 收缩、val/test 冻结选参、rf 超额总资本 PB 主口径、iv 逐位对账、配对区块 CI、缓冲语义、旧口径映射均经独立复核与探针证实。**无 P0/P1 阻止项**。6 项 P2/信息级备注均不阻止回测。

**判定：PASS，可跑全量。** 全量须串行（防 OOM，§9），跑后按 §6 派独立子智能体做 result_audit 落盘验收；解读时注意 P2-5（缓冲归因）与 §10.2 紧约束协方差信息受限。