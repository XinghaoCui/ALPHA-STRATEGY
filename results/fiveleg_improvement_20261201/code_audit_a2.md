# A2 代码审查包：受约束最小方差复验（code_audit_a2.md）

日期：2026-12-01　HEAD：7563246　状态：**只写代码+编译+玩具测试完成，未启动全量回测**（预注册§6顺序）。
trial_registry：`A2-1`（组合配置 / 受约束最小方差复验 / 旧实验正增量但旧口径 / **高优先复验对象，非确认结论**，§5）。

## 1. 目的与预注册引用
- `PRE_REGISTRATION.md` §4 第二批：受约束最小方差复验（新口径）。§5 明示：旧结论为**高优先复验对象**（旧口径），不是确认结论，不重复扫参但必须复验。
- 旧实验（`results/portfolio_opt_20261126/alloc_study.py` `bounded_minvar36` + `组合优化研究.md`）：受约束最小方差相对原旗舰旧 mean/std 净夏普 +0.248，单项95% CI[0.086,0.433]，Bonferroni 后[0.031,0.487]。但 (a) 旧 mean/std 口径（无 rf）；(b) 底层腿含旧成交假设（部分收盘信号当日收盘成交）；(c) 全窗已用于研究（伪 OOS，无内层选参切分）；(d) 文档自述"尚需独立验证"。
- 本实验：修正后腿收益（build_legs books，时点安全）+ rf 超额选参（内层 val 实现月标准夏普 ddof=1）+ 统一资本账本（p03.build_ledger，PB 主口径）复验。经济假设：腿间协方差信息（收缩后）可在不预测均值的前提下降低组合波动/回撤；强收缩+紧约束防止优化器放大估计误差（§5"无约束MV敏感，不换复杂优化器包装"）。
- §1 统一口径：rf 实现月（label+1）严格匹配；标准夏普=√12·mean(r−rf)/std(r−rf, ddof=1)；禁止净收益 mean/std 冒充；禁止对绝对 LS P&L 重复扣 rf。§8：粗网格先行、报曲面非只最优、内层选参外层冻结。§11：禁未来函数/测试期选参/审查前全量。

## 2. 新增文件清单（无任何生产文件修改）
| 文件 | 性质 |
|---|---|
| `results/fiveleg_improvement_20261201/a2_minvar.py` | 新增入口（--dry-run / 全量） |
| `results/fiveleg_improvement_20261201/test_a2.py` | 新增合成单元测试（50例） |
| `results/fiveleg_improvement_20261201/code_audit_a2.md` | 本审查包 |
| `results/fiveleg_improvement_20261201/dryrun_a2/a2_{grid,monthly,surface,weights}.csv, a2_config.json` | dry-run 玩具产物（独立子目录，不触碰正式产物名） |

`git status --porcelain` 仅显示新增目录 `?? results/fiveleg_improvement_20261201/`；`git diff --check` 干净（exit 0），无任何已跟踪文件改动。生产文件（holdings_ledger.py / exp_combo_methods.py / data_loader.py / fiveleg_variant_utils.py 等）**零改动**。a2 只读 import：`holdings_ledger.combined_net`（+玩具用 Month）、同目录 `p01_baseline`（rf/指标/对齐）、`p03_capital_ledger`（账本/敞口/CapitalConfig）；`exp_combo_methods.{build_legs,rolling_alloc}` 仅全量分支延迟 import。**求解器为纯 numpy 精确活跃集枚举，不依赖 scipy/sklearn**；导入期验证无 scipy/sklearn/data_loader/exp_combo_methods（pyarrow 为 pandas 3.0 自身依赖，非数据管线）。trial_registry.csv 未改动（A2-1 行已由总控登记）。

## 3. 收益语义（核心不变量）
- `ls_net` = `combined_net(books, W)` = **绝对**纯多空 P&L（含10bp交易费、carry 归下月、跨腿同 session 订单净额化）。配权只改 W，不改腿构造；权重变动产生的订单由生产账本自动收 10bp 费（非解析加权腿收益）。
- 总资本映射（p03.build_ledger，每项入账一次）：`total_net = ls_net + cash_interest + proceeds_interest + short_margin_interest + futures_margin_interest − financing_cost − borrow_fee − unborrowable_cost − futures_basis_roll_cost`。rf 净基数 = E−N（全利息开关），dollar-neutral 恰好赚一次 rf。本层**不再**对 ls_net 重复扣 rf/股息/10bp。
- 主指标：总资本 rf 超额标准夏普（ddof=1，实现月 rf）；同时报纯多空口径 sharpe_ls_full 与 deprecated mean/std（p01.stats_block 自带，仅历史对照）。测试验证标准夏普与 deprecated 口径数值不同。
- 玩具不变量（long-only 合成腿，L=1/S=0/F=0）：PB need=0 → B=0、C=0 → total_net=ls_net 精确成立（测试逐 cell 验证），rf 超额仍扣 rf（选参口径不因此退化）。

## 4. 协方差收缩 / 约束求解（审查重点）
### 4.1 PIT 信息集
- t 月权重只用 `legs.iloc[:k]`（形成月标签 <t 的**已实现**日历腿收益）。与生产 `rolling_alloc` 同一可观测性约定：行 k−1 在行 k 的形成日收盘已完整（含上一目标边界 carry）。**旧 alloc_study 用 `iloc[:k-1]`（额外滞后1月）——口径差异如实标注**（§9）。
- 两级收缩（全部 PIT）：S=tail(cov_win=36) 样本协方差（ddof=1）；S1=(1−δ)S+δ·diag(S)；L=expanding 全历史(<t)样本协方差，L1 同样向对角收缩 δ；Σ=(1−γ)S1+γ·L1（γ 默认 0.5，变体 0）。除以 mean diag 为**正标量缩放，不改最小方差解**（测试验证缩放不变性），仅改善数值条件。
- 样本不足（tail 有效行 < min_cov_obs=24，与 rolling_alloc erc/mv 回退约定一致）→ 回退先验权重（测试验证回退=iv）。
### 4.2 约束与求解器
- 问题：min w'Σw，s.t. sum(w)=1，(1−m)·prior ≤ w ≤ (1+m)·prior。prior=滚动 iv（tail vol_win=36 样本 std 倒数归一，生产同约定）或等权（变体）。prior≥0 且 m<1 → long-only 自动满足。prior 和=1 → sum(lo)=1−m<1<1+m=sum(hi) 恒可行。
- **精确活跃集枚举**（纯 numpy）：每维 free/lo/hi 三态，n=5 → 3^5=243 态（先验可行性剪枝）。固定边界变量 wb 后自由变量封闭形式：wf=α·Qff⁻¹1−Qff⁻¹Qfb·wb，α=(s+1'v)/(1'u)，s=1−sum(wb)。KKT 校验：free 梯度相等=λ；lo 处 g_i≥λ；hi 处 g_i≤λ。Σ 收缩后 PD（δ≥0.25）→ 凸问题 KKT 点即全局最优；取目标最小候选。
- 硬校验（失败 raise，不静默回退）：|sum−1|≤1e-8；边界容差 1e-8；目标不劣于先验（先验恒可行）；无 KKT 可行候选 → RuntimeError。
- 交叉验证：2 资产解析手算（binding/interior/宽约束封闭形式 w1=(b−c)/(a+b−2c)）；随机 PD（n=2/3/5，seed 固定）vs **scipy SLSQP**（atol 1e-6，且目标不劣于 SLSQP 解）。
- **强约束的真实副产品（审查者须知）**：m=0.25 时若 n−1 个权重钉在边界，剩余自由权重由 sum=1 完全决定、**与协方差无关** → 紧约束下协方差扰动/未来函数变异可能不改权重（非 bug，是约束主导）。因此 PIT 变异判别力测试用宽约束 m=0.9 保证内点解（测试注释明示）。这也意味着紧约束 cell 的"协方差信息价值"天然受限——复验结论解读时须考虑。
- 禁无约束复杂均值预测（§5）：本实现**不含任何均值项**，纯风险模型。

## 5. 阈值交易（缓冲）与重估日程
- 每 reest（主网格 6 月，变体 12 月）重估 desired；`max_i|desired_i−cur_i| ≤ buffer`（**绝对权重单位**，默认 0.01=1pp）→ 持有 cur；否则采纳。首个有效月无条件采纳。重估间隔内持有目标权重（与 rolling_alloc 同约定：生产账本每月按目标再平衡，漂移再平衡费已含 ls_net）。
- buffer 比较对象是**上期目标权重**（非漂移后实际权重）——语义需裁决（§10）。buffer=0 时 desired 不变也不交易（max|dw|=0≤0）。
- 热身 warmup=60 月（生产约定），所有 cell（含对照）同 warmup 掩码 → 首月建仓口径一致、同窗公平。
- meta 逐月记录 reest/adjusted/max_dw；grid 报 buffer_hold_frac、n_reest、weight_turnover_annual（Σ|Δw|/2 年化）与账本 turnover（含漂移再平衡）两口径。

## 6. 选参样本切分（内 val 外 test，禁测试期选参）
- 主窗实现月 2015-02..2025-12（131月）= **val 2015-02..2020-12（71月）+ test 2021-01..2025-12（60月）**。run_cell 硬校验 val+test 恰好划分主窗（重叠/缺口 raise）。
- 内层：仅用 val 月**总资本 rf 超额标准夏普**（ddof=1，实现月 rf，p03 PB 账本后）在主网格 family="grid"（δ×m 12 cell，prior=iv，γ=0.5）选 (δ,m)。平手裁决：δ 大（强收缩）优先，其次 m 小（紧约束）——保守确定性规则（测试验证）。
- 外层：冻结选中配置，**test 窗评价 + 配对区块 CI vs IV_ROLL 为主结论**；全窗数字=val+test 混合（val 参与过选参），config/selection 中显式标注 `sharpe_full_MIXED`/`REFERENCE`。变体面板（prior=equal×3 / γ=0 / reest=12 / cov_win=60 / buffer 0.00/0.02）与对照只报不选。
- 权重本身逐月滚动 OOS（只用 <t 收益），与选参切分正交：test 月权重不含 test 信息。
- **选参只用 val 的测试**：扰动 test 段腿收益（×3+0.01）→ 全部 cell 的 val 夏普逐位不变（atol 1e-12）、选中配置不变；test 夏普显著变化（判别力）。
- 2015-2025 整体仍属开发历史/伪 OOS（§7）；真正新月份只开封一次（本脚本不涉及）。

## 7. rf 超额口径与 CI
- rf：`Data/ff_factors_daily.parquet` 日度 rf → p01.rf_monthly 自然月复利 → p03.build_ledger 按**实现月**（形成月标签+1）严格匹配；缺 rf 直接 raise。测试验证 realized=formation+1 逐月成立、rf 值与独立 reindex 一致。
- 标准夏普=√12·mean(total−rf)/std(total−rf, ddof=1)（p01.sharpe_excess/stats_block）。测试手算 ddof=1 逐位一致，且与 deprecated mean/std 不同。
- **CI = 配对区块 bootstrap**（block=6，B=2000 默认，seed=3）：同一重抽索引作用于两条总资本 rf 超额序列，统计量=标准夏普差（ddof=1）。**非旧 boot_diff（exp_weight_opt 的 mean/std 口径）**——不复用旧函数。n<2·block → NaN。测试：同序列差=0（atol 1e-12）、分位有序、seed 可复现、短窗 NaN。
- 每 cell 报 ci_test_*（主结论）与 ci_full_*（参考）vs IV_ROLL；另报 sharpe_test/full_minus_ivroll 点估。

## 8. 对照同窗 / 网格 / 运行命令
### 8.1 对照与网格（23 cell）
- 对照 3：**IV_ROLL**（滚动 iv，warmup=60/reest=6/vol_win=36，生产 rolling_alloc 同参数；本地轻量逐行复刻，**全量模式与生产 rolling_alloc 逐位硬对账 atol=0**；= p03_pb 基准路径，软校验复现锚点 sharpe 1.3662483821/cagr 0.0624444039）；**EQUAL**（等权，同 warmup）；**IV_FULL_IS**（全样本 iv，**前视锚点**，family=anchor_is，仅参照，不参与采纳/选参）。
- 主网格 12：δ∈{0.25,0.5,0.75,1.0} × m∈{0.10,0.25,0.50}（0.25=旧实验 75–125%；0.10 更温和；0.50 更宽），prior=iv，γ=0.5，reest=6，buffer=0.01，cov_win=36。
- 变体 8：prior=equal×m{0.10,0.25,0.50}（δ=0.5）；γ=0；reest=12；cov_win=60；buffer 0.00/0.02（参考点 δ=0.5/m=0.25=旧实验规格）。
- **报参数平台**：a2_surface.csv = δ×m×{val,test,full}×{sharpe,cagr_diff,mdd} 长表（非只最优）；有平台才细化（另预注册，本脚本不自动细化）。
### 8.2 命令与资源
```bash
# 玩具（已跑，PASS，不加载CRSP）
py -3.14 -B results/fiveleg_improvement_20261201/test_a2.py        # 50/50 OK, exit 0
py -3.14 -B results/fiveleg_improvement_20261201/a2_minvar.py --dry-run  # ALL PASS, exit 0
# 全量（审查通过后才允许；重任务，串行防OOM）
py -3.14 -B results/fiveleg_improvement_20261201/a2_minvar.py [--spread-bp 50] [--boot-B 2000] [--mix-json 实测.json]
```
- 全量管线：build_legs(books=True) → l5=LEGS 2010+ dropna → iv 复刻 vs 生产逐位对账 → rf 实现月 → pb_capital_config → 23 cell（每 cell rolling 配权 + combined_net + exposure + build_ledger + val/test/full 指标）→ val 选参 → test/full 配对 CI → 曲面 → IV_ROLL 复现 p03_pb 锚点（软校验）→ 落盘。
- 内存/时间：build_legs 峰值约 6–10GB、20–60 分钟（同 p01/p03/a1 估计）；配权层纯 numpy（每 cell ~22 次重估 × ≤243 活跃集 × ≤5×5 求解，秒级）；CI 23 cell×2 窗×2000 次纯 numpy，秒级。**不得与其他全量 CRSP/IPCA 任务并行**（§9）。dry-run <200MB、~30 秒（含 50 例测试同量级）。
- 输出：全量=本目录 a2_*；dry-run=dryrun_a2/。覆盖保护：已存在默认 FileExistsError，须 --force（§9）。Windows GBK 控制台：print 中文+ASCII 数学符号；CSV/JSON utf-8。
- 落盘产物：a2_grid.csv（23行×56列：参数+val/test/full 夏普/CAGR差/MDD+CVaR/最差月/换手两口径/缓冲/融资借券+CI_test/CI_full+delta基准+selected）、a2_monthly.csv（cell×形成月长表：账本全分项+rf/超额/NAV+turnover+逐腿权重）、a2_surface.csv（δ×m×window×metric）、a2_weights.csv（对照+全部 minvar cell 逐月权重）、a2_config.json（version/commit/语义/网格/CI方法/选参协议与结果/ESTIMATE flags/PB锚点/旧实验锚点/资本配置/复现）。

## 9. 与旧实验的差异（复验口径映射，禁止直接比较数字）
| 维度 | 旧（portfolio_opt_20261126） | 新（a2_minvar） |
|---|---|---|
| 腿收益 | 旧账本，部分信号同日收盘成交假设 | build_legs books 时点安全（形成收盘→次日收盘/开盘，carry归下月） |
| 夏普口径 | mean/std 净夏普（无 rf） | 总资本 rf 超额标准夏普（ddof=1，实现月 rf） |
| 资本层 | 无（纯多空） | p03 PB 账本（现金rf/保证金/融资/借券/基差） |
| 历史切片 | iloc[:k−1]（额外滞后1月） | iloc[:k]（rolling_alloc 可观测性约定） |
| 协方差 | 36月样本向对角收缩50%，单级 | 两级：对角 δ 网格 + expanding 长期 γ（默认0.5，变体0） |
| 约束 | 0.75–1.25×iv（SLSQP） | (1−m)–(1+m)×prior，m∈{0.10,0.25,0.50}，prior iv/equal；精确活跃集枚举+KKT |
| 重估/缓冲 | 6月，无缓冲 | 6月（变体12月）+阈值交易 buffer 0.01（变体0/0.02） |
| 选参 | 全窗研究（伪OOS），无内层切分 | val 2015-02..2020-12 选参，test 2021-01..2025-12 冻结评价 |
| CI | 旧净夏普差区块 bootstrap | 总资本 rf 超额标准夏普差配对区块 bootstrap |
| 旧锚点 | +0.248 CI[0.086,0.433]（mean/std） | **不可与新口径直接比较**；config 中 old_experiment_anchor 仅作差异说明 |

## 10. 需审查者裁决的关键假设
1. **收缩率**：δ 网格{0.25,0.5,0.75,1.0}（δ=1=纯对角=逆方差配权，非逆波动）；γ=0.5 向 expanding 长期协方差收缩为**选择**（长期协方差同样向对角收缩 δ，防早期奇异）；cov_win=36 沿用旧实验（变体60）。是否需 Ledoit-Wolf 自适应 δ 作对照（任务书允许固定 δ，本实现选固定网格）。
2. **约束范围**：m=0.25 复刻旧 75–125%；m=0.10 更温和/m=0.50 更宽作平台。prior=iv（trailing36）vs equal。**紧约束副产品**（§4.2）：n−1 权重钉边界时协方差不影响解 → m=0.10 cell 可能退化为"先验的确定性函数"，解读时须注意。
3. **求解器**：精确活跃集枚举（纯 numpy，确定性，无 scipy 依赖）vs 旧 SLSQP——已交叉核对（atol 1e-6）；n=5 规模下枚举完备。失败 raise 不静默回退。是否接受。
4. **缓冲语义**：绝对权重单位 max|Δw|≤0.01（vs 相对变化或 L1 范数）；比较上期**目标**权重（非漂移后实际）；buffer=0 时 desired 不变不交易。默认 0.01 为选择（旧实验无缓冲），敏感性 0/0.02 已含。
5. **选参切分**：val=2015-02..2020-12 / test=2021-01..2025-12 固定切分（非 expanding 走步重选）。val 含 2016-20 弱段与 2020 崩溃；test 含 2022 熊市。平手裁决 δ 大/m 小。全窗数字标注 MIXED 仅参考。是否需补 expanding 重选变体（另预注册）。
6. **资本配置**：PB 15/15 主口径（与 p03_pb/a1 一致）；融资利差 50bp、借券档/mix/不可借/基差继承 p03 ESTIMATE（需实测）；期初名义忽略月内漂移。
7. **历史切片口径**：iloc[:k]（生产 rolling_alloc 约定）vs 旧 iloc[:k−1]——差 1 月信息集，本实现选生产约定；审查者如认为 small 腿 open 时钟需额外滞后，应另行裁决（影响所有滚动法，非 A2 独有）。

## 11. 单元测试清单（50例，全部通过，退出码0）
手算约束最小方差：2资产 binding(.25,.75)/interior(.5,.5)/上界 binding(.625,.375)/宽约束解析 w1=(b−c)/(a+b−2c) / 缩放不变性 / 随机PD n=2/3/5×m{0.1,0.25,0.5} 权重和=1+边界+long-only+目标不劣于先验 / **vs scipy SLSQP 交叉核对** / 坏输入（先验和≠1/负先验/m=0/零对角）raise // 收缩公式手算 (S+diag)/2、δ=0/0.25/1 / 对角保持 / 交替序列封闭形式 var=a²N/(N−1) / **两级长期混合独立 numpy 手算** / γ=0=单级 / 样本不足 None / 坏 δ raise // **PIT：未来腿收益扰动不变过去权重（逐位 atol=0）且未来权重应变** / 协方差与先验只用过去 / **未来窗变异必抓（宽约束内点解，判别力）** / warmup NaN // 缓冲：小变持有/大变采纳/边界相等持有（二进制精确 2^-6）/首月采纳/恒定 desired 不交易/meta.max_dw // **选参只用 val：test 扰动不变选中配置与 val 夏普（atol 1e-12）、test 夏普变** / val 夏普 ddof=1 手算 / 平手裁决 δ大m小 / 仅 grid family / selected 唯一 // 账本：long-only 玩具 total=ls、B=0、C=0、L=1 / **独立库存循环重构 combined_net（atol 1e-12）** / rf 实现月=形成月+1 逐月 / 标准夏普 ddof=1 手算+deprecated 不同 / CAGR/MDD 手算 / n_months=val+test / 错误 expected_n raise / val-test 重叠 raise / 逐月权重和=1 // CI：同序列=0 / 短窗 NaN / 分位有序+seed 可复现 / grid CI 列齐全+IV_ROLL 自比=0 // iv 复刻独立 numpy 手算 / 回退先验=iv / equal 先验 / 配置校验拒 12 类坏值 / 网格 23=3+12+8、id 唯一、δ×m 全覆盖 / 曲面=grid×3窗×3指标 / IS 锚点唯一且标注。

已执行验证：py_compile 两文件通过（exit 0）；test_a2 **50/50 OK（exit 0）**；--dry-run **ALL PASS（exit 0）**，产物落盘 dryrun_a2/ 并抽查（grid 5×56、monthly 180×36、surface 27×5、weights 180×5；选中 MV_D1_M0.25 仅按 val；扰动 run val 夏普逐位不变、test 变、选中不变；CI 同序列=0）；导入期无 scipy/sklearn/data_loader/exp_combo_methods。**未运行全量 build_legs。**

## 12. 提请审查者重点核查
1. §4 PIT：iloc[:k] 切片与 rolling_alloc 约定一致性；两级收缩 expanding 项是否严格 <t；未来扰动/变异测试判别力（含紧约束下协方差无关的真实性质）。
2. §4.2 求解器：活跃集枚举+KKT 的完备性（凸 PD）；硬校验失败 raise；与 SLSQP 交叉核对容差。
3. §6 选参：val/test 划分硬校验；选参统计量=总资本 rf 超额（非 ls、非 mean/std）；test 冻结；全窗 MIXED 标注。
4. §3/§7 收益语义：rf 入账一次；实现月匹配；CI 为 rf 超额标准夏普差（非旧口径）。
5. §8 iv 复刻 vs 生产逐位对账（全量硬闸门）；IV_ROLL 复现 p03_pb 锚点（软校验）；同 warmup 同窗公平。
6. §10 假设裁决项（收缩率/约束/求解器/缓冲/切分/资本配置/历史切片）。