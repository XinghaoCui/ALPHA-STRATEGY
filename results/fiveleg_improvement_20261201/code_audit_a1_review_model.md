# A1 独立代码审查（路2：模型 / 波动估计 / 选参 / 统计归因）

审查对象：`results/fiveleg_improvement_20261201/a1_target_vol.py`（996行）+ `test_a1.py`（590行，48例）+ `code_audit_a1.md`
参照：`momentum_targetvol.py:110`（realized_vol）/ `p01_baseline.py`（指标）/ `p03_capital_ledger.py`（账本）/ `fiveleg_variant_utils.py:102`（日频代理）/ `exp_combo_methods.py`（生产管线）/ `holdings_ledger.py:206`（combined_net）
协议：`PRE_REGISTRATION.md` §1 口径 / §4 第二批 A1 / §6 审查闸门 / §7 纪律 / §8 样本统计多重试验 / §9 并行资源 / §11 禁止
方法：逐行核 + 独立合成探针（手算 EWMA/std/ expanding / 盈亏平衡 / 指标 / 敞口线性，numpy/纯Python 第二实现，不复用被测代码路径）+ 运行 test_a1（48/48 OK）+ dry-run（ALL PASS exit 0）+ 34-cell 全网格 in-memory 复算。探针脚本置于仓库外临时目录，未改任何仓库文件、未跑全量 CRSP。
环境：py 3.14.4 / pandas 3.0.3 / numpy 2.4.6。HEAD 7563246。

## 总判定：**通过（PASS）**

- **P0 = 0，P1 = 0**。未发现未来函数 / 标签穿越 / 收益现金重复入账 / 错误成交时点 / 维度错位 / 测试期选参（代码层）。
- **P2 = 9**（防御性加固 / 文档精度 / 测试完备性 / 结果阶段指引），记录后可跑，不阻止全量。
- 5 波动估计器、融资盈亏平衡（算术+几何）、指标口径、压力期标注、缓冲敏感性、34-cell 稀疏网格均经独立手算复核一致。
- 审查者裁决项（audit §11：PB/RegT 制度、代理近似、嵌套杠杆、stress_max 解释、EWMA halflife/λ 敏感性）属**研究决策**而非正确性缺陷，按 §6「研究分歧不阻止」交主 Agent 裁决，不阻止运行。

---

## 逐项核查（file:line + 证据 + 判定）

### 1. 波动估计器（5个）—— 正确，P2×3

实现 `realized_vol_daily` a1:195-232。PIT 核心 `hist = s.loc[:t]`（a1:214，严格 ≤t）；`s = daily.dropna().sort_index()`（a1:207）；索引严格递增校验 a1:209-210；min_obs=60 闸门 a1:215-217（与生产 `momentum_targetvol.realized_vol:114-117` 同约定）。

| 估计器 | 代码 | 公式 | 独立复核 |
|---|---|---|---|
| window | a1:224 | `tail(window).std(ddof=1)*sqrt252` | == numpy `np.std(hist[-w:],ddof=1)*sqrt252`，w∈{60,126,252} 全 PASS（atol 1e-12）；与生产 momentum_targetvol:118-119 逐字一致 |
| ewma | a1:219 | `hist.ewm(halflife=63,adjust=True).std().iloc[-1]*sqrt252` | == numpy 偏差校正加权 std：`var=Σw(x-μ)²/(Σw-Σw²/Σw)`，w=(1-α)^(n-1-i)，α=1-0.5^(1/63)。maxdiff **5.55e-17** PASS；且 ≠ 有偏变体（判别力 PASS） |
| max_short_long | a1:221-222 | `max(tail60.std,tail252.std)*sqrt252` | == numpy 逐点 max PASS |
| stress_max | a1:227-228 | `base.expanding(min_periods=1).max()` | == 纯Python expanding max PASS；非递减（ratchet）PASS |
| shrink | a1:229-231 | `(1-λ)base+λ*base.expanding().mean()`，λ=0.5 | == 纯Python 0.5base+0.5expmean PASS |

PIT 证伪：未来日收益 ×9 扰动（>dec[1]），**全 5 估计器**过去 sigma 不变（atol=0 rtol=0 PASS）；与 test_a1:97-106 一致。代理收益本身 PIT：`daily_returns_from_targets(execution_lag=1)`（fiveleg_variant_utils:102-148）形成 f→执行 f+1→f+2 起 earning，sigma_hat_t 所用 ≤t 收益全部来自 <t 形成的 target，无同日决策污染。生产 core 腿亦用同一代理法（exp_combo_methods:240-241），方法论一致。

- **P2-1（防御性，已证伪确认）**：`realized_vol_daily` 不校验 `decisions` 单调递增（a1:211 仅转换）。stress_max/shrink 的 expanding 按**输入顺序**累积。探针：低波早期+高波晚期，decisions=[late,early] 乱序 → stress_max(early)=0.095627 被未来 late 污染（PIT 正确值 0.015938），**leak=True**；排序后 early=0.015938 正确。实际管线 formations=exp_base.index 恒有序（rolling_alloc 索引有序 + build_ledger a1/p03:296-297 严格递增校验），故**交付路径无前视**。建议加 `decisions.is_monotonic_increasing` 断言加固。非 P0/P1（无实际未来函数）。
- **P2-2（文档精度）**：stress_max「历史最差窗」= **月末采样** trailing 窗之 expanding max，非逐日滚动窗穷举最差；且 sigma 非递减 → **单向去杠杆棘轮**（波动飙升后即使回落也不再加杠杆）。探针构造月中尖峰未触发低估（月末窗恰好捕获），但语义应在文档写明，结果阶段须把 stress_max 的低 mean_leverage/低 CAGR 解释为「一次性风险削减」而非「劣 alpha」。
- **P2-3（文档精度）**：EWMA 用 pandas 默认 **bias=False 均值调整加权 std**（分母 Σw-Σw²/Σw），非 RiskMetrics 零均值有偏 EWMA；shrink 是向**自身波动历史均值**收缩（vol-of-vol 平滑），非 Ledoit-Wolf 协方差收缩。两者均为合理选择，建议文档点明口径以免误读。halflife=63 / λ=0.5 为 ASSUMPTION（audit §11.1e 已列敏感性需求）。

### 2. 选参纪律 —— 合规，P2×1

- 稀疏网格 `default_cells` a1:528-548：**34 = 1 基准 + 27 主网格 + 4 变体 + 2 缓冲**。探针 in-memory 复算：grid 34 行、family 计数 27/4/2/1、id 唯一、(target,cap,window) 全覆盖 PASS（与 test_a1:562-574 一致）。
- 先验 a1:118-121：target{5,7.5,10%}×cap{1.5,2,2.5}×window{60,126,252}，参考点 7.5/2/126。粗网格先行、**不自动细化/不自动选优**（a1:72，audit §7「细化须另预注册」）。
- 曲面报告 `SURFACE_METRICS` a1:551-552 + run_grid a1:588-595：surface = 27 grid × 5 指标 = **135 行**（探针 PASS），报邻域非只最优，符合 §8。
- 基准先行算 delta（sharpe/cagr/mdd/geo_excess minus base，a1:580-584），所有 cell 同窗同 rf 同账本配置，公平对比。
- **无测试期选参（代码层）**：脚本只跑固定预注册网格并报曲面，不 rank-and-pick。全网格跑在开发窗 2015-2025（§7 定义为「开发历史/伪OOS」，audit §10 如实标注）。
- **P2-4（结果阶段指引）**：A1 未实现 §8 多重试验校正（DSR/BH-FDR/配对区块 bootstrap/子期）。34 cell 同窗比较属探索曲面；**任何采纳须另经 §8 走步/确认 + 多重校正**，不得在本窗直接选最优 34 之一采纳。A1 假设是「杠杆放大既有 alpha、夏普≈不变」的机制验证，非新 alpha 发现，多重性压力较小，但 CAGR 改善声明仍需子期/校正支撑。

### 3. 融资盈亏平衡 —— 正确，P2×1

`financing_breakeven` a1:323-365。线性前提 `total(spread)=total0-(spread-spread0)/120000×B`（月度利差=bp/10000/12=bp/120000，p03:143-145/196-197）。

- **算术封闭** a1:341 `spread0+120000*mean(excess0)/mean(B)`：独立合成（B=[.3,.5,.4,.2]，非 toy）手算 1892.8571 == 函数 1892.8571 PASS。
- **几何二分** a1:343-364：geo_excess_cagr=0，区间[-2000,30000]bp，60 次。独立 200 次二分求 `prod(1+tot)=prod(1+rf)` 根 1890.1625 == 函数 1890.1625 PASS；geo<arith（波动拖累）PASS；geo 对利差单调递减 PASS；报出根处 geo_excess≈0（<1e-9）PASS。
- **B 与利差无关**（线性前提）探针：build_ledger spread0 vs +600bp → borrowing 逐月不变 PASS；total_net 差 == -(600/120000)*B（atol 1e-12）PASS。
- 边界：mean(B)=0→NaN+note（a1:337-339）PASS；负超额→be<spread0（a1:341，test:320-326 -120bp）PASS。
- 破产哨兵 a1:345-346（1+tot≤0→-1.0）保证二分方向一致、避免负底分数幂 NaN；探针深负超额/微借款两极端触发 bracket 端点+note（见下）。
- **P2-5（稳健性/解读）**：(a) 几何 be 可为**删失 bracket 端点**（深负超额→geo=-2000 note `geo_excess<=0_even_at_-2000bp`；微借款巨超额→geo=30000 note `geo_excess>0_even_at_30000bp`），非真根，结果阶段须读 `breakeven_note`。(b) 算术 be 在 mean(B) 极小但非零时爆炸（探针 57,600,050bp），数学正确、经济含义=「融资几乎无关」，建议对超阈值 be 加标注。bracket 端点/破产哨兵路径**未被单元测试覆盖**（探针已补验，行为正确）。

### 4. 指标口径 —— 正确，P2×1

run_cell a1:467-468 调 `p01.stats_block`；rf 实现月 p03:298-302（label+1）。

- 标准夏普 `sqrt12*mean(r-rf)/std(r-rf,ddof=1)`（p01:121-126）：探针纯 numpy 手算一致 PASS；test_a1:339-349 纯 Python mean/var 手算 + deprecated mean/std 必不同 PASS。
- CAGR `prod(1+r)^(12/n)-1`（p01:116-118）PASS；**MDD 含起始 1**（p01:136-139 `cummax.clip(lower=1)`）：探针首月 -0.05 → mdd=-0.0507 立即计入 PASS；CVaR95/99（p01:142-147 ≤分位尾部均值）PASS；worst_month=min PASS；longest_recovery 含起始 1（p01:150-162）。
- 同窗无杠杆基准对比：BASE cell k=1（a1:429-436），全 cell 同 131 月 mask（a1:459-463，Period 比较避免纳秒边界），delta 列齐全 PASS。toy 实证：BASE total_net 全正→mdd=0 真实（探针 mdd_hand==mdd_grid），非硬编码。
- **P2-6（完备性）**：grid 报 mean_gross 但缺 mean_net_exposure / 市场β / FF风格 / 容量（§1 清单）。β/风格由基准继承（P0-4 已归因），杠杆按比例放大β，overlay 实验可接受；结果阶段如需完整 §1 清单应补 net 敞口与β缩放说明。

### 5. 压力期 —— 正确，P2×1

`STRESS_WINDOWS` a1:126-132：2008-09_2009-06 / 2020-02_2020-06 / 2022-01_2022-12（pre_registered）+ 2015-08_2016-02 / 2018-10_2018-12（supplementary）。`stress_rows` a1:376-412 实现月口径选择。

- **2008 OUT_OF_SAMPLE 如实标注**：a1:387-388 `OUT_OF_SAMPLE_books_start_2010`，n_months=0；探针 34 cell 全部 2008 行含 OUT_OF_SAMPLE PASS；dryrun_a1/a1_stress.csv 第2/7/12行一致。不伪造。
- 逐窗报 mean_leverage / financing_cost_sum/mean / borrow_fee_mean / cum_total / geo_excess / mdd_window / worst_month / breakeven_arith（a1:398-410）PASS。
- 实现月选择正确：test_a1:407-423 2020 窗 5 月（形成 2020-01..05→实现 02..06），mean_leverage 取对应形成月 k PASS。
- **P2-7（解读）**：`mdd_window=p01.max_drawdown(sub)`（a1:407）为**窗内局部** MDD（窗首 NAV 重置 1），若进入窗时已水下则低估真实回撤；test 名 `test_stress_mdd_window_local` 已披露。结果阶段须注明局部口径。另：压力窗杠杆为**危机前**低波→高杠杆（PIT 诚实，月度调整滞后），2020-02 崩盘月承受事前杠杆，非前视减仓——正确行为，结果解读须说明。toy 3 月不重叠任何压力窗→全 n_months=0（dryrun 一致），全量将填充 2020/2022/补充窗。

### 6. 统计归因 —— 框架正确、列齐全，P2×1

- audit §1 明确：「杠杆同比例放大收益与波动，夏普近似不变，代价=绝对回撤放大+融资/借券成本」→ **风险缩放（放大既有 alpha），非新 alpha**，框架正确。
- 归因列齐全：sharpe_total_minus_base / cagr_total_minus_base / mdd_total_minus_base / geo_excess_minus_base（a1:580-584）；financing_drag_bp_on_equity（a1:505）；borrow_fee_annual（a1:504）；sharpe_ls vs sharpe_total（纯多空 vs 总资本，a1:490-491）；ls_gap_vs_k_base_mean_abs（非精确 k 倍信息项，a1:513）。
- **toy 实证归因**（dryrun_a1/a1_grid.csv 第3行 + 探针）：k=2.5 → cagr_total_minus_base **+0.1111**、sharpe_total_minus_base **-0.1713**、financing_drag **261bp**、ls_gap 5.2e-05。即 CAGR 升、夏普降（融资拖累）→ **纯风险缩放，无新 alpha**，机制与假设一致，列能区分。
- **P2-8（结果阶段指引）**：无显式「k×base 无融资反事实」列以干净分离融资拖累与杠杆效应（可由 sharpe_ls/sharpe_total/base 重构）。结果阶段须明确：改善来源=风险缩放 vs 波动择时风险管理效应 vs 融资拖累，**不得声明新选股 alpha**；并计入**嵌套杠杆**（core 内部 target-vol lev≤1.5，exp_combo_methods:240-245 确认；组合帽作用于权重，core 有效敞口可>k，audit §11.5 已列裁决）。

### 7. 缓冲敏感性 —— 正确

- band 0.00/0.10/0.20 参考点 cell（a1:546-547）+ 主网格 band 0.10。相对语义 `|d-k_prev|≤band*k_prev`（a1:251），warmup 1.0 参与首月缓冲（a1:243/256）。
- 探针/test：手算序列 sigma=[.05,.052,.08,.075]→k=[1.5,1.5,0.9375,0.9375]（test:140-149）；band0 恒调（test:151-157）；band.2 持有 13.8%（test:159-168）；相对语义 k_prev2.0 desired1.9 持有/1.7 调（test:170-176）全 PASS。
- buffer_hold_frac（a1:489）/ lev_turnover_annual（a1:488）报告 PASS。sigma≤0/NaN→warmup k=1 valid=False（a1:247-248）探针 PASS。

### 8. 测试质量 —— 良好（48/48 PASS，dry-run ALL PASS exit 0），P2×1

- 运行复核：`py -3.14 -B test_a1.py` → **Ran 48 tests OK**（exit 0）；`a1_target_vol.py --dry-run`（临时目录）→ **ALL PASS exit 0**。产物形状探针：grid 34×52 / monthly 102×37 / stress 170×14 / surface 135×5，与 audit §8 声明一致；dryrun_a1/a1_grid.csv（3×52）BASE be_arith=NaN note=no_borrowing、TOY75C25 regT=3、sharpe 3.7300/3.5586 与新跑一致。
- 强测试：盈亏平衡封闭形式 + **在 be 利差处重建账本 mean excess=0**（test:294-299）+ 几何根重建 geo≈0（test:301-311）；夏普 ddof1 纯 Python 手算 + deprecated 必不同（test:339-349）；CAGR/MDD numpy 手算（test:357-367）；PIT 全 5 估计器（test:97-106）；变异未来窗必抓（test:116-125）/ 只缩多头必抓（test:211-217）；变波动 regime 判别力（test:487-516，非常数序列，避免空真）。**未发现空真测试**。
- **P2-9（测试完备性，探针已补）**：(a) EWMA 仅测正性/PIT（test:444-451），**未手算数值**——探针补验偏差校正加权 std 一致；(b) stress_max/shrink 用**同一 pandas 算子**复核（test:462-477，半同义反复）——探针用纯 Python expanding 独立验证；(c) 几何 bracket 端点/破产哨兵、(d) sigma≤0 守卫、(e) 乱序 decisions、(f) proxy_monthly_check、(g) regT 诊断 F≠0（toy F=0）均未单测——探针补验：F≠0 敞口线性 PASS、bracket/哨兵行为正确、乱序确认 P2-1 防御缺口。建议补这些用例。

---

## 独立探针汇总（仓库外临时目录，未改仓库文件）

41/42 初轮 PASS（唯一 FAIL 为探针自身设计缺陷：乱序数据未触发 leak）；probe2 修正后**确认乱序防御缺口存在**（leak=True），并验证：toy MDD=0 真实（total_net 全正）、stress_max 月末采样语义、盈亏平衡 bracket 端点+note、B 与利差无关。关键手算一致性：

- EWMA == numpy 偏差校正加权 std（maxdiff 5.55e-17）
- window/max_short_long/stress_max/shrink == numpy/纯Python 第二实现（atol 1e-12）
- 盈亏平衡算术 1892.8571 / 几何 1890.1625 == 独立封闭/二分
- 夏普 ddof1 / CAGR / MDD含起始1 / CVaR95 == numpy
- 敞口 L/S/F 对 k 线性（含 F≠0）；total_net 差 == -(dspread/120000)*B
- 34-cell 全网格 in-memory：family 27/4/2/1、surface 135、stress 170、2008 全 OUT_OF_SAMPLE、delta/financing_drag/regT/ls_gap 列齐全

## P2 清单（记录后可跑，不阻止）

1. realized_vol_daily 加 decisions 单调递增断言（乱序 stress_max/shrink 会前视；现调用方恒有序，交付路径安全）。
2. 文档写明 stress_max=月末采样窗 expanding max + 单向去杠杆棘轮；结果阶段据此解读。
3. 文档写明 EWMA=pandas bias=False 均值调整加权 std（非零均值 RiskMetrics）；shrink=向自身波动历史均值收缩（非协方差收缩）。
4. 采纳须另经 §8 走步/确认 + DSR/BH-FDR/配对 bootstrap/子期；不得本窗选最优 34 之一直接采纳。
5. 几何 be 删失端点须读 breakeven_note；算术 be 微借款爆炸建议标注；补 bracket/哨兵单测。
6. grid 补 mean_net_exposure；β/风格/容量由基准继承须说明（§1 清单）。
7. mdd_window 为窗内局部口径须注明；压力窗杠杆=危机前事前杠杆（PIT 诚实）须解读。
8. 结果阶段显式分离风险缩放/波动择时/融资拖累，不得声明新选股 alpha；计入嵌套 core 杠杆。
9. 补单测：EWMA 手算值、stress_max/shrink 纯 Python expanding、sigma≤0 守卫、乱序 decisions、proxy_monthly_check、regT F≠0。

## 审查者裁决项（研究决策，非正确性缺陷，交主 Agent，§6 不阻止）

audit §11 已如实列出：(1) 代理 small next_open→next_close ≤1日近似（仅 sigma，corr<0.90 WARN 信息项 a1:930-931）；(2) sigma 基于无杠杆基准（无反馈）vs 杠杆后自身波动；(3) **PB 15/15 主口径 vs Reg T 50/50**（RegT 下帽 2.0/2.5 超限，本实现 PB 为主 + RegT 仅诊断 a1:368-373，探针 k2.5→3月超限/k1→0 一致；PB 可行性 k≲6.04，帽 2.5 安全）；(4) stress_max 历史最差窗解释；(5) 嵌套杠杆帽语义；(6) 融资利差 50bp/借券档/mix/不可借/基差继承 p03 ESTIMATE（需实测，盈亏平衡已报）；(7) 2008 不在样本（books 自 2010、组合自 2015-01）。

## 结论

A1 模型/波动估计/选参/统计归因实现**正确且 PIT 安全**，收益语义（权重缩放过生产 combined_net、资本层 rf 入账一次、敞口线性硬校验 a1:452-455）与 p01/p03/生产管线一致，盈亏平衡两口径经独立手算复核，指标口径合规，压力期 2008 如实 OUT_OF_SAMPLE，稀疏网格报曲面非只最优，归因框架明确区分风险缩放与新 alpha。**P0=0 / P1=0 / P2=9，通过**，可按 §6 在主 Agent 裁决研究假设后启动全量（串行防 OOM，§9）。P2 为加固/文档/结果阶段指引，不阻止回测。

（ housekeeping 备注：trial_registry.csv 有两条 A1-1 记录（行6含「收缩/保证金」、行13较简），建议合并为一条 canonical，非正确性问题。）