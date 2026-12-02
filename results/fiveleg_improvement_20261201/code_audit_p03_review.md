# P0-3 独立代码审查报告（code_audit_p03_review.md）

审查者：独立子智能体（未参与编写）。日期：2026-12-01。HEAD：7563246。
对象：`results/fiveleg_improvement_20261201/p03_capital_ledger.py`（628行）+ `test_p03.py`（362行）+ 审查包 `code_audit_p03.md`。
参照：`holdings_ledger.py`（combined_net:206 / scaled_core:177 / Month:9）、`p01_baseline.py`、`exp_combo_methods.py`（build_leg_variants:126 / rolling_alloc:303 / _delayed_market:92）、`PRE_REGISTRATION.md` §1/§2/§3 P0-3/§6/§11。

方法：逐行读代码 + 独立合成探针（`C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\probe_p03_review.py`，精确分数手算账本、真实 build_ledger 路径变异注入、第三套净额化实现交叉验证、生产形态五腿 Reg T 可行性、口径量级）。已复跑 `test_p03.py`（29/29 OK，exit 0）与 `--dry-run`（输出到临时目录，ALL PASS，total_net 与仓库 dryrun_p03/ 产物逐位一致）。**未运行全量 build_legs。未修改任何生产文件**（git status 仅 `?? results/fiveleg_improvement_20261201/`；git diff --check 干净）。

## 0. 总判定

**通过，可跑全量。无 P0；无正确性 P1。** 两项 P1 为**全量前必须裁决的口径/运营项**（保证金制度可行性、short_margin_earns_rf 默认值），属研究分歧/配置裁决而非代码缺陷，按预注册§6"研究分歧不阻止（做对照）"处理：建议两版并报后再跑，避免默认配置中途 abort 浪费重任务。P2 共 7 项，记录后可跑。

核心不变量全部独立证实：
- rf 入账一次（净基数=E−N）：代数证明 + 300 组随机名义探针 maxerr 2.2e-16 + 精确分数手算三月锚点。
- 手算锚点独立复核：m1=0.0115425、m2=−0.0045、m3=0.0094，用 `fractions.Fraction` 从第一性原理重算（不依赖 toy_hand_ledger），12 分项×3 月全部 <1e-12 吻合。
- 资本结构恒等式、借券阶梯、融资费、实现月 rf 匹配、exposure_from_books 独立第二实现：全部证实（详见§1-§8）。

## 1. rf 入账一次（审查重点1）——正确，无 P0/P1

- ls_net 语义核实：`combined_net`（holdings_ledger.py:206-252）= gross−internal−charge，纯股票/期货 P&L，**无任何现金 rf 项**；p01_baseline.py:9-13 同口径声明。故 ls_net 是绝对收益，本层加现金 rf **不是重复扣/加 rf**。10bp 交易费已含 ls_net，p03:88 注释明确本层不再扣，代码无二次扣费。✓
- 映射（p03:207-209）：total_net = ls_net + cash_interest + proceeds_interest + short_margin_interest + futures_margin_interest − financing_cost − borrow_fee − unborrowable_cost − futures_basis_roll_cost。四个利息池互不重叠（C / S / m_S·S / m_F·F），融资费 rf 部分作用于 B。✓
- 净 rf 基数恒等式：C+S+m_S·S+m_F·F−B，代入 C=E−L−m_S·S−m_F·F+B（p03:185）→ **E−L+S = E−N**，B 相消，与是否借满无关。dollar-neutral N=0 → 恰好赚一次 rf。探针：300 组随机 (L,S,F,rf) 全开关 maxerr 2.2e-16；m3 净多 N=0.4 基数=0.6 亦吻合。✓
- 开关语义：默认 short_margin=False → 基数 E−N−m_S·S（DN 1/1 时 0.5，探针 net_rf=0.0015=0.003×0.5 ✓）；proceeds=False → 基数 E−N−S（探针=0 ✓）。
- **重复扣 rf 变异必抓？分层回答（探针 B，走真实 build_ledger 路径）**：
  - B1 total 公式错扣 rf、components 正确（模拟真实代码编辑）→ resid_identity=−rf → build_ledger **RuntimeError，抓**。✓
  - B2 total 与 components 一致地错扣 rf → 硬对账过，但映射恒等式测试（test_p03:104-115，从月度列重算）resid=4e-3 → **抓**。✓
  - B3 现金池基数错（C 池混入 S，各列一致）→ 硬对账过、**映射恒等式也过（resid 1.7e-18，空真）**，仅手算锚点抓（diff 3.2e-3）。✓ 套件整体抓，但"硬对账"本身不是独立经济校验（见 P2-1）。
  - 结论：审查包§8"重复扣rf变异必抓"在**套件层面成立**；单靠 build_ledger 硬对账不充分。
- 期货对冲口径澄清（重要，审查包未明说）：`_delayed_market`（exp_combo_methods.py:94）用 `d.ff["mktrf"]`；实测 parquet **mktrf = mkt − rf**（max diff 3.5e-18）。故合成对冲 P&L = hedge×(mkt−rf)，对空头即 −price+(rf−q) = **公平价值期货 carry**，内含 (rf−q)·F 是衍生品基差收益，**不是现金 rf 重复入账**；p03 另加 m_F·F 保证金 rf（现金）与 20bp 基差估计（执行偏差）在经济上各自独立、不重复。p03:23-25 把恒等式限定"无期货时"是正确且必要的_scope_。但"总 rf 收入=rf·E"只对纯现金层成立，含对冲时总 rf 相关收入 = rf·(E−N) + (rf−q)·F − 基差估计；建议审查包/结果报告明示，防止误读（P2-6）。

## 2. 资本结构恒等式（审查重点2）——正确，手算+探针证实

- B=max(0, L+m_S·S+m_F·F−E)（p03:176-177），cap=(1−m_L)·L（p03:178），violation=B>cap+1e-12（p03:179，浮点容差恰当：m3 need=0.6000000000000001 vs cap=0.6 不误报）。✓
- C=E−L−m_S·S−m_F·F+B（p03:185）；margin_actual=(L−B)+m_S·S+m_F·F（p03:187）；C=E−margin_actual 代数恒等。✓
- 资产负债表 E=L+m_S·S+m_F·F+C−B（p03:217，proceeds 资产 S 与空头负债 S 相消）✓。
- 手算：m1 B=0/C=0.24；m2 B=0.5=cap/C=0；m3 B=0.6=cap/C=0，与精确分数探针逐位吻合。借满时 margin_actual=margin_required=m_L·L+m_S·S+m_F·F；未借满时 margin_actual=E≥margin_required（resid_margin_req=cap−B≥0，p03:218）✓。
- 经济合理性：need>0 时借到 C=0 为止（不多借），融资利差>0 下成本最优；Reg T 50/50 下 gross=2 的 DN 账本恰好用满 E（探针 D：B=cap=0.5 无自由现金，边界可行）。✓
- 硬对账 <1e-10（p03:333-335）存在且 dry-run 残差=0；但见 P2-1（resid_identity 同式重言、build_ledger 信任返回列）与 P2-4（缺 isfinite 守卫）。

## 3. 借券费（审查重点3）——正确；不可借近似已如实标注

- borrow_fee = Σ_t (tier_bp/10000/12) × S(1−u) × mix[t]（p03:198-200）。m1 手算 0.0005×0.45×0.5+0.001×0.45×0.5=0.0003375 ✓；默认阶梯 50/150/350 测试 ✓。mix 作用于可借名义（隐含不可借按档比例分布，简化可接受）。
- 不可借 penalty：200bp/年×S×u（p03:203-204），docstring:50、审查包§3.3、_estimate_flags（p03:469-470）均标 **ESTIMATE/近似**，并明示"无法 retroactively 剔除不可借空头（会改 P&L，需上游重建），strict 应 raise"。标注如实。✓
- 量级提醒（P2-7）：u=2%、200bp → 对 S 仅 0.04bp/年，作为费用几乎可忽略；真实不可借风险是**强制回补 P&L**（未建模），penalty 低估尾部。机制验证阶段可接受，结果须带"近似"标签；后续做 u∈{0,0.02,0.05} 敏感性。

## 4. 融资费与期货入账时点（审查重点4）——正确

- financing_cost=(rf+spread/12)×B（p03:196-197），rf 用实现月日复利值，利差简单/12；m2 (0.003+0.001)×0.5=0.002、m3 (0.004+0.001)×0.6=0.003 手算吻合 ✓。无借款零融资 ✓。
- 期货：basis_roll=bp/12×F（p03:205，可负=roll 收益，测试覆盖）；margin_interest=rf×m_F·F（p03:193）。全部与 ls_net 同实现月 accrue（p03:21-22, 298-317），与持仓 t+1 月持有约定一致 ✓。mktrf 公平价值 carry 见§1 澄清，20bp 为额外执行估计，不重复。

## 5. 关键假设裁决（审查重点5，审查包§3/§10）

**P1-B（全量前裁决，非代码缺陷）：short_margin_earns_rf 默认 False。**
- 事实：默认 False（p03:117）→ DN 1/1 净 rf 基数 0.5，只赚半个 rf；True → 基数 E−N=1。代码两态均正确实现且有测试（test_p03:291-302）。
- 裁决依据：PRE_REGISTRATION.md:23 架构 A 明文"五腿/改进多腿+**T-bill抵押品**+组合级风险预算"。空头保证金以 T-bill 抵押赚满 rf 正是架构 A 的题中之义；PB 惯例允许保证金现金放 T-bill。默认 False 是保守下界，但与主架构不一致。
- 影响量级：两态净 rf 基数差 = m_S·S = 0.5（DN 1/1），×rf CAGR≈2%（2015-2025）≈**1%/年 CAGR**，相对 ~5% alpha 重大，直接决定产品 A 主指标，**不得静默单选**。
- 建议：**两版并报**——True 为架构 A 主口径（与预注册§2 一致），False 为保守敏感性下界；_estimate_flags 已标 ASSUMPTION ✓。若只许一版，默认应改 True 并附 False 对照。 heavy 运行串行，两版共用同一次 build_legs 敞口即可（build_ledger 是轻层）。

**P1-A（全量前裁决，运营/口径）：默认 Reg T 50/50 + raise 对生产账本边界不可行。**
- 机制：violation ⟺ margin_required=0.5(L+S)+0.1F>1 ⟺ gross>2−0.2F。生产各腿 decile gross=2（holdings_ledger:47），iv 权重和=1（exp_combo_methods:319）→ 净额化前 gross=2；core lev=(0.12/σ).clip(upper=1.5)（exp_combo_methods:139,242）可 >1，期货保证金 0.1F>0。跨腿净额化会降 gross，但**是否降到 2−0.2F 以下逐月不定**。
- 探针 D（生产形态五腿：core lev1.3+hedge、gross2.18、F0.045）：默认配置 **ValueError raise**（need 0.6395>cap 0.545）；PB 组合保证金 m_L=m_S=0.15 可行（B=0.258）。gross=2 无期货无 lev 恰好边界可行。
- 后果：全量重任务（20-60 分钟）可能在 build_ledger 中途 abort；且"Reg T 不可融资"本身可能是合法研究发现，不应以崩溃形式偶然发现。
- 建议（预注册式事前决定，三选一）：(a) 保持默认 raise，若触发则把"Reg T 不可行"作为结论落盘，再以预注册的 PB 组合保证金配置（m_L=m_S=0.15，标 ESTIMATE/ASSUMPTION）重跑，两版并报；(b) 直接以 PB 组合保证金为机构主口径、Reg T 为对照；(c) 若坚持 Reg T，先小样本核净额化后 gross 路径再定。**不建议 warn 截断作主口径**（见 P2-3 负现金缺陷）。

**proceeds_earns_rf=True（p03:116）**：机构 rebate=rf−借券费，与架构 A 的 PB 框架一致，保留为主口径；零售零息 False 作敏感性。小盘档 350bp>rf → 负 rebate 符合 hard-to-borrow 现实。建议补入 _estimate_flags（P2-5）。

**估计常数标注核查**：short_mix/unborrowable_frac/penalty/basis/spread/margin_futures 逐项 ESTIMATE ✓（p03:466-476 + config JSON 实测含 8 键）；short_margin 开关/notional_basis 标 ASSUMPTION ✓。**缺口**：borrow_tiers_bp 费率虽任务书给定，但**大/中/小市值档边界全仓库未定义**，short_mix 实测前必须先定义（如 CRSP/NYSE 市值分位）；proceeds/futures_margin 开关未入 flags（P2-5）。审查包§3.5"实测前只能作账本机制验证、不能作可投资结论"定位恰当 ✓。

## 6. 口径（审查重点6）——已声明，量级可接受（P2-6）

- rf 实现月匹配：p03:298-302 `idx.to_period("M")+1` 与 p01.align_realized:97-102 完全同口径；缺 rf 即 raise ✓；toy 形成 2015-01/02/03→rf 0.002/0.003/0.004 逐位验证 ✓。主窗 Period 比较掩码 + EXPECTED_N=131 硬校验（p03:594-599）继承 p01 P1 修复 ✓。
- 年化 bp/12 简单 vs rf 日复利：探针 E，350bp 档 simple/12 与月复利差 **0.458bp/月**（≈5.5bp/年 on notional，相对 350bp 费率为二阶小量）；rf 2%/年日复利(21d) vs /12 差 0.013bp/月（可忽略）。费用按市场惯例简单 accrual 可接受，差异已声明 ✓。
- 期初名义忽略月内漂移（p03:44,120）：ls_net 本身按日漂移计（生产账本），费用按期初名义——口径不一致但已声明。量级示例：空头月内涨 10% → 借券费低估 2.92bp/月（小盘档）；**偏差与压力月正相关**（崩盘月空头膨胀），方向保守性不定。机制验证阶段可接受；后续可用日均名义精化。
- small 腿 open 时钟名义在形成日收盘即计入资本占用（~1 天时点差），二阶小量，并入 P2-6 记录。

## 7. 测试质量（审查重点7）——29/29 通过，锚点独立复核成立；两处弱点

- 复跑 `py -3.14 -B test_p03.py`：**Ran 29 tests, OK, exit 0** ✓（与审查包§8 清单逐一对应，计数=29 核实）。
- 手算锚点 m1=0.0115425/m2=−0.0045/m3=0.0094：审查者用精确分数独立重算（探针 A），**三月 total 与 12 分项全部吻合**，锚点非循环论证 ✓。toy_hand_ledger 本身不调用 ledger_month ✓。
- 非空真核心测试：手算全分项、build_ledger vs 手算+实现月 rf、映射恒等式、未来扰动不变过去（含 NAV）、rf 缺失报错、Reg T binding/raise/warn、跨腿净额化、ddof=1 夏普手算——均实质断言 ✓。
- **P2-2（弱点，探针 B4 实证）**：`test_ls_not_excess_no_rf_subtracted_inside`（test_p03:117-124）断言 total>0.0074；正确值 0.012，其声称要抓的"再扣 rf"变异值 **0.009 仍 >0.0074 → 该测试抓不住自己声称的变异**。套件层面双扣 rf 仍被映射测试+锚点抓（§1），故不升级。建议改 assertAlmostEqual(total, 0.012, places=12)。
- **P2-1（硬对账重言）**：resid_identity=total_net−components 为**同一表达式两次书写**（p03:207-215），正常路径恒=0；build_ledger 硬校验读的是 ledger_month **返回的 resid 列**（p03:325-335），不从月度表独立重算。探针 B1b：事后篡改 total 而 resid 列陈旧 → 不抓。真实代码内公式分歧会抓（B1 ✓），但"逐月硬对账"的独立性弱于审查包§6 措辞。建议 build_ledger 从列重算 total−Σ分项，并保留手算锚点为第一守卫（现已足够强）。
- 覆盖缺口（P2 建议，不阻塞）：warn 负现金无测试；mix_* 列 NaN 无测试；short_mix 校验失败无测试。

## 8. exposure_from_books 独立第二实现（审查重点8）——正确，交叉验证通过

- 净额化：(clock,name) 字典累加（p03:265-267）vs combined_net 的 pd.concat.groupby(level=[0,1]).sum()（holdings_ledger:225,233）——**独立实现，约定一致**；clock 回退表达式 p03:265 与 holdings_ledger:223 逐字相同 ✓。
- index_future 单列 F=|v|（p03:272-273），不分时钟；其余正/负分列 L/S ✓。scaled_core:197 注入该键，股票 permno 无冲突 ✓。
- 探针 C（随机 3 腿×4 月、重叠名、双时钟、含期货）：与**第三套 groupby 实现** L/S/F maxdiff<1e-12；ls_net 与 combined_net **逐位相等**（直接取 det，避免分歧的设计正确）；同腿反向同名净额=0；**异时钟同名不净额**（L=S=0.35 保留）✓；缺腿月 combined_net 先 raise（无静默丢月；p03:268-269 的 ok=False 跳过为不可达死代码，无害）✓。
- 全零权重行：combined_net 计清算费、exposure L=S=F=0，一致 ✓。NaN 权重行双方同跳过 ✓。

## 9. P0/P1/P2 清单（证据汇总）

| 级别 | 编号 | 判定 | 证据（file:line / 探针） |
|---|---|---|---|
| P0 | — | **无** | rf 一次/恒等式/实现月/净额化/锚点全部独立证实 |
| P1 | P1-A | 默认 Reg T 50/50+raise 对生产账本边界不可行，全量可能中途 abort；**事前裁决保证金制度**（建议 Reg T 与 PB 0.15 两版并报） | p03:176-184；exp_combo_methods:139,242,319；holdings_ledger:47；探针 D（gross2.18→raise；0.15→可行） |
| P1 | P1-B | short_margin_earns_rf 默认 False 与架构 A"T-bill抵押品"不一致，影响 ~1%/年 CAGR；**裁决：True 主口径+False 保守对照（两版并报）** | p03:117；PRE_REGISTRATION:23；审查包§3.1/§10.1；探针 A（基数 0.5 vs 1） |
| P2 | P2-1 | resid_identity 同式重言；build_ledger 信任返回 resid 列，硬对账非独立经济守卫（一致错基数仅手算锚点抓） | p03:207-215,325-335；探针 B1/B1b/B2/B3 |
| P2 | P2-2 | test_ls_not_excess 阈值 0.0074 过松，变异值 0.009 漏抓（套件层面仍抓） | test_p03:117-124；探针 B4 |
| P2 | P2-3 | warn 截断后 C<0 按 −rf 计息、无利差/无守卫；p03:184 注释"下方校验"不存在 | p03:184-185,190；探针 D（C=−0.02） |
| P2 | P2-4 | 硬校验缺 np.isfinite 守卫（对比 p01:368）；NaN mix_* 列静默产出 NaN total（pandas max skipna） | p03:169,333-335；探针（total_net[0]=nan, recon max=0.0）；默认全量路径不可达 |
| P2 | P2-5 | ESTIMATE/ASSUMPTION 标注缺口：市值档边界未定义；proceeds/futures_margin 开关未入 flags | p03:107-118,466-476；审查包§3 表 |
| P2 | P2-6 | 口径差已声明、量级二阶：bp/12 vs 复利 0.458bp/月@350bp；期初名义漂移（压力月相关，示例 2.92bp/月）；small 腿 ~1 天时点差；**mktrf 对冲内含 (rf−q)·F carry 应在报告明示**（非现金 rf 重复） | p03:43-44,120；exp_combo_methods:94；parquet 实测 mktrf=mkt−rf；探针 E |
| P2 | P2-7 | 不可借 penalty 为费用近似（已如实标注），强制回补 P&L 尾部风险未建模；量级 0.04bp/年 on S 极小 | p03:50,203-204,469-470；审查包§3.3 |

## 10. 全量放行结论与前置建议

**结论：通过，可跑全量**（预注册§6 顺序：本审查即"派独立子智能体审查"环节）。无未来函数/标签穿越/错误成交时点/收益现金重复计算/训练测试污染/错误映射/维度错位类 P0/P1 正确性缺陷；生产文件零改动核实。

前置（不阻塞代码，阻塞"单版静默跑"）：
1. 裁决 P1-A 保证金制度与 P1-B short_margin 默认，**预注册两版并报**（建议主口径：架构 A = T-bill 抵押 short_margin=True + 机构保证金制度；对照：保守 False + Reg T 严格）。两版共用同一次 build_legs 敞口，build_ledger 轻层重算即可，heavy 任务仍串行。
2. 若默认 Reg T 版触发 violation：按事前决定把"Reg T 不可融资"作为发现落盘，再跑 PB 版；勿临时改 policy 掩盖。
3. 结果定位：估计常数实测前仅"账本机制验证"，不得作可投资结论（审查包§3.5 已声明，维持）。
4. P2 择机修复（建议优先 P2-2 紧断言、P2-4 isfinite 守卫、P2-1 build_ledger 列级重算、P2-5 补标注/定义市值档边界），均不阻塞本次全量。

探针与复跑产物：`C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\probe_p03_review.py`、`...\dryrun_p03_review\`（临时目录，未触碰仓库正式产物）。仓库 dryrun_p03/ 产物抽查：total_net=[0.0115425,−0.0045,0.0094]、rf=[0.002,0.003,0.004]、残差全 0，与本次复跑逐位一致。