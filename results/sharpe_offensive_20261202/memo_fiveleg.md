# 五腿策略资本化 PB 夏普攻坚：改进假设备忘录

日期：2026-12-02｜范围：只读调研与轻量 CSV 汇总；**未运行 CRSP/Compustat 重活、未启动任何新回测**。本文件只提出假设与验证设计，不宣称新结果。

## 0. 研究裁决与目标函数

### 0.1 唯一目标

在相同本金、相同交易时点、相同成本与保证金账本下，最大化 2015-02 至 2025-12 共 131 个实现月的**资本化 PB 标准夏普**：

\[
S=\sqrt{12}\frac{\operatorname{mean}(r^{total}_{net,t}-rf_t)}{\operatorname{std}(r^{total}_{net,t}-rf_t,ddof=1)}.
\]

同时报告超额 CAGR、MDD、CVaR95/99、换手、借券/融资/保证金成本。不得用纯多空 P&L 的 mean/std 或对纯 P&L 机械减 rf。PB 与 Reg T 必须并列；PB 主结论不能掩盖保证金制度依赖。

### 0.2 已有证据（不是本次新实验）

| 事实 | 证据与含义 |
|---|---|
| 旗舰 PB 夏普 1.366248，CAGR 6.24%，MDD −3.57% | `fiveleg_improvement_20261201/RESULTS.md`、`leave_one_out.csv` |
| LOO：core +0.313、ipca +0.487、wq40Q +0.053、small −0.157、neissQ −0.096 | 正数=剔腿后夏普下降；core 是主选股引擎，ipca 是最大协方差/分散来源 |
| IPCA 的 predictive R² 为负；仅 mu 或仅对角协方差均明显差于完整协方差 | IPCA 应继续作风险模型，不应改成收益预测引擎 |
| A1 目标波动最佳仅 +0.009；A2 最小方差 test +0.249 但波动 −20.6%、超额 CAGR 牺牲约 0.66pp/年 | 两者主要是风险缩放/去风险，不能称新 alpha |
| B4 short_filter 五腿 +0.0946，但 core standalone 1.0458→0.9259 | 质量过滤是风险/分散渠道；long_boost、二维排序、不对称版均伤 |
| RP2 高 MAX/IVOL 空头筛全伤，max_q90 仅 −0.0010 | 高 MAX 很可能是好空头；不得重复“剔除高波动/彩票股空头” |
| B3 vol_whole 五腿仅 +0.0018，其他崩溃控制均伤 | 不再做整本波动择时或空腿二元清仓 |
| C1 no_small 实测 mix 下 +0.1825，但 CI[−0.092,+0.440]含 0；早段 −0.168、晚段 +0.369 | 不能采纳 drop-small；约 71% 来自波动重构、29% 来自借券节省 |
| 指增盈利 5 因子在长仓指增中跨期方向一致；6 因子开发夏普 0.839、超额约 +1.00pp，但 CI 含 0 | 可借用**因子构造与经济机制**，不可把指增结果移植成五腿 alpha 证据 |

本次唯一新增的轻量计算：对既有 `long_short_attr.csv` 按腿求和（131 行，形成月 2015-01 至 2025-11）。small 腿累计加权贡献为 long +0.077574、short −0.023739、合计 +0.053835；这是**既有归因表的描述性汇总，不是新回测，也未扣完整资本账本**。它支持“先拆 small 多空，再决定删哪一侧”，但不证明长侧可独立投资。

## 1. 统一实验纪律

每个假设必须同时跑以下四个反事实，缺一不可：

1. **冻结基准腿权 W_base**：只替换目标腿/目标股票，隔离选股或单腿机制，避免配比反馈冒充 alpha。
2. **允许本变体按原 rolling_alloc("iv",60/6/36) 重估 W**：测真实可部署边际。
3. **成本归因**：分别报告 0bp 诊断、10bp 生产、10bp+实测/估计借券；交易成本只入账一次。
4. **安慰剂**：见各假设，必须保留与真实变体相同的换手/集中度近似水平。

额外硬约束：

- 信号形成日 t 收盘后可知，下一可交易时点成交；small 仍为 next-open，其余 next-close；旧仓边界 carry 归下一实现月。
- 所有滚动估计只用决策时点已完整实现的收益。`exp_combo_methods.rolling_alloc` 当前已用 `legs.iloc[:k]`，不是前视；需要修复的是**跨变体选择和反复试参的选择偏差**，不是诬称现有 iv 配权用了未来。
- 任何新参数先写预注册卡；主变体只用一个经济先验值，邻域仅作敏感性，不取最优。
- 2015–2025 是开发历史/伪 OOS。报告配对 12 月区块 bootstrap、年度 walk-forward、子期符号、参数平台、全部尝试计数与 DSR/BH-FDR；CI 含 0 或子期反号只能保留候选。
- Compustat 为 RESTATED，不是 as-reported PIT；借券率仍是 ESTIMATE。数据缺口未补齐前，相关结论必须降级。

---

## H01｜盈利质量对 core 的“残差倾斜”，而非硬过滤或加权平均

**优先级：P0（首选）｜预期渠道：选股 alpha，可能有轻微成本/风险重构**

**经济机制。** 动量捕捉价格确认，盈利质量捕捉企业创造现金与利润的能力。指增证据显示 cfo_at、pm、gp、accr、roa 的方向跨期一致；Novy-Marx (2013) 的毛利溢价与 Asness et al. (2019) 的 QMJ 提供经济依据。但 B4 已证明“低质量空头硬过滤”不是 core alpha 增强，直接把这些因子平均进动量又会重现“弱因子稀释强动量”。因此只测试**去除动量、行业、市值暴露后的质量增量**。

**构造。** 在 top3000 生产宇宙、形成日 t：

\[
Q_t=\frac{1}{5}\sum_{f\in\{cfo,pm,gp,-accr,roa\}}z_{f,t},\qquad
Q_t^\perp=Q_t-\widehat{\mathbb{E}}[Q_t\mid 1,SIC2,\log(ME),S^{core}_t].
\]

\[
S^{new}_t=(1-\kappa)S^{core}_t+\kappa z(Q_t^\perp),\qquad \kappa=0.20.
\]

- 行业用 `factor_fundamentals_ext.load_industry_map` 的 as-of SIC2；标准化复用指增 `within_group_z`，但最终回归仅用当月截面。
- 五项齐全才计算 Q；缺失不补 0，避免把“无数据”伪装成中等质量。覆盖不足的月份/股票回退原 core，并报告覆盖率。
- 只改 core 十分位多空名单；每侧仍 $1 名义，目标波动与 β 对冲参数不变。
- 主变体仅 κ=0.20；κ=0 必须逐位复现 base，κ=0.10/0.40 只做平台敏感性。

**复用。** `characteristics.fundamental_chars/fundamental_chars_ext`；`results/market_outperformance_20261127/index_enhance.py:within_group_z`；`exp_combo_methods.build_leg_variants` 的 zm/zi/zh52 与 iv3 权重；`b4_quality_core` 的 PIT 帧、target 构造和 base 名单复用模式；`holdings_ledger.target_book/scaled_core`；`p03_capital_ledger.build_ledger`。

**为什么可能优于已有变体。** B4 的 long_boost 是硬阈值换名，二维排序让质量取代动量，均损失信息；本变体保留原动量排序主体，只倾斜质量残差，且显式控制行业/市值/动量，避免把风格暴露当 alpha。

**正确性风险。** RESTATED 前视残留；月度 as-of 与形成日时间戳错位；缺失覆盖偏差；对动量回归后可能把真实经济溢价也正交掉；并列股票 tie-break 与生产 `decile_target` 不一致；10bp 未捕捉冲击。

**最小验证。** 先只用已有/缓存的月末特征做纯函数与月度缓存构建，不重跑全 CRSP：base 恒等、未来扰动过去不变、覆盖率/行业回归秩检查；随后单个 core 变体接五腿。主判据必须是冻结 W 下 core standalone 净 alpha 与五腿 PB 同时改善。

**反事实/安慰剂。** (a) 不残差化的 Q 倾斜，区分“去风格”与“质量信息”；(b) 同月随机置换 Q^\perp，保持覆盖与换手；(c) 随机选取同等覆盖率股票做同等幅度倾斜。若只有随机版或仅重估 W 版改善，判非 alpha。

---

## H02｜严格 walk-forward 的置信风险预算，替代跨变体挑最优

**优先级：P0（与 H01 并行）｜预期渠道：协方差/风险预算/成本，不冒充选股 alpha**

**经济机制。** 当前 rolling iv 只用各腿自身波动，忽略相关性，也不区分“过去高夏普”是稳定能力还是 131 月噪声。五腿仅 5 个资产，样本协方差并非高维灾难，真正风险是**规则选择过拟合**。用年度外层 walk-forward，在内层只允许少量经济规则，并按成本后下界置信度选择，可减少数据窥探。

**构造。** 候选规则预先固定为四个：IV、ERC、置信 IV、置信 ERC，不加入无约束均值方差。

\[
\hat\mu_i^{net}=\operatorname{shrink}_{0.5}\left(\overline{r_i-rf}-\hat c_i\right),\quad
t_i=\frac{\hat\mu_i^{net}}{SE(\hat\mu_i^{net})},\quad
b_i=\pi_i^{IV}\left[1+\rho\max(0,t_i)\right],\ \rho=0.5,
\]

\[
\min_w \frac12 w^\top\hat\Sigma w-\sum_i b_i\log w_i,\quad \sum_i w_i=1,\quad 0.75\pi_i^{IV}\le w_i\le1.25\pi_i^{IV}.
\]

- \(\hat\Sigma\)：过去 60 月协方差，Ledoit-Wolf 向常数相关目标收缩；至少 36 个有效月，不足回退 IV。
- 每年最后一个形成日决定下一年权重；内层用此前至少 60 月训练、随后 12 月验证，按**资本化 PB 夏普的区块 bootstrap 下界**选规则；平手优先 IV。
- 选中规则冻结 12 个月；\(\rho=0\) 必须退化为 ERC，\(\rho=0.5\) 是唯一主规格。不得在 2015–2025 全窗选规则再回填。
- 成本 \(\hat c_i\) 至少含 10bp 交易与 C1 逐腿借券估计；最终仍以 p03 组合账本为准。

**复用。** `exp_combo_methods.rolling_alloc/erc_weights`；`a2_minvar.shrink_cov/minvar_weights/apply_buffer` 的对数障碍求解可改为风险预算，但不沿用其纯最小方差目标；`c1_leg_borrow.csv`；`p03_capital_ledger`；`exp_weight_opt.boot_diff`。

**为什么可能优于已有变体。** A2 通过最小方差主动降波动，容易牺牲超额收益；本变体固定总风险预算、只改相关性与置信分配，并用严格外层走步阻止“历史最佳规则”偏差。它即使有效，也归因于协方差/风险预算，不是新 alpha。

**正确性风险。** 内层验证月份与训练标签重叠；行 k−1 在决策时点尚未完整结算；权重边界导致隐性去风险；每换规则都重估造成额外换手；bootstrap 下界本身不稳定；把 pb 账本近似成腿净收益线性加权会漏保证金/融资非线性。

**最小验证。** 在已有腿月收益上先做纯权重路径回放（不重算 CRSP），检查年度冻结、历史切片、边界与恒等；再串行跑四规则资本化账本。报告规则切换次数、平均换手、波动变化和成本后下界。

**反事实/安慰剂。** (a) 只打乱训练期腿收益的跨腿配对（保留各腿边际分布）后重复整个选择流程；(b) 将规则选择延迟 12 个月；(c) 用等权先验替代 IV。若真实版不胜这些对照或收益完全来自波动下降，不采纳。

---

## H03｜small 腿多空拆解：保留长侧、按净贡献收缩空侧

**优先级：P0（最高信息增益之一）｜预期渠道：成本 + 多空结构 + 分散，可能含选股**

**经济机制。** C1 已否决 no_small，但“整腿删除”会同时删除长侧 alpha、空侧反转与负相关分散。既有归因汇总显示 small 的 long 贡献为正、short 为负（未含完整借券账本）；C1 又显示 small 空头 68% 集中于小盘、年借券估计 2.78%。因此应测试**保留长侧、连续收缩贵空头**，而不是二元删腿。

**构造。** 用同一形成日名单分别建立 \(B_{small,L}\) 与 \(B_{small,S}\)，均沿用 next-open 与生产 carry 规则。生产 small 腿多/空每侧 $1 名义：

\[
B^{new}_{small}=B_L+\gamma_t\,B_S,\qquad
\gamma_t=\operatorname{clip}\left(1+\lambda\frac{\hat b_{S,t}-\hat b_{S,0}}{|\hat b_{S,0}|},0.5,1\right),\ \lambda=0.5.
\]

\(\hat b_{S,t}\) 为过去 12 月 small 空头净贡献（扣借券与成本）的滚动估计；估计不可靠时 \(\gamma_t=1\)。**实现时修正原memo符号：近期低于baseline必须缩空，故用加号；减号会反向放大。** 被压缩的空头名义转入现金/ T-bill，**不得偷偷提高长侧杠杆**。主规格 λ=0.5；λ=0 必须复现 base。

**复用。** `p04_attribution.long_short_attribution/per_stock_contrib`；`c1_capital_efficient.net_short_by_name/size_tiers/measured_short_mix`；`exp_combo_methods` 的 small target 与 next-open book；`p03_capital_ledger.build_ledger`。

**为什么可能优于已有变体。** no_small 的早段反伤可能来自丢失长侧/分散；本变体只削减弱且贵的空侧，并允许状态连续变化。它直接针对 C1 揭示的 2.78% 借券集中，而非重复 MAX/IVOL 空头筛。

**正确性风险。** 多空拆分后长侧有市场 β，需单独对冲或明确保留；空头净贡献含未来实现月份，必须 lag 且只用完整月；small 的 next-open 与其他腿 next-close 不可错误净额；压缩空头后 short_mix 与保证金必须重算，不能沿用原 mix；γ 估计噪声导致频繁切换。

**最小验证。** 先用既有 `long_short_attr.csv` 与 C1 逐腿借券做 2015–2025 描述性分解，确认长/空侧在早/晚段和成本前后符号；再只跑 small 单腿与五腿。另报“固定 γ=0.5”对照，区分动态估计价值。

**反事实/安慰剂。** (a) 固定砍空 50%，测是否大多数收益来自静态去风险；(b) 随机打乱滚动净贡献顺序，保留分布；(c) 只按小盘市值比例砍空、不含净贡献，区分借券/规模与 alpha。若固定版同样好、动态版无增量，则只保留成本机制候选。

---

## H04｜下尾协方差收缩 + 等风险贡献，而非最小方差

**优先级：P1｜预期渠道：协方差/尾部风险预算**

**经济机制。** IPCA 已证明完整协方差是最大分散来源，A2 又证明对角收缩最小方差能降风险。尚缺检验的是：五腿在市场下跌月的**共同下尾行为**是否比全样本方差含更多可用的分散信息。目标不是降低波动，而是在相同腿风险预算下减少坏月份共同亏损。

**构造。** 用过去 60 月腿收益估计全样本相关 \(C\)；在组合自身最差 1/3 月份估计下尾相关 \(C^-\)，样本不足 12 月则回退 C。对 \(C^-\) 做最近 PSD 投影，再与 C 混合：

\[
C_{\rho}=0.5C+0.5C^-,\qquad
\hat\Sigma_\rho=D^{1/2}C_{\rho}D^{1/2},\qquad D=\operatorname{diag}(S).
\]

随后用 \(\hat\Sigma_\rho\) 做 ERC，权重相对 IV 先验限制在 [0.75,1.25]；不改变 core 的 target-vol。主规格固定 0.5，0/1 仅作端点敏感性，不择优。

**复用。** `exp_combo_methods.erc_weights`；`a2_minvar.estimate_cov` 的历史切片与有限性检查；`p04_attribution.leg_correlation`；`p03_capital_ledger`。

**为什么可能优于 A2。** A2 优化 \(w^\top\Sigma w\)，容易牺牲收益；本变体优化风险贡献平等，并只替换相关性结构，明确区分“坏月共同风险”和“总体低波动”。下尾相关也可能是更稳健的状态变量。

**正确性风险。** 下尾样本仅约 20 月，估计噪声大；最差月份选择使用组合历史收益，但必须截至 t−1；PSD 投影会改对角，需重新归一；ERC 对数障碍在边界附近不收敛；若权重最终更集中，必须报告 effN 与换手。

**最小验证。** 用已有腿收益做 5×5 协方差纯函数测试：对称、PSD、C=C− 时恒等、打乱月份后失去下尾信息；再回放权重和资本账本。

**反事实/安慰剂。** (a) 各腿独立打乱月份，保留边际但摧毁同期下尾相关；(b) 用“最好 1/3 月”上尾相关替代下尾，检验是否任何状态相关都有效；(c) 全样本 ERC。若下尾版不胜全样本 ERC，判负。

---

## H05｜连续借券感知空头打分，而不是删腿或硬筛高波动

**优先级：P1（依赖借券数据）｜预期渠道：成本 + 空头选股**

**经济机制。** 借券供给有限时，借券费反映做空需求与拥挤(Drechsler & Drechsler, 2018)。高费股票可能仍有很强负 alpha，直接删除会重复 RP2 的错误；正确做法是让**净预期收益**进入连续排序。C1 已证实统一 170bp 低估 small 空头成本，但市值档只是代理，不能冒充实测。

**构造。** 对每个空头候选 \(i\)：

\[
f_{i,t}^{\perp}=f_{i,t}-\widehat{\mathbb{E}}[f_{i,t}\mid\log ME,Amihud,SIC2],\qquad
S^{short,net}_{i,t}=z(S^{short}_{i,t})-\lambda z(f_{i,t}^{\perp}),\quad \lambda=0.25.
\]

- \(f_{i,t}\) 优先用形成日前可得的券商/证券借贷报价；未取得前只用 C1 市值档费率作**代理实验**，必须标 ESTIMATE。
- 在原空头扩展池（最差 2×十分位）内按净分取最差十分位，长侧完全不变；不按 MAX/IVOL 删除。
- λ=0 必须复现 base；λ=0.25 主规格，0.10/0.50 仅敏感性。先只改 core，再决定是否推广到 small/wq40Q/neissQ。

**复用。** `c1_capital_efficient.size_tiers/measured_short_mix`；`b4_quality_core.quality_variant_target` 的扩展池与 tie-break；`characteristics_alpha3.amihud`；`p03_capital_ledger.build_ledger`。

**为什么可能优于已有变体。** 它保留高费但高负 alpha 的好空头，只对“贵且相对不划算”连续降权；区别于 no_small 的整腿删除、RP2 的风险硬筛和 B4 的质量硬筛。

**正确性风险。** 借券报价当时不可得或含未来回填；费用应按实际净空头名义加权，不能按股票数；费用与市值/流动性共线，残差化可能删掉真正成本信号；10bp 与借券费重复计算；不可借股票不能仅降权，必须按可成交性处理。

**最小验证。** 先做成本账本恒等与成本增量核算：不改变交易时，仅换费率，PB 夏普变化必须等于新增借券成本影响。然后再测净分选股；没有真实逐股费率时只做到“代理机制+敏感性”，不得宣称可投资增益。

**反事实/安慰剂。** (a) 同月随机置换费率，保留费率分布；(b) 只用 logME 惩罚，检验是否只是小盘剔除；(c) 同幅度随机净分惩罚。若随机费率版同样好，说明只是换手/随机扰动，不是借券感知。

---

## H06｜core 三信号共识条件化：只强化一致信号，不引入新因子

**优先级：P1｜预期渠道：选股 alpha/信号精炼；低数据需求**

**经济机制。** 动量、日内动量、52 周高分别反映中期趋势、短期买卖压力与价格确认。三者一致时信息更可信；冲突时简单加权可能放大噪声。该机制不同于 B4 的基本面过滤，也不同于已失败的 FIP 历史路径条件器。

**构造。** 对股票 i，在三个信号均有效时：

\[
a_{i,t}=\frac{|\operatorname{sign}(z_m)+\operatorname{sign}(z_i)+\operatorname{sign}(z_h)|}{3}\in\{1/3,1\},
\]

\[
S^{consensus}_{i,t}=S^{core}_{i,t}\left[1-\eta(1-a_{i,t})\right],\qquad \eta=0.5.
\]

任一信号缺失时 \(a=1\)，即不奖励也不惩罚，严禁把 fillna(0) 当作“中性共识”。十分位仍按生产 tie-break；每侧 $1 名义不变。η=0 必须逐位复现 base。

**复用。** `sota_additions.iv3_weights`；`exp_combo_methods.build_leg_variants` 的 zm/zi/zh52；`fiveleg_variant_utils.decile_target`；`b4_quality_core` 的名单恒等与未来扰动测试模式。

**为什么可能优于已有变体。** 不增加数据、不引入弱基本面因子、不减少候选池覆盖；只改变横截面信息置信度。它直接精炼 core 主引擎，理论杠杆高于继续加腿。

**正确性风险。** 对 z 先 fillna(0) 会伪造共识；符号对接近 0 的 z 极敏感；乘法强化可能集中到高波动/高确信股票，需检查行业与市值；与原 iv3 权重反馈耦合，必须固定 iv3 基准权重做首轮实验。

**最小验证。** 纯函数手算 3 股（全一致、两票一致、缺失），base 恒等；随后单 core 替换，先冻结五腿 W。主判据为 core standalone 净 alpha，不以五腿风险下降代替。

**反事实/安慰剂。** (a) 每月随机翻转一个分量的符号，保持边际分布；(b) 用相同 \(|S^{core}|\) 幅度的随机乘子，匹配集中度；(c) 只强化一致多/空头但不改分数，区分共识与单纯集中。若随机乘子同样改善，否决信号解释。

---

## H07｜α/尾部联合的股票权重，而不是 MAX/IVOL 空头筛

**优先级：P2｜预期渠道：尾部风险预算与成本；不宣称新 alpha**

**经济机制。** RP2 证明“高 MAX 的空头是好空头”，不能按单股波动删空头。但 core 十分位内部等权仍可能让少数股票主导组合 CVaR。应使用**边际尾部损失贡献**而非单股 MAX/IVOL，并让强 alpha 股票获得保护，而非一刀切。

**构造。** 在 core 每个多/空端内部，先用过去 126 日形成期持仓收益估计组合日收益 \(r_p\)，定义最差 5% 日期集合 \(T^-\)。股票 i 的不利尾部贡献：

\[
e_{i,t}=-\frac{1}{|T^-|}\sum_{s\in T^-}w_{i,s}r_{i,s}.
\]

仅当 \(e_{i,t}\) 位于该端前 20% 且信号分位未处于该端最强 20% 时，才把权重连续降至 0.5；其余权重重新归一到原 $1 名义。主规格固定 5%/20%/0.5，不扫参；多空分别处理，空头符号必须使用实际 P&L 方向。

**复用。** `p04_attribution.per_stock_contrib` 的逐股 P&L 恒等；`characteristics_alpha3.max_ret/realized_skew` 仅作诊断，不作删选轴；`holdings_ledger.target_book`；`p01_baseline.cvar`。

**为什么可能优于 RP2。** 它度量的是“对组合坏日的贡献”，不是股票自身彩票特征；强 alpha 空头即使高 MAX 也保留。目标是降低集中尾部而不牺牲选股。

**正确性风险。** 126 日最差 5% 仅约 6 日，极不稳定；用形成期历史持仓估计当前目标组合有近似误差；重归一可能提高其他股权重；多空端分别估计会漏跨端对冲；收益方向或 carry 错位会把好空头当坏空头。

**最小验证。** 手算 4 股 toy book，使 long+short+hedge=total 恒等；先只做 core，冻结 W。报告被降权股票的 alpha 分位、MAX 分布和换手，证明不是 RP2 换皮。

**反事实/安慰剂。** (a) 随机选同等数量股票降权，匹配换手；(b) 用单股 IVOL 代替边际尾部贡献，若同样有效则机制不独特；(c) 只降权弱 alpha 端。若 CVaR 改善但 PB 夏普不改善，只登记为尾部控制，不称高夏普增强。

---

## H08｜盈利 5 因子独立多空腿，替换 neissQ 而非掺入 core

**优先级：P2｜预期渠道：新独立选股 alpha/腿替换；证据待五腿口径重验**

**经济机制。** neissQ 的 LOO 为 −0.096，且与 small 相关 0.575，存在冗余；指增盈利 5 因子跨期方向一致、经济机制清晰。与其把质量平均进 core（H01），不如构造一个真正独立的低换手盈利多空腿，并做一对一替换，检验它是否提供不同分散。

**构造。** top3000 宇宙内用 cfo_at、pm、gp、−accr、roa 做行业×市值三分位组内 z，等权复合；每季度形成日选顶/底十分位，等权多空、next-close 成交。主规格季度调仓；月频仅作衰减/成本敏感性。先独立腿，再分别替换 neissQ 和 wq40Q，**不同时替换两腿**。

**复用。** `results/market_outperformance_20261127/profit_composite.py` 的 5 因子定义；`index_enhance.within_group_z`；`exp_combo_methods._targets/_target_sleeve`；`holdings_ledger.target_book`；`p03_capital_ledger`。

**为什么可能优于已有变体。** B4 已显示质量硬过滤伤 core standalone；独立腿保留质量的完整横截面信息，不稀释动量。替换负边际 neissQ 比直接加第六腿更能检验增量，避免五腿变六腿的权重稀释。

**正确性风险。** 指增结果是长仓相对市场，不能直接推断多空 alpha；指增宇宙远大于 top3000，必须重算；RESTATED 与覆盖偏差；季度形成日与月频 carry 对齐；多空腿可能有显著 β/行业暴露，必须风格归因。

**最小验证。** 先做独立腿的净 P&L、风格 β、与现有五腿相关和借券 mix；只有独立腿不为负且相关结构有差异，才做单腿替换。主判据为冻结 W 与重估 W 下 PB 同时改善。

**反事实/安慰剂。** (a) 用同频、同行业/市值中性的随机五分位替代盈利分，保持换手与覆盖；(b) 只替换权重为 0 的 neissQ（freeze）区分去风险与新增 alpha；(c) 用 rd_at 替换最弱盈利项，检验是否只是研发暴露。若随机版或 freeze 版解释大部分增益，不采纳为 alpha。

---

## 2. 推荐执行顺序与决策闸门

| 顺序 | 假设 | 先做什么 | 进入下一轮的条件 |
|---|---|---|---|
| 1 | H03 small 多空拆解 | 既有归因+借券分解；固定 γ 对照 | 长侧保留、空侧压缩的净贡献在早/晚段至少不反号，且不是纯降波动 |
| 1 | H01 core 盈利残差倾斜 | 缓存特征纯函数+单 core | 冻结 W 下 core standalone 与五腿 PB 同向改善；随机残差无效 |
| 1 | H02 严格 WF 风险预算 | 腿收益权重回放，不重算 CRSP | 年度冻结、成本后下界稳定；打乱配对后优势消失 |
| 2 | H04 下尾协方差 ERC | 5×5 协方差与权重回放 | 不胜全样本 ERC 则停止；胜者必须报告 effN/换手 |
| 2 | H05 借券净分 | 成本账本恒等+代理敏感性 | 实测逐股费率可得后才升级；随机费率对照无效 |
| 2 | H06 共识条件化 | toy+单 core | core standalone alpha 改善，不能只靠集中度/降波动 |
| 3 | H07 α/尾部联合权重 | toy book+单 core | CVaR 与 PB 同升；否则仅归为风险管理 |
| 3 | H08 盈利腿替换 | 独立腿先行 | 独立腿净 alpha 与低相关同时成立，再替换 neissQ |

### 统一否决/保留规则

- **可升级为挑战者**：冻结 W 与重估 W 均正、成本后正、至少多数子期同号、安慰剂无效、参数为平台而非孤点。
- **仅候选**：点估正但 CI 含 0，或仅 PB 好而 core standalone 反降，或优势主要来自波动下降/保证金/现金利息。
- **不采纳**：随机安慰剂同样好、仅晚段有效且早段显著反伤、依赖不可得借券数据、只能靠全窗选参成立、或把 RESTATED/纯 P&L 口径错误当成证据。
- 所有负结果登记到试验家族；454 个既有测试通过只说明旧管线正确，不能替代新假设的审查。

## 3. 最关键数据缺口与最大正确性风险

1. **逐股、逐日、当时可得的借券费率与可借数量**：当前只有市值档 ESTIMATE，H03/H05 无法证明真实净 alpha。
2. **Compustat as-reported/PIT vintages**：H01/H08 的基本面结论受 RESTATED 限制；固定 +6 个月滞后不等于真实公告时点。
3. **2015–2025 之后未触碰的独立样本**：所有候选都需未来新月份一次性开封，不能继续在同一开发历史挑赢家。
4. **真实成交/冲击/融资与保证金**：10bp 比例成本不足以证明容量；PB 与 Reg T 差异必须保留。
5. **最大正确性风险**：基本面可用时点/复权历史穿越，以及动态权重使用尚未完整结算的腿收益；其次是借券费、交易费、现金利息重复入账和统一/实测 short_mix 混用。任何一项触发即 P0/P1，禁止回测或采纳。

## 4. 参考文献

1. Ledoit, O., & Wolf, M. (2004). *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices*. Journal of Multivariate Analysis, 88(2), 365–411. DOI: 10.1016/S0047-259X(03)00096-4。
2. Bailey, D. H., Borwein, J., López de Prado, M., & Zhu, Q. J. (2017). *The Probability of Backtest Overfitting*. Journal of Computational Finance, 20(4), 39–69. DOI: 10.21314/JCF.2017.318。
3. Novy-Marx, R. (2013). *The Other Side of Value: The Gross Profitability Premium*. Journal of Financial Economics, 108(1), 1–28. DOI: 10.1016/j.jfineco.2013.01.002。
4. Asness, C. S., Frazzini, A., & Pedersen, L. H. (2019). *Quality Minus Junk*. Review of Accounting Studies, 24, 34–112. DOI: 10.1007/s11142-018-9479-2。
5. Drechsler, I., & Drechsler, D. (2018). *The Shorting Premium and Asset Prices*. Working Paper（证券借贷供给、费用与做空需求机制）；后续正式发表版本应以作者/期刊最终版为准。
6. Barroso, P., & Santa-Clara, P. (2015). *Momentum Has Its Moments*. Journal of Financial Economics, 118(3), 606–631. DOI: 10.1016/j.jfineco.2015.01.008（仅用于说明风险缩放不是新选股 alpha）。
