# 五腿与指数增强：2020–2026 新 Alpha 文献与候选备忘录

> 日期：2026-12-02  
> 范围：只读文献调研；未修改代码、未下载数据、未运行回测。  
> 目标：寻找可能提高现有五腿策略或长仓指数增强组合**资本口径 Sharpe**的增量信号，而不是再发现一个高毛收益、高换手、不可实施的教科书异象。  
> 数据约束：优先只使用 CRSP、Compustat、IBES、OptionMetrics、SEC Form 4。文本披露与 ETF 流量方向虽被纳入广泛筛查，但因需要额外数据，未进入核心候选。

## 一、先给结论

**第一优先级三项：**

1. **IBES 修正广度加速**：不是简单盈余惊喜或 PEAD，而是“多少分析师在持续上修/下修”与“修正是否加速”的结合。与现有盈利因子相关性可控，但必须先取得 IBES 逐分析师时间戳数据。
2. **残差化 IV–RV 波动率价差**：Chen–Welch (2026) 在 2005 年后非微盘股票中筛出的少数幸存信号族之一。必须剔除 IV 水平、已实现波动、Beta 后仍有增量，否则就是项目已经失败的低波/BAB 换皮。
3. **公告前不确定性化解**：2025 年 Management Science 新论文显示盈余公告溢价主要发生在公告前；这是与本地已失败 SUE/PEAD 不同的事件时间机制。但事件择时换手高，必须做严格净成本与容量检验。

**最可能无效的共同原因：**发表后衰减、微盘依赖、与动量/盈利/低波高度重复、以及把风险或 Beta 通道误认为选股 Alpha。McLean–Pontiff (2016) 的 97 个异象样本外收益下降 26%，发表后再下降 32%，合计约 58%；Chen–Velikov (2023) 的成本调整显示，2005 年后平均异象在原始实现下净收益约 −1bp/月，成本最优实现也仅约 +4bp/月。Chen–Welch (2026) 进一步发现，约 200 个已发表异象在 2005 年后、市值前 90% 的非微盘股票中，中位数毛多空收益仅约 7bp/月；即使最强者经过选择偏差收缩后也仅约 6bp/月，长仓侧调整后至多接近零。

因此，下面的“优先级”表示**研究顺序**，不表示已经证明能提高 Sharpe。

---

## 二、统一记号、组合口径与最小验证标准

### 2.1 记号

- \(z_{\mathcal I,\mathcal S}(x)\)：在行业 \(\mathcal I\)×规模组 \(\mathcal S\) 内做截面 rank-z。行业优先用 SIC2/SIC3；规模组用市值十分位。稀疏信号可改用行业×Beta 组，但必须固定。
- 所有信号在 \(t\) 日收盘后形成，最早 \(t+1\) 交易；Compustat 必须按 `rdq` 加披露滞后使用，IBES 按预测发布时间，Form 4 按 SEC 接收时间，OptionMetrics 按报价时间。
- 长仓指数增强统一用主动权重：
  \[
  w_i^{active}=\lambda\,clip(z_i,-3,3),\qquad
  w_i=w_i^{bench}(1+w_i^{active}),\qquad \sum_i w_i=1.
  \]
  \(\lambda\) 必须预注册，建议只比较 0.25/0.50，不靠连续扫描选最优。
- 多空组合在行业×规模组内做五分位或十分位多空；不得用全市场简单分组后把行业暴露当成 Alpha。
- 项目成本口径：
  \[
  r^{net}=r^{gross}-2\,c\,TO,
  \]
  其中 \(c\) 为单边成本，\(TO\) 为单边换手。至少比较 \(c=10/20/30\)bp，并用 FIM/ADV 参与率模型复核。盈亏平衡单边成本为 \(c^{BE}=\bar r^{gross}/(2\bar{TO})\)。

### 2.2 每个候选都必须通过的最小净成本检验

1. **样本**：2006–2025 为主，2016–2025 与 2020–2025 为子期；top3000/市值前90% 为主，top1000 为补充。2020–2025 不是独立样本外，因为 2015–2025 已被项目反复观察。
2. **统计**：报告毛/净 Newey–West t、年化收益、波动、Sharpe、MDD、换手、容量；多个候选同时搜索时必须报告 Deflated Sharpe 或等效选择偏差修正。
3. **长仓适用**：报告相对基准的净主动收益、主动 IR、Tracking Error、Beta/行业暴露。不能只证明多空显著。
4. **五腿适用**：做资本口径小比例 sleeve 叠加，报告增量 Sharpe 的 block-bootstrap CI；CI 含零或子期变号只能记为候选。
5. **去重**：与现有 core、盈利族、动量、BAB、IVOL、MAX、WQ40 分别报告信号相关和收益相关。若剔除这些暴露后 Alpha 消失，应归类为风险/协方差贡献，而非新选股 Alpha。
6. **实施**：LS 必须计借券费、召回与空头容量；长仓不得用不可借、停牌或无法成交的股票凑组合。

---

## 三、十个核心候选

## C1. IBES 修正广度加速（Revision Breadth Acceleration）

**论文/来源**

- Arnott (1985), *The Use and Misuse of Consensus Earnings*, Journal of Portfolio Management。
- Chan, Jegadeesh & Lakonishok (1996), *Momentum Strategies*, Journal of Finance：分析师对信息逐步调整，形成可预测的修正路径。
- Bouchaud, Krüger, Landier & Thesmar (2019), *Sticky Expectations and the Profitability of Momentum Strategies*, Journal of Finance。
- Mill Street Research (2023), *Do Analyst Estimate Revisions (Still) Help Forecast Relative Stock Returns?*：业界证据，非同行评审。

**经济机制**

分析师因声誉、羊群和保守更新而分批修正；企业基本面变化也具有持续性。相较于一致预期水平，**修正的广度与加速**更少被价格一次性吸收。广度比幅度更持久，且天然有界。

**因子公式**

对同一分析师、同一预测口径（优先 FY1，并固定 `fpi`/财年）：
\[
r_{ik,t}^{(h)}=\operatorname{sign}\!\left(E_{ik,t}^{(h)}-E_{ik,t-60}^{(h)}\right),
\quad
B_{i,t}^{(60)}=\frac{N_{i,t}^{(+)}-N_{i,t}^{(-)}}{N_{i,t}^{(+)}+N_{i,t}^{(-)}}.
\]
要求有效上/下修分析师数至少 3 家；未更新不计入分母。主信号：
\[
S_{i,t}=z\!\left(B_{i,t}^{(60)}\right)
+0.5\,z\!\left(B_{i,t}^{(20)}-B_{i,t}^{(60)}\right).
\]
预测年度滚动时不得把不同财年预测直接拼接；按相同预测 ID 重置或使用 NTM。

**方向**

\(S\) 越高越好：持续、广泛且加速的上修看多；下修看空。

**数据需求**

IBES `det_epsus`/`stat_epsus` 的逐分析师历史快照：`estimid`、分析师 ID、`fpi`、`fped`、EPS 值、`activdate`/更新时间、财年标识；CRSP 市值、行业、收益。当前本地尚未确认具备 IBES 明细，这是首要数据缺口。

**频率**

月度；周度仅作稳健性，不默认提高频。

**预期衰减**

中高。修正信号已发表三十余年，但 Mill Street 的 2003–2022 非微盘样本仍显示持续预测力；其结果为毛收益、未计成本，不能直接外推。2026 年大样本复核对普通已发表异象整体悲观，故必须做 2006 年后与 top3000 检验。

**长仓/LS 用法**

- 长仓：基准权重正向 tilt，适合指增。
- LS：行业内多空；空头需计借券成本。
- 更适合作为现有五腿的独立信息腿或指增 tilt，而不是替代 core。

**与现有 core/盈利族相关性风险**

与价格动量中高相关，与盈利水平低至中相关。必须对 12–1 动量、过去 1 月反转、行业收益和规模去相关；否则可能只是“分析师确认后的动量”。

**最小净成本检验**

top3000、至少 3 家分析师、月度调仓；比较 10/20/30bp 单边成本及 FIM。要求净 NW-t≥3、长仓净主动收益为正、2006–2015 与 2016–2025 同号，且资本口径叠加 CI 不含零。若收益仅在微盘或仅在多空短腿显著，直接降级。

**优先级**

**P1。** 新信息源、与现有盈利族不完全重复、长仓友好；但数据采购和 PIT 对齐是硬门槛。

---

## C2. 行业同行修正扩散（Peer Revision Diffusion）

**论文/来源**

- Akhigbe, Madura & Newman (2006), *Industry Effects of Analyst Stock Revisions*, Journal of Financial Research。
- 行业信息传递、客户/供应商与竞争企业信息外溢文献；本项目已有 IndRetBig/行业动量研究作为本地对照。

**经济机制**

一家公司的修正往往包含行业需求、成本或政策信息；同行公司随后被分析师重新评估。若公司自身尚未被充分修正，可能出现“同行已上修、自身滞后”的补涨。

**因子公式**

\[
B_{i,t}^{peer}=\operatorname{median}_{j\in\mathcal I(i),\,j\ne i} B_{j,t}^{(60)},
\qquad
S_{i,t}=z\!\left(B_{i,t}^{peer}-B_{i,t}^{(60)}\right).
\]
\(S\) 高表示同行修正明显好于自身；方向为多。必须剔除本公司，避免机械自相关。

**方向**

正：同行上修而自身滞后，做多；反向做空。

**数据需求**

IBES 修正广度明细 + CRSP SIC 行业、收益、市值。行业分类改变需做历史映射。

**频率**

月度。

**预期衰减**

中高。行业动量本身并不新鲜，且本地普通行业动量未显示干净增量优势。只有“同行修正减自身修正”的条件形式值得测试；不能再做普通 IndRetBig 换皮。

**长仓/LS 用法**

长仓只能在行业内部 tilt，不能变成行业择时；LS 采用行业中性多空。

**与现有 core/盈利族相关性风险**

与行业动量、C1 高度相关。必须对行业收益、C1、自身动量去相关；若去掉 C1 后消失，应合并而非单独立腿。

**最小净成本检验**

与 C1 相同，但额外报告：剔除 C1 后的净 Alpha、行业暴露归零检验、行业数量敏感性与 top1000 结果。要求相对 C1 有增量，而非仅提升样本内 t 值。

**优先级**

**P2。** 机制合理，但本地已有行业动量负面经验，先作为 C1 的扩展实验。

---

## C3. 机会主义内部人买入（Opportunistic Insider Purchases）

**论文/来源**

- Cohen, Malloy & Pomorski (2012), *Decoding Inside Information*, Journal of Finance：原始价值加权机会主义组合约 82bp/月。
- Ali & Hirshleifer (2017), *Opportunism and Competitiveness in Insider Trading*, Journal of Financial Economics：公告前机会主义交易与后续漂移。
- Zhao (2026), arXiv:2602.06198v2：2018–2024 微盘样本；首日反应大部分由波动解释，跳过首日后日历期 Alpha 不显著，大样本外延未通过匹配检验。

**经济机制**

非例行、 clustered 的内部人买入更可能包含私有信息；赠与、行权、税务预扣和 10b5-1 例行计划不应与机会主义交易混在一起。

**因子公式**

\[
D_{i,90}=\sum_{\tau=t-90}^{t}\sum_{k\in\mathcal P_i}
Q_{\tau k}P_{\tau k},
\qquad
S_{i,t}=z\!\left(\log(1+D_{i,90})\right)
\cdot I(\text{non-routine})\cdot I(\text{liquid}).
\]
\(\mathcal P_i\) 仅含交易代码 P 的公开市场/协议转让买入；剔除授予、行权、税务预扣。`non-routine` 需结合 10b5-1 脚注、历史交易日历规律、金额规律与多内部人聚集分类。

**方向**

正：机会主义净买入看多。内部人卖出不宜对称做空，因信号噪声和稀释事件更多。

**数据需求**

SEC Form 4 结构化字段与脚注：`acceptanceDateTime`、`transactionDate`、`transactionCode`、`transactionShares`、`transactionPricePerShare`、`transactionAcquiredDisposedCode`、`sharesOwnedFollowingTransaction`、10b5-1 标识/脚注；CRSP 收益率、市值、ADV。分类器必须人工抽样校验，不能声称简单规则已完全识别例行交易。

**频率**

事件驱动；信号可月度更新，但持仓和退出按事件时间定义。

**预期衰减**

中高，且 2026 年最新证据明显降温。Zhao (2026) 显示微盘首日跳空主要由高波动解释；29 日漂移 t=1.70，跳过首日后无显著日历期 Alpha，大股票扩展也未通过全部门槛。因此本候选不应排在第一位。

**长仓/LS 用法**

长仓最自然：只增加机会主义买入公司权重。LS 的空头端缺少可靠对称证据，建议只做多侧或仅低配，不用内部人卖出构建激进空头。

**与现有 core/盈利族相关性风险**

与微盘、低流动性、价值和短期反转相关。必须排除微盘、控制波动与市值，并检验 top1000/top3000；否则只是小盘/波动风险。

**最小净成本检验**

以 SEC 接收时间而非交易日期为准；接收在盘后则下一交易时段执行。分别报告“包含首日”和“跳过首日”结果，后者若净收益不显著即淘汰。计入 10/20/30bp、冲击与容量；要求 top3000 正收益、子期同号、叠加 CI 不含零。

**优先级**

**P2，但带止损条件。** 若跳过首日后在 top3000 无净 Alpha，直接终止，不再靠分类器扫描救活。

---

## C4. 残差化 IV–RV 波动率价差（Residual RIVolSpread）

**论文/来源**

- Bali & Hovakimian (2009), *Volatility Spreads and Expected Stock Returns*, Management Science。
- Gao, Wang & Yan (2020), *Attention: Implied Volatility Spreads and Stock Returns*, Journal of Behavioral Finance。
- Chen & Welch (2026), *What Useful Alphas?*：2005 年后非微盘样本中，RIVolSpread 是少数表现较好的波动率信号；但原始收益仍小，选择偏差与成本后优势有限。

**经济机制**

隐含波动率包含风险溢价与情绪/注意力成分。当 IV 相对随后已实现波动率异常高时，期权需求或恐慌可能过度定价，股票后续收益偏低；反之则偏高。

**因子公式**

\[
IV_{i,t}^{30}=\text{30 天近价期权 IV 中位数},
\qquad
RV_{i,t}^{20}=\sqrt{252}\,\sigma(r_{i,t-19:t}),
\]
\[
VSpread_{i,t}=IV_{i,t}^{30}-RV_{i,t}^{20},
\qquad
S_{i,t}=-z\!\left(VSpread_{i,t}\mid IV^{level},RV,\beta,size,\mathcal I\right).
\]
关键是**条件残差**：先在行业/规模内对 IV 水平、RV、Beta、市值回归，再取负残差。若不残差化，极易重复项目已失败的低波/BAB。

**方向**

负号：高 IV–RV 价差看空，低价差看多。

**数据需求**

OptionMetrics 个股期权：`secid`、`date`、`exdate`、`strike_price`、`cp_flag`、`iv`、`delta`、`best_bid`、`best_offer`、`volume`、`open_interest`；CRSP 日收益、市值、ADV、行业。期权仅作为信号，不交易期权本身。

**频率**

月度；周度作稳健性。

**预期衰减**

中高，但有 2026 年大样本幸存证据。原始文献样本较早，近年机构期权数据普及可能压缩收益。必须把“IV 水平效应”剥离，剩下的才可能是新信息。

**长仓/LS 用法**

长仓：低残差价差公司超配，高价差公司低配。LS：行业内多空；需注意空头集中在高波动股票。

**与现有 core/盈利族相关性风险**

与 IVOL、低波、BAB、MAX 高度相关。通过残差化仍可能保留波动风险溢价；必须与现有 MAX/IVOL 过滤器和低波腿做替换/叠加对照，禁止把 Beta 下降当成 Alpha。

**最小净成本检验**

严格报价过滤：近价、期限 20–50 天、买卖价差/中间价设上限、有成交量或足够持仓量。比较 10/20/30bp 与 FIM；报告剔除 IV 水平后的净 t、top1000/top3000、牛熊子期。若仅在波动缩放或对冲后改善，归类为风险控制。

**优先级**

**P1。** 数据信息量与现有组合差异最大，且最新大样本证据相对支持；但去低波重复是成败关键。

---

## C5. 期权偏斜创新（Skew Innovation，而非静态 Skew/MAX）

**论文/来源**

- Feng, Zhang & Friesen (2015), *The Relationship between the Option-Implied Volatility Smile, Stock Returns and Heterogeneous Beliefs*, International Review of Financial Analysis。
- Xing, Zhang & Zhao (2010), *What Does the Individual Option Volatility Smile Tell Us about Future Equity Returns?*, Journal of Financial and Quantitative Analysis。
- Cremers & Weinbaum (2010), *Deviations from Put-Call Parity and Stock Return Predictability*, Journal of Financial and Quantitative Analysis。

**经济机制**

下行保护需求、异质信念和彩票偏好会改变偏斜。静态偏斜往往只是杠杆/波动代理；**偏斜相对自身历史的变化**更可能包含新增信息或情绪冲击。

**因子公式**

\[
SKEW_{i,t}=IV^{put}_{i,t}(\Delta\approx0.20)-IV^{call}_{i,t}(\Delta\approx0.20),
\]
\[
\Delta SKEW_{i,t}=SKEW_{i,t}-\operatorname{mean}_{252}(SKEW_{i,t}),
\qquad
S_{i,t}=-z(\Delta SKEW_{i,t}).
\]
使用同到期日、双侧有效报价；delta 不可用时用 moneyness 近似。偏斜快速变陡看空，变平看多。

**方向**

负号：下行偏斜创新上升看空；下降看多。

**数据需求**

OptionMetrics 全链期权、CRSP 收益与波动。需要可靠 delta 或 moneyness、到期日匹配和报价质量过滤。

**频率**

周度或月度；预注册主频率，避免同时扫描多周期。

**预期衰减**

高。静态 skew/smile 研究较早，方向在不同样本和估计方法下并不完全一致；本候选的价值只在“创新”与“条件化”，不在复制原始 level factor。

**长仓/LS 用法**

长仓：偏斜创新低/变平者超配。LS：可实施，但空腿可能是高崩盘风险股票，需借券与风控约束。

**与现有 core/盈利族相关性风险**

与 C4、IVOL、崩盘风险和低波暴露高度相关。必须对 C4、IV、RV、Beta 去相关；若与 C4 合并后无增量，应视为同一期权信息族。

**最小净成本检验**

报价过滤、到期日匹配、无未来修正；比较 level 与 innovation 两个版本，但只预注册 innovation 为主。报告剔除 C4 后的净增量、偏斜估计方法敏感性、top3000 结果与空头借券成本。

**优先级**

**P2。** 有新增信息潜力，但方向稳健性和与 C4 的去重是主要风险。

---

## C6. 盈余公告前不确定性化解（Pre-Earnings Uncertainty Resolution）

**论文/来源**

- Gao 等 (2025), *Uncertainty Risk Resolution Before Earnings Announcements*, Management Science；院方新闻稿曾用 *Uncertainty Resolution Before Earnings Announcements* 标题。
- Savor & Wilson (2016), *Earnings Announcements and Systematic Risk*, Journal of Finance：公告溢价具有风险成分。
- 2025 年院方新闻稿报告：公告窗口约 21 天，约 72% 的公告回报在公告前 10 天实现；论文策略月度风险调整回报约 2.48%。这是论文报告值，不是本地净成本结果。

**经济机制**

公告前投资者主动搜寻信息、分析师修正和管理层预告逐步消除不确定性；风险规避下降带来公告前正收益。该机制与公告后 SUE/PEAD 不同。

**因子公式**

论文的不确定性代理需以原文 PDF 为准。给定现有数据，可预注册一个**本地实现假设**：
\[
U_{i,t}=IV^{ATM}_{i,t}(30D)-IV^{ATM}_{i,t}(90D),
\]
对已知公告日 \(d_i\) 的股票，在 \(d_i-10\) 形成：
\[
S_{i,t}=z(U_{i,d_i-10}),\qquad t\in[d_i-9,d_i-1].
\]
\(S\) 高者持有至公告前一日退出，避免公告跳空。若原文使用不同代理，应以原文为主重新预注册，不得事后混合。

**方向**

正：公告前不确定性高、且正在化解者做多。

**数据需求**

IBES 计划/实际公告日期与时间；OptionMetrics ATM IV 与期限结构；CRSP 日收益。若 IBES 日期覆盖不足，需要额外公告日历数据，不能按财季截止日猜测。

**频率**

事件驱动，约每季一次；按事件持有 5–10 天。

**预期衰减**

中等，但很新。2025 年论文尚未经过多年实盘与多市场重复；事件溢价可能部分来自风险、流动性或公告时间选择，不能直接视为错误定价。

**长仓/LS 用法**

长仓：公告前短期超配，适合作为指增事件 sleeve。LS：公告前多空理论可行，但空头公告跳空风险大，需严格限制。

**与现有 core/盈利族相关性风险**

与波动率、公告风险、短期动量相关；与盈利水平相关性低。必须控制公告时间、行业集中、Beta 与 IV 水平，并区分风险溢价和选股 Alpha。

**最小净成本检验**

公告日必须 PIT；盘前/盘后公告分开。分别测试持有至公告前与跨公告两种版本，但主版本不跨公告。成本用 10/20/30bp 加事件冲击；报告净事件收益、每月换手、公告集中行业、top1000/top3000、剔除波动/公告风险后是否仍显著。

**优先级**

**P1/P2 边界。** 机制新且与本地失败 PEAD 不同；若公告日期或净成本不达标，应降为 P2。

---

## C7. R&D 投资惊喜 × 盈利质量（R&D Surprise Conditional on Profitability）

**论文/来源**

- Hou, Hsu, Wang, Watanabe & Xu (2022), *Corporate R&D and Stock Returns: International Evidence*, Journal of Financial and Quantitative Analysis。
- Li (2025), *The Role of Intangible Investment in Predicting Stock Returns: Six Decades of Evidence*, Financial Management。
- 本地 `ext_rd_at` 早期接近零、近期较强，说明简单 R&D 强度存在明显 regime 依赖。

**经济机制**

R&D 是无形的增长期权，但只有具备盈利能力和现金产生能力的公司更可能把 R&D 转化为未来现金流。无条件的“高 R&D 买入”会把过度投资和亏损成长混入。

**因子公式**

\[
RDQ_{i,q}=\frac{xrdq_{i,q}}{at_{i,q-1}},
\qquad
SurpRD_{i,q}=RDQ_{i,q}-\operatorname{mean}_{4}(RDQ_{i,q}),
\]
\[
S_{i,q}=z(SurpRD_{i,q})\cdot
I\!\left(GP_{i,q}>\operatorname{median}_{\mathcal I(i)}GP_{i,q}\right).
\]
高盈利公司的正 R&D 惊喜看多；低盈利公司的高 R&D 不给正信号。`xrdq` 缺失不得填零。

**方向**

条件为正：高盈利质量下的 R&D 增加；低盈利公司可设为零或单独检验负向。

**数据需求**

Compustat 季度 `xrdq`、`at`、`revt`、`cogs`、`rdq`；年度 `xrd` 用于稳健性；CRSP 行业/市值。当前 `xrd` 缺失约 55.8%，`xrdq` 缺失约 62.6%，缺失处理是主要风险。

**频率**

季度更新，月度持有；按 `rdq` 加至少一个季度滞后。

**预期衰减**

中等。R&D 文献较强，但简单 R&D 强度在 2026 年大样本中被归为基本失效的 intangibles 类；本地也显示 regime 依赖。只能测试“惊喜×盈利质量”的条件增量。

**长仓/LS 用法**

长仓 tilt 可行；LS 受缺失与行业集中限制，建议只做行业中性研究组合。

**与现有 core/盈利族相关性风险**

与 GP、OP、ROA、成长风格高度相关。必须剔除简单 `rd_at` 和盈利族后的残差惊喜；否则只是盈利因子的代理。

**最小净成本检验**

主样本限制 R&D 实际报告公司，并报告缺失选择偏差；做缺失指示变量、零填充仅作反事实对照，不作为主结果。比较季度/月度调仓、10/20/30bp；要求对现有六因子盈利指增组合有净增量。

**优先级**

**P2。** 有条件机制，但缺失率和盈利族冗余可能致命。

---

## C8. R&D 调整后盈利能力（R&D-Adjusted Operating Profitability）

**论文/来源**

- Novy-Marx (2013), *The Other Side of Value: The Gross Profitability Premium*, Journal of Financial Economics。
- Chen & Welch (2026)：R&D 调整后经营盈利是 2005 年后非微盘幸存盈利族之一。
- 本地 `cash_op`、`rd_op`、`cash_op_q` 曾显著，但正式混合稀释 momentum core。

**经济机制**

费用化 R&D 会压低会计盈利；加回 R&D 可更接近经济盈利。但 R&D 也是真实成本，不能无限加回。

**因子公式**

\[
OP^{RD}_{i,t}=
\frac{revt_{i,t}-cogs_{i,t}-xsga_{i,t}+xrd_{i,t}}{at_{i,t}}.
\]
实施前必须核对 Compustat 数据字典，确认 `xsga` 是否已包含 `xrd`，避免重复加回。`xrd` 缺失不填零；主结果仅用可观测公司，缺失版本另报。

**方向**

高 \(OP^{RD}\) 看多。

**数据需求**

Compustat 年度/季度损益表与总资产；CRSP 行业、市值。Compustat 为 restated，并非真正 as-reported PIT，需做披露滞后和后续修订敏感性。

**频率**

季度或年度更新，月度持有。

**预期衰减**

中高。2026 年证据显示盈利族整体仍有相对韧性，但项目本地已证明盈利因子作为独立腿会稀释核心。它更适合作为控制变量或指增内部 refinement，不应默认新增 sleeve。

**长仓/LS 用法**

长仓盈利 tilt 可行；LS 可做行业中性，但借券与成本仍需计入。

**与现有 core/盈利族相关性风险**

极高。与 GP、现金盈利、ROA、现有六因子指增组合重叠。价值仅在 R&D 调整后的残差，而非原变量。

**最小净成本检验**

与现有盈利六因子做替换实验和叠加实验；报告剔除 GP/OP/ROA 后的净增量、R&D 缺失行业覆盖、2006–2015/2016–2025 稳定性。若不能提高资本口径 Sharpe，只保留为控制变量。

**优先级**

**P3。** 文献支持但本地冗余风险最大，适合作为 C7 的对照而非主攻。

---

## C9. 行业相对投资冲击（Industry-Relative Investment Shock）

**论文/来源**

- Cooper, Gulen & Schill (2008), *Asset Growth and the Cross-Section of Stock Returns*, Journal of Finance。
- Hou, Xue & Zhang (2015), *Investing Factor*, Journal of Financial Economics/q-factor。
- 本地简单 asset growth、capital investment 已基本失败；Chen & Welch (2026) 也显示投资类异象在 2005 年后非微盘基本失效。

**经济机制**

行业内相对过度的资产扩张可能来自过度自信、代理问题或坏项目；但行业共同扩张不应误判为个股异常。只有**相对行业的投资冲击**才可能包含选股信息。

**因子公式**

\[
AG_{i,q}=\frac{at_{i,q}}{at_{i,q-4}}-1,
\qquad
AG^{rel}_{i,q}=AG_{i,q}-\operatorname{median}_{j\in\mathcal I(i)}AG_{j,q},
\]
\[
S_{i,q}=-z(AG^{rel}_{i,q})\,
I\!\left(r^{12-1}_{i,q}<\operatorname{median}_{\mathcal I(i)}r^{12-1}_{i,q}\right).
\]
方向为负：行业相对高投资且前期价格未充分反映者看空。加入动量条件是为了区分“过度投资”与“高增长”，不是扫描最优参数。

**方向**

负号。

**数据需求**

Compustat 季度总资产、`rdq`；CRSP 行业、12–1 动量、市值。需处理并购、财务公司、资产重组异常值。

**频率**

季度更新，月度持有。

**预期衰减**

高。经典 AG/capx 已多次被本地否定；本候选只是去行业均值并加条件，不能视为新发现。若不能显著优于简单 AG，应淘汰。

**长仓/LS 用法**

长仓：低行业相对投资冲击者超配；LS：行业中性，但需排除并购/重组驱动。

**与现有 core/盈利族相关性风险**

与价值、投资、盈利、动量相关。必须对简单 AG、capx、净发行和行业动量去相关。

**最小净成本检验**

 Winsorize、剔除并购与资产跳变；比较无条件 AG 与条件版本，报告条件版本是否提供净增量。若只在去行业后改善但绝对收益很小，仍不足以进入资本组合。

**优先级**

**P3。** 属于探索性负向筛选，不优先购买数据或工程资源。

---

## C10. 修正—价格背离（Revision–Price Divergence）

**论文/来源**

- Chan, Jegadeesh & Lakonishok (1996) 的修正动量与价格反应不足。
- Bouchaud et al. (2019) 的粘性预期。
- Mill Street (2023) 发现修正与价格动量/估值结合可改善预测，但结果为毛收益业界证据。

**经济机制**

分析师已持续上修，但价格尚未形成相应趋势，可能意味着修正尚未被充分交易；反之，价格已大涨而修正未跟进，则追高风险较高。

**因子公式**

\[
S_{i,t}=z(B_{i,t}^{(60)})\cdot
\left[-z\!\left(r_{i,t-63:t-21}\right)\right].
\]
即“修正为正、过去 2–12 月价格弱”得分高。使用跳过最近一月的动量，避免与短期反转混同。

**方向**

正：正修正与价格滞后的组合看多；负修正与价格滞后的组合看空。

**数据需求**

IBES 修正广度 + CRSP 日收益、市值、行业。

**频率**

月度。

**预期衰减**

中高。本质是修正与动量的条件交互；若交互不显著，就会退化为 C1 或普通动量。

**长仓/LS 用法**

长仓 tilt 可行；LS 行业中性。需避免把“价格弱”单独作为便宜或反转信号。

**与现有 core/盈利族相关性风险**

与 C1、12–1 动量、短期反转高度相关。必须做完整交互项回归，并报告剔除 C1 和动量后的残差收益。

**最小净成本检验**

预注册 20/60/120 天修正窗口中的 60 天主版本；其他仅作敏感性。报告交互项净 t、C1 增量、top3000、子期稳定性与 10/20/30bp 成本。

**优先级**

**P2。** 实现成本低（有 IBES 后），但与 C1 共享数据，适合作为同一研究包的第二个规格。

---

## 四、广泛筛查后未进入核心候选的方向

### 4.1 简单 PEAD / SUE

本地已有日历 SUE、真实 `rdq` 事件 SUE、大盘 PEAD、小盘 SUE 等失败记录：事件 SUE 净 Sharpe 约 0.407、与动量相关约 0.555，正式混合降低 Sharpe；大盘 PEAD NW-t 仅 1.55。故不再把“再做一个 SUE 腿”列为新候选。C6 是公告前机制，C10 是分析师修正机制，均不等同于 PEAD。

### 4.2 MAX、低波、BAB、GP 包装

本地 MAX/IVOL/range-vol/idio-vol/52-week-high 相关约 0.92–0.98，多数是同一 Beta/低波通道；最新五腿过滤均未改善。GP 搜索 13,500 次无严格幸存者。没有新条件机制时，不推荐重启。

### 4.3 Lazy Prices / 10-K 文本变化

Cohen, Malloy & Nguyen (2020), *Lazy Prices*, Journal of Finance：1995–2014 样本中，买入“未改变报告语言/结构”的公司、做空“改变者”，原始月 Alpha 最高约 188bp，年化异常收益超过 22%。机制是投资者忽视简单文本变化，而非传统公告反应不足。

**未进入核心候选原因：**需要 SEC 10-K/10-Q 原文、历史版本对齐和文本解析，超出当前列明的五类数据；且 NLP/LLM 已显著降低实现摩擦，“高摩擦护城河”可能被侵蚀。若未来允许新增 SEC filing 数据，可作为 P2 单独预注册，但必须做 2015–2025 发表后净成本复现。

### 4.4 ETF 流量 / 拥挤

Ben-David, Franzoni & Moussawi (2018), *Do ETFs Increase Volatility?*, Journal of Finance，以及后续 ETF 需求压力文献表明，ETF 申赎会通过一篮子交易影响成分股价格。该方向需要 ETF 日度份额/流量、历史持仓和 AP 申赎数据，不能仅由 CRSP 个股数据实现。

**未进入核心候选原因：**数据不在指定范围；ETF 流量与收益双向因果，容易把追涨杀跌误认为可交易压力；高频版本成本高。若新增 ETF 数据，优先研究“非信息性流量冲击后的反转”，而不是“流入即买入”。

### 4.5 简单盈利、资产增长、资本开支、净发行

这些方向本地已有失败或稀释记录。2026 年 Chen–Welch 也显示盈利是少数相对幸存族，但长仓侧选择偏差调整后接近零。C7/C8 只作为条件 refinement，C9 只作为探索性负向筛选，均不默认加入组合。

---

## 五、数据获取优先序

1. **IBES 逐分析师 EPS 预测快照与公告日期**：解锁 C1、C2、C6、C10，是覆盖面最广的一笔数据投资。
2. **OptionMetrics 个股期权链**：解锁 C4、C5、C6；重点字段为 `iv`、`delta`、`strike_price`、`exdate`、`cp_flag`、买卖价差、成交量和持仓量。
3. **SEC Form 4 结构化交易与脚注**：解锁 C3；必须保留 SEC 接收时间与 10b5-1/例行交易信息。
4. **Compustat as-reported/PIT 历史版本**：当前 restated 数据不足以完全消除财务候选的前视偏差；`rdq` 只能部分缓解。
5. **可选新增**：SEC 10-K/10-Q 历史原文、ETF 份额与持仓数据。它们分别对应 Lazy Prices 和 ETF 流量方向，但不属于本次核心十候选。

---

## 六、最终研究排序

| 排名 | 候选 | 主要优势 | 主要失败模式 | 建议 |
|---|---|---|---|---|
| 1 | C1 IBES 修正广度加速 | 新信息、长仓友好、与盈利族不完全重复 | 退化为动量；IBES PIT 错误 | 先买数据，首先做 |
| 2 | C4 残差化 IV–RV | 2026 大样本少数幸存信号；与 core 差异大 | 重复低波/BAB；期权报价噪声 | 必须残差化，首先做 |
| 3 | C6 公告前不确定性化解 | 2025 新机制；不同于本地失败 PEAD | 事件换手/成本；公告日期偏差 | 小规模事件 sleeve 先验证 |
| 4 | C10 修正—价格背离 | 实现简单，可和 C1 共用数据 | 只是 C1 或动量换皮 | 作为 C1 的第二规格 |
| 5 | C3 机会主义内部人买入 | 信息独特、长仓自然 | 2026 最新证据偏负；微盘/首日跳空 | 跳过首日，top3000 一票否决 |
| 6 | C2 行业同行修正扩散 | 行业信息扩散 | 本地行业动量已无增量 | 仅在 C1 后做增量检验 |
| 7 | C5 偏斜创新 | 期权信息新维度 | 方向不稳、与 C4 高相关 | 与 C4 一起去重 |
| 8 | C7 R&D 惊喜×盈利 | 条件机制合理 | R&D 缺失 60%、盈利冗余 | 缺失与选择偏差先行 |
| 9 | C8 R&D 调整盈利 | 文献幸存族 | 本地盈利腿已稀释核心 | 只作控制/refinement |
| 10 | C9 行业相对投资冲击 | 负向筛选、低换手 | 经典 AG 已失败 | 探索性，不优先 |

**采纳原则：**任何候选只有在“论文证据—本地 PIT 实现—净成本—长仓适用—资本口径增量 Sharpe”五关全部通过后才进入预注册采纳；CI 含零、子期变号或仅靠 Beta/对冲改善，均不得写成已发现新 Alpha。

---

## 七、主要来源

### 发表后衰减与成本

- McLean & Pontiff (2016), *Does Academic Research Destroy Stock Return Predictability?*, Journal of Finance 71(1), 5–32. [DOI](https://doi.org/10.1111/jofi.12365)
- Chen & Velikov (2023), *Zeroing in on the Expected Returns of Anomalies*, Journal of Financial and Quantitative Analysis 58(3), 968–1004. [DOI](https://doi.org/10.1017/S0022109022000253)
- Chen & Zimmermann (2020), *Publication Bias and the Cross-Section of Stock Returns*, Review of Asset Pricing Studies 10(2), 249–289. [DOI](https://doi.org/10.1093/rapstu/raa001)
- Hou, Xue & Zhang (2020), *Replication of Anomalies*, Journal of Financial and Quantitative Analysis. [期刊入口](https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis)
- Chen & Welch (2026), *What Useful Alphas?*, arXiv:2607.06502. [摘要](https://arxiv.org/abs/2607.06502) / [全文](https://arxiv.org/html/2607.06502v1)

### 分析师修正与公告

- Mill Street Research (2023), *Do Analyst Estimate Revisions (Still) Help Forecast Relative Stock Returns?* [业界研究](https://www.millstreetresearch.com/do-analyst-estimate-revisions-still-help-forecast-relative-stock-returns/)
- Gao 等 (2025), *Uncertainty Risk Resolution Before Earnings Announcements*, Management Science；院方新闻稿 [研究成果介绍](https://news.qq.com/rain/a/20250617A02G9N00)
- Savor & Wilson (2016), *Earnings Announcements and Systematic Risk*, Journal of Finance. [院方摘要](https://sf.cufe.edu.cn/kydt/kyjg/zgzcglyjzx/xzzq/../../../../info/1198/6593.htm)

### 内部人

- Cohen, Malloy & Pomorski (2012), *Decoding Inside Information*, Journal of Finance. [DOI](https://doi.org/10.1111/jofi.12008)
- Zhao (2026), *Insider Purchases Far Below the 52-Week High: Decomposing the Disclosure Reaction in Microcap Equities*, arXiv:2602.06198v2. [摘要](https://arxiv.org/abs/2602.06198)

### 期权

- Bali & Hovakimian (2009), *Volatility Spreads and Expected Stock Returns*, Management Science 55(11), 1797–1812. [期刊 DOI](https://doi.org/10.1287/mnsc.1090.1061)
- Feng, Zhang & Friesen (2015), *The Relationship between the Option-Implied Volatility Smile, Stock Returns and Heterogeneous Beliefs*, International Review of Financial Analysis. [检索元数据](https://m.zhangqiaokeyan.com/academic-journal-foreign_international-review-financial-analysis_thesis/020414395279.html)
- WRDS OptionMetrics 数据说明. [WRDS](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/optionmetrics/)

### R&D、无形投资与投资

- Hou, Hsu, Wang, Watanabe & Xu (2022), *Corporate R&D and Stock Returns: International Evidence*, Journal of Financial and Quantitative Analysis. [院方论文列表](https://saif.sjtu.edu.cn/journal-papers/subject?page=22&year=0)
- Li (2025), *The Role of Intangible Investment in Predicting Stock Returns: Six Decades of Evidence*, Financial Management. [出版元数据](https://www.x-mol.com/paper/journal/8095?r_detail=1734817768243171328)
- Cooper, Gulen & Schill (2008), *Asset Growth and the Cross-Section of Stock Returns*, Journal of Finance. [RePEc](https://econpapers.repec.org/article/blajfinan/v_3a63_3ay_3a2008_3ai_3a4_3ap_3a1609-1651.htm)

### 未入选但已筛查

- Cohen, Malloy & Nguyen (2020), *Lazy Prices*, Journal of Finance 75(3), 1371–1415. [NBER/RePEc 摘要](https://ideas.repec.org/p/nbr/nberwo/25084.html)
