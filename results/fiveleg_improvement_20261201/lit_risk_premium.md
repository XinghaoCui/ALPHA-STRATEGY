# 风险暴露 / 风险溢价视角：五腿策略超额收益提升候选（文献调研）

- 日期：2026-12-01
- 调研角度：哪些风险溢价可系统性捕获；风险解释 vs mispricing 解释；条件 beta / 状态依赖择时；拥挤度 / 因子动量 / 因子估值；尾部风险溢价；2020 后因子衰减。
- 基线参照：`results/fiveleg_improvement_20261201/baseline_config.json`（五腿 core / small / wq40Q / neissQ / ipca，inverse-vol 配置，10bp 成本，评估窗 2015-02 ~ 2025-12 共 131 个月，label 月参考 Sharpe≈1.007；core 池 top1000、small 池 1001–3000）。
- 方法：WebSearch 检索 + 摘要 / 二手综述交叉核对（NBER / SSRN / 期刊页 / QuantPedia / openassetpricing / AQR / 作者主页）。优先 2018–2026 近期证据 + 经典奠基。关键数字尽量双源核对；未能直接读原文表格的数字标注"转引"。
- 本地数据盘点（影响可行性判断）：CRSP 日频（价 / 收益 / 市值 / 量 / 股数，`load_crsp` 支持 `adjopen`/`adjclose`，见 `overnight_smallcap_leg.py:181`）；Compustat 年报季报 RESTATED；FF 日频因子 parquet（1999-12 ~ 2025-12）；OAP 212 因子公开收益。免费外部：FRED / FINRA 保证金余额 / SEC 13F / Form4 / 纽约联储一级交易商 / Fed Z.1。

**证据强度定义**
- ★★★ 强：顶刊 + 独立复现 / 跨国样本 + 机制证据较一致。
- ★★ 中：顶刊但存在公开争论，或样本 / 成本敏感性大，或数字转引自二手综述。
- ★ 弱：工作论文 / 媒体转引机构数据 / 结论尚未被独立验证。

**总览（11 个候选）**

| # | 候选 | 主要渠道 | 新数据需求 | 优先级 | 证据 |
|---|------|----------|-----------|--------|------|
| 1 | 因子动量择时（OAP 收益时序） | alpha 增强 / 权重动态化 | 无 | 高 | ★★★ |
| 2 | 腿级波动率管理 / 条件风险缩放 | 风险缩放（夏普） | 无 | 高（但增量存疑，见正文） | ★★★（有争论） |
| 3 | 隔夜 / 日内风险分解升级小盘隔夜腿 | alpha 精化 + 成本 | 无（adjopen 已有） | 高 | ★★★ |
| 4 | 彩票 / IVOL 空头侧筛（MAX、IVOL） | 空头侧 alpha + 尾部保护 | 无 | 高 | ★★★ |
| 5 | 拥挤度 / 发表后衰减"折扣层" | 选择纪律 + 风险预警 | 无（13F 可选） | 高（元框架） | ★★★ |
| 6 | BAB / BAC 低贝塔风险溢价 | 分散 + 条件择时 | 无（TED 替代需 FRED） | 中 | ★★★（机制有争论） |
| 7 | 流动性风险溢价（水平 +  beta） | 分散（小盘腿倾斜） | PS 因子免费下载（可选） | 中 | ★★★（成本敏感） |
| 8 | 中介资本 / 融资约束状态缩放 | 风险缩放 / 状态择时 | 免费（Fed / NY Fed / FINRA） | 中 | ★★ |
| 9 | 横截面尾部风险 beta | 尾部保护 / 风险缩放 | 无（期权 VRP 需付费新数据） | 中 | ★★ |
| 10 | 质量 / 盈利能力溢价（QMJ 式） | 防御倾斜 / 空头筛 | 无 | 中低（当前状态不利） | ★★★（近期回撤大） |
| 11 | 因子估值差反向择时 | 权重动态化 | 无 | 低 | ★★（净成本证据弱） |

---

## 候选 1：因子动量择时（用 OAP 212 因子公开收益做时序动量）

**① 经济机制**：因子收益存在序列相关（反应不足 + 套利资本缓慢流入），近期表现好的因子未来一段时间继续好。这不是新风险溢价，而是对已有风险溢价 / mispricing 的**时变捕获**：因子溢价本身时变，因子动量是最便宜的时变代理。

**② 学术来源**
- Gupta & Kelly (2019), "Factor Momentum Everywhere", *Journal of Portfolio Management*：65 个特征因子中 59 个一阶自相关为正、49 个显著；组合所有因子 TSFM 择时的年化 Sharpe≈0.84；1 个月回看对 47 个因子产生显著正 alpha。[论文页](https://paperswithbacktest.com/strategies/factor-momentum-everywhere)、[Alpha Architect 综述](https://alphaarchitect.com/the-explanatory-power-of-factor-momentum/)
- Ehsani & Linnainmaa (2022), "Factor Momentum and the Momentum Factor", *Journal of Finance*：个股动量在很大程度上是因子动量的体现（因子收益持续性驱动），控制因子动量后个股动量 alpha 大幅缩水。[综述转引](https://cloud.tencent.com/developer/article/2269028)
- 风险 / 争论：因子动量 2020 年后表现不稳（见候选 5 衰减框架）；Asness (2016) 警告一切因子择时的换手成本。

**③ 数据可行性**：**完全本地**。OAP 212 因子日 / 月收益已在库（`exp_oap_screen.py` 已打通）。无需任何新数据。注意 OAP 收益是"论文口径"（含微盘、毛收益），用于择时信号可以，用于收益预期必须打折（候选 5）。

**④ 预期改善渠道**：alpha / 权重动态化。对五腿中可映射到 OAP 因子的腿（动量核心→mom 类、净发行→neiss 类、IPCA→协方差类）做 1/3/6/12 月回看的 TSFM 缩放（sign + 幅度截断 ±2），替代部分静态 inverse-vol 权重。

**⑤ 与现有五腿相关性预判**：信号与腿自身收益自相关高（这是设计使然），但**择时叠加层与腿原始收益相关性低**（择时只改幅度不改方向时近似正交）。与 inverse-vol 配置部分重叠（都降高波动期暴露），净增量需实验分离。

**⑥ 优先级：高。最小可证伪实验**：在 `walkforward_protocol` 下，对五腿各自收益做 1/3/6/12 月 TSFM（仓位 = clip(过去 k 月累计收益 / 长期波动, -2, 2) 的符号 × inverse-vol），与静态 iv 基线对比扣 10bp 成本后的 rf 超额 Sharpe / CAGR；预注册"至少一个回看窗在 2015–2025 全窗 + 两个子窗同时改善 ≥0.05 Sharpe 才算通过"。失败判据：仅全样本内改善、子窗不一致。

---

## 候选 2：腿级波动率管理 / 条件风险缩放（Moreira–Muir 及其批评）

**① 经济机制**：波动率可预测而期望收益不随波动同比例变化 → 高波动期降杠杆产生正 alpha。Moreira–Muir 明确指出这**难以用传统风险解释**（衰退期反而少冒险），更接近"波动率管理免费午餐"或杠杆约束 / 行为机制。对动量腿，机制是规避 momentum crash（熊市后高波动反弹期空头腿被轧）。

**② 学术来源**
- Moreira & Muir (2017), "Volatility-Managed Portfolios", *Journal of Finance*：对市场、价值、动量、盈利、ROE、投资、BAB 均产生大 alpha；管理后市场组合相对原组合 alpha≈4.9%/年、Sharpe 提升约 25%。[摘要](https://economy.alljournals.cn/view_abstract.aspx?aid=C0AA8CB0927F7510A298847FF5ED4F80&pcid=4182BDE6AAE91C51&st=aipub)、[数字转引](https://summitward.com/learn/volatility-targeting)
- Barroso & Santa-Clara (2015), *JFE*：已实现波动缩放动量，Sharpe 约翻倍。[QuantPedia 转引](https://quantpedia.com/strategies/momentum-factor-effect-in-stocks)
- Daniel & Moskowitz (2016), "Momentum Crashes", *JFE*：动态动量（条件 Sharpe 缩放，GJR-GARCH）1934–2013 Sharpe 1.20 vs 静态 0.68。[转引](https://cloud.tencent.com/developer/article/2269028)
- **批评（必须诚实列出）**：Liu, Tang & Zhou (2019, *JPM*) "Volatility-Managed Portfolio: Does It Really Work?" 指出全样本定标杠杆 L 有前视 / 样本内选择问题，部分增益不可实时复制。[中文综述](https://m.renrendoc.com/paper/219473175.html)

**③ 数据可行性**：**完全本地**（CRSP 日频已实现波动）。

**④ 预期改善渠道**：风险缩放（夏普 / MDD），不是新 alpha 源。

**⑤ 与现有五腿相关性预判**：**基线已含动量腿目标波动 + 组合层 inverse-vol 风险平价**，本候选的增量空间被现有机制吃掉大半。剩余可测增量：(a) 腿级（而非组合级）逆已实现方差缩放；(b) 对 small / wq40 / neiss 等非动量腿是否同样有效；(c) 下行波动 vs 全波动。

**⑥ 优先级：高（实验便宜），但预期增量中等偏低。最小可证伪实验**：固定组合层 iv 不变，仅对单腿叠加"上月已实现方差倒数"缩放（杠杆定标用滚动窗而非全样本，规避 Liu et al. 批评），逐腿 A/B；预注册"扣成本后组合 Sharpe 改善 <0.03 即判无增量"。这是防重复建设实验，失败也有价值（确认现有机制已饱和）。

---

## 候选 3：隔夜 / 日内风险分解——直接升级小盘隔夜反转腿

**① 经济机制**：隔夜与日内收益由不同投资者 clientele 定价（散户开盘前 / 机构收盘），存在"拉锯战"。关键风险结论：**市场 beta 在隔夜段被正向定价、日内段负向**（Hendershott et al.）——即隔夜收益携带真正的系统性风险溢价，而日内反转更多是流动性 / 微观结构补偿。动量收益大部分来自隔夜段且隔夜段收益持续性更强。

**② 学术来源**
- Lou, Polk & Skouras (2019), "A Tug of War: Overnight Versus Intraday Expected Returns", *JFE* 134(1):192–213：隔夜 / 日内各自强持续、互相反转；机构收盘压价、散户开盘推价。[RePEc](https://ideas.repec.org/a/eee/jfinec/v134y2019i1p192-213.html)（转引见[天风综述](http://m.hibor.com.cn/wap_detail.aspx?id=ed3c9bb1cf2b1c3f524e3d6fc590f18d)）
- Hendershott, Livdan & Rösch (2020), "Asset Pricing: A Tale of Night and Day", *JFE*：beta 与隔夜期望收益正相关、与日内负相关；CAPM 在隔夜段成立。[转引](https://www.sciencedirect.com/science/article/abs/pii/S1044028323000224)
- Bogousslavsky (2021), "The Cross-Section of Intraday and Overnight Returns", *JFE*：多个异象收益集中在隔夜段。[期刊页](https://www.sciencedirect.com/science/article/abs/pii/S0304405X21000854)
- Akbas, Boehmer, Jiang & Koch (2022), "Overnight Returns, Daytime Reversals, and Future Stock Returns", *JFE* 145(3):850–875：高频正隔夜收益次日被日内反转，拉锯强度预测横截面收益。[RePEc](https://ideas.repec.org/a/eee/jfinec/v145y2022i3p850-875.html)

**③ 数据可行性**：**完全本地**。`load_crsp(columns=[...,"adjopen","adjclose"])` 已在 `overnight_smallcap_leg.py` 使用；隔夜 = open/prevClose − 1，日内 = close/open − 1 可直接构造。无需 TAQ。

**④ 预期改善渠道**：alpha 精化 + 成本。现有小盘隔夜反转腿可测试：(a) 信号只用隔夜段累计反转 vs 全收益反转（文献预测隔夜段信号更纯）；(b) 持仓收益拆隔夜 / 日内归因，若日内段贡献为负可改 open→close 或缩短持有；(c) 用"隔夜 beta"替代全日 beta 做对冲，可能降低对冲残差。

**⑤ 与现有五腿相关性预判**：与动量核心**负相关或低相关**（隔夜反转 vs 12-1 动量；且动量收益偏隔夜、反转偏日内，分解后两腿信号源分离更干净）。与 wq40 量价腿中等相关。

**⑥ 优先级：高。最小可证伪实验**：在 small 腿现有框架内做 2×2（信号：全收益 vs 纯隔夜；执行：open→open vs close→close），同窗同成本对比；预注册"纯隔夜信号 + 现有执行在扣成本 Sharpe 上改善 ≥0.05 且换手不升 >20% 才采纳"。另做收益归因表（隔夜 / 日内贡献）作为诊断产物。

---

## 候选 4：彩票需求 / 特质波动空头侧筛（MAX、IVOL）

**① 经济机制**：投资者（尤其散户）高估小概率大涨（彩票偏好），推高高 MAX / 高 IVOL 股价 → 未来低收益。这是 **mispricing + 套利限制**（做空贵、机构不碰）而非补偿性风险溢价——但正因为套利限制持续存在，空头侧溢价可持续。对五腿的价值主要在**空头腿质量**：避开"便宜但会轧空"的彩票股。

**② 学术来源**
- Ang, Hodrick, Xing & Zhang (2006), *JF*：高 IVOL 组相对低 IVOL 组月均低约 1.06%（经典 IVOL 之谜）。[NBER 页](https://ideas.repec.org/r/nbr/nberwo/10852.html)
- Bali, Cakici & Whitelaw (2011), "Maxing Out", *JFE*：低 MAX 组跑赢高 MAX 组约 1.03%/月，控制规模 / BM / 动量 / IVOL 后仍显著。[数字转引](https://www.sciencedirect.com/science/article/abs/pii/S1059056017307517)
- Bali, Brown, Murray & Tang (2017), *JFQA*：彩票需求可解释 beta 异象（与候选 6 的杠杆约束解释对立）。[转引](https://zhuanlan.zhihu.com/p/130413019)
- Stambaugh, Yu & Yuan (2015), *JFE*：IVOL 之谜是 mispricing（空头侧驱动、情绪依赖）——支持"用作空头筛而非独立多空腿"。
- 近期： lottery 策略收益依赖投机情绪状态（[J. Empirical Finance 2022](https://www.sciencedirect.com/science/article/abs/pii/S0927539822000858)）；高 MAX 效应集中在低机构持股股（需 13F，免费但滞后）。

**③ 数据可行性**：**完全本地**。MAX = 月内最高 5 日均收益、IVOL = 对 FF 日频回归残差波动，CRSP+FF 即可。机构持股过滤需 13F（免费、45 天滞后，可选增强）。

**④ 预期改善渠道**：空头侧 alpha + 尾部保护（彩票股是轧空 / 崩盘反弹重灾区）。不建议做独立第 6 腿（与现有空头重叠、容量小），建议做**空头准入过滤器**。

**⑤ 与现有五腿相关性预判**：与 wq40 / neiss 空头腿持仓重叠度高（高 MAX 常是净发行多、量价差的股）；作为过滤器是"修剪"而非"新增"，组合层面相关性影响小。与 small 隔夜反转腿的空头可能冲突（反转空头常是近期大涨股=高 MAX），需专门检查两腿交互。

**⑥ 优先级：高。最小可证伪实验**：对 wq40Q / neissQ 空头候选池加"剔除当月 MAX 前 10%"过滤，A/B 扣成本对比；预注册"组合 Sharpe 改善 ≥0.03 或空头腿最大单月亏损改善 ≥20% 且 CAGR 不降"。同时输出与 small 腿空头重叠度报告。

---

## 候选 5：拥挤度 / 发表后衰减"折扣层"（元框架，非新 alpha）

**① 经济机制**：异象收益 = mispricing 被套利资本侵蚀的存量。学术发表 → 知情交易涌入 → 溢价衰减 + 持仓相关性上升（拥挤）→ 尾部回撤风险上升。对"用 OAP 212 因子筛新 alpha"的现有流程（`exp_oap_screen.py`），这是**必须内建的先验折扣**，否则筛选本身在挖衰减后的残羹。

**② 学术来源**
- McLean & Pontiff (2016), *JF*：97 个异象，样本外收益降 26%、发表后降 58%（32% 归因发表后知情交易）；发表后组合间相关性上升；衰减在高 IVOL / 低流动性股中更慢（套利限制保护溢价）。[摘要转引](https://xueshu.baidu.com/usercenter/paper/show?paperid=6fd538877e49aa88199a9b22d646aa57)、[QuantPedia](https://quantpedia.com/in-sample-vs-out-of-sample-analysis-of-trading-strategies/)
- Chen & Velikov (2023), "Zeroing In on the Expected Returns of Anomalies", *JFQA* 58(3):968–1004：120 个因子扣有效价差后样本内月均从 >0.6% 降到 0.3%，样本外为负；经验贝叶斯修正选择偏差后，最强 5% 因子发表后月均仅 0.21%（市值加权 0.07%）。[作者页](https://sites.google.com/site/chenandrewy/publications)、[数字转引](https://m.douban.com/book/review/14653063/)
- Hou, Xue & Zhang (2020), "Replicating Anomalies", *RFS*：452 个异象中 65% 在控制微盘后不显著。[转引](https://summitward.com/learn/beyond-fama-french-factor-models)
- Jensen, Kelly & Pedersen (2023), "Is There a Replication Crisis in Finance?", *JF* 78(5):2465–2518：153 因子 / 93 国，贝叶斯框架下约 85% 可复现、13 主题聚类——**反驳"全灭论"**：多数因子真实存在，但独立主题只有十几个。[期刊页](https://ideas.repec.org/a/bla/jfinan/v78y2023i5p2465-2518.html)、[数据站](https://jkpfactors.com/)
- Chen & Zimmermann (2022), "Open Source Cross-Sectional Asset Pricing", *Critical Finance Review*：207+ 预测变量开源复现，发表后衰减与 MP 一致（样本内越强衰减越大）。[arXiv 相关](https://arxiv.org/html/2206.15365v10)
- Lou & Polk (2022), "Comomentum", *RFS* 35(7):3272–3302：动量多空两端股票的高频异常收益相关性（comomentum）度量套利拥挤；高 comomentum 预测低动量收益与更多崩溃。[RePEc](https://ideas.repec.org/a/oup/rfinst/v35y2022i7p3272-3302..html)
- 2026 最新："What Useful Alphas?"（[arXiv 2607.06502](https://arxiv.org/html/2607.06502v1)，工作论文）：异象中位月收益从全样本全股票的 48bp 降到"2005 后 + 大市值"的 7bp（约 -85%），两个因素近似相乘。★（工作论文，但与 HXZ/CV 方向一致）
- 拥挤度实操综述：MSCI 框架（估值差 / 配对相关 / 因子动量 / 相对波动 + 融券利用率），[CFA Institute digest](https://rpc.cfainstitute.org/research/cfa-digest/2014/01/standing-out-from-the-crowd-measuring-crowding-in-quantitative-strategies-digest-summary)、[中文转引](https://bigquant.com/wiki/doc/U7Vca9Hr1D)。

**③ 数据可行性**：**完全本地**（OAP 收益 + CRSP 相关性 + Compustat 估值差）。13F 拥挤度可选（免费、滞后 45 天）。融券利用率需付费数据（标注：缺）。

**④ 预期改善渠道**：不直接加 alpha，而是 (a) 对 OAP 筛选出的候选预期收益统一乘衰减折扣（建议先验：毛收益 ×0.4–0.5 再扣成本，依据 MP58% + CV 成本）；(b) 用 comomentum 式配对相关 + 估值差 + 因子波动做五腿拥挤预警，拥挤极值时降 gross（与候选 8 状态缩放联动）；(c) 筛选时优先"高 IVOL / 低流动性 / 套利限制强"的因子（MP 发现这类衰减慢）——但注意与容量 / 成本目标冲突，需权衡。

**⑤ 与现有五腿相关性预判**：不适用（元框架）。但注意：五腿本身多为已发表因子，**应假设当前真实溢价只有论文值的 40–60%**，这直接校准"提高 rf 超额 CAGR"目标的合理预期。

**⑥ 优先级：高（先于任何新腿建设）。最小可证伪实验**：对 `exp_oap_screen.py` 历史筛出的候选，按发表年份分组回测 2015–2025 实现收益 vs 论文样本收益，验证衰减率是否落在 40–70% 区间；对五腿各建 comomentum 式拥挤指标（多空两端残差相关 60 日均值），检验指标极值后 3 个月腿收益是否显著更差（预注册 t>2 才算预警有效）。

---

## 候选 6：BAB / BAC 低贝塔风险溢价（杠杆约束机制）

**① 经济机制**：杠杆受限投资者为追求高收益超配高 beta 股 → 高 beta 被高估、低 beta 被低估。BAB = 做多低 beta（杠杆到 beta=1）做空高 beta（去杠杆到 beta=1），捕获的是**杠杆约束租金**，介于风险与 mispricing 之间。BAC（betting against correlation）把 beta 拆成波动 × 相关性，发现相关性端同样有溢价，支持杠杆约束而非纯彩票解释。

**② 学术来源**
- Frazzini & Pedersen (2014), "Betting Against Beta", *JFE* 111(1):1–25：美股 BAB 1926–2012 Sharpe≈0.78（转引记忆值，原文表 1）；TED 收紧（融资约束强）时 BAB 未来收益更好；20 个国际市场 + 多资产类别一致。[Alpha Architect 综述](https://alphaarchitect.com/2022/04/betting-against-beta-new-insights/)
- Asness, Frazzini, Gormsen & Pedersen (2020), "Betting Against Correlation", *JFE* 135(3):629–652：BAC 与 BAV 均显著；保证金借款低（约束紧）时 BAB/BAC 都更好；赌场分红（博彩偏好代理）只解释 MAX 不解释 BAB。[中文详述](https://zhuanlan.zhihu.com/p/614727425)
- 对立证据：Bali et al. (2017) 彩票需求解释（候选 4）；Schneider, Wagner & Zechner (2020) 偏度解释；"Betting against betting against beta" (2022, *JFE* 143(1):80–106) 质疑 BAB 对构造细节敏感。[RePEc](https://ideas.repec.org/a/eee/jfinec/v143y2022i1p80-106.html)
- 2025 最新：β 异象的波动率难题（*JFE* 2025）：低波动状态下 BAB Sharpe 约为全样本 2 倍、FF6 无法解释其条件表现——BAB 在"最不需要风险补偿时"表现最好，进一步挑战纯风险解释。[中文综述](https://zhuanlan.zhihu.com/p/1949926160579429506)
- Blitz, van Vliet & Baltussen (2020), "Beyond the Volatility Anomaly", *JPM*：低波效应不能被行业 / 彩票 / 已知因子完全解释，稳健存在。[综述](https://link.springer.com/article/10.1007/s11408-023-00427-0)

**③ 数据可行性**：**完全本地**（CRSP 日频滚动 beta / 相关性，FF 市场因子）。条件变量 TED 已停发（2022），可用 FRED 的 SOFR–TBill 或 EFFR–OIS 替代 + FINRA 保证金余额（免费）。

**④ 预期改善渠道**：分散（BAB 与动量长期负相关，是动量崩溃的天然对冲）+ 条件择时（融资紧张期加仓）。注意 BAB 多头需杠杆，与本项目"低波绝对收益"定位有张力——建议以**低 beta 倾斜 / 对冲端优化**形式进入，而非全量 BAB。

**⑤ 与现有五腿相关性预判**：与动量核心（β 对冲后）**中低相关**；与 low-vol 原型高度重叠（BAB≈杠杆化低波多空）——若未来复活低波腿，BAB 是其理论升级而非新增。与 small 隔夜反转腿低相关。2020 后 BAB 类策略拥挤度上升（候选 5 折扣适用）。

**⑥ 优先级：中。最小可证伪实验**：构造 BAC（波动 5 组内按相关性 2 分，β 中性多空，top1000 池），检验 2015–2025 扣成本后与五腿组合的相关性及增量 Sharpe；再做条件版（FINRA 保证金余额同比低时 ×1.5）A/B。预注册"增量 Sharpe ≥0.05 且与组合相关 <0.3 才考虑入腿"。

---

## 候选 7：流动性风险溢价（水平 + 系统性 beta）

**① 经济机制**：两层：(a) 流动性水平溢价——持有难卖的股票要求补偿（Amihud）；(b) 流动性风险溢价——收益对**市场流动性冲击**敏感的股票在危机时跌最狠，要求事前补偿（Pástor–Stambaugh）。这是教科书级的真实风险溢价（非 mispricing），但**实现成本与溢价同源**（赚的就是别人不愿付的流动性成本）。

**② 学术来源**
- Amihud (2002), *J. Financial Markets*：|ret|/volume 非流动性指标，预期非流动性正向预测超额收益。
- Pástor & Stambaugh (2003), "Liquidity Risk and Expected Stock Returns", *JPE* 111(3):642–685：流动性 beta 最高组比最低组年多赚约 7.5%（风险调整后）。[数字转引](https://summitward.com/learn/beyond-fama-french-factor-models)、[WRDS 因子说明](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/fama-french-portfolios-factors/)
- Acharya & Pedersen (2005), *JFE*：流动性调整 CAPM，四个流动性 beta 均被定价。
- 成本警告：Chen & Velikov（候选 5）——流动性类异象毛收益大部分被有效价差吃掉；Frazzini, Israel & Moskowitz "Trading Costs of Asset Pricing Anomalies"（AQR 实盘数据）则显示大机构实际成本低于学术估计。[QuantPedia 转引](https://quantpedia.com/strategies/short-term-reversal-in-stocks)

**③ 数据可行性**：**基本本地**。Amihud = |日收益|/美元成交量（CRSP 量 × 价）；PS 非流动性因子可用 CRSP 全市场日频自行构造（收益对滞后市场流动性 innovations 回归），或直接下载 Ken French 库 PS 流动性因子（月频，免费，小增量）。

**④ 预期改善渠道**：分散 + 小盘腿倾斜。small 腿（1001–3000 名）天然承担流动性风险，可检验其收益中有多少是流动性 beta 补偿（归因），并测试"危机期流动性 beta 低的子集"是否回撤更小。

**⑤ 与现有五腿相关性预判**：与 small 腿**高相关**（同一风险源）；与动量核心中等相关（动量崩溃常伴流动性危机）；与 wq40 量价腿中等。作为独立腿增量有限，作为 small 腿的条件倾斜 / 归因工具更合适。

**⑥ 优先级：中。最小可证伪实验**：先归因——small 腿月收益对 PS 流动性创新因子回归，报告 beta 与 alpha 占比；再测试"剔除流动性 beta 最高 20% 候选"是否降低 2020-03 / 2022 类危机月回撤而 CAGR 损失 <10%。预注册归因结果，不预设方向。

---

## 候选 8：中介资本 / 融资约束状态缩放（条件 beta 的宏观锚）

**① 经济机制**：金融中介（一级交易商）净值 / 杠杆决定全市场风险承担能力：中介资本受损 → 风险溢价上升（此时应加仓）；中介杠杆扩张 → 溢价被压缩（应减仓）。这是**有理论锚的风险溢价时变**，比纯统计择时（候选 1/2）多一层经济约束，可与波动率管理互补（AEM 杠杆因子与波动率因子不完全重叠）。

**② 学术来源**
- Adrian, Etula & Muir (2014), "Intermediary Asset Pricing", *JF*：经纪交易商杠杆创新单因子可定价股票 / 国债，杠杆上升（约束松）→ 未来市场收益低。[中文综述](https://zhuanlan.zhihu.com/p/28723045055)
- He, Kelly & Manela (2017), "Intermediary Asset Pricing: New Evidence from Many Asset Classes", *JFE* 126(1):1–35：一级交易商控股公司资本比率（市值权益/(权益+账面负债)）在 7 类资产中风险价格均为正、5 类显著。[综述](https://zhuanlan.zhihu.com/p/28723045055)、[作者页](https://www.gsb.stanford.edu/faculty-research/faculty/zhiguo-he)
- Frazzini & Pedersen (2014)：TED 预测 BAB（候选 6）；Boguth & Simutin (2018)、Jylhä (2018)、Lu & Qin (2021) 杠杆约束代理预测 BAB 收益。[转引](https://www.fxbaogao.com/detail/4712014)
- 注意：HKM 因子对**个股横截面**的解释力弱于对资产类别时序；本项目用途是**组合 gross 的状态缩放**，不是选股因子。2020 后一级交易商结构变化（银行系退出）使历史关系外推需谨慎。★★

**③ 数据可行性**：**需免费新数据**：HKM 中介资本因子（Asaf Manela 主页公开下载）或 NY Fed 一级交易商数据 + Fed Z.1 经纪商杠杆（AEM）。FRED / FINRA 保证金余额作融资约束代理。全部免费，无付费墙。

**④ 预期改善渠道**：风险缩放 / 状态择时（gross 在 0.7–1.3 间温和变动），改善 MDD 与 rf 超额 Sharpe；不新增选股 alpha。

**⑤ 与现有五腿相关性预判**：缩放层与腿收益低相关；与候选 2 波动率缩放**中等相关**（危机期都减仓），增量在于"波动不高但中介资本受损"的状态（如 2023 银行危机、2025 关税冲击类事件）——需实验证明与 vol 缩放正交的部分有效。

**⑥ 优先级：中。最小可证伪实验**：下载 HKM 资本比率（免费），构造"资本比率 12 月变化 z-score"缩放因子，与现有 iv 配置叠乘，walk-forward 对比；预注册"扣成本 Sharpe 改善 ≥0.03 且 2020-03 / 2022 回撤不恶化"。同时报告与 vol 缩放信号的相关性（>0.7 则判冗余）。

---

## 候选 9：横截面尾部风险 beta（卖保险的可落地替代）

**① 经济机制**：投资者厌恶崩盘 / 左尾（罕见事件恐惧），对"市场大跌时跌更狠"的股票要求补偿 → 高尾部 beta 股溢价。指数层面，方差风险溢价 / 跳跃尾溢价占股权溢价很大一块（Bollerslev–Todorov）——**卖保险（卖 put / 卖方差）长期有正溢价但左尾致命**。本项目无期权数据，可落地的是横截面版本：识别并管理组合的尾部 beta 暴露。

**② 学术来源**
- Kelly & Jiang (2014), "Tail Risk and Asset Prices", *Review of Financial Studies* 27(10)：从个股极端日收益构造横截面尾部风险度量，被定价；相关博士论文综述转引 crash-risk 多空策略约 6%/年（1967–2004）。[转引](https://m.zhangqiaokeyan.com/academic-degree-domestic_mphd_thesis/02061138447.html) ★★（6% 为转引）
- Bollerslev & Todorov (2011), "Tails, Fears, and Risk Premia", *JF* 66(6):2165–2211：罕见事件补偿占 S&P500 股权溢价与方差风险溢价的很大部分；左尾溢价时变且预测市场收益。[摘要转引](https://xueshu.baidu.com/usercenter/paper/show?paperid=1q5j08c08n3b0060q2350mn0n4437188)
- "Crash Sensitivity and the Cross Section of Expected Stock Returns" (2018), *JFQA* 53(3):1059–1100：崩盘敏感度被定价。[期刊页](https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/crash-sensitivity-and-the-cross-section-of-expected-stock-returns/019088FD8D7381470D7F0A8943169112)
- 尾部保护策略综述：[Quantitative Finance 2017](https://www.tandfonline.com/doi/full/10.1080/14697688.2016.1249512)——买尾部保护长期负 carry，卖尾部保护正 carry 但崩盘损失集中。
- **标注：期权类 VRP / put-write 策略需 OptionMetrics 等付费数据，本轮不可落地，仅列为未来方向。**

**③ 数据可行性**：横截面版**完全本地**：尾部 beta = 个股日收益对市场左尾日（市场收益 < 5% 分位）的条件 beta / 下行 beta（Ang, Chen & Xing 2006 式），CRSP+FF 日频即可。期权版缺数据。

**④ 预期改善渠道**：尾部保护 / 风险缩放。五腿是市场中性低波原型，尾部风险主要不在市场 beta 而在**因子崩溃**（动量崩溃、小盘流动性螺旋）——可构造"腿收益对组合左尾日的敏感度"，对尾部贡献高的腿在拥挤极值期（候选 5 信号）降权。

**⑤ 与现有五腿相关性预判**：尾部 beta 度量与波动率度量中等相关但不同（低波组合可以高尾部 beta，如卖保险型收益结构）；与候选 2/5 联动使用。

**⑥ 优先级：中。最小可证伪实验**：计算五腿各自"组合左尾日条件 beta"，检验 2015–2025 中最差 10 个组合月是否集中于高尾部 beta 腿的贡献期；若是，测试"尾部 beta 倒数加权"替代部分 iv 权重。预注册"最差 10 月均值改善 ≥15% 且全窗 Sharpe 不降 >0.02"。

---

## 候选 10：质量 / 盈利能力溢价（QMJ 式防御倾斜）

**① 经济机制**：质量（高盈利、低杠杆、盈利稳定）溢价的风险解释：高质量公司在坏状态更抗跌（基本面久期短），投资者低估"安全"的价值；mispricing 解释：投资者追逐彩票 / 成长故事，系统性冷落无聊的高质量公司。FF5 已含盈利 / 投资因子，本项目 FF5 暴露检验显示 alpha 稳健（见 git log c7edb77），说明五腿 alpha 不是盈利 / 投资 beta 的伪装——反过来，**质量可作为空头侧的"反彩票"筛**与候选 4 互补。

**② 学术来源**
- Novy-Marx (2013), "The Other Side of Value", *JFE*：毛利 / 总资产溢价约 0.37%/月（转引记忆值），与价值负相关、可解释部分异象。
- Asness, Frazzini & Pedersen (2019), "Quality Minus Junk", *Review of Accounting Studies* 24:34–112：QMJ（盈利 + 成长 + 安全三维）美股 1957–2026 长期年化约 3.6%（AQR 数据，媒体转引），全球 24 国显著。[综述](https://link.springer.com/article/10.1007/s11408-023-00427-0)
- Ball, Gerakos, Linnainmaa & Nikolaev (2015), *JFE*：经营盈利能力（剔除应计）比毛利更纯。
- **近期状态（诚实标注，★媒体转引 AQR 数据）**：QMJ 2023–2025 连续三年亏损，2023-11 ~ 2026-06 累计 −36%，为 1957 年以来最差回撤；2026-07 单月 +14.3% 创纪录反弹（AI 垃圾股泡沫破裂迹象）。[报道 1](https://www.odaily.news/zh-CN/post/5213648)、[报道 2](https://m.toutiao.com/a770241238609988666/)。这说明质量溢价**状态依赖极强**，当前可能正处于均值回归起点，但也可能继续被投机周期压制。

**③ 数据可行性**：**完全本地**（Compustat RESTATED 盈利 / 杠杆 / 盈利波动 + CRSP beta / O-score 输入）。注意年报滞后对齐（项目已有 PIT 框架）。

**④ 预期改善渠道**：防御倾斜 / 空头筛（做空 junk 端与候选 4 做空彩票端重叠但维度不同：基本面 vs 价格）。不建议独立腿（与 FF5 RMW 重叠、当前回撤状态不明）。

**⑤ 与现有五腿相关性预判**：与动量核心低相关（质量与动量历史上互补）；与 neiss 腿中等相关（junk 公司常净发行多）；与 small 腿负相关倾向（小盘多 junk）。

**⑥ 优先级：中低。最小可证伪实验**：构造简化质量分（盈利 + 杠杆 + 盈利波动三指标，Compustat），检验 wq40Q / neissQ 空头候选中质量最差 20% 子集的后续收益是否显著更差（即质量筛能否提升空头质量）；预注册"空头腿扣成本 Sharpe 改善 ≥0.03"。同时输出 QMJ 本地复制 2023–2025 回撤，验证媒体数字。

---

## 候选 11：因子估值差反向择时（value spread）

**① 经济机制**：因子多空两端估值差（如多头组 BM − 空头组 BM）走阔 → 因子"便宜" → 未来收益高。本质是价值溢价在因子层面的应用；若有效，其收益可能只是**又一层价值 beta**而非独立 alpha。

**② 学术来源**
- Cohen, Polk & Vuolteenaho (2003), "The Value Spread", *JF* 58:609–641：价值差预测价值因子收益。
- Asness (2016), "The Siren Song of Factor Timing", *JPM*：因子择时换手成本高、样本外难净赚。[综述](https://www.robeco.com/en-int/insights/2020/06/factor-investing-debates-should-you-time-your-factor-exposures)
- Asness, Chandra, Ilmanen & Israel (2017), "Contrarian Factor Timing Is Deceptively Difficult", *JPM*：估值差择时的增益大部分可被价值因子本身解释，扣成本后所剩无几。[中文转引](https://m.blog.csdn.net/u011078141/article/details/89453638)
- 对立方：Arnott et al. (2016/2017) 估值择时有效；Haddad, Kozak & Santosh (2020), "Factor Timing", *JF*：用 BM 条件化主成分因子后 SDF 波动从 1.67 升到 2.96——理论上因子择时空间大，但**实证实现（尤其扣成本）是另一回事**。[中文详述](https://zhuanlan.zhihu.com/p/406018993)
- 结论：学术上存在，净成本后证据弱且与价值 beta 纠缠。★★

**③ 数据可行性**：**完全本地**（Compustat BE/市值 + OAP 因子多空端持仓不可得——OAP 只给收益不给持仓，估值差需**自建因子组合**才能算两端 BM；对五腿自身持仓可算）。标注：对 OAP 212 因子做估值差择时需先本地复现因子持仓，工作量中等。

**④ 预期改善渠道**：权重动态化（低频、低换手，成本友好——这是它相对候选 1 的唯一优势）。

**⑤ 与现有五腿相关性预判**：估值差信号与价值因子收益高相关；五腿无显式价值腿，若叠加等于引入隐性价值 beta，改变组合风险画像（2020 后价值状态波动大）。

**⑥ 优先级：低。最小可证伪实验**：仅对五腿自身持仓算月度估值差（多头加权 BM − 空头加权 BM），检验其 z-score 对下季腿收益的预测力（预注册 |t|>2 且方向稳定）；通过后再谈权重应用。不通过即关闭此方向。

---

## 横向结论与建议执行顺序

1. **先建折扣层（候选 5），再谈新 alpha**。MP58% + CV 成本证据 + 2026 工作论文（48bp→7bp）一致指向：OAP 筛选出的"新 alpha"预期应按论文值 40–60% 毛收益再扣成本。本项目 core 池 top1000 已避开微盘（HXZ 65% 不显著的主因），这是相对学术样本的优势，但也意味着剩下的溢价更薄。
2. **零新数据、直接可跑的第一梯队**：候选 1（OAP 因子动量）、候选 3（隔夜 / 日内分解）、候选 4（MAX 空头筛）、候选 2（防重复建设 A/B）。四个实验共用现有 walk-forward + 10bp 成本框架，互相独立可并行。
3. **第二梯队（免费新数据 / 中等工作量）**：候选 8（HKM 资本比率缩放）、候选 6（BAC + FINRA 条件）、候选 7（PS 归因）、候选 9（尾部 beta 加权）。
4. **谨慎 / 低优先**：候选 10（质量，当前状态极端，先做空头筛实验）、候选 11（估值差，净成本证据弱）。
5. **明确不做（本轮）**：期权 VRP / put-write（缺付费数据）；独立低波腿（与现有原型 / BAB 重叠）。
6. **对"风险 vs mispricing"的总判断**：对本项目最有用的"风险溢价"其实是**杠杆约束租金（BAB）、流动性补偿、尾部恐惧补偿**三类——它们因套利限制而持续，但捕获方式都受成本 / 容量约束；纯统计时变（因子动量、vol 管理）证据最强但 2020 后拥挤风险最高，必须配候选 5 的拥挤预警。

## 诚实性与局限声明

- 多数关键数字（BAB 0.78、Novy-Marx 0.37%/月、Amihud 具体幅度、Kelly–Jiang 6%/年、QMJ 3.6%/年及近期回撤）来自二手综述 / 媒体转引而非原文表格，已在文中标注；落地实验前应对照原文（SSRN / 期刊 / AQR 数据页）复核。
- 本轮检索以英文关键词 + 中文综述交叉为主，未逐篇 WebFetch 全文；2025–2026 最新工作论文（如 arXiv 2607.06502、JFE 2025 β 波动率难题）证据强度标为 ★/★★。
- 所有"预期改善"均为文献外推，非本地实测；每个候选的最小可证伪实验都给了失败判据，应以预注册方式执行（沿用 `PRE_REGISTRATION.md` 流程）。
- 相关性预判（⑤）是基于机制的先验，未用本地数据计算，实验第一步应输出实测相关矩阵。

## 主要参考链接

- Moreira & Muir 2017 摘要: https://economy.alljournals.cn/view_abstract.aspx?aid=C0AA8CB0927F7510A298847FF5ED4F80&pcid=4182BDE6AAE91C51&st=aipub
- Volatility targeting 数字综述: https://summitward.com/learn/volatility-targeting
- Liu-Tang-Zhou 批评综述: https://m.renrendoc.com/paper/219473175.html
- Gupta & Kelly 2019: https://paperswithbacktest.com/strategies/factor-momentum-everywhere ; https://alphaarchitect.com/the-explanatory-power-of-factor-momentum/
- 动量 30 年综述（DM16/BS15/BHM11 数字）: https://cloud.tencent.com/developer/article/2269028
- McLean & Pontiff 2016: https://xueshu.baidu.com/usercenter/paper/show?paperid=6fd538877e49aa88199a9b22d646aa57 ; https://quantpedia.com/in-sample-vs-out-of-sample-analysis-of-trading-strategies/
- Chen & Velikov 2023 / 作者页: https://sites.google.com/site/chenandrewy/publications ; https://m.douban.com/book/review/14653063/
- Jensen-Kelly-Pedersen 2023: https://ideas.repec.org/a/bla/jfinan/v78y2023i5p2465-2518.html ; https://jkpfactors.com/
- Hou-Xue-Zhang / 因子模型综述: https://summitward.com/learn/beyond-fama-french-factor-models
- What Useful Alphas (2026 wp): https://arxiv.org/html/2607.06502v1
- Lou-Polk Comomentum 2022: https://ideas.repec.org/a/oup/rfinst/v35y2022i7p3272-3302..html
- MSCI 拥挤度框架转引: https://bigquant.com/wiki/doc/U7Vca9Hr1D ; https://rpc.cfainstitute.org/research/cfa-digest/2014/01/standing-out-from-the-crowd-measuring-crowding-in-quantitative-strategies-digest-summary
- Frazzini-Pedersen BAB 综述: https://alphaarchitect.com/2022/04/betting-against-beta-new-insights/
- BAC / 低波争论详述: https://zhuanlan.zhihu.com/p/614727425
- JFE 2025 β 波动率难题: https://zhuanlan.zhihu.com/p/1949926160579429506
- Betting against BAB 2022: https://ideas.repec.org/a/eee/jfinec/v143y2022i1p80-106.html
- 低波文献综述 2023: https://link.springer.com/article/10.1007/s11408-023-00427-0
- MAX 1.03%/月转引: https://www.sciencedirect.com/science/article/abs/pii/S1059056017307517
- 彩票策略情绪依赖 2022: https://www.sciencedirect.com/science/article/abs/pii/S0927539822000858
- PS 2003 7.5% 转引: https://summitward.com/learn/beyond-fama-french-factor-models ; https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/fama-french-portfolios-factors/
- 隔夜/日内: https://ideas.repec.org/a/eee/jfinec/v145y2022i3p850-875.html ; https://www.sciencedirect.com/science/article/abs/pii/S0304405X21000854 ; https://www.sciencedirect.com/science/article/abs/pii/S1044028323000224 ; http://m.hibor.com.cn/wap_detail.aspx?id=ed3c9bb1cf2b1c3f524e3d6fc590f18d
- 中介资产定价综述: https://zhuanlan.zhihu.com/p/28723045055 ; https://www.gsb.stanford.edu/faculty-research/faculty/zhiguo-he
- 尾部风险: https://xueshu.baidu.com/usercenter/paper/show?paperid=1q5j08c08n3b0060q2350mn0n4437188 ; https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/crash-sensitivity-and-the-cross-section-of-expected-stock-returns/019088FD8D7381470D7F0A8943169112 ; https://www.tandfonline.com/doi/full/10.1080/14697688.2016.1249512
- QMJ 近期状态（媒体转引 AQR）: https://www.odaily.news/zh-CN/post/5213648 ; https://m.toutiao.com/a770241238609988666/
- 因子择时争论: https://www.robeco.com/en-int/insights/2020/06/factor-investing-debates-should-you-time-your-factor-exposures ; https://m.blog.csdn.net/u011078141/article/details/89453638 ; https://zhuanlan.zhihu.com/p/406018993
- 残差动量数字: https://m.sohu.com/a/603463037_505915/ ; https://zhuanlan.zhihu.com/p/95259084