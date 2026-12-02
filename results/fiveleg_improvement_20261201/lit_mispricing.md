# Mispricing / 行为金融 / 信息摩擦角度 Alpha 源调研

日期：2026-12-01
任务：为五腿策略（动量核心、小盘隔夜反转、WQ40量价、净发行、IPCA协方差；市场中性低波，CAGR~5%，rf超额夏普~0.99）寻找可落地的 mispricing 类增量 alpha。
数据边界：本地 CRSP 日频 + Compustat RESTATED（funda + **fundq 含 rdq/ibq/saleq/actq/lctq/cheq/dlcq/dpq/invtq/rectq**）+ FF 因子 + OAP 212；免费公开数据（SEC EDGAR 文本/Form4/13F、FINRA 短卖、Google Trends、LM 词典）。

**本地数据核实**（2026-12-01 实际读取 schema）：
- `Data/Compustat/clean/comp_fundq.parquet`：44 列，含 `rdq`（盈余公告日）、`ibq`、`saleq`、`niq`、`oibdpq`、`atq`、`actq`、`lctq`、`cheq`、`dlcq`、`dlttq`、`invtq`、`rectq`、`dpq`、`cshoq`、`oancfy`、`capxy`。→ **SUE（时序模型）、季度应计、NOA 均可本地构造，无需 IBES**。
- 项目已有 `characteristics_pead.py`、`exp_earnings_followup.py`、`exp_earnings_day_mom.py`：PEAD 独立腿/盈余日动量已探索过，本报告聚焦**条件化用途**。
- `Data/Compustat/link.parquet` + CRSP secinfo：CUSIP/PERMCO 连接可用，13F/Form4 解析后能对接本地股票池。

---

## 总判断（先读这段）

1. **独立腿级别的经典 mispricing 异象大多已衰减**：McLean & Pontiff (2016, JF 71(1):5-32) 97 个异象样本外衰减 26%、发表后衰减 58%；Falck, Rej & Thesmar (2022, Quantitative Finance 22(10):1835-1853) 发表后夏普约减半；Martineau (2022, Critical Finance Review, "Rest in Peace Post-Earnings Announcement Drift") 大盘股 PEAD 2006 年后消失、微盘股近年也消失。**不要新增"教科书异象独立腿"**。
2. **仍然活着的 mispricing alpha 集中在两类**：(a) **实现摩擦高**的信号（文本解析、Form4 逐笔分类、13F 解析——"没人愿意做的脏活"本身就是套利限制）；(b) **条件化过滤器**（不新增腿，而是改善现有腿的选股/空头保护/事件规避，本地数据零成本可测）。
3. **优先级排序**：A = 内部人机会主义买入（免费 Form4）、PEAD/盈余质量条件化（纯本地）、Lazy Prices 文本变化（免费 EDGAR）；B = 短卖拥挤过滤、隔夜腿条件化、注意力×内部人；C = 13F/fire-sale（数据工程重或滞后大）。
4. **诚实警示**：2026 年 arXiv 微盘 Form4 研究（Zhao 2026, arXiv:2602.06198v2）显示 2018-2024 微盘内部人买入的**首日反应大部分是波动率效应、跳过首日的日历组合无显著 alpha、29 日漂移 t 仅 1.70**，且样本有 34.7% 幸存者偏差损失。内部人信号的"慢漂移"部分在小盘可能已被侵蚀，**必须按 2018+ 子样本单独验证**，不能直接套用 2012 年前的 82bp/月。

---

## 候选 1：机会主义内部人买入（Form 4，routine/opportunistic 分解）

**① mispricing 机制**：内部人拥有私有信息（未来盈余、经营拐点），市场对其披露反应不足（小盘信息扩散慢，Hong-Stein 1999）。关键摩擦：一半以上内部人交易是"例行"（每年同月重复，如期权行权缴税卖出），无信息； naive 跟随全部 Form4 会被噪音稀释。套利限制：信号分散在数万份 XML 文件里、需 3 年历史分类、小盘做空难。

**② 学术来源**：
- Cohen, Malloy & Pomorski (2012), "Decoding Inside Information", *Journal of Finance* 67(3):1009-1043：剔除 routine 交易者后，opportunistic 组合**价值加权 82bp/月**异常收益，routine 组≈0；机会主义交易预测未来公司-specific 新闻与盈余公告反应。[HBS 摘要](https://www.hbs.edu/faculty/Pages/item.aspx?num=40609)
- Ali & Hirshleifer (2017), "Opportunism as a firm and managerial trait", *JFE* 126(3)：用**盈余公告前交易的盈利性**识别机会主义内部人（比 CMP 的"同月重复"更强），其交易策略**四因子 alpha >1%/月**，且与盈余管理/重述/SEC 执法相关。[JFE 摘要中文](http://sf.cufe.edu.cn/info/1198/6038.htm)
- Lakonishok & Lee (2001, JF)：买入（非卖出）才有信息，集中在小盘、多内部人同时买入时最强。Jeng et al. (2003)：买入异常收益约 6%/年。
- **衰减证据（必读）**：Zhao (2026), arXiv:2602.06198v2，13,534 笔微盘（$30M-$500M）code-P 买入 2018-2024：首日异常收益距 52 周高点最远五分位 4.13% vs 最近 0.86%（t=9.77），但**控制波动率后 raw gap 仅 0.94pp（t=2.11，未过预注册门槛）**；2-30 日漂移 t=1.70；**跳过首日的日历时间组合无显著 alpha**；大盘扩展未过匹配对照门槛。[arXiv](https://arxiv.org/html/2602.06198v2)

**③ 数据可行性**：**免费**。SEC EDGAR Form 4 XML（2003 年 SOX 两日申报规则后电子化，速率限制 10 req/s）；OpenInsider 免费 screener 可做快速原型（注意其 code-P 含非公开市场买入，需审计）。需下载全量 Form4 → 按 insider×firm 建 3 年历史 → 分类 routine/opportunistic → 聚合公司-月净买入。10b5-1 计划标记 2023 年后才有 checkbox，早期无法剔除预设计划交易（噪音源）。本地 CRSP/Compustat 提供股票池与市值过滤。**缺口：无；工程量中等（XML 解析 + 历史分类）**。

**④ 预期改善渠道**：新增低相关事件型信息腿（月频持有 1-3 个月），或作为现有动量/质量腿的**确认信号**（内部人买入 + 质量改善双重确认）。小盘暴露与现有小盘隔夜腿同域但机制不同（信息 vs 流动性）。

**⑤ 与五腿相关性预判**：与动量核心**负相关倾向**（内部人逆势买入，Jenter 2005）；与净发行低-中相关（回购前内部人买入有重叠，需正交化）；与 WQ40/隔夜反转/IPCA 低相关。**组合分散价值高**。

**⑥ 优先级 + 最小可证伪实验**：**A**。实验：2005-2025 EDGAR Form4，CMP 同月重复法分类，opportunistic 净买入（金额/市值）月度五分位，日历时间 FF5 alpha，扣 20bp 往返成本。**门槛：全样本 t>3 且 alpha>30bp/月；2018-2025 子样本 alpha>0 且 t>2**（后者是衰减检验，不过则降级为事件过滤器）。与五腿收益相关 <0.3。

---

## 候选 2：内部人 × 散户注意力条件化（SVI）

**① mispricing 机制**：内部人**主动利用**散户注意力驱动的暂时性高估卖出/低估买入（估值套利而非信息传递）。高注意力（ABSVI>1）时的内部人交易捕捉的是**暂时错误定价**，收益更高但短暂（~6 个月完全反转）；低注意力时的交易才是传统基本面信息。

**② 学术来源**：Mansi, Peng, Qi & Shi (2025), "Attention and Insider Trading", *JFQA* 60(5)（2004/7-2021/12 美股）：ABSVI 条件化策略**月 alpha 115.4-136.7bp vs 无条件 73.2-89.7bp**；条件化收益第 1 月见顶、第 2 月起衰减、约 6 月完全反转；高估期（RIM/MISP 指标）内部人卖更多买更少；效应集中在散户持股高、彩票特征股票。[JFQA 目录](https://ideas.repec.org/s/cup/jfinqa.html)、[中文解读（二手来源）](https://zhuanlan.zhihu.com/p/1963011764116518096)。注意力代理：Da, Engelberg & Gao (2011), "In Search of Attention", *JF* 66(5):1461-1499，SVI 直接度量散户注意力。[RePEc](https://ideas.repec.org/r/bla/jfinan/v66y2011i5p1461-1499.html)

**③ 数据可行性**：Google Trends **免费**（pytrends，周频 SVI，需按股票分批抓取、注意缩放与限流；历史可回溯 2004+）。ABSVI = 当月 SVI / 过去 6 月 SVI 中位数。内部人数据同候选 1。**缺口：无付费数据；工程量为 Google Trends 抓取管道（数千股票×月，需缓存与断点续抓）**。

**④ 预期改善渠道**：把候选 1 的持有期从 1-3 月压缩到 **1 月内**并提高信号强度；或独立做"高注意力+内部人卖出"的**空头增强**（与现有空头腿互补）。

**⑤ 与五腿相关性预判**：与隔夜反转/WQ40 中相关（同属散户行为域，但方向与持有期不同）；与动量/净发行低相关。注意 6 月反转意味着**不能长持**。

**⑥ 优先级 + 最小可证伪实验**：**B+**（依赖候选 1 先落地）。实验：候选 1 信号按 ABSVI>1 / <1 分组，持有 1 月，比较 FF5 alpha 与 2-6 月反转路径。**门槛：高注意力组 1 月 alpha 显著高于低注意力组（差>40bp/月，t>2），且 2018+ 子样本存活**。证据强度：中（单篇 JFQA，二手解读核对过数字，建议下载原文复核）。

---

## 候选 3：Lazy Prices——定期报告文本变化（MD&A/风险因素）

**① mispricing 机制**：公司默认复制上期报告措辞；**措辞变化**（尤其 MD&A 与风险因素）携带管理层私有信息，但投资者"懒"——文件冗长、变化微妙，公告日几乎无反应，信息在随后数月缓慢定价。套利限制：解析成本高（需全文对比）、信号低频、容量大但拥挤度近年上升。

**② 学术来源**：Cohen, Malloy & Nguyen (2020), "Lazy Prices", *Journal of Finance* 75(3):1371-1415（1995-2014 全部 10-K/10-Q）：做多"无变化"/做空"变化"组合**年化超额 >20%（价值加权）**；变化预测未来盈余新闻与经营恶化；负面变化集中驱动空头收益。[Harvard DASH 全文 PDF](https://dash.harvard.edu/entities/publication/576a041c-19c4-47d8-b28d-2a5ef079f54f)、[RePEc](https://ideas.repec.org/a/bla/jfinan/v75y2020i3p1371-1415.html)、[中文解读](https://zhuanlan.zhihu.com/p/354068567)

**③ 数据可行性**：**免费**。EDGAR 10-K/10-Q 全文（full-text search 覆盖 2001+，早期可直接按 CIK 抓取）。构造：相邻两期同节文本 cosine 相似度/Jaccard（去 boilerplate、标准化数字/日期），变化度 = 1−相似度；可加 LM 词典对变化句做情感方向。**缺口：无；工程量大（全市场全文下载+解析+对齐，建议先 S&P1500 或本地股票池内市值前 2000）**。

**④ 预期改善渠道**：低频（季/年）基本面信息腿，与现有五腿机制完全不同；或作为**空头排雷**（文本大改+负面情感 → 从多头剔除/加入空头候选）。

**⑤ 与五腿相关性预判**：与全部五腿**低相关**（文本信息正交于量价/发行/协方差）；与净发行可能有弱负相关（恶化公司既改文本又发股）。分散价值最高的候选之一。

**⑥ 优先级 + 最小可证伪实验**：**A-**。**衰减风险高**：2023 后 LLM 解析普及，"实现摩擦"护城河变浅。实验：2010-2025 本地股票池，MD&A+风险因素变化度五分位 LS，FF5 alpha 扣成本。**门槛：全样本 t>3；2020-2025 子样本 alpha>0**（后者不过则只做空头排雷过滤器）。证据强度：强（JF 顶刊+大样本），但时效性存疑。

---

## 候选 4：10-K 语气 / 可读性 / 风险因素新颖度 / 语气管理

**① mispricing 机制**：(a) 负面语气词被投资者低估（LM 词典专用金融语义，通用词典误判）；(b) 复杂冗长披露提高信息处理成本 → 定价效率低；(c) 管理层**策略性语气管理**（SEO/内部人卖出前夸大正面语气）制造暂时高估；(d) 风险因素 boilerplate 化掩盖真实风险变化。

**② 学术来源**：
- Loughran & McDonald (2011), "When Is a Liability Not a Liability?", *JF* 66(1):35-65：金融专用负面词表；10-K 负面词占比与后续收益/交易量显著相关（通用 Harvard 词典误分类严重）。
- Loughran & McDonald (2014), "Measuring Readability in Financial Disclosures", *JF* 69(4):1643-1665：**文件规模（log 字节）是最优可读性代理**（比 Fog index 稳健）；复杂披露与更高波动、更弱定价效率相关。
- Huang, Teoh & Zhang (2014), "Tone Management", *The Accounting Review* 89(3):1083-1113：盈余公告前策略性正面语气预测 SEO、内部人卖出与后续负收益——**与净发行腿直接互补**。
- Cazier, McMullin & Treu (2020), *TAR* 96(4):131-155：冗长 boilerplate 风险因素披露的司法/监管评估。[文献综述来源](https://zhuanlan.zhihu.com/p/685445485)

**③ 数据可行性**：**免费**。EDGAR 10-K/8-K 全文 + LM 词典（Notre Dame SRAF 免费下载）。可读性用文件字节数（零解析成本）。语气管理需对齐盈余公告/SEO 日期（本地 rdq + Compustat 发行数据可近似）。**缺口：无；工程量中（与候选 3 共享下载管道）**。

**④ 预期改善渠道**：(a) 净发行腿增强：发行前语气异常正面 → 加重空头权重；(b) 多头质量过滤：负面语气+高复杂度 → 剔除；(c) 独立低频信号弱，不建议独立腿。

**⑤ 与五腿相关性预判**：与净发行**中-高相关**（语气管理机制重叠，增量需正交化检验）；与动量/量价低相关。

**⑥ 优先级 + 最小可证伪实验**：**B**。实验：本地股票池 2010-2025，10-K 负面词占比 + log 文件大小双排序，检验对现有质量/净发行腿的**增量 IC**（Fama-MacBeth 控制现有特征）。**门槛：增量 IC t>2 且方向稳定；净发行×语气交互项显著**。证据强度：强（词典/可读性）；语气管理为中等（TAR 单篇，效应集中在事件窗口）。

---

## 候选 5：PEAD 条件化用途（事件过滤 / 空头保护，非独立腿）

**① mispricing 机制**：盈余信息反应不足（有限注意+信息处理缓慢），SUE 方向漂移 60 日。**但独立套利已死**（大盘 2006 后、微盘近年）——残余价值在于：其他腿在盈余窗口内**逆漂移方向交易会被惩罚**（如隔夜反转腿在盈余后 fade 价格 = 与漂移对赌）。

**② 学术来源**：
- Bernard & Thomas (1989), *JAR* 27(suppl):1-36：SUE 十分位 LS 60 日年化 ~18%（历史基准）。
- **Martineau (2022), "Rest in Peace Post-Earnings Announcement Drift", *Critical Finance Review***：大盘股 PEAD 2006 年后不存在，微盘股近年也消失。[中文详细解读含原文引句](https://techwhims.com/tradesys/strategy/pead-prototype/)
- Veenman (2012)：内部人买入披露的反应取决于先前盈余信号——**坏盈余后的内部人买入更有信息**（候选 1×5 交互）。
- Chordia, Goyal, Sadka, Shivakumar & Subrahmanyam (2009), *JFE*："Liquidity and the Post-Earnings-Announcement Drift"：漂移衰减集中在大流动性股票。[综述来源](https://alpha-suite.org/blog/post-earnings-announcement-drift)

**③ 数据可行性**：**纯本地，零新增数据**。`comp_fundq` 有 `rdq` + `ibq/saleq` → 季节性随机游走 SUE（同比季度差/标准差），无需 IBES（项目无 IBES，时序 SUE 是唯一可行口径，且 Livingston 1977/Bradshaw 2001 证据表明分析师口径更强——这是本候选的天花板限制）。项目已有 `characteristics_pead.py` 可复用。

**④ 预期改善渠道**：(a) **空头保护**：正 SUE 股票从动量/反转空头候选剔除（避免逼空+漂移双重打击）；(b) **事件过滤**：rdq±3 日内暂停隔夜反转腿开新仓（盈余夜价格变动是信息而非流动性冲击，fade 它 = 负期望）；(c) 多头确认：负 SUE 股票从质量多头剔除。

**⑤ 与五腿相关性预判**：不新增暴露，是**现有腿的掩码**；与隔夜反转/WQ40 的交互最强（事件窗口重叠）。

**⑥ 优先级 + 最小可证伪实验**：**A**（最便宜、纯本地、直接针对现有腿弱点）。实验：基线五腿回测上加三个掩码（空头剔除正 SUE top2 分位；rdq±3 日隔夜腿停开仓；多头剔除负 SUE bottom2 分位），2010-2025 对比净 CAGR/夏普/MDD。**门槛：净夏普不降且空头腿尾部损失（5% 分位日收益）改善；或净 CAGR +≥30bp**。证据强度：机制强、独立 alpha 已死（诚实标注）；条件化用途是**推断**，需实验证实。

---

## 候选 6：盈余质量精化——应计可靠性分解 + NOA（本地）

**① mispricing 机制**：投资者不理解应计与现金流对未来盈余的不同持续性（Sloan）；**低可靠性应计**（应收/存货膨胀）最容易被操纵、误定价最深；净经营资产（NOA）膨胀 = 会计账面虚增，投资者外推历史盈利。套利限制：空头端难（高应计股借券贵），异象集中在空头侧。

**② 学术来源**：
- Sloan (1996), *TAR* 71(3):289-315：应计 LS ~10%/年（原始）。
- Richardson, Sloan, Soliman & Tuna (2005), *JAE* 39:437-485：应计按可靠性分解，**低可靠性成分（Δ应收、Δ存货）驱动误定价**。
- Hirshleifer, Hou, Teoh & Zhang (2004), *JAE* 38:297-331："Do investors overvalue firms with bloated balance sheets?"：**NOA/总资产负向预测收益**，比流量应计更稳健。
- Green, Hand & Soliman (2011), *TAR* 86(3):967-986："Going, Going, Gone?"：应计异象 ~2000 年后表观消失（机构套利进入）。[综述 PDF](https://assets.super.so/e46b77e7-ee08-445e-b43f-4ffd88ae0a0e/files/cb8704e9-a43d-424e-a511-c2c1a6ca2bae.pdf)
- Hirshleifer, Teoh & Yu (2011), *RFS* 24(7):2429-2461："Short Arbitrage, Return Asymmetry and the Accrual Anomaly"：**应计异象集中在空头侧**，卖空约束是持续原因。[RePEc](https://ideas.repec.org/a/eee/jfinec/v140y2021i3p744-767.html)（引用列表）

**③ 数据可行性**：**纯本地**。季度应计 = Δ(非现金流动资产−流动负债)−折旧：`actq/cheq/lctq/dlcq/dpq` 齐全；可靠性分解需 `rectq/invtq`（已有）。NOA = (总资产−现金−金融资产)−(总负债−金融负债)：`atq/cheq/dlcq/dlttq` 可构造主体，金融资产细项缺（用现金近似，标注口径误差）。**缺口：无**。

**④ 预期改善渠道**：项目已证盈利质量族稳定 → 本候选是**升级而非新增**：(a) 用可靠性加权应计替代总应计；(b) NOA 作为质量族新成员；(c) 高 NOA+高应计 → 空头候选优先（利用空头侧不对称）。

**⑤ 与五腿相关性预判**：与现有质量/盈利特征**高相关**（同族），增量必须用正交化后 IC 检验；与净发行中相关（膨胀公司常发股）。

**⑥ 优先级 + 最小可证伪实验**：**B+**（便宜但增量可能小）。实验：2010-2025 构造季度可靠性应计 + NOA/AT，Fama-MacBeth 控制现有质量族后检验增量 IC；空头腿按 NOA 排序分组比较。**门槛：增量 IC |t|>2；或空头腿 alpha +≥20bp/月**。证据强度：经典强、**独立异象已衰减**（诚实标注），条件化/精化用途合理。

---

## 候选 7：短卖拥挤度（FINRA 双月空头余额）——空头保护 + 知情空头识别

**① mispricing 机制**：高空头余额 = 知情套利者集中做空 → 负向预测（异象）；但**拥挤空头**在利好冲击下逼空风险大（借券召回、gamma squeeze）。两种用途方向相反：跟随知情空头（低机构持股+高空头余额）vs 规避拥挤空头（高 days-to-cover）。

**② 学术来源**：
- Asquith, Pathak & Ritter (2005), *JFE* 78(2):243-276："Short interest, institutional ownership, and stock returns"：高空头余额股后续负收益，**集中在低机构持股（做空约束大）的股票**。[RePEc 引用](https://ideas.repec.org/a/eee/jfinec/v140y2021i3p744-767.html)
- Boehmer, Huszár, Wang, Zhang & Zhang (2022), "Can Shorts Predict Returns? A Global Perspective", *RFS* 35:2428-2463：全球日频短卖数据，空头流量显著预测收益（美国知情）。[张晓燕主页列表](https://baike.quark.cn/baike?id=60ad6e0d662840629ab52d219eaa0504)

**③ 数据可行性**：**免费**。FINRA 双月 short interest（按证券，含 days-to-cover 所需股数；本地 CRSP 成交量可算 DTC）。历史可回溯 ~2007+（FINRA/Nasdaq 公开文件）。**缺口：无付费数据；双月频率+~7 工作日发布滞后是硬限制，只能做慢变量**。

**④ 预期改善渠道**：(a) 现有空头腿（动量/净发行/隔夜）候选按 SI/流通股排序，**剔除 top 分位拥挤空头**（逼空尾部保护）；(b) 低机构持股+高 SI+基本面恶化 → 空头确认。

**⑤ 与五腿相关性预判**：与净发行空头侧中相关（发股公司常被做空）；与隔夜反转空头侧交互强（小盘逼空域）。

**⑥ 优先级 + 最小可证伪实验**：**B+**。实验：2010-2025 FINRA SI 对接本地空头候选，按 SI ratio 分位分组比较空头腿收益与尾部损失。**门槛：剔除高 SI 组后空头腿 5% 分位损失改善且 alpha 不降；或高 SI 组独立负 alpha t>2**。证据强度：强（JFE/RFS），但双月滞后削弱可交易性。

---

## 候选 8：日频短卖流量（FINRA RegSHO）——隔夜腿次日条件化

**① mispricing 机制**：日频短卖流量含知情交易与流动性需求两种成分；异常高短卖量日的次日收益可预测（知情空头→负漂移；散户对手盘→反转）。与现有隔夜反转腿的机制（散户流动性冲击夜间定价）直接交互。

**② 学术来源**：
- Boehmer, Jones, Zhang & Zhang (2021), "Tracking Retail Investor Activity", *JF* 76:2249-2305：sub-penny 规则识别散户单，散户净买入预测次日正收益（做市商/机构反向）。[五道口列表](https://www.pbcsf.tsinghua.edu.cn/info/1018/1013.htm)
- 日内短卖研究（CUHK 讲座摘要）："Shorts near the open are best at predicting the cross-section of returns"，异常短卖（相对 20 日均值）预测当日/次日收益。[来源](https://sme.cuhk.edu.cn/event/1686)
- **诚实标注**：FINRA 日频 short volume ratio 的次日预测性在学术顶刊证据**较弱**（多为 practitioner/工作论文），且 RegSHO 文件只含**场外（off-exchange）成交量**（约占全市场 40-50%），非全市场空头流量。

**③ 数据可行性**：**免费**。FINRA RegSHO 日频 short sale volume 文件（2010+，按证券，含 exempt/non-exempt）。对接本地 CRSP 日频。**缺口：无；但口径局限（仅场外）必须写进特征定义，且 2010 前无数据 → 子样本实验**。

**④ 预期改善渠道**：隔夜反转腿开仓日按 short volume ratio 条件化：高短卖量日的下跌可能是知情（不该 fade）vs 低短卖量日的下跌是流动性（该 fade）。**区分"信息性下跌"与"流动性下跌"正是隔夜腿的核心误判源**。

**⑤ 与五腿相关性预判**：与隔夜反转/WQ40 **高相关域**（同数据频率同机制域），增量是条件化而非新暴露。

**⑥ 优先级 + 最小可证伪实验**：**B**（证据弱于候选 7，但频率匹配隔夜腿）。实验：2015-2025 FINRA 日频 join CRSP，隔夜反转信号 × short volume ratio 双排序，检验单调性与净 alpha 增量。**门槛：交互项 t>2 且条件化后净夏普 +≥0.05**。证据强度：中-弱。

---

## 候选 9：Fire-sale / 基金流量价格压力反转

**① mispricing 机制**：共同基金极端赎回 → 被迫按比例卖出持仓（非信息性需求冲击）→ 价格超跌 → 数月内反转。套利限制：承接方资本有限（Shleifer-Vishny 1992），压力持续数周-数月。

**② 学术来源**：
- Coval & Stafford (2007), "Asset fire sales (and purchases) in equity markets", *JFE* 86(2):479-512：fire-sale 股票当季 CAR **−7.9%**，随后一年 **+6.1%**、18 个月 **+9.7%**。[ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0304405X07001158)、[Limits of Arbitrage 综述引用](https://www.researchgate.net/publication/227368095_Limits_of_Arbitrage)
- Lou (2012), "A Flow-Based Explanation for Return Predictability", *RFS* 25(12):3457-3489：流量驱动交易预测收益并反转。
- 被迫卖出 front-running 研究（1990-2010）：实时策略 **0.5%/月 alpha**，集中 NYSE 均值以下小盘；**压力持续期从 1990s 约 1 个月缩短到 2010s 约 2 周**（衰减直接证据）。[摘要来源](https://economy.alljournals.cn/relate_search.aspx?aid=184CB8A369B3BBECAE3DFCBD2F462B0B2E2676)（作者未核实，标注为工作论文级证据）

**③ 数据可行性**：**部分免费，核心缺口**。基金流量（CRSP MF/TrimTabs）不免费；13F 持仓变化免费但季频+45 日滞后，无法捕捉季度内 fire-sale。**本地代理**：极端放量下跌（成交量 z-score>3 + 收益<−5%）且无盈余公告（rdq 排除）→ 近似"非信息性抛售"，随后 5-20 日反转。**缺口：真实流量数据；代理与 WQ40/短期反转高度重叠**。

**④ 预期改善渠道**：隔夜反转腿的**事件分类器**（区分流动性冲击 vs 信息冲击），或 13F 拥挤度（持仓基金数骤降）作为慢速确认。

**⑤ 与五腿相关性预判**：与隔夜反转/WQ40 **极高相关**（本质同类），独立增量存疑。

**⑥ 优先级 + 最小可证伪实验**：**C**（数据缺口+重叠）。实验：本地"无盈余极端放量下跌"事件研究，5/10/20 日反转 CAR，与现有隔夜腿信号正交化后检验增量。**门槛：正交化后 alpha t>2**。证据强度：机制强、**可交易性已衰减（2 周窗口）+本地代理失真**。

---

## 候选 10：13F 机构信号（activist copycat / 持仓广度变化 / 短 horizon 机构）

**① mispricing 机制**：机构有信息优势但披露滞后 45 天；市场对披露反应不足（尤其 activist 建仓、多机构同时新建仓）。套利限制：解析数千份 13F XML、CUSIP 对接、滞后期内价格已部分反应。

**② 学术来源**：
- Brav, Jiang, Partnoy & Thomas (2008), "The Returns to Hedge Fund Activism", *JF* 63(4):1729-1775：activist 目标股公告窗口显著正收益；**copycat 13F 策略（持有最新公开持仓）四因子 alpha 0.3-0.6%/月**（滞后两月口径）。[Columbia PDF](https://business.columbia.edu/sites/default/files-efs/pubfiles/4132/jiang_activism.pdf)
- Yan & Zhang (2009), "Institutional Investors and Equity Returns: Are Short-term Institutions Better Informed?", *RFS* 22(2):803-835：短 horizon 机构交易正向预测收益。
- Chen, Jegadeesh & Wermers (2000), *JFQA* 35(3):343-368：基金买入-卖出差预测收益。
- "Do Hedge Funds Strategically Misreport Their Holdings? Evidence from 13F Restatements"（工作论文，Zhi Da 讲座介绍）：13F 重述持仓伴随显著异常收益，常用数据库不调整重述。[讲座摘要](https://www.acem.sjtu.edu.cn/acem2021/academic/70730.html)（作者未核实，工作论文级）

**③ 数据可行性**：**免费但工程重**。EDGAR 13F-HR（2013+ XML，之前文本）；本地 `link.parquet`/secinfo 做 CUSIP→PERMCO。**缺口：2013 前历史需文本解析（或放弃早期样本）；45 日滞后不可消除；13D/G activist 事件可单独免费抓取（EDGAR full-text）**。

**④ 预期改善渠道**：(a) activist 13D 披露事件 overlay（事件驱动，与五腿低相关）；(b) 持仓广度变化（Δ持有机构数）作为慢速确认/拥挤度指标；(c) copycat 独立腿 alpha 太薄（0.3-0.6%/月扣成本后≈0），不建议。

**⑤ 与五腿相关性预判**：与动量中相关（机构追涨）；与净发行低相关；activist 事件与五腿低相关。

**⑥ 优先级 + 最小可证伪实验**：**B-**（activist 事件子集）/ **C**（全量 13F）。实验：2010-2025 EDGAR 13D 披露事件（免费 full-text search），事件后 1/3/6 月 FF5 alpha。**门槛：t>3 且扣成本 alpha>30bp/月**。证据强度：activist 强（JF）；广度变化中；copycat 已薄。

---

## 候选 11：隔夜/日内收益分解条件化（盈余夜 × 注意力 × 彩票）

**① mispricing 机制**：隔夜与日内收益由不同投资者/机制驱动（隔夜=散户注意力+彩票需求+盈余信息夜间定价；日内=机构+做市商）。现有隔夜反转腿若不区分"盈余信息夜"与"流动性夜"，会在信息夜逆势。

**② 学术来源**：
- Lou, Polk & Skouras (2019), "A tug of war: Overnight versus intraday expected returns", *JFE* 134(1):192-213：隔夜与日内收益横截面预测因子几乎相反；隔夜溢价集中在高注意力/彩票股。
- Hendershott, Livdan & Rösch (2020), "Asset pricing: A tale of night and day", *JFE* 138(2):635-662：beta 溢价在隔夜实现，市场溢价在日内——隔夜/日内暴露含义不同。
- 项目已有 `exp_earnings_day_mom.py`/`_earningsday.log`：盈余日效应已部分探索，本候选是其系统化。

**③ 数据可行性**：**纯本地**。CRSP 日频含 openprc/closeprc → 隔夜/日内分解；rdq 标记盈余夜；MAX（上月最大日收益）本地可算。**缺口：无**。

**④ 预期改善渠道**：隔夜反转腿掩码：(a) 盈余夜（rdq 当日/前夜）不开新仓；(b) 高 MAX/高注意力股的反转信号降权（彩票需求驱动的隔夜溢价不是流动性冲击）。

**⑤ 与五腿相关性预判**：不新增暴露，是隔夜腿的**内部精化**；与 WQ40 交互需检验。

**⑥ 优先级 + 最小可证伪实验**：**B+**（纯本地、便宜）。实验：基线隔夜腿按盈余夜 dummy × MAX 分位分组比较信号收益；加掩码后全组合净夏普/MDD。**门槛：掩码后净夏普 +≥0.03 或 MDD 改善 ≥10%**。证据强度：机制强（JFE 两篇），具体掩码效果需实验。

---

## 候选 12：彩票偏好（MAX）空头过滤

**① mispricing 机制**：散户彩票偏好（偏好正偏态/近期暴涨股）→ 高 MAX 股被高估、后续负收益；但高 MAX 股同时是**逼空高发域**（借券贵、散户抱团）。空头腿若不加区分地做空高 MAX 股，尾部损失大。

**② 学术来源**：Bali, Cakici & Whitelaw (2011), "Maxing out: Stocks as lotteries and the cross-section of expected returns", *JFE* 99(2):427-446：MAX（上月最大单日收益）负向预测收益，控制偏度后仍显著。做空约束与应计/彩票异象的不对称：Hirshleifer, Teoh & Yu (2011, RFS)。

**③ 数据可行性**：**纯本地**（CRSP 日收益取月内 max）。**缺口：无**。

**④ 预期改善渠道**：现有空头腿（动量/净发行/隔夜）候选剔除 MAX top 分位，或按 MAX 降权；与候选 7（SI 拥挤）联用效果可能叠加。

**⑤ 与五腿相关性预判**：与动量空头侧中相关（暴涨股常在动量空头）；与隔夜反转空头侧高相关域。

**⑥ 优先级 + 最小可证伪实验**：**B**（最便宜的过滤器之一）。实验：空头候选按 MAX 分位分组，比较 alpha 与 5% 分位尾部损失。**门槛：剔除高 MAX 后尾部损失改善且 alpha 不降**。证据强度：MAX 异象强（JFE），**但作为过滤器的用途是推断**；注意 MAX 独立空头异象发表后衰减（McLean-Pontiff 框架）。

---

## 横切：2020 后衰减 / 套利资本证据（所有候选的折扣系数）

| 证据 | 关键数字 | 含义 |
|---|---|---|
| McLean & Pontiff (2016, JF 71(1):5-32) | 97 异象：样本外 −26%，发表后 −58%（其中 ~32pp 归因套利资本） | 任何已发表异象默认打 4-6 折 |
| Falck, Rej & Thesmar (2022, Quant. Finance 22(10):1835-1853) | 发表后夏普约减半 | 同上，夏普口径 |
| Martineau (2022, CFR) | 大盘 PEAD 2006 后消失；微盘近年消失 | 独立 PEAD 腿否决 |
| Green, Hand & Soliman (2011, TAR) | 应计异象 ~2000 后表观消失 | 独立应计腿否决，精化/条件化保留 |
| Hou, Xue & Zhang (2020, RFS 33(5):2019-2133) "Replicating Anomalies" | 452 异象多数复制失败（q 因子模型下） | 新候选必须过 FF5+q 因子双重检验 |
| Chen & Zimmermann (2022, CFR 11(2):207-264) OSAP | 200+ 因子开源复现，分 clear/likely/not/indirect 四类 | 本地 OAP 212 已覆盖大部分"已发表"信号 → **增量必须来自 OAP 之外（文本/Form4/FINRA/13F）或条件化** |
| Zhao (2026, arXiv:2602.06198v2) | 2018-2024 微盘 Form4：跳过首日无 alpha，漂移 t=1.70 | 内部人"慢漂移"在小盘可能已侵蚀，2018+ 子样本必检 |
| forced-sale front-running（工作论文） | 压力窗口 1 月→2 周（1990s→2010s） | 价格压力类可交易性衰减 |

[OSAP](https://github.com/OpenSourceAP/CrossSection)、[McLean-Pontiff 摘要](https://academicnewsletter.sufe.edu.cn/node/15225)、[PEAD 衰减综述](https://alpha-suite.org/blog/post-earnings-announcement-drift)、[衰减数字解读](https://techwhims.com/tradesys/theory/emh-boundaries/)

**对五腿策略的操作含义**：
1. 现有五腿中动量/净发行/IPCA 属"仍存活"类（动量发表后仍 6-8%/年，行为偏差深植+做空成本），不必恐慌；但**任何新增独立腿必须先问"OAP 212 里有没有"**——有则大概率已衰减。
2. 增量优先级：**条件化过滤器（候选 5/6/7/11/12，纯本地或免费慢数据）> 高实现摩擦新信号（候选 1/3，免费但脏活）> 薄 alpha 重工程（候选 9/10）**。
3. 所有实验预注册门槛 + **2020-2025 子样本单独报告**（衰减检验）+ 扣成本（沿用项目 cost_model）+ 与五腿相关矩阵。任何候选 2020+ 子样本 alpha≤0 即降级为过滤器或否决。

## 落地顺序建议（按"证据强度×数据成本×增量正交性"）

| 批次 | 候选 | 数据成本 | 预期角色 |
|---|---|---|---|
| 第一批（纯本地，1-2 周） | 5 PEAD 条件化、11 隔夜分解掩码、12 MAX 过滤、6 应计精化 | 零新增 | 现有腿精化，净夏普 +0.03~0.08（推断，需实验） |
| 第二批（免费慢数据，2-4 周） | 7 FINRA SI 空头保护、4 语气/可读性（净发行增强） | 低（公开文件） | 空头尾部保护 + 净发行腿增量 |
| 第三批（免费重工程，1-2 月） | 1 Form4 机会主义、3 Lazy Prices、2 SVI 条件化 | 中-高（解析管道） | 新低相关腿（若 2018+ 存活） |
| 暂缓 | 8 日频短卖（证据弱）、9 fire-sale（缺口+重叠）、10 全量 13F（薄+重） | — | 仅 activist 13D 事件子集值得试 |

**诚实声明**：以上"预期改善"幅度均为机制推断，非实测；所有学术数字来自原文摘要/可靠二手解读（已标注来源与证据强度），候选 2/9/10 的部分工作论文作者未逐一核实原文。衰减风险已逐候选标注。最终取舍以预注册实验为准。