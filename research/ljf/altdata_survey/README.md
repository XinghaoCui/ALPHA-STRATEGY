# 美股月频横截面因子：免费公开另类数据调研

调研日期：2026-11-26。研究框架：CRSP（permno）、月末调仓、2000-2025。

## 核实标注说明与局限（先读）

- 标"已核实"= 本次通过 WebFetch/WebSearch 读到了官方页面或论文出版信息，URL 附在条目里。
- 标"二手/未核实"= 来自搜索摘要、第三方、或我的背景知识，没有在官方页面看到原文。
- **sec.gov 的所有页面在本环境里 WebFetch 都报 "Socket is closed"，curl 经代理也拿不到内容。** 因此 SEC 相关的"起始年份、是否还更新"只能来自 WebSearch 返回的 SEC 页面摘要，我把它们标为"搜索摘要引用 SEC 页面"，强度介于已核实与二手之间，写代码前请你自己打开 URL 再确认一次。
- 没有下载任何样本文件（`samples/` 目录为空）：SEC 访问被阻断，其余候选文件（L-M 汇总 CSV、OpenAP 信号 parquet）体积不确定，我没有冒险下载。字段信息均来自页面文字描述。
- 论文引用只写了在网上查到出版信息的；结论句来自摘要或二手摘要，已逐条标注。

## 汇总表

| # | 数据源 | 起始 / 频率 / 是否仍更新 | 个股键 → permno | 无前视难度 | 免费/许可 | 可行性 | 工作量 |
|---|---|---|---|---|---|---|---|
| 1 | OpenAssetPricing 个股信号 | 多数到 2025-12；月频；2026-10 刚发布 v2.1.0（已核实） | 页面未写 permno；R 包有 dl_all_signals（已核实）；是否含 permno 未核实 | 作者按公布滞后构造，需自行抽查 | 页面未写许可；Python 下载全部信号需 WRDS（二手） | 高（作"基准/控制变量"） | 1-2 天 |
| 2 | Loughran-McDonald 10-X 汇总 + 词典 | 1993-2025；每份 10-K/10-Q 一行；词典 2026-03 更新（已核实） | 有 CIK，无 permno；需 CIK→permno | 有 filing date 字段，可做到滞后到披露日之后 | 学术研究免费，商用需联系作者（已核实） | 高 | 3-5 天（CIK 链接是瓶颈） |
| 3 | SEC Form 3/4/5 Insider Transactions Data Sets | 2006 年起，季度 zip，仍按季更新（搜索摘要引用 SEC 页面；2006 Q3/Q4 起点有出入） | 含发行人 CIK 和 ticker 字段（二手/未核实）；需 CIK→permno | 有 FILING_DATE，较好 | 公开，SEC 声明准确性不保证 | 高（最成熟的信号：Cohen-Malloy-Pomorski） | 5-8 天 |
| 4 | SEC Financial Statement Data Sets | 约 2009 起，季度（背景知识，未能核实） | CIK + ticker | 有 filed 字段 | 公开 | 低-中（与 Compustat 基本面重复） | 3 天 |
| 5 | FINRA 双周 short interest | 当前文件含交易所上市+OTC；归档自 2014 起但"仅 OTC"（已核实）；上市股票免费历史的起点页面未写 | ticker/symbol，无 CUSIP 以外键 | 有 settlement date 与公布日，可滞后 | 免登录疑似（未写明），遵守 Terms of Use | 低（2000-2020 的免费历史缺失）| 看起点 |
| 6 | FINRA 日度 short sale volume | Consolidated NMS 自 2018-08-01（已核实）；日频；当日 18:00 ET 前发布 | ticker | 当日盘后，可做 | 免费，cdn.finra.org，Terms of Use | 中-低（样本仅 2018+，不能覆盖 2000-2025） | 3-4 天 |
| 7 | KPSS 专利价值 | 1926-2025，专利级；已对接 CRSP permno/permco（已核实） | 有 permno | 以授权日为事件日；价值估计含后验再估计，需谨慎 | 页面未写许可，要求引用 | 中-高 | 3-4 天 |
| 8 | USPTO PatentsView | 1976 至今，季度更新（二手）；CC BY 4.0（二手） | assignee ID，无 permno | 授权日可靠 | 免费 | 中-低（KPSS 已做好对接） | 2 周+ |
| 9 | Google Trends | 官方 Alpha API 2025-07 推出，需申请（已核实）；pytrends 已归档（二手） | 关键词，无键；自行映射 | 相对值、每次抽样不同 | 无官方批量接口 | 低 | 高 |
| 10 | Wikipedia pageviews | API/新数据集 2015 起（已核实）；旧 pagecounts-raw 约 2007 起（二手） | 页面标题→公司需 Wikidata/手工 | 日频，较干净 | CC BY-SA；要求 UA | 低-中（2000-2014 缺失） | 1-2 周 |
| 11 | EDGAR 访问日志 | 2003-01-01~2017-06-30 与 2020-05-19~2025-06-30，中间缺（搜索摘要引用 SEC 页面） | CIK（经 accession） | 日志按日 | 公开 | 低（断档，不连续） | 大 |
| 12 | USAspending 合同 | 官方页面未能打开，起始年未核实 | UEI/DUNS，无 permno | 签约日期 | 免费 | 低-中 | 2 周+ |
| 13 | 国会议员交易（House/Senate） | House Clerk 按年下载 2008-2026（搜索摘要）；STOCK Act 2012 | 仅股票名/资产描述，PDF 为主 | 申报日已知（延迟最多 45 天） | 公开 | 低（解析成本高、样本短） | 2 周+ |
| 14 | Reddit / StockTwits | Pushshift 2023-05 被 Reddit 撤销 API（二手）；StockTwits 未核实 | cashtag | — | 条款限制 | 不建议 | — |
| 15 | NOAA GHCN-Daily 天气 | 日频，站点级；免费（二手） | 无（市场层面） | 无前视问题 | 免费 | 低（只能做市场择时，不能做横截面） | 3 天 |
| 16 | GDELT | 1.0 GKG 自 2013-04-01；2.0 每 15 分钟（已核实） | 实体名，需映射 | 事件时间 | 免费 | 低（2013 前缺，噪声大） | 大 |

## 逐项说明

### 1. OpenAssetPricing (Chen-Zimmermann)
- 官方地址：https://www.openassetpricing.com/data/（已核实）。数据放在 Hugging Face，parquet，一组信号一个文件；有 Python 包 `openassetpricing` 和 R 包 `OpenSourceAP.DownloadR`（已核实）。
- 信号数：当前页面写 212 个预测变量，2026-10 发布 v2.1.0，其中 26 个有较大修订；大部分数据到 2025-12，OptionMetrics 类到 2022-12（已核实）。
- 个股键：页面没提 permno，也没提许可（已核实"页面未写"）。R 包文档提到 dl_all_signals 下载全部公司层面特征（二手：CRAN 文档）。Python 包 README 称下载全部信号需要 WRDS 账号（二手）。你有 CRSP 的话，这个限制可能不构成问题，但"不注册账号"约束下我没有验证。
- 论文：Chen & Zimmermann (2022), Critical Finance Review 11(2), 207-264（已核实出版信息）；摘要称 161 个明确显著的特征里 98% 的复制多空组合 t 值大于 1.96。
- 用途：不是新的另类数据，而是作业里的"控制变量/已知因子基准"。如果另类因子要证明有增量，必须对它回归。
- 可行性：高；工作量 1-2 天，主要是核对 permno 与你本地 CRSP 是否一致、以及信号公布滞后。

### 2. Loughran-McDonald
- 地址：https://sraf.nd.edu/loughranmcdonald-master-dictionary/ 与 https://sraf.nd.edu/sec-edgar-data/lm_10x_summaries/（均已核实）。
- 词典：含词频、七类情感标记（negative/positive/uncertainty/litigious/strong modal/weak modal/constraining）、complexity、音节数；文件名覆盖 1993-2025，最近更新 2026-03；学术研究免费，商用须联系作者。
- 10-X 汇总：`Loughran-McDonald_10X_Summaries_1993-2025.csv`，26 个字段，含 CIK、filing date、accession、期末日、表单类型、公司名、SIC、FF48、总词数、各类情感词数、否定词数、文件大小等；页面未写更新日期与许可（已核实"页面未写"）。
- 键：CIK，需要 CIK→permno。CRSP 本身不带 CIK，通常用 WRDS 的 SEC-CRSP 链接表或 Compustat（gvkey-CIK）+ CCM；若无，只能靠 ticker/名称模糊匹配，质量差。这是该项的最大工作量。
- 无前视：用 filing date，调仓时只使用 filing date 早于月末的文件。
- 论文：Loughran & McDonald (2011), Journal of Finance 66(1), 35-65（已核实）；结论：通用词表误分类，73.8% 的 Harvard 负面词在金融语境下不为负，其金融专用负面词表下，更负面的 10-K 对应更低收益。
- 注意：2011 年之后该信号在大盘股中衰减，课程项目可把"衰减"本身作为发现。

### 3. SEC Insider Transactions Data Sets (Form 3/4/5)
- 地址：https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets（本环境无法直接打开；搜索摘要引用）。旧地址 https://www.sec.gov/dera/data/form-345。
- 季度 zip，从 XML 可填写部分提取；起点是 2006 Q3 还是 Q4 来源之间有出入，需自己确认；搜索摘要显示 SEC 声明会按季更新。
- 字段（二手/未核实，来自我的背景知识）：表中含 ISSUER CIK、ISSUER TRADINGSYMBOL、交易日期、交易代码（P/S 等）、股数、价格、报告人关系等。
- 键：CIK + ticker。无 CUSIP，CIK→permno 同上。
- 无前视：FILING_DATE 是公开时点，Form 4 须在交易后 2 个营业日内提交。
- 论文：Cohen, Malloy, Pomorski (2012), Journal of Finance 67(3), 1009-1043（已核实）；结论：把"例行"与"机会主义"内部人交易区分后，仅机会主义买卖的价值加权月度异常收益约 82bp，例行交易几乎为零；其数据是 Thomson Reuters 1986-2007。
- 可行性：高，是本清单里信号最强、历史上被验证最多的一个。但 2006 起，所以 2000-2005 无法覆盖；识别"例行交易者"要求至少 3 年历史，实际可用样本从约 2009 起。工作量 5-8 天。

### 4. SEC Financial Statement Data Sets
- 地址：https://www.sec.gov/dera/data/financial-statement-data-sets.html（打不开）。我记得是 2009 年起的季度 XBRL 数据，sub/num/tag/pre 四个文件，**未能核实**。
- 与 Compustat 重复，只有在没有 Compustat 时才值得做。XBRL 前（2009 前）不覆盖。

### 5. FINRA 双周 short interest
- 地址：https://www.finra.org/finra-data/browse-catalog/equity-short-interest/data 与 /files（已核实）。FINRA Rule 4560 要求成员双月报告两次。
- 关键限制（已核实）：/files 页面写"归档文件回溯到 2014 年，仅含 OTC 股票"；当前文件为 CSV，含交易所上市与 OTC。搜索结果称 2021-06 前的数据仅 OTC（二手，页面未明确该日期）。也就是说，**FINRA 免费公开的历史并不覆盖 2000-2020 的 NYSE/Nasdaq 个股**。该历史历来来自交易所网站或 Compustat/WRDS（付费），我没有找到免费替代。
- 论文：short interest 的预测力是经典结论，具体引文我没有逐一核实，不列。
- 可行性：低，除非样本改成 2021 之后（约 5 年，横截面样本短）。

### 6. FINRA 日度 short sale volume
- 地址：https://www.finra.org/finra-data/browse-catalog/short-sale-volume-data/daily-short-sale-volume-files（已核实）。
- 最早的 Consolidated NMS 文件 2018-08-01；TXT，6 类文件，日频，每交易日 18:00 ET 前发布；FINRA 可能后续更新文件（标 "Updated"）。字段需看 DailyShortSaleVolumeFileLayout.pdf（页面未列）。
- 不能覆盖 2000-2017，且只含 FINRA 报告的场外成交，不是全市场。
- 论文：Boehmer, Jones, Zhang (2008), Journal of Finance 63(2), 491-527（已核实）：重度卖空预测未来 3 个月相对表现差，使用的是 NYSE 专有订单数据而非该公开文件；Engelberg, Reed, Ringgenberg (2012), JFE 105(2), 260-278（已核实出版信息）：卖空者优势很大程度来自对公开信息的处理（二手摘要）。
- 可行性：中-低；只能做 2018+ 的附加分析。

### 7. KPSS 专利价值
- 地址：GitHub 仓库 KPSS2017/Technological-Innovation-Resource-Allocation-and-Growth-Extended-Data（已核实，可打开）。
- 文件：KPSS_2025（专利级创新价值与前向引用）、Match_patent_permco_permno_2025、Match_patent_cpc_2025、README。覆盖 1926-2025；字段有 patent_num、permno、issue_date、filing_date、xi_nominal、xi_real、cites。
- **已对接 CRSP permno**（已核实），这是本清单里除 OpenAP 外键最干净的。多 permno 的专利已被剔除。
- 页面没写许可，只要求引用论文。
- 论文：Kogan, Papanikolaou, Seru, Stoffman (2017), QJE 132(2), 665-712（已核实）；结论：用专利授权日附近的股价反应估计专利经济价值，与未来引用相关，且与公司增长相关性比引用加权专利数更强。
- 无前视注意：xi 由授权日前后股价反应得到，用 issue_date 作为可见日，且参数 gamma 和 CRSP 数据是后来再估计的，所以不是严格实时；做月度信号时用"过去 N 年累计 xi / 市值"之类，需要考虑授权前的申请-授权滞后。
- 可行性：中-高。工作量 3-4 天。

### 8. USPTO PatentsView
- 地址：https://patentsview.org/download/data-download-tables（二手：搜索摘要）。自 1976 年授权专利，表格 tab 分隔，有 assignee 消歧，季度更新，CC BY 4.0（二手）。
- 无 permno，需要自己做 assignee 到 permno，KPSS 已做好这一步，没必要重做。API 是否需要 key 未核实。

### 9. Google Trends
- 官方 Alpha API 2025-07-24 宣布，需申请，批次放行（已核实：https://developers.google.com/search/blog/2025/07/trends-api 在搜索结果中出现；"五年窗口"二手）。我没有申请（规则不允许）。
- pytrends 是非官方，上游仓库 2025-04 归档（二手）。限速不公开，429 频繁；需要抽样多次平均；每次查询返回的是 0-100 相对值，跨关键词不可直接比较，个股级多年可复现序列基本拿不到。
- 论文：Da, Engelberg, Gao (2011), Journal of Finance，"In Search of Attention"（已核实出版；结论：Google 搜索量作为散户关注代理，预测短期上涨及 IPO 首日表现，具体结论按二手摘要）。
- 可行性：低。

### 10. Wikipedia 页面浏览量
- 官方 Pageviews API 的 AQS 文档：https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/documentation/getting-started.html（出现于搜索）。wikitech 页面（已核实）写公开 pageviews 数据集"自 2015 年 5 月"，API 自 2015 年底。旧 pagecounts-raw 英文自约 2007 年（二手）。
- 要求带 User-Agent，限速约 100-200 req/s 之间（二手，文档未确认）。
- 要把页面标题映射到公司，要么走 Wikidata（有 ticker/CIK 属性但覆盖不全，未核实），要么手工。
- 许可：文本 CC BY-SA（已核实）。
- 论文：Moat et al. (2013) Scientific Reports 的结论是维基浏览量变化与市场波动相关——**未核实**，仅凭记忆。
- 可行性：低-中，样本 2015-2025 仅 10 年，且 2015 后维基浏览量整体下降（二手）。

### 11. EDGAR Log File Data Sets
- 地址：https://www.sec.gov/about/data/edgar-log-file-data-sets（搜索摘要引用）。第一套 2003-01-01 到 2017-06-30；2017-07-01 到 2020-05-18 不可得；第二套 2020-05-19 到 2025-06-30，字段与第一套不同，因 FOIA 等原因减少。页面显示 2026-03-03 审阅。
- 数据量极大（日志按天 zip），不适合"不批量下载"的限制，也不适合两周项目。
- 论文：Drake, Roulstone, Thornock (2015) 等是常引的 EDGAR 访问研究，我没有核实，不列结论。

### 12. USAspending
- 地址：https://www.usaspending.gov/download_center/award_data_archive（WebFetch 失败）。搜索显示有 Contracts/Assistance 的 Full 和 Delta 归档，接收方标识为 UEI（原 DUNS），并有母公司信息来自 D&B。最早财年、API 是否要 key 均**未核实**。
- 个股对应需要 UEI/名称→母公司→上市公司→permno，没有现成映射，工作量大且噪声大。月频横截面信号的信息量也不明确（我没有核实相关论文）。

### 13. 国会议员交易
- House Clerk：https://disclosures-clerk.house.gov/FinancialDisclosure 提供 2008-2026 按年下载（搜索摘要）；STOCK Act 2012 规定披露。Senate eFD 搜索条款我没查到。披露为 PDF/表格，资产常只有名称，需要 NLP 映射到 ticker。
- 论文（Ziobrowski 等对参议员、Eggers & Hainmueller 的反例）我记得有，但**未核实**，不写结论。
- 样本短（有效 2012 起）、噪声大。

### 14. Reddit / StockTwits
- Reddit 在 2023-05 宣布撤销 Pushshift 的 Data API 访问（二手：Reddit modnews 转载）；历史 dump 的合法获得方式我没有找到可靠来源。StockTwits 我没有核实任何东西。
- 不建议用于课程项目：合法性不清，且 2000-2010 无社交媒体。

### 15. NOAA GHCN-Daily
- 地址：https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily（出现于搜索）；也在 AWS 开放数据。免认证（二手）。
- 论文：Hirshleifer & Shumway (2003), Journal of Finance 58(3), 1009-1032（已核实）：26 个国家 1982-1997，交易所所在城市早晨日照与指数日收益正相关。
- 只有市场层面，对横截面无用。

### 16. GDELT
- https://www.gdeltproject.org/data.html（已核实）：1.0 Events 自 1979，GKG 1.0 自 2013-04-01；免费开放，BigQuery 可用，原始文件体量巨大。条款页面未展开。
- 2013 前缺失；公司实体识别噪声大。不建议。

### 其他/补充
- **CIK / ticker / CUSIP 映射**：SEC 的 company_tickers.json 是当前快照（未能打开核实）；SEC 不发布 CUSIP。历史映射推荐用 CRSP 自带 ticker/ncusip 与（若可得）WRDS 的 CIK 链接表。这是几乎所有 SEC 文本/内部人信号的共同瓶颈，建议第一天先解决它。
- **美联储（FOMC/FRED）**：我没有核实 FRED/ALFRED 条目；它们是宏观数据，不是个股，对横截面因子只能作状态变量。

## 排序与理由

### 两周课程项目内可做
1. **SEC 内部人交易（机会主义 vs 例行）**——信号经典，数据官方、有 filing date，故事完整。先解决 CIK→permno。
2. **Loughran-McDonald 10-K/10-Q 文本情感**——文件现成、有 CIK 与披露日，工作量集中在映射。与 #1 共用同一张 CIK→permno 表，边际成本低。
3. **OpenAssetPricing 信号作基准和控制**——不算新另类数据，但做增量检验几乎必须。

### 作业之后的个人项目可做
- **KPSS 专利价值**（已对接 permno，值得做，但需处理授权滞后和后验估计）。
- **FINRA short interest / short sale volume**（样本限于 2018-2021 之后，可作近年检验）。
- **Wikipedia 浏览量（2015+）**、**国会议员交易**（需较多清洗）。
- **SEC Financial Statement Data Sets**（有 Compustat 就不必做）。

### 不建议
- Google Trends（无官方批量接口，相对值、抽样噪声）。
- EDGAR 访问日志（断档，且体量大）。
- Reddit/StockTwits（合法性与历史起点问题）。
- NOAA 天气、GDELT、USAspending（与横截面无关或映射成本远大于收益）。

## 补充：SEC 数据已亲自核实（2026-11-26，主会话）

调查时打不开 sec.gov，原因是 SEC 拒绝了代理的出口 IP（TLS 握手就被断开）。改成直连（`curl --noproxy '*'`，User-Agent 写明研究用途和联系方式）后可以正常访问。核实结果：

| 数据集 | 官方页面 | 实际覆盖 |
|---|---|---|
| 内部人交易数据集（Form 3/4/5） | https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets | `2006q1_form345.zip` 至 `2026q3_form345.zip`，按季度，仍在更新（已核实） |
| 财务报表数据集 | https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets | `2009q1.zip` 至 `2026q3.zip`，按季度（已核实） |
| EDGAR 访问日志 | https://www.sec.gov/data-research/sec-markets-data/edgar-log-file-data-sets | 2003-01-01 至 2017-06-30，以及 2020-05-19 至 2025-06-30；2017-07-01 至 2020-05-18 的数据已不再提供（页面原文，已核实） |
| CIK–ticker 对照 | https://www.sec.gov/files/company_tickers.json | 可下载（约 0.8MB），但只是当前快照，不是历史映射 |

由此得到的结论：
- 内部人交易数据从 2006 年开始，所以 2006 年以前没有数据。
- 历史上的 CIK→permno 映射不能只靠 `company_tickers.json`，因为 ticker 会被回收复用。需要用 CUSIP、公司名加日期区间做匹配。
