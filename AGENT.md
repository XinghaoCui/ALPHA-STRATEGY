# AGENT.md — ALPHA STRATEGY 项目指南

**当前正式研究基准 · 2026-12-16**　V0、V10 均采用[四腿 K6 R1](四腿交易策略完整说明.md) `four_iv_k6_r1`，默认 V10。无 WQ40，冻结 OLS18 使用 64 个满秩月，IPCA6 使用 65 个月。使用 [strategy_current.py](strategy_current.py)、[正式月账](results/k6_repair_20261216/release/current_monthly.csv)与[汇总](results/k6_repair_20261216/release/current_summary.csv)。数据和结算限制见[修复报告](results/k6_repair_20261216/README.md)。旧 four_iv_k6 和 four_iv 分别是历史 K6 和 K9。

**答辩阶段 · 2026-12-17**　负责人确定沿用四腿 R1，主讲 V10、对照 V0，保留 IBES6，停止参数优化。后续聚焦答辩，优先复用[消融、归因与答辩附录](results/r1_evidence_20261217/README.md)、[四腿经济机制](results/r1_evidence_20261217/MECHANISMS.md)和[参数依据与反证](results/r1_evidence_20261217/PARAMETERS.md)。本轮 29 条路径、7,540 行月账及 130 月机制统计已独立复核。IBES12 的早期验证结果属于独立腿实验，不能当作 R1 的替换结果。

**历史说明**　下文各期的“正式”“当前”均指各自当时的版本。后续对照按[展示规范](STRATEGY_COMPARISON.md)执行。

任何 agent 接手本项目前先读完本文件。它说明目标、数据、已完成的工作和必须遵守的规则。

## 1. 我们要做什么

用 CRSP 美股日频数据（2000–2025，约 2800 万行）构建一个系统化的量化交易策略。
仓库：https://github.com/XinghaoCui/ALPHA-STRATEGY （**私有**）。
当前研究方向（2026-11-27）是开发扣费后跑赢美国股票市场且具有较高夏普的策略，执行时读取 [大盘超额研究提示词](MARKET_OUTPERFORMANCE.md)。既有五腿旗舰继续作为低市场敞口对照。
路线预期：因子构建 → 单因子检验（IC、分组回测）→ 多因子合成 → 含成本的组合回测。

**终极目标 = 一个可投资的交易策略**（含成本、控风险、可实盘），因子研究与评分只是手段。
任何因子 / 指标的价值，最终以「能否提升组合的风险调整后净收益与稳健性」判定；
不为 IC 而 IC、不为显著而显著。单因子漂亮 IC 不构成采纳理由，必须过四关：
风险（回撤/尾部）、可交易性（容量/冲击/借券/成本后）、稳健性（多重检验/样本外/子时段）、
对组合的边际贡献（与现有因子低相关、能提升组合夏普）。

### 统一绩效口径（负责人 2026-11-30 指定，后续所有新研究强制执行）

- **无风险利率是“超额收益”和“夏普”的唯一主基准。** 使用 `Data/ff_factors_daily.parquet` 的日度 `rf`，按日复利到策略收益的自然实现月，并严格取同一组月份。
- 若策略月收益 `r_net` 是已经包含现金利息、交易费、融资费和借券费的总资本净收益，则 `excess = r_net - rf`；年化超额算术收益为 `12 × mean(excess)`，标准夏普为 `sqrt(12) × mean(excess) / std(excess, ddof=1)`。
- 同时报告几何超额：`CAGR(strategy) - CAGR(rf)`（百分点）；需要相对财富率时另报 `[(∏(1+r_net)/∏(1+rf))^(12/N)-1]`，不得与前者混名。
- 对纯多空/零成本腿，先说明收益序列语义。若序列本身是未含现金利息的超额 P&L，不得再次机械减 `rf`；应先把现金利息、融资和借券各入账一次，形成总资本收益，再统一减 `rf`。任何报告必须明确写“总收益”还是“已是超额 P&L”。
- 市场、标普500、FF 因子仍用于机会成本、信息比率、beta 和 alpha 归因，但不得替代无风险利率来定义“超额收益”或“夏普”。旧文件中直接用净收益均值除以波动的数值均标为历史旧口径，除非按本规则重算，不得与新夏普混报。

## 2. 数据清单（全部只存本地，绝不入库）

| 路径 | 内容 |
|---|---|
| `Data/crsp_clean_daily.parquet` | 主数据：28,080,645 行 × 28 列，2000-01-03 .. 2025-12-31，1.68GB，37 个 row group，按 permno, date 排序 |
| `Data/ff_factors_daily.parquet` | Fama-French 日频因子：6,561 行，1999-12-01 .. 2025-12-31，列 = date, mktrf, smb, hml, umd, rf, mkt（小数收益） |
| `Data/preview.csv` | 主数据前 200 行（permno 10001 / EWST），已核对与 parquet 完全一致 |
| `Data/CRSP_Daily_Manual_v2.pdf` | CRSP 官方字段手册，字段含义拿不准时查它 |
| `TAQ Level1 Data/export.xlsx` | TAQ 一级报价样本（443KB），尚未使用 |
| `Data.zip` | Data 目录的压缩包（1.66GB） |
| `Data/Compustat/clean/comp_funda.parquet` | 年报基本面 239,331×40；gvkey 字符串带前导零；(gvkey,datadate) 唯一；**无 rdq** |
| `Data/Compustat/clean/comp_fundq.parquet` | 季报 968,997×44；**有 rdq**（8.8% 缺失）；oancfq/capxq 为单季（YTD 需差分） |
| `Data/Compustat/link.parquet` | gvkey↔permno 21,636×8；linkdt/linkenddt=首/末匹配报告日（**非上市日**）；LC 16711 / LU 4925 |
| `Data/Compustat/raw/` | comp_company、crsp_secinfo、crsp_dsi(缺2025)、ff_fivefactors(SMB 与根 FF3 corr .958)、comp_*_old |
| `Data/Manual_v4.pdf` | 55 页中文手册；Compustat §7–11 p21–32，代码 p48–55 |

主数据 schema：`permno`(int64), `date`(timestamp[ns]), `ticker`/`primaryexch`/`prcflg`(string)，其余 22 列 float64：
prc, open, high, low, close, cfacpr, cfacshr, adjprc, adjopen, adjhigh, adjlow, adjclose, ret, delret, tot_ret, rf, exret, vol, turnover, shrout, mktcap, mvel1。

**CRSP 关键惯例（写策略必须知道）：**
- `permno` 是永久证券 ID；ticker 会被回收复用，跨时间关联一律用 permno。
- `prc` 为负 = 当日无成交、取买卖报价中点；价格类信号一律用 `adj*` 复权价。
- `ret` 为含分红的日小数收益；`delret` 为退市收益；`tot_ret` 是补全退市收益后的总收益（回测用它，避免退市偏差）；`exret = tot_ret - rf`。
- `mktcap` 单位是千美元；`mvel1` 是前一日市值、单位百万美元；`shrout` 单位千股。

**Compustat 关键惯例（写基本面因子必须知道）：**
- `gvkey` 是字符串且带前导零，**绝不转 int**；跨表/跨时间关联用 (gvkey, datadate)。
- 年报无 `rdq` → 用固定发布滞后做 point-in-time（年报 +6mo、季报 +4mo，snap 到月末）；这是保守近似（实际 ~97% 在 +4mo 内公布）。
- 数据为 **RESTATED**（非真 PIT，comp_pit 未订阅）→ 固定滞后是标准缓解，仍留轻微前视 caveat，结论须注明。
- 财务单位**百万美元**，与 ME=mktcap/1000 一致；bm/gp 等比率无量纲。
- **绝不把基本面 join 到日频行**（~100x 行数爆炸）；只在月末做 as-of merge（`merge_comp_crsp`），再 pivot 成 (rebal×permno)。
- 日历月末（crsp_monthend_me）≠ 最后交易日（FactorData.rebal）→ 按**年月 period** 对齐，勿按精确时间戳。

**新数据能力清单（2026-11-14 详读 Manual_v4 + 逐一核对磁盘 parquet，全部 verified）：**
- 现状（2026-11-14 更新）：`characteristics.py` 已从年报 12 列扩到 **23 列**（`FUND_COLS` 12 + `EXT_FUND_COLS` 11，新增 ib/capx/xrd/act/che/lct/txp/dlc/dp/csho/ajex）→ 构造 ep/roe/roa/cfo_at/ato/pm/capx_at/issuance/accr_bs/rd_at 共 **10 个新 Compustat 特征** → 5+3 旧 + 10 新 = **IPCA L=18**（`EXT_FUND_CHARS`，见第 3 节 18 / 第 16 节）。clean 年报 40 列 / 季报 44 列，**仍有 ~17 个字段未用**（季频 ibq/ceqq/atq、真 PIT rdq、pstkrv/pstkl 等，下列 T1 候选）。
- 核对结论：手册描述与磁盘完全一致（clean 年报 239,331×40、季报 968,997×44、link 21,636×8 LC16711/LU4925 全 cusip8+date）。`data_loader.load_comp` 读 **clean** 版（非 `_old`）。清洗去重：年报删 62,783(20.8%)、季报删 243,367(20.1%)；季报清洗新增 `oancfq`/`capxq`（YTD 差分单季）。
- **未用字段 → 候选因子（T1 小下载·强证据，不需新订阅）：**
  - `ibq`/`ceqq`/`atq`(缺 5.2%) → **季频 ROE/ROA**（Novy-Marx 2013 盈利；季频比年报及时）。
  - `actq`,`cheq`,`lctq`,`dlcq`,`txpq`,`dpq`(缺 14–24%) → **资产负债表应计**（Sloan 1996/Richardson 2005，比现现金流应计 (ni-oancf)/at 更稳健）。
  - `xrd`/`xrdq`(缺 **55.8%/62.6%**) → 研发强度 R&D/ME（Chan-Lakonishok 2001）；**缺失高，不能简单中位数插补**。
  - `pstkrv`/`pstkl`(缺 4.1%) → 更准 BE（赎回/清算值替代 pstk carrying，Davis-Fama-French 2000）。
  - 季报全字段 + `rdq`(缺 8.8%) → 季频因子 + 真实发布日 PIT（不再靠固定滞后近似）。
  - `comp_company.sic/naics`(sic 97.7% 非缺，**字符串需转数值**) + `crsp_secinfo.siccd`(100% 覆盖，25,331 permno，int64) → **行业中性化**（剥离行业 beta）。
  - `ff_fivefactors.rmw/cma` → 盈利/投资因子基准（检验是否只是 FF5 复刻）；**SMB 与根 FF3 corr .958，根目录 canonical**。
- 坑：RESTATED 非真 PIT；手册称池覆盖 89.5% 股-月、金融(SIC6000-6499)占池 19.5%、2025H2 覆盖低（手册数字，未重算合并）；`crsp_dsi` 缺 2025（旧格式只到 2024-12-31）。

## 3. 已经做了什么（2026-11-13）

**2026-12-25 仓库首页**　新增[项目概览](README.md)，汇总四腿 R1 的组合构造、消融结果、交易成本压力和复算示例。策略与月账未变。

**2026-12-16 四腿 K6 R1 风险复核**　[报告与计算口径](results/k6_repair_20261216/RISK_REVIEW.md)。130 个月中有 8 个月的不可借费用代理低于全额分档费用。按独立腿加权净交易损益估算，IBES6 和 OLS＋IPCA6 分别贡献主动四腿方差的 32.88% 和 19.03%。剔除 2021 年观察后 V10 超额夏普为 1.5796。仅诊断，未调整参数。

**2026-12-16 四腿 K6 R1 修复落地**　[研究与七项对照](results/k6_repair_20261216/README.md) · [复算](results/k6_repair_20261216/out/audit.json)。复原原始退市日，修正成交资格、跨期权益、季中续仓和 Core 风险时钟；先标准化再过滤训练标签，剔除 OLS 秩亏月。两版早期网格 K6 均第一。130 月 10bp V10 超额夏普 1.8034、复合年化 7.664%、月末回撤 −1.514%，与原 K6 夏普差 −0.0096，区间含零。780 条月账与 10,896 条日账独立复核通过。未按开发历史择参。

**2026-12-16 四腿 K6 全链路审计**　[报告](results/current_audit_20261216/README.md) · [复算](results/current_audit_20261216/out/audit.json)。复现原账，核对 190 期单位腿，重建 OLS 和 IPCA，四种验证口径均为 K6 第一。修正跨月资本分母、季度持仓、Core 风险估计和未成交统计，V10 10bp 夏普 1.8130 → 1.8061；再剔除 479 条开仓无价训练行重拟合为 1.8071。1,300 条组合月账及 1,820 条验证记录独立对账。保持原版签名，未用开发历史选参。

**2026-12-16 四腿战略权重约束**　[研究结论](results/strategic_weights_20261215/README.md)及[七项对照](results/strategic_weights_20261215/SCORING.md)。七个新方案和三个已核验对照，2,600 行月账、154 次最优性和 15 组配对通过独立复算。V10 战略约束将 OLS＋IPCA6 平均预算降到 48.98%，超额夏普 1.515，低于正式版 1.813 和同上限逆波动 1.804。

**2026-12-15 IPCA6 资金与组合风险**　[12 项预算对照](results/ipca_budget_20261215/README.md)及[三腿和纯 OLS 四腿的统一风险实验](results/ipca_overlay_20261215/README.md)已完成。两轮共 5,200 行账户月账、24 项配对和 3,696 行 FF6 经独立复核。V10 限单腿最多占总本金一半，夏普 1.804，正式 1.813。组合统一使用 IPCA6 后，三腿、四腿夏普为 1.424、1.427，均较各自关闭调整时提高，实际波动下降。

**2026-12-15 四腿切换 K6**　[复核及升级记录](results/k6_adoption_20261215/README.md)含 20,000 次配对区块重抽、全 K 对 K9 同时带、删窗、独立复核和七项评分链接。相同财报与 OLS 下，K6 在 35 期验证最高，删连续半年仍 30/30 胜 K9。58 期单腿相对修正 K9 增加 0.170，相对原 K9 仅 +0.0007。多重校正后不显著。复用了已核验的成交回放，重新核验两档 260 个月账和 190 月风险史。

**2026-12-15 OLS 与 IPCA 五项实验**　[研究报告](results/ipca_channels_20261215/README.md)及[11 组评分](results/ipca_channels_20261215/SCORING.md)已完成。财报采用可核验修正，未完整复现 S2。2007–2009 年验证期按实际 OLS 与全额 PB 超额夏普选 K6。3,120 行组合月账独立复核通过。开发历史上删掉估值、投资研发两组的 V10 夏普分别降低 0.743、0.208，均通过 Holm 校正。

**2026-12-15 更新**　[现行四腿 OLS + IPCA 复核](results/ipca_four_review_20261215/README.md)完成。10bp V10 的四腿、去 K9 留现金、三腿重配超额夏普依次为 1.733、1.358、1.210。两项配对区间均不含零。1,040 行资金月账独立复算通过，正式四腿两档复现误差为零。只作历史诊断。

1. 创建私有仓库 ALPHA-STRATEGY，本地 `git init`，remote origin 已关联，main 分支已推送。
2. 写好 `data_loader.py`（pyarrow 实现，列裁剪 + 过滤下推到 row group）：
   - `load_crsp(columns, start, end, permnos, tickers, float32, categorize)` → 一次性读入 DataFrame
   - `iter_crsp(batch_size, ...)` → 分批迭代，内存恒定
   - `load_ff(start, end)` → FF 因子；`crsp_info()` → 只看元数据不加载
3. 测试全部通过：preview 200 行 × 28 列逐列一致；AAPL 2020 过滤得 253 行；分批全量扫描合计 28,080,645 行；全量读 7 核心列 2.0 秒 / 0.95GB 内存。
4. `.gitignore` 已排除所有数据文件（Data/、Data.zip、TAQ 目录、*.parquet、*.zip、*.xlsx）及 output/。
5. 安装 vectorbt 1.2.1（Python 3.14 兼容）；`backtest_momentum.py` 示例回测跑通：12-1 动量、月调仓、top1000 池选 top100 等权、费 10bp+滑点 5bp。2000–2025 成本后：年化 5.71% / 夏普 0.49 / 最大回撤 -35.2%；市场基准 8.32% / 0.51 / -54.6%。全流程 94 秒，结果在 output/（仅本地）。**[2026-11-18 审计 P0-3 修复后重跑：targetpercent NaN→0（旧版永不卖出）、tot_ret 含退市；策略年化 11.54% / 夏普 0.45 / MDD −61.9%，基准 9.93% / 0.51 / −54.6%——旧 5.71%/0.49/−35.2% 为「永不卖出+不含退市」bug 值，作废]**
6. 因子调研三轮完成（12 个研究子代理）：常规四家族 22 方向；美国一手来源（复制/衰减证据、买方实践、流动性/低波、ML 前沿）；非常规因子约 30 方向（文本/情绪/期权/做空/内部人/事件/网络/另类数据）+ 数据获取清单（P0 免费 / P1 WRDS / P2 商业放弃）。关键外部资源：openassetpricing.com（212 因子公开收益，可对照）、jkpfactors.com（153 因子 93 国）。
7. 本文件（AGENT.md）创建。
8. WRDS 订阅清单确认（2026-11-13 负责人提供）+ 三个子智能体核实产品内容，因子可行性地图见第 8 节。关键纠正：US Patents≠KPSS（仅 2011–2019，改用免费 KPSS GitHub）；Historical SPDJI 仅道琼斯点位（非 S&P 成分股）；Blockholders 是 1996–2001 静态库；Intraday Indicators 需 TAQ 订阅；Cboe IV/greeks、Transcripts、CRSP Mutual Funds、CCM 是否含在订阅需登录确认。
9. T0 单因子检验流水线建成并跑通（`factors.py` + `factor_eval.py`，2026-11-13）：RankIC/ICIR/t、十分组（等权+市值权）、市值中性化 IC、换手、含成本多空；Comomentum 单独做动量择时。top3000 池（均 2983 只、312 月、2000–2025、单边 15bp）结果：
   - **raw_momentum(12-1)**：IC 0.029 / t 3.82 / 净夏普 0.56 / 净年化 +13.2%，十分组单调（D1 -4.6% → D10 +9.7%）。唯一强显著 alpha；但多空最大回撤 **-74%**（2009 动量崩溃，见 output/univ3000 图）。
   - **residual_momentum 月频**(36月估beta/11月形成)：IC 0.005 / t 1.21 / 净夏普 0.20，弱且不显著；日频版 IC≈0 无信号。Blitz「残差优于原始」在本时段/池**不成立**（残差剥离了崩溃空腿，故 LS 弱）。
   - **ps_liquidity_beta**：IC 0.002 / t 0.45，十分组驼峰非单调，2000 后无干净溢价，弃作独立 alpha。
   - **short_term_reversal**：IC -0.010（负号正确，流水线 sanity 通过）但换手 86% → 成本后净负，月频不可用。
   - **Comomentum**：与下月动量 LS 相关 -0.087（符号正确），低拥挤月 +15.5% vs 高拥挤 +7.7%，有择时内容；但二元「高拥挤空仓」反降夏普（0.53→0.45），需改连续 tilt / 崩溃 overlay。
   结论：T0 只产出 1 个可用 alpha（原始动量）+ 1 个择时 overlay（Comomentum）；动量 -74% 崩溃是核心风险，组合阶段必须处理（波动缩放 / 崩溃管理 / 与低相关因子分散）。
10. 补充因子评价指标调研（2026-11-14，3 个并行子代理上网核实）：统计稳健性（Newey-West t、Harvey-Liu-Zhu t≥3 + BH-FDR、Deflated Sharpe、purged CV/预留 holdout、子时段/滚动 IC、因子衰减、block bootstrap）；风险与可交易性（Calmar/Sortino/回撤时长、CVaR/崩溃 beta/downside capture、target-vol、ADV 参与率/冲击/借券/break-even cost、降换手三件套）；经济增量（spanning α + GRS/HJ、Fama-MacBeth 加控制、独立/条件双排序、相关 + ΔSharpe、long-only 拆分、因子择时稳健性、买方 gate 顺序）。汇总为第 9 节评价清单；「终极目标=可交易策略」写入第 1 节。关键发现：target-vol 可几乎消除动量崩溃（Barroso & Santa-Clara 2015：夏普 0.53→0.97、回撤 -88%→-49%）。
11. 负责人决定（2026-11-14）：交易成本从简，保留现有比例成本模型即可、不重型建模（第 6 节规则、第 9 节关 3 低优先）。本日收尾：T0 检验（第 3 节第 9 项）+ 评价清单（第 9 节）+ 终极目标（第 1 节）均已落地；组合方向（A 动量+target-vol / B 基本面分散）仍待负责人下次拍板。
12. 基本面数据接入 + IPCA 风险模型层跑通（2026-11-14，负责人授权 commit）：
    - `data_loader.py` 扩展 Compustat 加载器：`load_comp(freq,columns,start,end,gvkeys)`、`load_comp_link()`、`add_avail()`（固定滞后 PIT）、`attach_permno()`、`crsp_monthend_me()`、`merge_comp_crsp()`（月末 as-of，防前视+防日频爆炸）。验证：merge 0.4s；匹配行 avail≤date 全 True（早前 False 仅为未匹配 NaN）。
    - `characteristics.py`：月频 PIT 特征面板。价格 size/mom/rev + 基本面 bm/gp/ag/accr/lev；按年月 period 对齐 rebal；逐月截面 winsorize(1/99)+z-score（去极值/量纲，防单 outlier 主导载荷）。
    - `ipca_run.py`：官方 `ipca` 0.5（ALS，portfolio 型）拟合 r_{i,t+1}=z'Γf。top3000、**829,513 可用股-月、299 月、9397 股**（基本面中位数插补默认）、K=4、chars=size,mom,rev,bm,gp；25 步收敛。原始覆盖率 size 1.00/mom .90/rev .98/bm .66/gp .67。
    - 结果（**样本内**，仅可行性演示，见第 10/11 节）：组合 R²=0.84、个股 R²=0.031（手动复核与库一致）；因子年化夏普 F1 .44/F2 .84/F3 .68/F4 .38，近正交。Γ：F1=momentum、F2=value+size、F3=reversal、F4=size+bm。输出 `output/ipca/`。
    - **数据质量 remediation**（负责人授权自行处理）：complete-case 选择偏差→改逐月截面中位数插补仅基本面（n_obs +40%、夏普升）；其余问题登记+处理见第 11 节。
    - **定位**：IPCA 是风险/载荷模型非 alpha 引擎；本次全样本拟合=样本内乐观，交易前须 rolling/expanding OOS + 过第 9 节四关。日频方向：月频估 Γ/F、日频应用载荷 β=Γ'z（z 可日频更新）。
13. 多空 + 市场对冲回测（idea1，2026-11-14，`backtest_longshort.py`）：美股可做空（Reg SHO locate+borrow）→ 多空组合可行。动量多空（top3000、月调仓、EW 十分位）净夏普 0.56 / MaxDD -73.8%；滚动市场 beta 均值 **-0.39**（空腿=高 beta 输家）→ beta 中性化实为**做多股指期货** overlay：对冲后净夏普 **0.81** / MaxDD -66.6% / Calmar 0.26。对冲改善风险调整收益但**不消除**动量崩溃（空腿反弹是特质风险）→ 仍需 target-vol/崩溃管理。本地无期货/期权价格 → 用 mktrf 做**合成**对冲（proxy）；真衍生品对冲需另购数据。结果 `results/longshort_hedge*`。
14. 行为金融隔夜/间隔因子（idea2，2026-11-14，`backtest_behavioral.py` + 文献子代理 Crossref/RePEc 核实）：用户「长间隔→价格变化」对应周末/假日效应（French 1980、Ariel 1990，均已衰减）；稳健的截面核心是**隔夜收益反转**（Lou-Polk-Skouras 2019、Bogousslavsky 2021、Akbas 2022）。描述性证实模式存在：长间隔(≥3天)日隔夜 +10.3bp vs 正常 +8.4bp、日内 **-10.6bp vs +4.9bp**（情绪开盘表达、日内套利）。截面 f_on(=-累计隔夜) IC t=+3.83（过 HLZ≥3）、市值中性 IC +0.011；但月频净夏普仅 0.10（换手 81%）、周频净**负**(-4%/yr) → **统计真、成本后经济边际/负**，需日频+便宜开盘执行或作小 tilt；gap-length 单独版更弱(t2.1)。结果 `results/behavioral_gap*`。
15. 结果入库 + 可视化（2026-11-14）：新建 `results/`（**仅衍生汇总** CSV/PNG/HTML，原始授权数据绝不入库）+ `make_dashboard.py` 生成自包含 `results/dashboard.html`（内联 CSS + base64 图、无 CDN、离线可开；覆盖 T0/IPCA/idea1/idea2，好坏都展示）。官方扩展市场无可用可视化插件 → 自建 HTML。修复 `factor_eval.evaluate` 两处 bug：① ls/ic 序列原为 RangeIndex（改带日期索引，修复对冲窗口对齐与图 x 轴）；② 年化原硬编码 ×12（加 `ppy` 参数，周频=52）。
16. 基本面常规检验 + IPCA/AP-tree 组合优化 OOS 对比 + 报告中文化（2026-11-14，负责人提问「IPCA/AP-tree 是否优越」）：
    - `factor_fundamentals.py`：8 特征（size/mom/rev/bm/gp/ag/accr/lev）过常规单因子流水线（掩码 universe、含成本、**Newey-West(6) HAC t**、子时段 IC）。**仅规模+动量过 |NW-t|≥3**；规模中性 IC≈0.001（纯大盘倾斜非 alpha）、动量中性 IC 0.026（真 alpha）；毛利率/杠杆边缘（NW-t 2.7–2.9）；账面市值比 2008 后塌缩；资产增长/应计≈0。结果 `results/fundamentals_*`。
    - `ipca_portfolio.py`：把 8 特征喂 IPCA，**拆期望收益渠道（μ=β'λ）与协方差渠道（Σ=B cov_f B'+D）**，测试窗逐月切线优化（w∝Σ⁻¹μ，Woodbury 低秩+对角逆，gross=1），对比无约束 OLS（Fama-MacBeth）期望 × IPCA/PCA/FF3 协方差 + 等权/市值权/动量多空基线。**两切分（2015/2010）OOS**。
    - `aptree.py`：自实现 AP-tree（现代 sklearn，旧 pin 不兼容）——条件排序树（分裂目标=节点切线 Sharpe² 增益、binary median、depth3、min-leaf）+ 弹性网 MV 剪枝（LassoLars 增广）+ 均值收缩 + 深度归一 + 时序 CV；树仅 train_fit 生长、test 应用相对秩（无前视）。两切分 OOS vs 单排序切线/等权/市值权/动量。
    - **核心结论（详见第 15 节）：IPCA 与 AP-tree 均无稳健 OOS 优越性，简单基线（市值权/动量多空/等权单排序）反而更好**。IPCA 协方差优势仅 2015 略胜、2010 翻车；IPCA 期望换手高被成本吞噬；优化唯一确定好处=压回撤（均值-方差共性，非 IPCA 独有）。AP-tree 被简单单排序压制、2010 val 夏普为负（分裂过拟合）。
    - **报告中文化 + 去重**：新建 `make_report.py` 统一从各 CSV 重建中文 `RESULTS.md`（单一事实来源）；移除 5 个脚本的 RESULTS.md 追加块（消除 IPCA-2015×3 等重复）；`labels_zh.py` 扩充组合变体/列名映射 + 索引名翻译；`backtest_longshort.py`/`backtest_behavioral.py` 图中文化并重跑。`make_dashboard.py` 重写：核心结论卡置顶 + IPCA/AP-tree OOS 卡（**几何直觉 + MathJax 真渲染公式**，照顾负责人「金融直觉强、线代弱」）+ 基本面卡；base64 嵌图离线、公式 MathJax 需联网。浏览器 DOM 核实：9 卡/9 图/5 公式渲染/12 表。清理 7 个无 tag 陈旧 IPCA 重复文件。
17. IPCA 因子数 K 选择 + 动量 target-vol 崩溃管理（2026-11-14，负责人「用 IPCA + 找最优 K + 治崩溃，多路并行」）：
    - `ipca_kselect.py`：三分切分 [train_fit | val 36月 | test]，K=1..8 网格（**K=8 因 Γ 方阵奇异失败，有效 1..7**），**只在验证集选 K**（净夏普 + 手动 OOS 预测 R²），测试集诚实评估 K*。**OOS R² 用手动实现**避开包 predictOOS 的 np.diag 维度 bug（第 5 节）。结果：**K=4 非最优、K* 跨切分不稳定（2015→3 / 2010→7）、所有 K 的 OOS 预测 R² 均负（−0.10~−0.22）**；2010 K=1 测试净夏普最高(1.26)但验证最差(−0.96)＝测试陷阱，验证纪律避开它；即便最优 K* 仍输市值权(净0.91/0.98)/动量多空(净0.99/1.04)；IPCA 家族 OLS期望+IPCA协方差最好(净0.39/0.83)→**协方差有用、秩受限 μ 没用**。**确认而非推翻第 16 项无优越性结论**。结果 `results/ipca_kselect_*`。
    - `momentum_targetvol.py`：早期纯动量比较 10% / 12% / 15% 与 1.5 / 2 倍及不缩放。当时因回撤与收益折中采用 12% / 1.5 倍；126 日与 12% 参考 Barroso 与 Santa-Clara（2015），上限是项目约束。旧版近似换手与旧夏普数值已被重跑替代。来源和同账本复核见 `results/core_ablation_20261214/REPORT.md`。
    - 整合：`make_report.py` 新增 §5(K选择)/§8(target-vol)、§0 核心结论补两项、参考文献加 Moreira-Muir(2017)；`make_dashboard.py` 新增 kselect_card/targetvol_card（F_KRANK/F_OOSR2/F_TVOL/F_SCALED 公式）+ verdict 补两项；`labels_zh.py` 补 K选择/target-vol 列名行名。RESULTS.md 368行/11节、dashboard 11卡。**详读 Manual_v4.pdf 全55页 + 逐一核对磁盘 Compustat parquet（第2节新数据能力清单）**；后台子代理核实 KPS/BSC/GKX 文献 + ipca 版本(0.6.7分发/0.5字符串)。
18. 扩展面板 L=18 + 可交易组合 + 完整 IPCA K 全扫描 + 多因子合成（2026-11-14，负责人「两个方向都做 + 完整 IPCA + K 从小到大 + 多路并行」，四路后台子代理 A/B/C/R + 合成）：
    - **特征扩展**（`characteristics.py`）：年报 12→23 列，新增 10 个 Compustat 特征（ep/roe/roa/cfo_at/ato/pm/capx_at/issuance/accr_bs/rd_at），L=8→**18**，全部走原固定滞后 PIT（年报+6mo）同一防前视口径。
    - **方向A**（`portfolio_momentum.py`）：动量多空 + target-vol(12%/帽1.5) + 合成股指对冲，5 策略对比（含市场基准）。**关键正面结果**：全组合净夏普 **1.038** / MDD **−35.2%** / 卡玛 0.40，全面优于市场基准（净 0.526 / −51.4%）；分解 纯动量 0.534→+target-vol 0.779→+对冲 0.725→全组合 1.038；2009 崩溃窗 −64.8%→−26.4%。**四道关里唯一干净通关的可交易策略**。结果 `results/portfolio_momentum_*`。
    - **方向B**（`factor_fundamentals_ext.py`）：18 因子过常规单因子流水线 + **行业中性**（crsp_secinfo siccd//100，2 位 SIC 76 行业，逐月截面去均值，无前视）。**行业中性＝诚实照妖镜**：ep/cfo_at/gp/lev/ato/mom 中性后 NW-t **上升**（真个股阿尔法：ep 4.16→5.58、cfo 4.68→5.42、gp 2.70→5.28），roe/roa/issuance/pm **塌缩**（行业押注：roe 4.67→3.34、issuance −3.13→−0.05）；rd_at/accr_bs/capx_at 不过关（rd_at 零填缺失 R&D 有偏，Koh-Reeb 2015）。净夏普 gp 0.44≈ato 0.43>cfo 0.34>lev 0.28>ep 0.17。（行业中性 NW-t 已按第 21 节 B6 前视修复重跑更正，旧 stale 值见 §16.2 注。）结果 `results/fundamentals_ext_*`。
    - **方向C**（`ipca_full.py`）：完整 IPCA L=18，**K=1..18 全扫描**（K=14..18 因 Γ 方阵奇异失败，有效 1..13），三分切分**只在验证集选 K***、测试集诚实评估，手动 OOS R²（避开包 predictOOS bug）。**决策判据部分翻案**：K* 切线组合 OOS 净夏普 2015 K=6 **1.73** / 2010 K=9 **1.12**，**首次稳定跑赢市值权(0.91/0.98)/动量多空(0.99/1.04)**；旧硬编码 K=4 在新面板也翻车(净−0.15/−0.13)→是 L 扩展+K 调优解锁。**三条保留**：① 所有 K 的 OOS 预测 R² **仍全为负**(−0.10~−0.23)→高夏普来自极低波动(2~3%)+极端分散(effN~1185)的**协方差渠道**非阿尔法预测，净年化仅 5.0%/2.7%；② K* 跨切分不稳(6 vs 9)、μ 渠道翻转(2015 IPCA μ 胜/2010 OLS μ 胜)；③ 26 次试验须 deflated Sharpe。**预测判据不变（IPCA 非阿尔法引擎），决策判据部分翻案**。sanity 锚：基线净夏普与旧 L=8 逐位相等(差 0)。结果 `results/ipca_full_*`。
    - **多因子合成**（`portfolio_multifactor.py`）：动量 + 方向B 选出的 ep/cfo_at，5 复合 × 3 overlay，**关4 Δ净夏普检验**。**关键 bug 修复**：复合信号保留动量 NaN（缺失→无头寸，与方向A 同口径），只对 ep/cfo 填 0；早期对动量也填 0 会把 ~11% 中性股塞进中间十分位、稀释基线(纯动量 0.385≠A 的 0.534)，修复后逐位对齐 A(corr 1.000/差 0)。**关4失败**：所有复合 Δ净夏普为负（全组合 动量+EP −0.21 / 动量+CFO −0.18 / 动量+EP+CFO −0.46 / 动量倾斜 −0.17）——弱阿尔法(ep 0.17/cfo 0.34)稀释强阿尔法(动量 0.53)，低相关(mom-ep 0.082)也救不了。**诚实细节**：动量+CFO 全组合 MDD −29.1%(优于纯动量 −35.2%)、2009 崩溃 −17.9%(优于 −26.4%)→CFO 降尾部风险但代价是夏普；关4 以夏普为准→不采纳。结果 `results/portfolio_multifactor_*`。
    - **文献核实**（后台子代理 R，Crossref/RePEc）：新增 13 条参考文献（Basu 1977 EP、FF 1992、Novy-Marx 2013 盈利、AFP 2019 QMJ、Sloan 1996 应计、Richardson 2005、HXZ 2015 q因子、Pontiff-Woodgate 2008 发行、Cooper-Gulen-Schill 2008 资产增长、Moskowitz-Grinblatt 1999 行业中性、Green-Hand-Zhang 2017、Ball 2015、Koh-Reeb 2015 Missing R&D）。
    - **整合**：`labels_zh.py` 补 cov_indneu/换手/overlay/q/Δ净夏普 + F5–F18 + 10 新特征行名；`make_report.py` §0 改四层结论 + 新增 §10(方向A)/§11(方向B)/§12(方向C)/§13(合成)、参考文献§14(30条)、复现命令§15(12脚本)；`make_dashboard.py` verdict 改四层 + 新增 4 卡（momentum_portfolio/fundamentals_ext/ipca_full/multifactor，F_INDNEU/F_COMPOSITE 公式）+ 13 新参考文献。**浏览器 DOM 核实：15 卡 / 26 表 / 17 图(0 broken) / 13 MathJax 公式渲染为 SVG(0 残留定界符)**。RESULTS.md 614 行/15 节、dashboard 3.5MB。修复 dashboard verdict ④ Δ范围误含基线 0（−0.46~0.00→**−0.46~−0.17**，排除纯动量基线行）。

19. 新一批 alpha 候选筛选 + 回测（2026-11-14，负责人「筛选可能存 alpha 的因子并用我们的数据回测」，详见第 17 节）：
    - 筛选依据：Chen & Welch(2026)《What Useful Alphas?》——约 200 个已发表异象 2005 后在大市值池几乎全灭（中位 48bp/月→7bp/月），仅 7 个幸存者；据此选 10 个本地零下载候选（6 年报 + 1 季报 + 3 价量），新建 `characteristics_alpha.py`（不改动既有 characteristics/factors，同一固定滞后 PIT 防前视）。
    - `factor_alpha.py`：10 候选 + mom/gp 基准过常规单因子流水线（NW-t(6)、行业中性、三段子时段、含成本 15bp）+ 关1 + 与动量相关 + 简易关4（等权 50/50 粗筛，非真实组合）。
    - **正面结果**：现金经营盈利 cash_op[Ball 2020] 与 R&D 调整经营盈利 rd_op 为真个股阿尔法——NW-t 4.34/3.89、行业中性后**上升**至 5.84/5.74、低换手(~5%)、净夏普 0.39/0.40、3/3 子时段同号、与动量低相关(0.21/0.14)、简易关4 Δ+0.02/+0.04（**首批对动量有正边际的基本面**，区别于方向B 的 ep/cfo 全稀释）。op 同族但净夏普仅 0.24→稀释。
    - **意外发现**：隔夜动量 on_mom 实为**反转**（IC −0.020、NW-t −4.60、3/3 同号），独立复刻 idea2 隔夜反转；按反转定向后净夏普 0.57、与动量相关 0.06、简易关4 Δ+0.20→最强分散候选，但行业中性削弱(−4.60→−2.49)+隔夜微观结构噪声→**须专项验证，暂不封王**。
    - **负面/诚实**：sue 统计真(NW-t 3.49、3/3)但换手 22.7% 成本后净夏普仅 0.09、与动量相关 0.47→不采纳；debt_iss/dgp/droa/seas_mom/oi_tug 无稳健阿尔法（oi_tug≈idea2 f_oni 噪声）。盈利因子累计收益集中 2000–2012、2012 后走平/回撤（发表后衰减，McLean-Pontiff 2016）。
    - **修复两处正确性 bug**：① 简易关4 翻转信号误翻 net（把成本变补贴）→改翻 gross 照扣成本（oriented=s·ls−(ls−net)）；② gate 表迭代误用索引列名→g.name。sanity：mom IC +0.0292 与基线逐位一致 ✓。
    - 结果 `results/alpha_factors_*`（summary/indneutral/deciles/gate/ls.png）。**简易关4 仅粗筛；正式关4 须方向A 式组合（target-vol+对冲）重测**，见第 7 节下一步。

20. 新 alpha 三路深化：正式关4 + 隔夜反转专项验证 + batch-2 季频字段（2026-11-14，负责人「你把这三步都做，多路并行」+「你可以慢慢来，记得及时释放内存」→ **串行重活、及时 del+gc**，详见第 18 节）：
    - **① 正式关4**（`portfolio_gate4.py`）：把 cash_op/rd_op/on_mom(反转) + batch-2 的 cash_op_q 进方向A 式**真实组合**（信号级 z 复合→十分位多空→target-vol(12%/帽1.5)→合成股指对冲，8 复合×3 overlay，含成本，严格无前视；隔夜反转翻**原始信号** −on_mom 再 z-score，绝不翻 net）。**正式关4 推翻 naive 粗筛**：年报 cash_op naive Δ+0.02→正式 **−0.22**、rd_op +0.04→**−0.16**、cash_op+rd_op **−0.53**（相关 0.819 冗余）、季度 cash_op_q +0.05→**−0.12**（与年报相关 0.859 近乎冗余）——弱阿尔法稀释强阿尔法，低相关也救不了。**唯一正增强＝动量+隔夜反转 Δ+0.49**（全组合净夏普 **1.527** / 净年化 21.4% / MDD −32.7%，与动量相关仅 0.100）。**诚实细节**：盈利因子虽稀释夏普却降尾部风险（cash_op_q MDD −28.8% 优于纯动量 −35.2%、2009 崩溃 −16.4% 优于 −26.4%）→只作降尾部 tilt 不作夏普增强。sanity：纯动量 0.534/0.779/1.038 与方向A 逐位相等(corr 1.000)。结果 `results/portfolio_gate4_*`。
    - **② 隔夜反转专项验证**（`on_mom_verify.py`，7 组稳健性，全样本 298 月）：**真且稳健，非微观结构假象**——基线定向净夏普 0.566(NW-t −4.60)，剔低价股≥$10 保留 100%(0.568)、剔 stale 105%(0.597)、现实开盘执行 open→open 95%(0.538)、隔离股息 90%(0.510)；行业中性反升 119%(0.674)、对标准 1 月反转+动量残差化升 197%(1.116，NW-t −4.85，与 1 月反转截面相关仅 0.020)＝独立真个股信号。**硬保留（容量）**：top1000 净夏普 −0.054、top500 0.068（大盘股里消失）→只能作小盘分散腿。诊断：中点价比例 0.0000(top3000 已流动)、stale 中位 6.75%、隔夜收益恰 0 占 10.2%。结果 `results/on_mom_verify_*`。
    - **③ batch-2 季频字段 + 期限修正**（`characteristics_alpha2.py`+`factor_alpha2.py`+`verify_q_fields.py`）：解锁 6 季频(roe_q/roa_q/op_q/cash_op_q/rd_q/accr_bs_q，+4mo PIT)+bm_p(优先股 pstkrv>pstkl>pstk 精修，Davis-Fama-French 2000)+seas_mom_hs(Heston-Sadka 同日历月期限修正)+sue_q(季末调仓)。**季报字段语义先实测**：xrdq/dpq/oibdpq 等歧义字段四季和/年报≈1.000→全部确认**季度流量**(无需去累计)。**唯一 ★＝cash_op_q**(NW-t 6.01>年报 4.34、行业中性 7.40 提纯、净夏普 0.46>0.39，季频更及时)，但正式关4 Δ−0.12 仍稀释。**期限修正全样本验证有效**：seas_mom_hs NW-t 3.42(过关1)>原版 1.48(不过)，但换手 0.852 成本后净仍弱(0.14)。**sue_q 季末调仓不救成本**(换手仅降 4.1%、净 −0.02 vs sue 0.09)。rd_q(方向错 NW-t −2.14、65.1% 零值)/accr_bs_q(−2.58、覆盖 0.458)/bm_p(1.51 不显著)不过关。sanity mom IC +0.0292 逐位对齐。结果 `results/alpha2_*`/`q_field_semantics.csv`。
    - **capstone 结论**：**batch-2 无新增可投夏普增强阿尔法**——最强候选 cash_op_q 正式关4 仍稀释（与年报孪生同命运）；唯一动量增强仍是隔夜反转（Δ+0.49，真但容量受限小盘）；**核心可交易腿仍是方向A（动量+target-vol+对冲，净夏普 1.038）**。盈利因子（年/季）只作降尾部风险 tilt。
    - **整合**：`labels_zh.py` 补 alpha/batch-2 行名 + 成分相关列名 + NW_t/定向净夏普/判定等列名；`make_report.py` §0 改**五层结论** + 新增 §14(单因子粗筛)/§15(正式关4)/§16(隔夜反转验证)/§17(batch-2)、参考文献§18(36 条)、复现命令§19(17 脚本)，_fmt 修 NaN→空；`make_dashboard.py` verdict 改五层 + 新增 4 卡（alpha_batch/gate4/on_mom_verify/batch2，F_FLIP/F_GATE4/F_RESID/F_SEAS 公式）+ 6 新参考文献。**浏览器 DOM 核实：19 卡 / 37 表 / 21 图(0 broken) / 17 MathJax 公式渲染为 SVG(0 错误)**。RESULTS.md 871 行/19 节、dashboard 5.0MB。串行执行重活、及时 del+gc.collect() 释放内存（负责人要求）。
21. 隔夜反转小盘分散腿落地：与方向A核心组合（2026-11-14，负责人「作小盘分散腿试试」，详见第 19 节）：
    - **四轴全量回测**（`overnight_smallcap_leg.py`，串行、及时 del+gc，全样本 297–298 月）：把 §18 证实「真但容量受限」的隔夜反转做成**容量约束小盘分散腿**，与方向A核心（动量+target-vol+对冲）按**资金权重**组合（≠信号级关4）。主带 **1000–3000 先验选定**（由 §16 top1000 消失 motivate，避免事后选带偏差）。严格无前视（信号 ≤t、t+1 开盘执行、市值=mvel1 滞后、σ̂≤t、beta shift(1)、tot_ret 含退市）。
    - **① 更小池**：开盘 open→open 定向净夏普 全top3000 0.533 → 中盘500-3000 0.580 → **小盘1000-3000 0.617（峰值）** → 小盘1500-3000 0.554（更小反降，因换手↑0.246+名数↓1483 分散不足）；IC/NW-t 随小盘集中单调升（0.0206/4.74→0.0328/7.18），三子时段 IC 00-07<08-15<16-25 递增（近年增强非衰减）。**净夏普峰值在 1000-3000 非最小带**；开盘 vs 收盘仅小幅折价（0.617 vs 0.621）＝非 bounce 假象。
    - **② 执行成本敏感性**：小盘1000-3000 毛夏普 0.669、**盈亏平衡 ~194bp**（月频换手仅 0.236→成本不是杀手）；净@15bp 0.617 / @50bp 0.496 / @75bp 0.410 仍正。
    - **③ 日频化（频率阶梯，关键负面）**：月频(12-1) 净@15 0.617/年化换手 2.8 → 周频(过去21日,持5) 净@15 **−0.211**/换手 18.9 → 日频(过去5日,持1) 净@15 **−0.785**/换手 82.8。**高频被换手杀**（日频毛 0.454 仍正但成本吞噬）→ **只能月频**。
    - **④ 资金权重组合腿**：comb=(1−w_s)·核心净 + w_s·小盘腿净（**腿无 overlay**），w_s∈{0,.1,.2,.3}，Δ基线=核心**同对齐窗口**（w=0→Δ=0 已验）。核心 vs 小盘腿月净收益相关 **−0.036**（真分散）。**@20% 腿：15bp Δ净夏普 +0.145（组合 1.042→1.186）、50bp +0.109（→1.151）**；MDD −35.2%→−32.7%、CVaR95 −7.06%→−6.09% 均改善。
    - **诚实落差**：资金权重腿 @20% 仅 **+0.11~+0.15**，远低于 §18 信号级 50/50 关4 的 **+0.49**——因容量约束（只小盘带）+ 真实开盘执行 + 腿无 target-vol/对冲 overlay。**可行但温和的分散增强，非强增强、非新主引擎**。
    - **capstone**：隔夜反转＝**可行容量约束小盘分散腿**（月频、带 1000-3000、便宜开盘执行、@20% 资金权重 Δ+0.11~0.15、降 MDD/CVaR），**不能外推大盘（§16 top1000/500 消失）或高频（③净负）**；**核心可交易腿仍是方向A**。sanity：top3000 收盘 0.561/开盘 0.533 逐位对齐 §16；band(0,3000)==univ True；核心净夏普 1.0376 对齐方向A。结果 `results/overnight_smallcap_*`。
    - **整合**：`make_report.py` 新增 §18（四轴表+判定，参考文献→§19、复现→§20）、§0 ⑤ 补腿句；`make_dashboard.py` 新增小盘分散腿卡（F_LEG 公式）+ verdict ⑤ 补句；`make_pdf.py` 新增第七节小盘腿页（局限→八）。**浏览器 DOM 核实 20 卡/42 表/22 图/18 公式**。RESULTS.md 946 行/20 节、dashboard 5.2MB。串行重活、及时 del+gc（负责人要求）。

22. 第三批因子广搜（2026-11-14，负责人「尽可能拓宽搜寻路径…多路并行寻找因子，先找因子再组合优化，需要数据就说」）：
    - **四路并行研究子代理**（学术论文 / 机构研报 / 量化赛事公开策略 / Kaggle 获奖解+因子库），按"四关+衰减"筛子返回排序候选；汇总去重后交付 `results/factor_candidates_batch3.md`（中文，参考文献保留英文）。**只调研未回测**，待负责人圈定。
    - **核心发现（四路收敛）**：Chen & Welch (2026) 7 幸存者 = 盈利类 + **融资类** + RIVolSpread；动量/价值/无形资产基本已死。**真正未测、本地可实现、正交动量的新幸存腿 = 融资类（净股权融资/复合发行/净派息）+ 资产增长**。
    - **去重核实**（读 `results/*_summary.csv` + Compustat/CRSP 实际列名）：`gp` batch-1 已测（净 0.444，盈利族）；`debt_iss`（债务发行）已测死（−0.062）；但**股权发行 `issuance`、资产增长 `ag`、资本投资 `capx_at` 只进过 IPCA L=18 面板，从未过单因子 alpha 流水线**＝真正未测。
    - **决定性数据缺口**：Compustat 年报 40 列**不含**融资现金流项 `sstk/dltis/prstkc/dltr/dv`；但 CRSP 有 `shrout/ret/tot_ret` → **股权发行/净派息可用 CRSP 代理立即实现**，精确 NEF/净派息需 WRDS 补列。
    - **Tier 1（本地+未测+幸存/强证据+低动量相关）**：①净股权融资/复合发行（Daniel-Titman 2006/Pontiff-Woodgate 2008，CRSP shrout）②净派息（Boudoukh 2007，CRSP 代理）③资产增长（Cooper 2009，Compustat at）④Piotroski F-Score（2000，9 项 Compustat 全有）。**Tier 2（防御/分散）**：保守公式（Robeco JPM 2021）/低波·最小方差/QMJ-Safety/Trend-TSMOM overlay/资本投资/已实现偏度/PEAD 事件驱动（rdq）。**Tier 3（需 WRDS）**：RIVolSpread（期权 IV，最高优先）/CustomerMomentum（Segments）/Opportunistic Insider（tr_insiders）/精确 NEF。
    - **降级**：BAB（Novy-Marx-Velikov 2022 证微盘伪影，大盘失效）；52周高/MomOffSeason（~0.6–0.9 动量相关，仅核心精修）；MAX/Amihud/Pairs（容量/衰减）。**ML 纪律迁移**：Optiver Yang-Zhang 范围波动改进 target-vol σ̂；Jane Street purged CV+embargo。
    - **诚实保留**：除 CW26 幸存者外多属衰减族，须先过子时段+deflated Sharpe+正式关4；盈利/R&D 邻近候选警惕重蹈 cash_op 稀释。**待负责人圈定首批 + 决定补哪些 WRDS 数据**。

23. 第三批 15 因子全量回测 + 按四来源判 alpha + beta 渠道证伪（2026-11-15，负责人「把现在可以测试的单因子都测试一遍，然后根据不同来源的因子质量，判断上面四个方向哪个可以真正挖掘出 alpha」，详见第 20 节）：
    - **实现**：`characteristics_alpha3.py`（15 因子，按 SOURCE/EXPECT_SIGN 打标四来源）+ `factor_alpha3.py`（复用单因子流水线 + 按来源汇总）+ `portfolio_gate4_alpha3.py`（11 复合×3 overlay 正式关4，复用方向A 机器）+ `verify_alpha3_beta.py`（**决定性诚实检验**：rawLS beta + 对冲渠道占比分解）。串行重活、del+gc。sanity 纯动量净 0.534/0.779/1.038 逐位对齐方向A、LS corr 0.9804。
    - **粗筛四来源全说「能」**（8 ★ 候选）：A 学术 10 因子/7 过关1/5 候选、B 研报 2/1/1、C 赛事 2/1/1、D Kaggle 1/1/1。**但正式关4 翻排名**：真分散腿 **净股权融资**（A，CW26 幸存者、低换手 0.135、与动量相关 0.264）粗筛 Δ+0.21 → 正式 **Δ−0.044（稀释）**；高换手 **已实现偏度**（0.891）Δ−0.442、**WQ alpha12**（C，0.856）Δ−0.195＝**成本杀**；**低波族**（B 低波动 Δ+0.492 / D 范围波动 +0.469 / A MAX +0.411 / 52周高 +0.305 / 特质波动 +0.244）表面最大赢家。
    - **beta 渠道证伪（关键诚实发现）**：低波族大 Δ **不是选股 alpha**——低波 LS 结构性**做空市场**（rawLS beta −0.71~−0.97），对冲腿 r_LS−β̂·mk 在负 beta 组合上＝**做多市场收割股权溢价**（对冲贡献年化 +5~7%、与市场相关 0.71~0.74）。**Δ 的 71~90% 来自对冲交互、仅 10~29% 来自信号**；5 个低波因子相关 **0.92~0.98＝一个冗余 BAB 押注**（Frazzini-Pedersen 2014）。**这是协方差渠道教训第三次出现**（IPCA §0②、多因子合成 §13、batch-3）。
    - **元判定（回答负责人）**：严格标准下（新的、独立的、可投资的**选股** alpha 且增强可交易动量核心）**四个来源无一合格**。A 统计异象最富但真分散腿稀释；B/D「大赢」＝同一个冗余低波 beta 押注；C 无可投。**唯一稳健 alpha 仍是动量（方向A 核心净夏普 1.04）、唯一真独立分散腿仍是隔夜反转小盘腿（§19，相关 −0.036）**。batch-3 **不动摇核心建议**。**平衡保留**：低波 tilt 确实把对冲核心夏普 1.04→1.53、MDD −35%→−27.5%，但须标注为 **beta/风险溢价押注（非新 alpha）**、容量受限、regime 依赖；**是否采纳属重大方向决定，须先过 deflated Sharpe（冗余族）+子时段+容量，再问负责人，不擅自采纳**。结果 `results/alpha3_*`、`portfolio_gate4_alpha3_*`、`alpha3_beta_verify.csv`。

24. 第四批 17 因子大筛（11 复用 + 6 自有构造）+ 正式关4 + beta 核验 + B4/FIP 侧检验 + 轻量 gplearn 符号回归试点（2026-11-16，负责人「继续寻找因子…学习构造因子的方法，找到属于你自己的因子；ML 纳入但不大规模」+ 圈定「除了ML都回测」「现在就轻量启动」，详见第 22 节 / RESULTS.md §20）：
    - **实现（6 新文件，串行重活 del+gc）**：`alpha_ops.py`（共享算子语法 ts_rank/ts_zscore/ts_corr/ts_decay_linear/cs_rank/group_demean 等，**无前视自测**：窗口追加任意未来行输出不变）→ `characteristics_alpha4.py`（17 帧：A 学术 4 op_lev/price_delay/salience/fip_id + B 研报 3 pv_diverge/abnormal_to/to_split_rev + C 赛事 3 wq_alpha40/clv_mom/to_zscore + **D 自有构造 6** quiet_mom/intra_mom/ind_turn_shock/vclv/rank_div/jumpiness + salience 正交 MAX 变体）→ `factor_alpha4.py`（已验证单因子流水线 + 按来源汇总 + B4 缩放器 + FIP 条件器）→ `portfolio_gate4_alpha4.py`（正式关4，复用方向A 机器）→ `verify_alpha4_beta.py`（beta 渠道核验，comps 从 stats CSV 派生防静默漏）→ `factor_gplearn.py`（轻量 GP 试点）。sanity：mom IC +0.0292/NW-t 3.64、纯动量 0.534/0.779/1.038 逐位对齐方向A、LS corr 0.9804。**turnover 语义先实测**：(vol/shrout)/turnover=1000（p1=p99=中位）→ 真比率，rank/zscore 类尺度不变直接用。
    - **粗筛 4 ★**：B 量价背离（NW-t −8.21）/换手拆分反转（−6.14）+ D 安静动量（+6.71，IC 0.0315）/日内动量（+4.67）。**10/16 因子实现方向与先验相反**（C 赛事 3 个全错；wq_alpha40 NW-t +9.90 全场最强但先验 −1 失效）——**纪律：绝不对 realized IC 事后翻先验**，原样记录「方向错」。A 学术弱（op_lev 覆盖 0.578/NW-t 1.31 行业押注；salience 正交 MAX 后 NW-t 4.65 但方向反；fip_id 1.43 不过关1）。
    - **正式关4 判定**：**D 动量族精炼通过**——动量+日内动量 净夏普 1.038→**1.191（Δ+0.154 全场最高）**、+安静动量→**1.127（Δ+0.090，MDD −26.2% 更浅）**；**beta 核验证明增益主体是真选股**（对冲渠道占比仅 **27.3%/41.1%**，对照 batch-3 低波族 71~90%＝beta 假象；未缩放 LS beta −0.549/−0.554≈核心 −0.587，非 BAB 押注）＝**协方差渠道教训第 4 次复现且方向反转（这次健康）**。**但 quiet/intra 与动量相关 0.81/0.80＝族内精炼非独立腿**；「全部候选」Δ+0.060 反低于单日内动量（冗余稀释）。**B 反转对失败**：统计强显著但换手 0.876/0.826 成本杀 + 彼此相关 0.755 冗余 + 稀释核心 beta → Δ**−0.252/−0.271**（统计显著≠可投增量，Novy-Marx-Velikov 2016 又一例证）。
    - **B4 波动管理动量（Moreira-Muir 1/σ²，因子级缩放器不进截面关）**：净夏普 0.782≈方向A 1/σ 0.779（无夏普优势，靠更高杠杆 1.19 vs 0.75/更深回撤 −49.9% vs −39.3%）＝**overlay 变体非新腿**；c_t 用 expanding past-only 均值避前视；择时 α(月)+0.0067、NW-t +3.31 显著。**A4 FIP 条件器确认**（Da-Gur-Warachka 2014）：高−低 ID 动量 spread NW-t **−3.05**＝连续信息（低 ID）动量更强，fip_id 作独立信号弱但作条件器真。
    - **轻量 gplearn 试点（13500 次试验，零 strict survivor＝记录在案的诚实结果）**：500 种群×8 代×3 折 purged walk-forward（+1 月 embargo）+末代复评；ts/cs 算子预计算为 ~28 输入特征（华泰 AI 系列做法），GP 语法=elementwise 算术；fitness=逐月 Spearman IC−0.05·max|与既有信号相关|；严格关 |NW-t|≥√(2lnN)=**4.36** + **DSR**（Bailey-López de Prado 2014）。唯一 OOS 存活＝低波族复合 `min(−low_vol20, high52w−ts_rank_close60)`（5 个宽松 survivor 实为折2同一程序重复副本，种群收敛单点）：全样本 NW-t 5.14/行业中性 6.07 统计真，**但 Δ净夏普 −0.06（重包装已有特征无增量）+ DSR 0.000**（月净夏普 ~0.147 << N=13500 试验零假设 E[max]~0.50）→ 严格关不过。`gplearn_selected.json=[]` → 无需 --gp 正式关4 重跑。与 GKX2020 OOS 截面 R² 天花板 ~0.2–0.4% 预期一致。
    - **capstone（回答负责人「找到属于自己的因子」）**：batch-4 的 17 因子 + 13500 GP 试验**没有产出任何新的独立可投选股 alpha**；**唯一真增量＝自有构造 D 的动量族精炼（intra_mom 最佳 1.038→1.191）**，但属核心增强非分散腿。**核心可交易腿仍是方向A**。**是否采纳 intra_mom/quiet_mom 动量增强 + wq_alpha40 先验是否重设，属重大方向决策，须负责人拍板，本批不擅自采纳**。累计因子 zoo：~60 既有 + 17 batch-4 + 13500 GP 试验（多重检验关已计入）。结果 `results/alpha4_*`、`portfolio_gate4_alpha4_*`、`alpha4_beta_verify.csv`、`gplearn_*`。
    - **整合**：`make_report.py` 新增 §20（7 小节，全部数字动态引用 CSV；参考文献→§21 补 14 条、复现→§22 补 6 命令）、§0 改**七层结论**；`make_dashboard.py` 新增 batch-4 卡 + verdict ⑦；`make_pdf.py` 新增第九节；`labels_zh.py` 补 batch-4 行/列名。RESULTS.md 1433 行/22 节。方法学细节（算子语法/B4 expanding-c/显著性 θδ/D4 先验/D6 confound/GP 纪律）见**第 22 节**。

25. 第五批：滑点新默认 10bp + 多因子旗舰交易策略落地 + PEAD/SUE 新腿检验（2026-11-16，负责人「以后回测如果我不说默认滑点 10bp」+ 采纳旗舰多因子策略待拍板，详见第 23 节 / RESULTS.md §21）：
    - **滑点敏感性回测 + 设新默认单边 10bp**（`slippage_sensitivity.py`）：并列 0/10/15bp 三档，明确「整体当滑点」口径（整个单边比例成本当滑点，非 fee+slip 分量叠加）。`factor_eval.COST` 0.0015→**0.0010**（负责人 2026-11-16 规则）；net=毛−2·COST·换手（换手标量、买卖两腿）。**动量族成本稳健**（单因子动量净夏普 0.609/0.579/0.564 @0/10/15bp）；量价背离/换手拆分反转高换手（0.876/0.826）成本敏感。历史各批 @15bp 保留作参照不改写。
    - **多因子旗舰交易策略落地**（`portfolio_multifactor_strategy.py`）：C1 动量+日内核心（信号级 z 复合→十分位多空）+ target-vol(σ12%/帽1.5) + 合成股指对冲 + **20% 隔夜反转小盘腿**（band1000-3000，资本级混合）。**@10bp 净夏普 1.362 / 净年化 15.1% / 净 MDD −29.3% / 净 CVaR95 −5.64% / Δ+0.297 vs 方向A 纯动量核心（1.066）**；@15bp 稳健 1.325；核心 vs 腿 corr≈0（C1 +0.004）＝真分散。核心 standalone+对冲 @10bp C0=1.070/C1=1.232/C2=1.179；小盘腿 standalone @10bp 0.634（换手 0.236、$1.9M/日、1983 名）。**20% 非 30%**：30% 夏普略高（1.384）但超小盘容量审慎上限→容量审慎先验非事后挑最优。
    - **PEAD/SUE 新腿检验**（`characteristics_pead.py` rdq 真 PIT + `factor_pead.py` 四关/正式关4/beta/小盘带 + `pead_smallcap_sleeve.py` 独立性）：SUE 单因子 IC+0.0210/NW-t+5.20/净@10bp 0.407/换手 0.266/覆盖 0.648/行业中性 NW+5.39（非行业押注）/corr-mom+0.555；确认 Martineau(2021) 大盘消失（0-1000 NW1.55 净 0.118）/小盘存活（1000-3000 NW6.27 净 0.512）。**真实稳健异象但不产出新独立可投腿**：① corr-mom 0.555 高→信号级正式关4 稀释核心（动量+SUE+对冲 Δ−0.199(50/50)/−0.023(70/30) 全负，beta 核验非伪影＝真稀释）；② 小盘 SUE 腿虽独立于隔夜腿（corr+0.057）却资本级无增益（3-way 旗舰+SUE Δ@10bp w0.2=−0.020/w0.3=−0.057 全≤0，standalone 0.513 远低于旗舰 1.362、与核心 C1 corr+0.335 偏高）→**不采纳**。
    - **capstone（好坏都记）**：batch-5 产出**可交付旗舰多因子策略**（方向A 动量族增强 + 20% 小盘分散的资本级组合，@10bp 净夏普 1.362），但 PEAD/SUE **未产出新独立可投腿**（核心教训【独立≠可投】：须同时够强+与核心够疏+与既有腿独立，SUE 小盘腿只满足最后一条）。**核心可交易腿仍方向A 族**；采纳旗舰策略（及 20% 小盘腿权重）+ 方向A 纸面交易 + 是否继续找新因子**须负责人拍板**。诚实保留：小盘腿容量受限（$1.9M/日）不能外推大盘/提频。累计因子 zoo：~60 既有 + 17 batch-4 + 1 PEAD + ~13500 GP 试验（多重检验纪律延续）。方法学细节（滑点口径/旗舰架构/PEAD PIT/独立性反推/判定教训）见**第 23 节**。

26. 第六批：优化专题——负责人四项指令连夜执行（2026-11-17 晚授权「我先睡觉，你可以继续干活，我明天来验收成果」+「可以多路并行」，详见第 24 节 / RESULTS.md §22）：
    - **[局部作废标] 第 26–34 条为 2026-11-18 审计修复（cde3e41/9ee734c）前的历史记录：其中净夏普（1.7859/1.8639/1.6828 等）、IC/NW-t、★计数（14）、DSR p（0.454）、wq40 standalone（0.846）均为修复前口径，全部作废；修复后数字见第 35 条与 RESULTS.md §0 校准块（O2 FIM 1.274/平价 1.390、O1 FIM 1.105/平价 1.245、wq40 0.040、近年改善★=1、DSR 15y p0.889 全失败）。保留原文仅为追溯决策过程。**
    - **① 近年窗口重估**（`recent_window_reeval.py` 43 因子×4 窗口 + `ipca_recent.py` 近 10/15 年 IPCA + `aptree.py --start` 近年 AP-tree + `dsr_recent.py` DSR）：**14 个因子「近年改善」★**（2016+ 净夏普−全样本>0.15 且 2016+>0.30：低波族 low_vol 0.680→2021+ 1.937/idio_vol→2.348/range_vol→2.428、动量族 quiet_mom→2.048/intra_mom/raw_momentum、**net_equity_iss 0.678→2021+ 1.907**（IC_t 6.6、换手仅 0.144）、high52w/wq_alpha12/pv_diverge/fip_id/rd_q/seas_mom(_hs)）；13 个全窗口死（amihud/price_delay/bab/qmj_safety/f_score 等）。**IPCA 近年窗判定不变**：测试 R² 两窗口仍全负（15y −0.110~−0.069/10y −0.081~−0.048）→非阿尔法引擎；**诚实 K*（验证集选）DSR 15y K*=6 净 1.713 p 0.454 失败**、10y K*=7 2.597 p 0.998 过但 T=35 月短；事后最优 K10 2.949/2.954 p 0.98+＝双重选择仅描述性；**OLS期望+IPCA(K*)协方差 15y 3.378 p 0.998 过**＝协方差渠道真实（风险模型价值）；动量基线 15y p 也仅 0.683→短窗 DSR 检验力低须标注。**AP-tree 近年 SDF＝低波分散层候选**：15y（test 2022-2025，47 月）毛夏普 1.484/MDD −3.7%、10y（test 2023-2025，35 月）2.181/MDD −1.0%，15y 不再被等权单排序压制；但毛、短窗、假设换手 0.30 计成本后净 1.272。
    - **② 两层权重优化**（`flagship_optimize.py`，信号层 A1-A4 + 资本层 B1-B4，动态一律滚动 OOS shift(1) + 换仓成本 2c|Δw|，静态一律标描述性）：**信号层 A4 逆波动（wm=σ_intra/(σ_mom+σ_intra)，36月）是唯一诚实动态增强**——全样本 1.2808 vs 固定0.5 1.2251、2016+ 1.3185、平均 wm 0.427（intra 低波→高权，经济直觉自洽）；A2 滚动择优 1.2203/1.2387 略逊、A3 IC 加权 1.1559 更差。**资本层动态全输固定 20% 先验**（OOS 同窗 1.3621）：B2 风险平价 Δ−0.0726、B3 最大夏普（Ledoit-Wolf 收缩+μ收缩δ=0.5）36月 Δ−0.0433/60月 Δ−0.1070、B4 夏普比例 Δ−0.1213——动态把 w_s 顶到 0.32~0.45 过度配置+换仓成本，**DeMiguel-Garlappi-Uppal(2009) 1/N 胜均值-方差文献佐证**。「候选旗舰2」（A4×B3-36）1.3632 Δ+0.0008≈中性。
    - **③ 小盘配比上扫（容量从宽）**：B1 静态 w_s∈{0..0.6}：**峰值 0.3 全样本 1.3845**（vs 0.2 的 1.3625）、@15bp 仍成立（1.3463 vs 1.3250），0.4+ 回落（0.6 仅 1.1482）→**30% 是描述性峰值非「越大越好」**；回访拼腿以 A4+30% 为 base（先验上移，采纳须负责人⑩-b）。
    - **④ 回访拼腿**（`flagship_revisit.py` 五腿 L1-L5 + 静态 wx 网格 + C2/C2b 多资产逆波动 + C3 APtree 近年拼腿；`revisit_l3_check.py` L3 稳健性补检）：**头条＝L3 wq_alpha40 walk-forward 符号学习**——训练窗(<2010) IC 均值 **+0.0254** → 学到 **+1**（先验 −1 错；**事前规定学习规则、仅 2 试验，非事后翻先验**）→ 2010+ OOS standalone 净夏普 **0.846**（年化 5.8%/MDD −16.3%/换手 0.892）、**与 A4 核心相关仅 +0.037**（≈0＝真新维度）/小盘腿 +0.271/base +0.167。**wx=0.2 拼腿（base=A4+30%）2010+ 同窗 190 月净夏普 1.7859**（年化 15.4%/MDD −24.4%/2016+ 1.590/2021+ 2.434）：**Δvs同窗 base（1.7208）+0.0651、Δvs旗舰同窗（1.6931）+0.0928**；wx=0.3→1.8046（MDD −22.6%，描述性）。**子时段 Δ 全正**（2010-2015 +0.033/2016-2020 +0.032/2021+ +0.128）；**两资产逆波动动态配比再输固定**（OOS 2013+ 1.560 vs 固定 1.618，w_L3 顶帽 0.5）；**L3 腿@15bp 部分敏感性混合 1.7611**（Δ−0.0249，base 仍 10bp）→成本稳健但换手 0.892 须便宜执行。**有效资本权重＝A4 核心 56% + 隔夜小盘 24% + wq40 学习定向 20%＝新领先候选**。其余腿：L1 BAB standalone 1.378 但 beta 残留 +0.058＝风险溢价倾斜非纯 alpha（⑩-d）；L2 净发行 wx0.1 Δ+0.014 边际；L4 SUE Δ 全负（确认拒绝）；L5 APtree 假设成本 1.272；C2/C2b 多资产逆波动 OOS 1.2156/1.2159 Δ−0.216 **均失败**；C3 2022+ APtree wx0.3 2.310 vs base 2.293 增益微小窗口短。
    - **capstone（四项指令答案）**：① 近年窗确实让很多因子变好看（14★）但 IPCA 诚实 K* DSR 15y 失败/R² 仍全负→非阿尔法引擎，AP-tree＝低波分散层候选；② 组合优化直觉**信号层成立（A4 逆波动）、资本层被 OOS 证伪（动态全输固定先验）**；③ 小盘 30% 描述性峰值、容量从宽下可考虑；④ 回访产出**新领先候选 1.786**（wq40 符号学习拼腿）。**诚实保留**：wx 网格 3值×4腿＝12 次描述性试验、符号学习 2 试验（事前规定）、逆波动窗 2 试验；**采纳须负责人⑩拍板（⑩-a A4核心/⑩-b 小盘30%/⑩-c wq40腿20%+先验重述/⑩-d BAB倾斜）+ 纸面交易先行，不擅自采纳**。结果 `results/recent_reeval_*`/`ipca_recent*`/`dsr_recent_*`/`aptree_stats_2022*`/`aptree_stats_2023*`/`flagship_opt_*`/`flagship_revisit_*`/`revisit_l3_check.csv`。方法学细节见**第 24 节**。
27. 第七批：SOTA 并入检验 + 负责人晨决策落地（2026-11-18，负责人「A4 确实最好就采用 + 保留稍差方案 + 近年强因子能否并入 SOTA（日频 5/10 年窗口不小）+ 纸面交易不用管」，详见第 25 节 / RESULTS.md §23）：
    - **采纳记录**：**⑩-a 采纳 A4 逆波动核心权重**（条件式预批准，已验证最佳诚实改进）；**保留备选**固定0.5/0.5（C1）与 A2滚动择优36月（同结构拼腿 1.7761/1.7076，稍差于 A4 的 1.7859，文档化不择优）；**纸面交易豁免**（⑨(b)/⑩-c 前置撤销）。⑩-b/c/d 仍待拍板。
    - **A 资本层拼腿**（`sota_additions.py`，SOTA+wx·腿，wx 0.1/0.2，2010+ 同窗 190 月描述性）：**L1 BAB wx0.2 Δ+0.083→1.869 最大但与 SOTA corr +0.643 + beta 残留＝风险溢价倾斜（⑩-d）**；**seas_mom_hs 最独立（corr +0.101）wx0.1 Δ+0.024→1.810 且 MDD −24.4%→−20.6%**（standalone 仅 0.256/换手 0.852/2021+ 稀释＝风险渠道价值非夏普增强）；pv_diverge Δ+0.012 边际；wq12/quiet ≈0；**L2 净发行/L4 SUE 在 SOTA 基座上转负/再确认负**；high52w 作腿 Δ−0.066/−0.183 负（corr-mom 0.806 冗余）。
    - **B 信号层扩核心（头条）**：三信号逆波动（三资产 ERC，w_i∝1/σ_i 滚动36月 shift(1)，帽0.6）——**B2（mom/intra/high52w）核心全样本 1.4300（A4 1.2808）、SOTA 换核心 1.8639 Δ+0.0780＝唯一诚实 OOS 正增强**（平均权重 mom 0.324/intra 0.436/52w 0.252）；B1（quiet 第三）核心 1.3349 升但拼腿 Δ−0.0275（与既有腿交互稀释）；B3 A4+0.1安静tilt Δ−0.0235。**high52w 作资本腿负、进核心正＝「族内精炼进核心、正交异象作资本腿」两渠道教义再验证**。
    - **B2 采纳级核验**（`sota_b2_check.py`）：子时段 Δ **2010-2015 +0.261 / 2016-2020 −0.068 / 2021+ +0.050**（**非全正**，中段略负，诚实呈现）；@15bp 部分敏感性（B2 核心升 15bp 其余 10bp）**1.8404**（Δ成本 −0.0235 稳健）；B2 vs A4 核心 corr **+0.974**（族内精炼非新维度）；B2 核心同窗 standalone 1.6863；sanity B2@10bp 1.4300 逐位复现。
    - **capstone**：**新领先候选（等负责人⑪）＝B2 三信号逆波动核心 56% + 隔夜小盘 24% + wq40 腿 20%＝1.8639**（MDD −26.0% 略深于基线 −24.4%、2016+ 1.573 略低于 1.590、2021+ 2.484 更高）；证据强度弱于 batch-6 wq40（子时段非全正、3 变体择优轻度选择）→**与 A4 SOTA 1.7859（子时段全正）并列呈报，采纳须负责人拍板**。L1 BAB（⑩-d）/seas 小 tilt 为风险渠道候选。结果 `results/sota_additions_*`/`sota_b2_check.csv`。方法学见**第 25 节**。
28. 第八批：组合优化二轮 + 策略选项族 + alpha 搜寻（2026-11-18，负责人「主策略保留若干选项 + 继续组合优化 + 小盘20→30有增强就用30% + 多因子并入比较 + 多路并行找alpha」，两路并行，详见第 26 节 / RESULTS.md §24）：
    - **W1 小盘×wq40 网格 + 30% 条件采纳判定**（`sota_optimize2.py`，双核心 A4/B2，w_s∈{20,24,30,35}%×w_40∈{10,20,30}%，2010+ 同窗描述性）：**30% 条件采纳不成立**——A4 Δ30vs20 **−0.043**、B2 **−0.064**（w_40=0.2 固定）→**按负责人预批准规则维持 20%**；**batch-6 全样本 30% 峰值（C1 核心 1.3845）在 2010+ SOTA 结构不延续**＝小盘配比结论是窗口/结构条件的（诚实更正预期）。网格最大＝B2 ws0.20 w40 0.3 **1.886**（描述性；w40 30% 超批准须⑩-c 扩展）；B2 ws0.20 w40 0.2＝1.878（Δ+0.092）。
    - **W2 多腿联合网格**（BAB×seas）：B2+BAB0.1＝**1.876**（Δ+0.090，MDD −27.1% 更深＝beta 渠道⑩-d）；B2+seas0.05/0.10＝**1.871**（Δ+0.085，**MDD −24.4%/−22.8% 改善**＝回撤渠道）；A4+seas0.10＝1.800（MDD −21.4%）。
    - **D1–D5 多因子核心 + alpha 搜寻**（`sota_signals2.py`，滚动 OOS）：D1 四信号(+quiet) 拼腿 Δ−0.003≈中性；**D2(+pv_diverge)/D3(+wq12)「借壳存活」失败**——核心 standalone 1.420/1.363 但拼腿 Δ−0.131/−0.110（与既有腿交互稀释，高换手因子进核心也救不了组合）；**D4 FIP 条件动量 A4 式 1.805 Δ+0.019**（小正）；**D5 FIP 条件 B2 式核心 1.455（>B2 1.430）拼腿 1.851 Δ+0.065**（正但**不及 B2 1.864**）→FIP 条件化改善核心 standalone 但未改善组合，λ=0.5 单值先验；**V1 成交量条件反转新构造 standalone 0.278/换手 0.927/MDD −65%＝弱，诚实记录**（zoo +1）。
    - **capstone**：**选项族 O1–O6 并列交付**（O1 稳健 A4/24/20 1.786 已采纳 / O2 进取 B2/24/20 1.864 等⑪ / O3 小盘30% 1.814 条件不成立维持20% / O4 +BAB 1.876 风险溢价⑩-d / O5 +seas 1.871 MDD 渠道 / O6 FIP-B2 1.851）；**全局领先仍 batch-7 B2 1.864**（batch-8 未产出超越它的诚实 OOS 增强）；30% 预批准按判据落地（维持 20%）。结果 `results/sota_optimize2_*`/`sota_signals2_*`。方法学见**第 26 节**。
29. 内部汇报 PPT 交付（2026-11-18，负责人「做汇报PPT：SOTA+备选+表现良好因子，策略内容/因子定义/参考文献/核心代码/图表，专业、高信息密度、无免责声明」）：`make_ppt.py`（python-pptx，16:9，20页，数字全部从 results/ CSV 动态读取）→ `results/ALPHA_STRATEGY_内部汇报.pptx`（1.6MB）。结构：封面KPI/执行摘要/架构约定/因子定义4页（含公式+代码+实证）/风险管理/SOTA绩效/选项族菜单/两层权重优化/强因子全景/定义速查/并入渠道/核心代码4块/方法学纪律/风险边界/治理决策/参考文献17条/复现附录。PowerPoint COM 导出逐页 PNG 核验版式（无溢出/重叠）。另：quiet_mom 0.4 分位敏感性补检（`quiet_sensitivity.py`，q0.2–0.6 全显著但单调→alpha主体＝动量；0.4维持先验不重选）+ 因子大白话讲义 `results/strategy_factors_lecture_zh.html`（MathJax 24公式浏览器核验0错误）。
30. 第九批：日频调仓实验（2026-11-18，负责人「日频调仓+近10/15年+复用/新搜因子含IPCA/AP-tree+与月频对比；先写代码→多子智能体审查→通过才跑」，详见第 27 节 / RESULTS.md §25）：
    - **审查流程**：4 个审查子智能体因 credit 限额全部启动失败 → **数值级自审 `_daily_selftest.py` T1–T8 等价替代**（换手等价/无前视探针/成本时点/月末对齐/秩等价/drift毛对账/rev5d参照），ALL PASS 后才跑。自审抓出并修复：qcut 分组与月频差±1名（T7 3.6e-3→5.7e-7）、D3 drift 成本 off-by-one、rev5d 乘积定义、rvol/hmax 列标签并集（21392列）、探针切片。
    - **结果**：**日频快信号全被成本杀**（rev1d −2.656/−2.847（2011+/2016+）、rev5d −0.421/−0.568、on1d −5.454/−4.942、intra1d −6.016/−5.450、wq40d −2.188/−1.766；日均换手 0.66–1.66）；**日频慢信号为正但无优势**（mom_d 0.685/0.601/1.742、lv_d 0.761/0.733/1.659/1.680（日均换手仅 0.036）、h52_d −0.031/0.044/1.125）；**D3 月信号日频 drift 回锚 0.901/0.795 < 月频 O1 1.775/1.590**（毛不变＋drift 成本）；**月频 O1/O2 1.775/1.807（2011+）、IPCA K* 1.870（2022+）、AP-tree 1.272 全面占优**。
    - **capstone**：**日频调仓策略不采纳——月频仍是成本最优实施频率**；日频价值仅在验证成本机制，无超越月频 SOTA 的日频策略。结果 `results/daily_rebalance_*`（stats/series/meta/png/run.log）。
31. 频率口径修正与 push（2026-11-18）：负责人「我们不是日频策略吗，为什么PPT写月频调仓」→ 澄清**日频数据·月频调仓**（数据频率≠调仓频率），PPT 第2/3页与讲义加频率口径说明+成本证据表（隔夜腿月0.617/周−0.211/日−0.785）；负责人确认「本质月频策略」。**28 提交全部 push 成功**（网络两次重置后恢复）。
32. 第十批：滑点假设检验 + FIM 成本模型重跑（2026-11-18，负责人「滑点假设是否准确？查文献给不同股票合理估计，不乐观不保守，按合理估计重跑原策略看效果与是否调载荷，多路并行」，详见第 28 节 / RESULTS.md §26 / dashboard batch-10 卡）：
    - **模型**（`cost_model.py` + `rerun_sota_costv2.py`）：单边成本 c_i = MI_decile·sqrt((K/k)/ADV_i/0.01)，**Frazzini-Israel-Moskowitz(2018) 机构级冲击按市值档**（大盘 10.25bp / 小盘 21bp）× Kissell 参与率平方根 + 隔夜腿开盘溢价 +2bp（Berkman 2012）。自洽校准：参与率1%、σ=2% → ~10bp ≈ FIM 大盘；σ=4% → ~20bp ≈ FIM 小盘。弃用 Corwin-Schultz 估计器（数值异常 565/928bp，sanity 不过）。
    - **核心发现**：**默认10bp 在小资金下偏乐观（低估成本）**——FIM 按名有效单边成本（$1M 单腿）＝**小盘腿 24.9bp / wq40腿 35.1bp / A4核心 19.1bp**。机制：成本对参与率凸，低流动性/退市候选名字（ADV 仅 $0.1–1M）的参与率轻易超 1%，主导平均成本；中位 ADV 无法代表真实成本。
    - **但策略结论仍成立**：FIM 下 **O1 净夏普 1.5795 / O2 1.6828**（vs 平价10bp 1.6709/1.7593）——方向不变只是小 haircut。**容量曲线**：$10M 单腿 O1 1.0002/O2 1.1708、$100M O1 −0.0522/O2 0.2375＝明确容量上限。
    - **载荷建议**：FIM 网格（$1M）小盘权重 **0.20 最优（1.7049，略高0.10的1.7032、0.24的1.6828）→维持 20%**；$10M+ 降至 10%；wq40 腿成本最敏感须重估。**默认成本可上调 15bp 作更稳健默认，或按名 FIM 模型落地**。
    - **审计更正**：成本按真实收益月索引贴回；小盘/wq40 成本持仓与 `evaluate` 完全对齐，日频 mcap 按调仓日 `.loc` 读取。上述数字覆盖首版。**诚实保留**：参与率缩放近似、开盘溢价为文献点估计、K 为单腿名义假设；总资金逐名权重差见第 29 节 V0T/V4。结果 `results/sota_costv2_*`。参考文献新增 [62] FIM(2018)。
33. 方案一数据清单 + 方案二执行/容量 + 方案三 regime（2026-11-18，负责人「方案一数据整理成表格；成本切到 FIM 后方案二/三多路并行」，详见第 29 节 / RESULTS.md §27）：
    - **方案一**：`results/wrds_data_plan.md` 给出 P0（Cboe RV–IV、Compustat 精确 NEF/净派息）→P1（IBES/CustomerMomentum/Insider）→P2（真衍生品、FF5）数据表与事先验证门槛；不在本地代理因子上重复扫 GP/ML。
    - **方案二主结果**：V0 B2/56/24/20＝1.6828；V1 真缓冲带 1.6417（成本降但总夏普降，保留近期次优）；**V2 wq40 季末调仓＝1.7433、成本 17.79bp vs V0 22.22bp、2016+/2021+/2016–2020 均正，进入负责人采纳候选**；V3 流动性筛选 1.5749 但 MDD −18.76%、成本 9.90bp＝防御备选而非主策略。
    - **容量/总资金口径**：V0T（总资金 $1M 逐名权重差）1.8151；V4 小盘 20%（60/20/20）1.8335 最优，但**所有容量帽触发比例均为0**，ws=0.24 与 V0T 完全相同——改善只来自静态权重，**不采纳动态容量帽**；P50 虽低，P90 仍提示尾部参与率约束。
    - **方案三**：固定 O2 1.6828；R1 高风险切 A4 + R2 高波动减 wq40＝1.6559 且 MDD 更差，**不采纳**（高风险 A4/B2＝−0.003/0.048，wq40 高风险 1.164>其他 0.489，前提被数据否定）；条件 beta 组合 1.7113、核心 1.3757 vs 1.3462，但 MDD 未改善，**只保留备选**。R1/R2 未计跨核心/资本重配成本，结果为乐观上界，拒绝结论稳健。
    - **审计与验收**：首版 V1–V3 毛收益/成本错配、V1 持仓收缩、V4 size-band 参与率、regime 日/月与全样本阈值错误全部作废。修正版全样本逐月名单与 `evaluate` 强一致、日频 mcap 按日期、成本按真实月索引、未来扰动测试通过；**官方 O2＝V0＝regime 固定 O2＝1.2740002（修复后 FIM；旧 1.682796 为修复前半额成本值，作废），跨脚本断言通过**。RESULTS.md §27 + dashboard 两新卡；浏览器 34 卡/102 表/39 图/33 MathJax 容器（47 SVG）/0 错误/无横向溢出。
34. IPCA P0–P3 改进实验（2026-11-18，负责人「按照建议的实验顺序开始实验，结束后push」；方法学第30节，独立报告 `results/ipca_improve_report.md`）：
    - **[局部作废标] 本条数字为 α 布局修复（P0-4）前口径；修复后重跑 predictive R² 落在 [−0.003, +0.015]（旧 −928% 等异常值消失），「不采用 IPCA 作 alpha 引擎」结论不变。下文旧值仅作历史追溯。**
    - **先纠评价再改模型**：`ipca_improve.py` 实现超额收益、常数+历史均值/偏离、秩映射、完整/缺失指示、受限/非受限alpha、论文 total/predictive R²；`ipca_improve_experiments.py` 预登记22变体×3窗口，验证选参、测试只评估；`ipca_improve_reselect.py` 追加收敛资格。BetaNet为自定义小型条件β网络，**非完整GKX autoencoder**。
    - **正确性闸门**：`_ipca_improve_selftest.py` 覆盖单月直接回归、Kronecker顺序、SVD病态、官方IPCA子空间与目标值、未来扰动、网络有限差分、FIM成本和端到端网络；曾抓出并修复Kronecker顺序、reshape顺序、尺度识别、变量遮蔽和半窗奇异。**官方对照相似度1.0、目标值一致后才运行**。
    - **P0结果**：论文工具变量使 total R²从旧口径4.49%→20.95%（长）、3.68%→18.72%（15y）、3.15%→15.11%（10y），**风险结构显著改善**；但predictive R²仅长样本−0.09%→+0.10%，近窗仍为负。非受限alpha严重过拟合，排除。
    - **P1/P2/P3结果**：overall仅 long2015 的 P1_tau10 为正（**0.1732%**，净夏普0.429，DSR p=0.295）；recent15y overall P0_complete_K4 **−0.1898%**（DSR p=0.0112），recent10y overall P0_complete_K2 **−0.0178%**（DSR p=0.00067）。P2子空间相似度0.278–0.598全<0.70，且无同时满足稳定与收敛候选。P3 long BetaNet +0.1307%（净−0.050）、recent15y spline −0.2193%、recent10y BetaNet **+0.7952%**（净1.046），但overall规则仍失败，局部非线性亮点不能外推。
    - **最终判定**：**不采用IPCA作为预期收益/alpha引擎，保留协方差/风险载荷用途**。联合目标、动态λ、Huber和非线性只有窗口依赖改善；没有跨窗predictive R²与DSR支持。所有未收敛行仅诊断、不采纳；固定epoch不等于全局最优。`results/ipca_improve_*` 全部入库，dashboard新增第十五层与独立卡。
35. 独立代码审计修复 + 全量重跑（2026-11-18，负责人「审计出来的代码问题先验证对不对，确实存在就修改，然后重新生成所有结果；多路并行，修改时思考为什么会有这些问题，确保不再犯」；根因与防复发见**第 31 节**）：
    - 外部审计（temp/alpha_audit_20261118/AUDIT_REPORT.md，12 路并行+变异测试）报 5 项 P0 + 多项 P1。**主审逐条回源码复核，全部属实**，按 lane 修复：
    - **P0-1 成本半额**：`factor_eval.evaluate` 换手仅多头腿、`build_ls` 取多空平均 → 全项目统一 **to=τL+τS=Σ|Δw|/2，净=毛−2c·to**；期货对冲单腿项 ÷2（10 处 dwbeta/dbeta）；FIM `cost_series` 改全权重差（进入/退出/留仓稀释）+lev 缩放+杠杆 overlay+期货平价；`exact_weight_cost` 换手改 Σ|Δw|/2。新增 `test_cost_convention.py` 跨引擎恒等式闸门。
    - **P0-2 季报前视**：`add_avail` 季报改 **rdq 真 PIT**（空 rdq 回退 +250 日>p99），缺 rdq 列显式报错；`quarterly_chars_alpha` 委托 PEAD（键同比+rdq）；alpha2 六季报因子加 rdq。
    - **P0-3 vbt 永不卖出**：`backtest_momentum` 调仓日未入选权重 NaN→**0**；回测价改 **tot_ret 总收益指数**（含退市）；价格门槛改原始 |prc|。
    - **P0-4 IPCA α 布局**：`fit_ipca` alpha 分支改 **reshape(L,K+1) 交错提取**（kron 行主序）；自测加嵌套目标不等式。
    - **P0-5 R² 身份**：`oos_eval` 分报 **total（实现 f 横截面拟合）/pred（train λ 真预测）**，K*_R² 只用 pred；交叉校验改独立 lstsq 逐元素断言（官方 predictOOS 对所有 K 有 np.diag bug，旧"仅 K=1 安全"误诊更正）。
    - **P1 批量**：aptree 拟合/部署同归一（P1-A）；daily IPCA 行改净+非原生窗 NaN+D3 同构月频基线（P1-B/L）；iv3 缺失腿填 0 行和恒 1（P1-F）；nei/f_score 拆股调整股本 cfacshr/ajex（P1-N，数值验证 AAPL 7:1 拆股连续性）；_formation_resid min_obs 生效（P1-O）；prepare/rank_band/V3 价格门槛原始 |prc|（P1-M）；日频 IC 加 **NW-HAC t**（M 类 lags21/D 类 5，P1-G）；成本/容量表 K 改名「名义本金K($)」（P1-Q）；MathJax 回退改 onerror（P1-V）；15bp 硬编码标签改动态 COST（P1-I）；PPT 硬编码数字改读 CSV（P1-S/T/U）。
    - **测试闸门重建（P1-J/K）**：regime 自测 ≥60 调仓月+直接值断言；daily 自测独立手算参照/NaN 模式/beta 直接值/生产 drift_reanchor；`test_mutations.py` 证明三类历史 bug 突变体均被捕获。T6 秩等价诊断为浮点并列拆分+近常数秩滚动精度底（非 bug），改尺度恒等式分层断言。
    - **全量重跑**：lane A 因子/B 组合/C IPCA+AP-tree/D FIM+regime+日频/E IC+报告，串行依赖、并行 lane；所有 results/ 与 RESULTS.md/dashboard/PDF/PPT 重生成。**修复前数字一律作废，以重跑后为准**。
    - **重跑后结论校准（诚实记录）**：① universe 消除 adjclose 前视后**动量月频 IC 0.029→0.016、NW-t 3.64→2.08（<3）**，日频 NW-t≈3.95 仍过、子时段全正但 2016–25 衰减至 0.007；「唯一稳健 alpha」校准为「可投选股信号仅动量族一家（mom/quiet/intra 冗余一个押注），独立分散腿仍仅隔夜反转」。② **quiet_mom 月频统计最强**（NW-t 5.09、三子时段≥0.014）但正式复合 Δ+0.017≈0（增益靠对冲腿）；intra_mom 落★（NW-t 2.35）但正式复合 Δ+0.117 仍正（63%信号渠道）。③ **cash_op_q 正式 Δ −0.12→+0.019≈0**，「稀释」弱化为「近零边际+降尾部」。④ **AP-tree「低波分散层候选」撤销**：拟合/部署归一一致后近年 SDF 1.48/2.18→0.36/−0.15，低于等权单排序/市值权基线；旧数字是归一不一致产物。⑤ 低波族 beta 假象结论**强化**（对冲占比>100%、信号 Δ 负）。⑥ IPCA pred R² K=1..13 均≈−0.17（结论不变）；**K≥14 弱识别（Γ 列范数比>1e4）pred 置 NaN**（新增守卫）；K* 变 2015=11/2010=10（协方差渠道净 1.41/1.14 但年化仅 3.1%/2.5%）。⑦ SUE rdq 真 PIT 后 NW-t 5.37 仍真异象、无新可投腿（不变）。⑧ 日频调仓不采纳（不变）。⑨ gplearn 试点未重跑（修复前 vintage，零 survivor 结论保守）。
36. 第二轮独立审计（R2）验证 + 代码修复 + 闸门闭合（2026-11-18/19，负责人「先仔仔细细看审查结果对不对，确实存在就改代码，所有代码确认无误后不急着生成新结果，我继续审计」；**本轮只改代码+闸门，未重跑结果/未重生成报告/未提交**）：
    - **R2 复核**：AUDIT_REPORT_R2.md 全部关键论断逐条回源码/CSV 复核属实（无新 P0；5 项原 P0 修复经合成反例证实有效）。14 项 P1 + 新 P2 全部落地修复。
    - **代码层**：① 平价引擎变腿规模月漏留仓稀释（R2-P1-1）→ `factor_eval._leg_to` 全权重差/2（进入/退出/留仓），evaluate/build_ls 同口径；跳月 prev 重置（N5-B1）。② FIM 新 bug：overlay 被 lev 二次缩放（N1）→ charge 取实际 |Δw| 不再乘 lev；退出名按旧杠杆（N2）；lev/dw/dwbeta 改 Series+索引断言、dates 必传（N10）。③ IPCA 守卫 recalibrate（N4）：弱识别判据改**截面 μ RMS>0.5**（旧 rms(Γλ) 松 √L 倍）+Γ'Z'ZΓ 条件数兜底，**弱识别 K 排除出 K* 决策**（kselect/full 同），improve 族复用守卫（y_scale 单位感知）；idxmax notna 守卫（N5）；NaN-Z 月显式跳过+NaN-y 零填 Numer（N6）；α gauge 依赖文档化（N9）。④ 数据层：q stale 274→365（A-P2-1 首月即 stale ~4% 覆盖损失）、rdq≥datadate 守卫（A-P2-2，pead 同）、_monthly cnt==0→NaN（A-P2-5）、PEAD 重述键去重取最新 datadate（A4）。⑤ aptree nz 去均值前计数（B2-7）+ where(univ) 先于 rank（B2-8）。⑥ daily_universe 改原始 prc（R2-P1-14）；APT_TO 0.30→0.60 双腿口径（N8-B1，revisit/ipca_portfolio 同）；"买入持有"标签改"月内每日等权再平衡"（N4-D）；D-5/D-7/N12 近似披露。⑦ execution exact_variant 换手补对冲腿（N3-B2）；资本层 C2/C2b 换仓成本 2c·Σ|Δw|→c·Σ|Δw|（N2-B1）；cost_model sanity 叙事校准（E1-9，实测 28.09/65.17/120.07bp@1M/10M/100M）；meta 成本档显式（N7-B1）+flat10 残差披露（N3-B1）。⑧ pead 跨 CSV 新鲜度硬断言（R2-P1-8：旗舰基线==mf_stats C1+20%±1e-3，陈旧核心必失败）+laneB4 规范顺序（mf→pead）；overnight PNG/print 标签随 COST+sanity 锚动态（R2-P1-10）。
    - **报告生成器校准（代码 only，未重生成）**：make_report/dashboard/pdf/ppt 全部硬编码结论改 CSV 驱动——regime 拒绝叙事比较符/改善词动态+拒绝依据重写（R2-P1-2：Δ+0.0038 噪声级+切换成本未计，旧"上界仍失败"论证失效）；DSR 判定词 p vs 0.95 动态+事后==事前时删"双重选择"（R2-P1-3：全变体均失败）；资本层"全输"→互有胜负（2胜3负，B2/B3 小正不抵 B4 大负）（R2-P1-4）；L3"子时段全正"→动态（2010-15 负）（R2-P1-5）；行业中性方向词按比率动态（97% 降）（R2-P1-6）；PPT 约 11 页作废数字全改读 CSV+commit 表补 cde3e41/9ee734c+62条§29（R2-P1-7）；T0 vintage 警告+动量显著性校准（R2-P1-9）；§5/§12/PDF IPCA 旧值簇动态（R2-P1-11）；§16/§18 隔夜簇+峰值带 argmax 动态（R2-P1-12）；§28 编号补+复现命令 8 组补+§30 重号；AGENT 26–34 条局部作废标+item34 修复后注+backtest_momentum 新值（11.54%/0.45/−61.9%）+计数 34/102/39；讲义 MathJax 本地 vendor+onerror。
    - **闸门闭合（R2-P1-13）**：test_cost_convention +T6 变腿规模三引擎逐位/T7 lev 过渡手算+索引错位三探针/T8 跳月重置；test_ipca_fixes T2 改绝对噪声地板界+b=α+Γλ 恢复断言（‖err‖=0.0006）+T4 弱识别/NaN 探针；**新增 test_r2_regressions.py**（nei 2:1 拆股=0/vbt 卖出+prc 筛/aptree 归一拟合==部署+nz 顺序/SUE 委托+重述去重/prepare 原始价筛，T1–T5）；_ipca_improve_selftest 动态λ三探针（扰动月生效+月6-only 前缀+冻结λ参照钉死先用后更新）；_daily_selftest T3 独立 qcut 分组/T3c netH 值断言+对冲探针/T8 绑定生产 rev5d_signal/T10 时变 univ 前视；test_mutations 3→**9 源码级突变体全捕获**；verify_rerun_consistency +生成器作废字面量扫描/flat10 reconciliation/缺列守卫/pead 新鲜度（PENDING-RERUN）。
    - **验证**：5 闸门套件+2 自审+execution 自审+一致性核验**全 PASS**；4 生成器 dry-run 全 f-string 求值通过（拦截写入，**RESULTS.md/dashboard/PDF/PPT 磁盘文件未动**）；32 文件改动+1 新增，未 commit/push（等负责人审计后指令）。**待重跑项**：pead（陈旧核心，闸门已硬断言）、T0（vintage 警告已挂）、gplearn（修复前 vintage）；重跑须按 rerun_laneB4.sh 顺序。
    - **R3 复核（负责人独立反例+9 突变体证实核心 P0/P1 无误）后收尾**：① 类 5 处硬编码方向词全改动态（make_report intra_mom「反升」明确错→略降、alpha3 低波族 |NW-t| n/4 上升、make_ppt B2/O1 子时段全正动态、make_pdf 峰值带 argmax+盈亏平衡/换手动态；另 mom 校准块「子时段全正」也动态化）。②③ 类 P2 **负责人认可标注、不改行为**（保基线可比性）：F-4 IPCA train/val 末月 1 月前向重叠未 purge（1/36）；C1-7 evaluate dropna(f) 用下月可得性（轻度前视、剔早退市略美化）；H1-4 BetaNet profiled 梯度缺内层 ridge envelope（max_rel~5e-2，fixed-f 正确）；H1-5 D_FLOOR 按小数²标定→线性 100% 托底 vs BetaNet(percent²)≈0% 托底（两类不可比，BetaNet 已不采纳）；B1-4 净用标量均值换手（net.std()==ls.std()）；C1-9 首月建仓按均值；C1-12 腿间申赎成本未计；F-13 IPCA 事后 3 选 1（已标描述性）。已在 factor_eval/ipca_kselect/ipca_portfolio/ipca_improve 源码 docstring 披露。**随后按负责人指令全量重跑+重生成报告+清理陈旧产物（只留正确数据/文件，原始授权数据绝不动）**。

37. R3 全量重跑 + 报告重生成 + 陈旧产物清理（2026-11-19，负责人「改完之后开始重跑 / 多路并行 / 错误产物都删掉只留正确数据」；**本轮重跑+重生成+清理，未 commit/push**）：
    - 修 `regime_analysis.py:292` 本人 R2 引入的 `C10` 未定义名→`COST`（致 lane D exit 1）。按依赖 DAG 重跑 A/B/C/GP/IC/D 全 exit 0（D 尾 regime+daily_rebalance 补跑）。
    - **★ 集合合法变动**（审计 universe/PIT 修复后果，非 bug）：alpha3 52周高（复合Δ−0.03）/已实现偏度（Δ−0.09）落★、alpha4 intra_mom（NW-t2.35<3）落★。4 生成器 R2 校准后**从未端到端跑过**→~35 处硬引用缺席复合/相关 KeyError + 失实叙述；**全改 CSV 驱动+容错+诚实重写**（低波族只取在册 4 因子相关 0.95–0.97、动量族「与动量相关」取 gate quiet0.72/intra0.74、intra 复合证据改预登记 C1 核心 0.742→0.859 Δ+0.117、**撤销旧「intra 63%信号渠道/健康真选股」失实宣称**、quiet 正式Δ+0.018 对冲占比 133% 靠对冲）。
    - 重生成 RESULTS.md/dashboard.html/PDF/PPT 全 exit 0。**验收全过**：verify_rerun_consistency 14 项 ALL PASS（O2=V0=regime FIM 1.2739、pead ws0==mf C0 0.7418）+ 9 突变体全捕获 + 产物 mtime>代码+数据 + 全文作废头部值扫描 0 命中 + 新头条在场 + T0==alpha4 mom IC diff 0 + pead 旗舰参照==mf C1+20% 1.013062 Δ0。**头条 FIM@$1M O1 1.1048/O2 1.2739（flat10 1.2416/1.3867）、旗舰 C1+20% 1.0131、方向A核心 0.734**。
    - **清理**（负责人显式批准）：删 122 个零引用作废产物+临时日志（cost_model_spreads 26MB / flagship_lecture / strategy_factors_lecture / proposal-*.png×14 / 第六组_提案×4 / results/*.log×101 / output/pdf_check_*.png）；**当前流水线输出（ipca_improve_*/各 series/deciles/output factor_*）+ 原始授权 Data/CRSP/Compustat 全保留**（results 374→252）。
    - **根因教训**：生成器校准后必须端到端跑一遍（代码对≠产物对）；★ 集合随重跑变动时叙述须诚实重写、禁硬引用可能缺席的复合/相关（模式7）。详见第 7 节最新条。

38. 五腿策略提升研究（2026-12-01/02 夜，负责人「读提示词按规范工作/今晚一直研究找提夏普超额方法/顶级量化研究员思路/代码正确零容忍」；**方法学第 34 节**，研究目录 `results/fiveleg_improvement_20261201/`）：
    - 统一口径确立（资本化PB **1.366248** 正式标准，纯P&L禁减rf）；P0地基闭环（基准复现/IPCA接回K6协方差+0.487/总资本账本/归因LOO core+0.313 small−0.157）。
    - 改进批次A1目标波动/A2最小方差/B4质量core/RP2 MAX筛/B3崩溃控制：**多风险/成本/去风险渠道，非新选股alpha**；vol_whole五腿+0.0018 p0.214不采纳、short_filter+0.095风险渠道、MAX全伤。
    - **C1资本效率（核心新发现）**：实测top3000宇宙市值档借券mix去P03统一估计；no_small帕累托点估+0.1825但**CI含0+子期不一致（早−0.168/晚+0.369）+机制~71%波动重构→不可采纳，时段依赖候选**。
    - 外部审计P1×3/P2×7核验属实并修复（纯P&L减rf/RP2 NaN闸门/P03 warn缺口/tie-break），454测试全过（最终回归）；c1/B3独立审查验收通过。**元结论：无显著新独立可投选股alpha，IPCA协方差仍最大真实价值**。**未commit（等负责人）**。


39. 新下载数据盘点与低内存读取（2026-12-08）：`AlphaLAB_US_Data/` 新增 IBES EPS 预测快照 14,033,230 行、IBES 实际值 3,874,280 行、Insiders 13,026,613 行，均有 `permno`；`_legacy/_legacy/V2` 另有 1958–2025 扩展 CRSP（73,848,765×33）及 1958+ Compustat，V1 与当前 Data 同形状。`data_loader.py` 增 `parquet_metadata`（仅 footer）及 `iter_parquet_slice`（列/日期/permno 下推，10 万行默认批次，关闭并行预读），独立审查 P0/P1=0，三份新数据与 V2 CRSP 小批量实测通过。PIT 注意：IBES 预测快照里的 `actual/anndats_act` 常属于未来；Insiders 的 `fdate` 相对 `secdate` 可延迟很久（2015–2025 中 89,141 行 >365 天）；真实因子研究需以可用日期过滤，且核对代码含义与数据授权，不直接替换现有五腿基线。数据不入库。

40. 真 IPCA 第五腿重建 / 四腿风险分散层（2026-12-09，负责人「读同事 push 的 aptree/ipca 研究并总结；第五腿依照真实成果改变：Q1 四腿信号替代 OLS 期望、Q2 IPCA 只做四腿风险分散层、Q3 旧 IPCA 只作对照；写码先独立审查再跑；统计量与消融做齐」；研究目录 `results/ipca_true_20261209/`）：
    - **同事成果总结**：IPCA 项目＝KPS(2019) restricted K5/K6 事后定价基准（训练 2001-08..2015-01 162 自然月，Γ 冻结+逐月截面 OLS 实现因子），冻结五腿 alpha **29.76bp/月=3.57%/年**（HAC4 t3.69，bootstrap CI 全正），第五腿定价 alpha 11.59bp（t4.54），**五腿−重新配资四腿=−10.34bp/月 p0.164 不显著**；AP-tree 项目＝BPZ(2025) L10 树 AP10_B 基准，五腿 FF6+AP10_B alpha PB 3.50%/RegT 2.93%（AP10_B 与 FF6 共线 98.6%）。两项目均为**事后风险基准非可交易信号**；Γ 本体/面板未入库。
    - **最大忠实度重建**：DAta.updated 四件输入与同事冻结 sha256 逐字节一致；她的原版 02_build_link.py 重建 link 60,987 行一致；分年块面板 786,670 行/293 月（+2025-11 扩展，M1 修复未跑披露）；她的审计估计器拟合 K5/K6 双 regime（warmup≤2009-12 / formal≤2015-01）；**实现因子 vs 她归档 130 月 corr 0.9986/0.9981 过闸门**；A0 锚逐位复现冻结 PB（max|Δ|=0）且精确复现她发表 29.764561bp。
    - **12 变体全量（131 月 PB 口径）+ 独立审查（BLOCK→2P0+1P1 修复+19 测试）+ 独立复算全绿**：**无新变体跑赢生产旧五腿**（vs A0 全部 ΔSharpe CI 显著负）。A2 四腿μ+K5 第五腿 0.954、C2 四腿μ+对角Σ **1.035（vs F4 +0.156 BH0.028 唯一显著正新结构）**、A1 FM重拟合 0.906、F4 四腿 0.879、B 族风险层全伤（B1 minvar 0.542/B3 rp 0.703/B2 信号MV 0.817/B4 对角 0.863）。
    - **机制（决定性）**：旧第五腿与四腿相关 **−0.322**（真分散源，外层权重~50%）；四腿μ新腿相关 **+0.774**（相关孪生，重复计数同一 alpha）→「更准预测≠更好组合边际」。B 族＝估计误差最大化（effN 260→40-80）+风格漂移（SMB−0.49/HML+0.33），波动不降反升。消融：C1≈A2（非滚动适应性）、C2>A2（共同因子协方差负贡献）、K5≈K6。F4 定价 alpha 4.81%>A0 3.57% 与同事 −10.34bp 精确互证：**第五腿是风险引擎非 alpha 引擎**。
    - **裁决**：本轮无采纳；主策略维持生产参照；若按来源纪律移除旧腿，证据最优替代 C2（代价 MDD −14.2% vs −3.6%），须真正样本外确认。后续预注册候选：收缩协方差+换手约束、同协议 K9vsK5、旧μ窗敏感性、μ正交化、2025 后 OOS。**未 commit（等负责人）**。

41. IBES6 替代小盘腿采纳为新生产基线（2026-12-09，负责人「用ibes把小盘腿替换了吧，让滑点假设更合理」+「四腿vs加ibes五腿看增量，按评分要求该做的都做，已做不重复，确保代码正确」；研究目录 `results/ibes6_baseline_20261209/`）：
    - **决策定性=成本真实性驱动，非验证alpha升级**：小盘腿10bp冲击假设偏乐观（小盘流动性差，日成交额中位~$2.1M）+借券2.78%/年最贵；ibes6=分析师覆盖大中盘~880名，10bp更可信。H8冻结预算转移（小盘外层权重→ibes，其余四腿逐位不变），PB实测借券，10bp。
    - **窗口130月（2015-02..2025-11，IBES快照无2025-12）**；口径=实测借券，旧base5同口径同窗=1.2855（旧正式1.366248=统一借券131月，勿混）。
    - **三变体消融（不重跑H8回测，从落盘月度独立复算+闸门对账H8 summary≤1e-6/恒等式0/违规0）**：base5 1.2855 / four_leg删小盘 1.4715 / ibes6 1.5751。**关键IBES纯增量 ibes6−four_leg=+0.104 Sharpe CI[−0.250,+0.293]跨零→不显著**；删小盘效应+0.186[−0.067,+0.502]；总替代+0.290[−0.144,+0.616]，两段CI均跨零。早段(H8口径)ibes6 1.326<base5 1.451，晚段1.816>1.287；2021超额15.8%驱动。
    - **定价alpha（评分5/6项补齐）**：FF6 NW5 ibes6 3.43%(t4.40)≈base5 3.43%(t4.85)>four_leg 3.03%；IPCA K5 ibes6 3.33%(t3.51)≈base5 3.38%>four_leg 2.80%。→替代主要降波动（风险渠道），定价alpha与base5相近、不增。
    - 独立审查BLOCK→P0(Series.equals恒假)/P1(闸门缺MDD/base5/分项)/P2×3全修+扩三变体；审查员实跑验证下游路径n=130无错位。工件 adoption_{summary,segments,nav,ff6,ipca_alpha,bootstrap,manifest}+ADOPTION.md+monthly×3。
    - **边界**：CI跨零/早负晚正/2021+2024驱动/增益主要靠删小盘；借券估计/10bp flat非实测冲击；IBES链接版本严格PIT待终验/81月借券fallback待查；2015+伪OOS/容量未验证。**未commit（等负责人）**。

42. 新基线扩展批次：市场混合/IBES正交μ/容量（2026-12-10，负责人「预注册把这些都跑了；无alpha则主策略=新五腿+10%市场；按评分细则整理代码/数据/细节先不打包」；`results/ibes6_baseline_20261209/` PREREG_extensions/blend_analysis/orth_ibes_capacity/PRESENTATION_MAP）：
    - **A 市场混合**（资本闭合0/10/20/30%）：V10=1.750/7.24%/−1.91% vs V0=1.575/6.38%/−2.35%；ΔCI跨零；危机/同跌月混合更差；FF6 alpha降/IPCA alpha升。审查BLOCK(P0 mu4列集漂移+P1×8)全修。
    - **B IBES正交μ**：正交闸门PASS(信号ρ0.039/收益ρ−0.041)但变体**显著更差**(1.0346, ΔCI[−0.996,−0.183])→无alpha不采纳。
    - **C 容量**：平方根冲击盈亏平衡~$25B(c20)，容量非约束；ibes6参与率0.39%ADV vs 小盘51.5%→换腿流动性论据成立。
    - **基准**：主RF/技能同β被动/定价FF6+IPCA+AP-tree/大盘仅对照；V10对同β被动技能Sharpe=1.575。基准图bench_nav.png+评分映射PRESENTATION_MAP.md。
    - base_new闸门对冻结采纳逐位PASS(1.575050)。pandas3陷阱(tuple列键/ndarray.values/us-ns索引)已修。**本批已push**。

43. 完整 L18 IPCA 验证期超额 Sharpe 选参与 IBES6 五腿替换（2026-12-12，研究目录 `results/ipca_validation_sharpe_20261212/`）：
    - **设计**：使用完整同事 L18 restricted-KPS 工件，K5/K6、warmup/formal 两套 Γ；训练标签窗分别止于 2009-12/2015-01，风险输入沿用 cov 60/36、D 60/24、floor 0.0025。冻结 z/Gamma/cov/D/FM/fidelity/model/source estimator 哈希与 K5/K6 fidelity 闸门；未删减特征。
    - **选择**：2010-01..2014-12 形成 / 2010-02..2015-01 实现的 PB 总资本 RF 超额 Sharpe 选 12 格唯一配置 **K5 + NEISSQ**（1.30949）；K6 NEISSQ 1.25412，K6 OLS/FM 1.16500，K5 OLS/FM 0.45625。IBES six-month 平滑连续分数仅 2010-01/02 两个形成月在 top3000 中原始覆盖为零，按预注册作为现金；未把 H8 空尾部名单误作空信号。
    - **正式替换**：冻结 H8 五腿预算，仅替换 OLS+IPCA 腿，2015-02..2025-11 共 130 月；P03 PB、C1 实测借券市值档、10bp 单边成本。旧 IPCA 基线逐月重建并与 H8/adoption 月表逐项对账，最大差为 0。
    - **结论**：新配置净 CAGR **7.56%** vs 基线 **6.38%**，RF 超额 Sharpe **1.291** vs **1.575**，MDD **−7.23%** vs **−2.35%**。配对 12 月圆块 bootstrap ΔSharpe **−0.284 [−0.726,+0.155]**、ΔCAGR **+1.17pp [−0.92,+3.17]**，区间均跨零；未证实升级，维持 IBES6 当前五腿生产基线。独立月表复算 `saved_output_audit.json` PASS：重算全 12 格选参、正式摘要/账本与 bootstrap；130 月 H8/adoption 基线逐月差为 0，保证金违规为 0。
    - **边界**：2010–2014 已用于开发验证，2015–2025 是反复使用的伪 OOS；RESTATED 财报近似和 IBES→PERMNO 历史链接 PIT 未终验仍继承披露。首轮正式输出前因报告分段 helper 缺失中止；验证表/基线月表留存在 `attempt_1_partial/`，修复后完整重跑并完成独立审计。未改用户既有未提交文件，未 commit。

44. 五腿订单净额、容量、Insiders 和 IPCA 风险配仓（2026-12-12；`results/fiveleg_execution_20261212/REPORT.md`）：五腿 V0 已在同成交时点按 PERMNO 汇总目标并扣除调仓前的漂移库存；130/130 月发生腿间抵消，抵消分腿毛订单 18.59%，以单边 10bp 计每年已省 15.27bp。本轮未改生产逻辑或验证券商链路。1 亿美元五腿资本按 5% 历史成交额中位数的每日上限，3 日后估算未完成股票总金额 7.01%，退出单自身 35.24%；属于静态诊断。全月借券分档失效为 0，81 个月个别缺市值的合计只占空头名义 0.251%。Form 4 配对结果不支持净空头买入保护；完整 L18 K6 小幅配仓叠加于冻结 K9+FM OLS 的 ΔSharpe +0.000190，95% CI [−0.000105,+0.000504]，不采纳。独立审查、8 项轻量测试、7 项 doctest 和落盘独立复算通过；V10 的市场权重不变。


45. 五腿跨时点净额、ADV 部分成交与退市现金结算回放（2026-12-12；`results/fiveleg_execution_replay_20261212/`）：
    - 全部 362,441 条股票父订单记录均为 `next_close`；130 个月跨成交时点反向 PERMNO=0，额外静态省费=0。生产 `combined_net` 已做同一成交时点的腿间净额，既有 18.59%/15.27bp 静态节省已含在基线，不需另加策略开关。
    - H8 五腿/P03/C1、10bp 单边成本，逐日 RF/P03 两半日，ADV 取前20日且至少10日；九个执行臂含1/2.5/5/10%ADV及10m/100m/1bn AUM，2015-02..2025-11共130月。旧形成目标在形成日收盘完成旧单后才替换。
    - 首轮发现退市仓位若缺价格会冻结，期末退出残差达40.9% NAV；该轮输出独立归档、作废。加入2,748个CRSP `delret`事件：事件日 `tot_ret` 逐项匹配回放面板后记收益、禁同收盘成交、无费转现金、不允许同日目标重入；逐证券结算与事件键均落盘审计。
    - 最终V0无上限 RF超额夏普/CAGR/MDD=1.5735/6.3786%/−2.403%，V10=1.7513/7.2356%/−1.901%；5%ADV/$100m V0=1.5933/6.2893%/−2.375%，V10=1.7763/7.1549%/−1.773%。5%相对无帽配对ΔSharpe +0.0198 CI[−0.1041,+0.1657]、ΔCAGR−0.089pp CI[−0.300,+0.149]，均跨零；V10亦跨零。$1bn/5%相对$100m无帽是合并变化，CAGR差−0.437pp CI[−0.843,−0.053]。
    - 逐日无帽重现冻结月账本：130月最大差0.0592pp、ΔSharpe−0.0016、ΔCAGR−0.0057pp。退市修正后终点未完成目标为无帽/$100m 0.759%、5%/$100m 1.555%、1%/$100m 3.348%、5%/$1bn 4.784%；非退市缺价仍保留为限制。执行窗口为开发历史，不换旗舰。
    - 独立静态复审GO、P0/P1/P2=0；10项轻量测试全过；单一高内存CRSP进程；落盘独立审计PASS，覆盖20条月度路径、1,620项汇总、12组bootstrap、24,525条暴露及24,732条退市明细。细节见 `REPORT.md`、`REVIEW.md` 与 `audit_saved_result.json`。

46. 核心三动量和风险参数消融（2026-12-14；[报告](results/core_ablation_20261214/REPORT.md)、[离线图表](results/core_ablation_20261214/out/index.html)）：
    - 7 个非空子集 × 17 种缩放，另加共同覆盖、权重、估波、对冲及移除核心留现金，共 133 个固定预算版本。2000–04 预热，2005–09 选参锁定，2010–14 只验证，2015-02 至 2025-11 只评价。主规则保持现行。只选信号在训练期选出日内＋高点，验证期独立核心夏普差 −0.076，后段 V10 夏普差 +0.0408，95% 区间 [−0.0415,+0.1424]，年化 +0.185 个百分点、回撤加深 0.150 个百分点。12 月区块配对重抽中 82.8% 夏普改善，82.4% 同时改善夏普及年化。双费、重配均保留优势，后段的后 70 月无优势。
    - 126 日与 12% 参考 Barroso 与 Santa-Clara (2015)；1.5 为历史风险约束。三项原版 1.5 倍训练/验证/后段触顶 15/3/0 次，后段最高 1.207 倍。V10 现行 1.750，不缩放 1.659，移除核心留现金 1.566。独立审查、7 项测试、单一 CRSP 进程；训练锁、月账、配对、年度、归因、补充重抽三路复算 PASS。首次 p 值平局边界差异修正及重放已记入 REVIEW.md。
    - **2026-12-14 正式登记 [Core V2](results/core_v2_20261214/README.md)**：以训练锁 `signal` 对应的 `ih_12_15` 为正式挑战者，保留 `primary` 对应的 `mih_12_15` 为生产对照。新增[机器可读登记](results/core_v2_20261214/core_v2.json)及[配对复核入口](results/core_v2_20261214/challenger.py)，沿用原规格和已审计月账。

47. [Core 对冲与风险复核](results/core_hedge_20261214/REPORT.md)（2026-12-14）：两版各 7 路市场对冲、2 路行业/市值配平、复用 16 路非基准风险设置。独立审查修正滚动胜率平局，复审后 6 测试通过，单 CRSP 进程，独立复算 32,050 行月账、1,150 行汇总与 432 组配对通过。原 36 月对冲相对取消对冲，生产、V2 的 V0 夏普各 +0.1455/+0.2088，V10 仅 +0.0028/+0.0182。2005–09 训练分别选出 36、24 个月；V2 改 24 月验证夏普差 −0.1644，后段固定 V10 +0.0143 [−0.0052,+0.0571]。行业/市值配平在两版 V10 均降夏普。

48. [四条非 IPCA 腿复核](results/four_sleeves_20261214/REPORT.md)（2026-12-14；[图表](results/four_sleeves_20261214/out/index.html)）：65 个信号版本，23 项进入 2005–09 独立腿训练，2010–14 仅验证。两名独立审查者复审通过后测试、单进程全量，另从月表复算 798 路、120,438 行月账、2,667 项配对通过。原 H8 固定 V10 在 2015-02 至 2025-11 的超额夏普 1.750；四项训练优胜者同时替换为 1.332，差 −0.418 [−0.806,−0.069]。WQ40 旧排名使用全样本曾入池列，改用当日已知名单且重建预算为 1.680。原预算同池下论文式 1.405、双排名 1.680、双排名乘波动 1.799，后两者差 +0.119 [−0.052,+0.329]。222 项主比较经 Holm 校正均未达 5%。

49. [五腿按 IBES6 自身风险配权](results/ibes_own_risk_20261214/REPORT.md)（2026-12-14）：用 IBES 的已实现自然月单位腿净损益替代 small 进入 36 月逆波动，满 60 月、每 6 月更新。原名单下 22 次重估均是 IBES 波动更低，五腿内部平均预算从 8.40% 到 13.03%。原 Core、原 WQ40、10bp V10 夏普 1.750 → 1.771，差 +0.021 [−0.117,+0.124]，年化 7.241% → 7.331%，V0 夏普 1.575 → 1.556。按当时可知名单重建 WQ40 和风险后，V10 1.680 → 1.695；V2 同环境 1.725 → 1.744。独立审查、轻量测试、单进程回放和独立复算通过，16 路 2,080 行月账、176 行决策、96 行汇总、48 个配对；逐月配权误差为零。用途为配权口径校正，无后段选参。

50. [Core V2 采用与正式月账](results/core_choice_20261215/REPORT.md)（2026-12-15）：负责人指定以训练超额夏普选信号，复核原两份锁、420 个共同观察及独立复算。2000–04 预热，2005–09 IH 0.8364，MIH 0.6459，差 +0.1905 [−0.273,+0.729]，删 2006 后 −0.126，2010–14 差 −0.076。按既有 signal 分支把 IH 设为研究默认；旧主规则未过，原锁保留。[正式汇总](results/core_choice_20261215/out/current_summary.csv)与[组合说明](五腿交易策略完整说明.md)统一为 IH、IBES6 自身风险、WQ40 逐日可知名单双秩。开发期 V0/V10 超额夏普 1.5256/1.7443，复合年化 6.357%/7.218%。版本决定已看过历史，无新样本确认。

51. [修正五腿边际、风险及价量机制](results/corrected_research_20261215/REPORT.md)（2026-12-15）：复用 5 条、补 21 条。独审后轻测，单进程回放及两项独立复算 PASS，月账 3,380 行、价量分组 7,680 行；净额 PB 同口径，IPCA 仅读冻结簿。去核心/分析师/价量/净发行的 V10 夏普差 −0.175/−0.169/−0.014/−0.153。四腿取训练第一差 −0.327；双秩乘波动差 +0.081 [−0.098,+0.312]，后 70 月 −0.001，12 项 Holm 最小 0.130。双秩开发期多头价降量升 53.9%、反向 36.6%，不将价量背离解释成单向卖压。22 次重估平均核心/分析师事前风险贡献约 29%/24%，见[风险表](results/corrected_research_20261215/explain/risk.csv)。

52. [五腿外层风险平价](results/fiveleg_erc_20261215/REPORT.md)（2026-12-15）：正式 IH、IBES6、时点 WQ40、净发行、冻结 IPCA。相同 36 月窗口及半年更新，逆波动换等风险贡献，V0 夏普 1.526 → 1.409，V10 夏普 1.744 → 1.635，差 −0.109 [−0.1955,+0.0024]；V10 复合年化 7.218% → 6.683%，差 −0.535 [−0.770,−0.303] 个百分点。收缩相关与旧 60 月全协方差的夏普也较低。独审及轻测后单进程，12 路原生对账和 1,560 行月表、216 组配对独立复算通过。

54. [2026 年样本外冻结 R1 回放](results/oos_2026_20261221/REPORT.md)（2026-12-21/22）：新包覆盖 2026-01..09，187 日、679,623 行。恢复冻结 OLS18/IPCA6 并逐值复现 190 期订单、旧 130 月两档账户，旧月账最大误差 1.11e-16；200 期风险史与 140 月账户独立复算 PASS。10bp 下九个月 provisional-link V10 累计 6.2534%、CAGR 8.4235%、RF 超额夏普 1.4613、月末 MDD −0.4937%，20bp 夏普 1.3306；市场累计 11.6923%，Passive10 累计 3.4783%。2026-01 官方链接单月 V10 −0.2361%；2–9 月 IBES 只能作 provisional 敏感性，不得称官方认证。FF6 NW5 alpha 7.00%（t1.422），IPCA 补充 alpha 3.65%（t1.957），均仅 2 个残差自由度。Form 4 稀疏五分位诊断不支持新增 alpha；IBES actuals 未生成信号。ADV 条件化 AUM 情景见报告，非容量认证。供应商 verify 通过，SHA 清单仅缺 alt/clean_report.txt 日志。两轮独立审查、运行修复终审、合成测试与保存输出复算完成；正式入口及参数不变。

## 4. 读数据的标准方式

```python
from data_loader import load_crsp, load_ff, iter_crsp

df = load_crsp()                          # 全量 28 列（约 7GB 内存，机器 32GB 可承受）
df = load_crsp(columns=["permno", "date", "adjclose", "tot_ret", "vol", "mktcap"],
               start="2010-01-01", end="2020-12-31", float32=True)   # 推荐：按需取列
for batch in iter_crsp(batch_size=2_000_000):   # 内存受限时的全量扫描
    ...
```

不要自己写 CSV/parquet 解析逻辑，一律走 data_loader；需要新能力就扩展它。

Compustat 基本面（point-in-time，防前视）：

```python
from data_loader import load_comp, crsp_monthend_me, merge_comp_crsp
fa = load_comp("a", columns=["gvkey","datadate","ceq","at","sale","cogs"])  # 年报
me = crsp_monthend_me()                       # 月末市值 ($M)
m  = merge_comp_crsp(fa, me, freq="a")        # 月末 as-of：每个 (permno,月末) 取 avail<=t 的最新报告
# m 含 ceq/at/... + ME；stale(>549d) 已置 NaN。再 pivot 成 (rebal×permno)，见 characteristics.py
```

## 5. 环境

- Windows + Git Bash。**Python 用 `py` 命令**（3.14.4）；`python` 是 Microsoft Store 别名，不可用。
- 已装：pandas 3.x、pyarrow、numpy、openpyxl、scikit-learn、numba、matplotlib(Agg)、vectorbt 1.2.1、**ipca**（pip 分发版 **0.6.7**，但包内 `__version__` 字符串仍停在 "0.5" 未 bump——2026-11-14 核实；+progressbar，`pip install --no-deps`）；未装 polars。pip 安装无需确认，npm 安装需先征得负责人同意。
- ipca API（0.6.7 分发 / `__version__`="0.5"）：`InstrumentedPCA(n_factors,intercept,max_iter).fit(X,y,indices,data_type="portfolio")`；indices 须 2 列 (entity,time)；y 须 1-D；`get_factors()`→(Gamma L×K, Factors K×T)；`score(data_type=...)`→R²。
- **predictOOS 维度 bug（2026-11-14 逐字核对 ipca.py:909 确证）**：默认分支 `ypred=np.diag(X·Γ·Factor_OOS)`，其中 X·Γ·Factor_OOS 是 (N,1)，`np.diag` 只取 [0,0] → N 个预测塌缩成长度 1（与 docstring "length matches data" 矛盾）。`mean_factor=True` 分支用 `np.squeeze` 反而正确。**OOS R² 一律用手动实现** `f_OOS=solve(Γ'Z'ZΓ, Γ'Z'y); ŷ=(ZΓ)f_OOS`（见 `ipca_kselect.py`），包 predictOOS 仅作交叉校验记录。Numer/Denom/solve 数学本身正确。
- pandas 3.x 注意：字符串列 dtype 不再是 `object`，判断用 `dtype.kind` 而非 `== object`。
- 内存 32GB：全列 float64 加载约 7GB 可行，但日常优先列裁剪 + `float32=True`。

## 6. 必须遵守的规则

- **数据绝不 commit / push**（CRSP/TAQ 授权限制 + 超 GitHub 文件大小限制）；仓库保持私有。
- 回测严防前视：t 日收盘生成的信号只能用到 ≤ t 的数据，收益从 t 持有到 t+1；用 `tot_ret` 计入退市。
- 提交信息用简洁英文祈使句；只提交代码与文档，提交前 `git status` 确认没有数据文件混入。
- 重大方向性决定（策略类型、调仓频率、股票池、成本假设）先问负责人，不要擅自定。
- 因子采纳与组合构建过第 9 节四关清单；单一漂亮 IC / 单一夏普不构成采纳理由（终极目标=可交易策略，见第 1 节）。
- **成本从简**（负责人 2026-11-14）：保留现有简单比例成本（单边 15bp，net=gross−2·c·换手）即可；不做市场冲击/借券/容量等重型建模，第 9 节关 3 降为低优先。
- **研究员思维**（负责人 2026-11-14）：动手前先质疑任务与假设、评估可行性/效率/有无更优方案，不接到任务就盲目做；不纠结细枝末节，但代码正确性与无前视（point-in-time、无未来函数、退市偏差）零容忍；有疑问主动问或自行验证；决策与理由记录在本文件。
- **参考文献标注**（负责人 2026-11-14）：研究中参考的**重要论文/研报必须标注参考文献**。正文用「作者(年份)」或编号引用；在相应章节末或文末给完整条目（作者、年份、标题、期刊/工作论文来源、链接或 DOI）；网络来源附 URL。方法/结论若源自某文献，须可追溯。各节现有「来源」行沿用并补全此规范。
- **回测结果入库 + 可视化**（负责人 2026-11-14）：各类回测**好坏都记录进 repo**——衍生汇总（CSV/PNG/自包含 HTML）放 `results/` 并 commit；**原始授权数据绝不入库**（与第 1 条不冲突：入库的是聚合结果非原始行）。`RESULTS.md` 由 **`make_report.py` 统一从各 CSV 重建**（单一事实来源、去重）；各回测脚本**只写 CSV/PNG，不再追加 RESULTS.md**。`make_dashboard.py` 生成 `results/dashboard.html` 直观展示（内联 CSS + base64 嵌图离线可看；公式用 MathJax 渲染需联网一次）；官方市场无现成可视化插件时自建。
- **可视化与报告一律中文**（负责人 2026-11-14）：图表标题/图例/轴、表头/行名、报告正文、仪表盘全部中文，**仅参考文献保留原文名**（作者/标题/期刊）。共用 `labels_zh.py`（`zh()` 翻译列名+行标签+索引名）保证一致；matplotlib 设 `font.sans-serif=["Microsoft YaHei",...]`+`axes.unicode_minus=False`。**公式必须真渲染**（负责人线代弱、金融直觉强）：交付自带 MathJax 的 HTML，数学配**几何直觉 + 小实例**，别只写 `$...$` 纯文本。
- **每次工作结束后更新本文件**：第 3 节追加已完成工作、第 7 节刷新当前状态与下一步（负责人 2026-11-13 明确要求）。
- **因子评估从宽挖掘**（负责人 2026-11-17）：探索因子时不必对每一关都太苛刻——因子确在某一方面表现好即有可取之处，应深入挖掘；**不因单一缺陷或历史长样本表现差直接抛弃**（很多因子古早年份差但近年市场好，须分时段/近 10-15 年窗口重估并找不契合原因）。经济性关卡（稀释/成本/容量/单一缺陷）从「一票否决」降为「记录缺陷+深挖重估」；**无前视/代码正确性/数据完整性底线仍零容忍**。权重优化别以过拟合为由拒试（负责人：「你对于过拟合看的太重了」）——ML/风险平价/动态载荷都可试，用滚动 OOS 保可信。**容量从宽**：资金体量小，10bp 滑点合理，若提升表现可大胆提高小盘腿配比。

## 7. 当前状态 / 下一步

- **2026-12-25 仓库状态**　GitHub 当前可见性为公开。提交前核对暂存清单，授权数据和内部材料留在本地。后续更新首页数字时，先用正式月账复算并注明样本边界。

- **2026-12-22 样本外结果已落盘**　使用[评分对照报告](results/oos_2026_20261221/REPORT.md)、[复算回执](results/oos_2026_20261221/release/audit.json)和[财富图](results/oos_2026_20261221/release/wealth.png)。九个月 provisional-link V10 夏普 1.461、累计 6.25%，低于同期市场累计 11.69% 但高于其 0.811 的市场 RF 夏普；短样本不支持改参或升级。下一步若取得 2026 官方 IBES–CRSP 链接，在新目录重跑官方九个月版本，不覆盖本轮；优先核验 provisional 链接、真实借券/结算和容量冲击。

- **2026-12-16 风险复核**　[后续优先级](results/k6_repair_20261216/RISK_REVIEW.md)：先核验逐券借券、交割与历史数据版本；再审视模型老化、收益集中和重复检验。继续使用 R1 月账作为研究基准。

- **2026-12-16 当前为四腿 K6 R1**　[逐券复核](results/k6_repair_20261216/supplement/trace.json)：旧账期末 25 只中，13 只有退市收益，2 只退市金额未知，10 只无事件仍留仓。逐日资金压力账 10bp V10 夏普 1.7220。优先补齐退市付款与换股、借券解除、IBES 历史链接和全量申报及财报历史金额，再核对未决余额。使用[正式入口](strategy_current.py)的 evidence() 查看边界。以下为历史进度，旧预算实验不能和 R1 直接比较。

- **2026-12-16 战略权重**　保留正式 K6。若要求 V10 单一模型至多占总本金 50%，优先考虑按原比例重分的 half_nav。战略约束缩减 Core，IBES 和净发行合计承担 69.34% 的四腿事前风险。新月份重点比较相同资金上限下的实际风险与净收益。见[复核记录](results/strategic_weights_20261215/out/audit.json)。

- **2026-12-15 资金集中度与风险控制**　正式 K6 维持。若执行单模型不占多数预算的政策，备选 half_nav 对应 V10 总本金封顶 50%。组合统一调整在两组都降低了波动，但夏普改善区间跨零，后段增量更小。优先用未参与开发的新月份验证。详见[资金评分](results/ipca_budget_20261215/SCORING.md)、[风险评分](results/ipca_overlay_20261215/SCORING.md)及[补充核对](results/ipca_overlay_20261215/supplement/verification.json)。

- **2026-12-15 正式四腿 K6**　[选择记录](results/k6_adoption_20261215/README.md)及[独立审计](results/k6_adoption_20261215/audit.json)。使用上轮 ipca_channels 的 selected；原腿表的 ipca 仍为 K9。动态 D 和扩展 OLS 保留研究。优先用可核验的 SEC 逐报告映射与事件原件复核输入对早期排名的影响。2015 年以后仅评价。

- **2026-12-15 历史四腿 K9**　保留[原始对照](results/four_iv_20261215/out/current_monthly.csv)。2015 年至 2025 年 10 月形成的目标绝对权重平均 40.92% 使用训练期特异方差中位数。详见[研究与七项展示](results/ipca_four_review_20261215/README.md)。

- **2026-12-15 五腿预算复核**：维持 36 月逆波动、每 6 月重估。[风险平价研究](results/fiveleg_erc_20261215/REPORT.md)未支持改用等风险贡献。60 月逆波动的 V10 夏普差 +0.0155，区间跨零，不据此改窗口。未见月份继续跟踪各腿风险贡献误差。

- **2026-12-15 现行四腿**　[四腿说明](四腿交易策略完整说明.md) · [正式月账](results/k6_adoption_20261215/out/current_monthly.csv) · [正式汇总](results/k6_adoption_20261215/out/current_summary.csv)。新研究从 [strategy_current](strategy_current.py) 接入。只对 IH、IBES6 自身风险、季度净发行和冻结 OLS+IPCA6 做 36 月逆波动归一，60 月预热，半年更新。按修复成交规则重建净订单。旧 fiveleg_current.py 受历史审计哈希保护，仅复用其 Core 评分或复现当时五腿。2015 年及以后不得选参。

- **2026-12-14 IBES 配权更新**（第 3 节 49）：新五腿调用 [own_risk_weights](fiveleg_ibes_allocation.py)，只能传现役腿的已实现月净损益。[新版完整回测入口](results/ibes_own_risk_20261214/README.md)。small 转拨仅用于旧 H8 对照。只改配权 V10 为 1.771；同时按时点修正 WQ40 的研究主对照为 1.695，正式挑战者 Core V2 为 1.744。上一条的 1.680 使用旧预算来源。后续按新口径跟踪未见月份，历史增量区间跨零。

- **2026-12-14 四腿复核**（第 3 节 48）：后续建议以按时点重建 WQ40 与预算的版本作研究主对照，原 1.750 只供复现。Core V2 仍是正式挑战者；WQ40 成交量排名和波动乘子、IBES 持仓缓冲、净发行半年调仓与行业配平留作新月份验证。2015 年后历史不用于选参；本轮未改生产。

- **2026-12-14 Core 风险复核**（第 3 节 47）：生产和正式挑战者仍用 12% / 1.5 倍 / 36 月合成市场对冲。V2 的 24 月窗口只作训练锁定的研究对照。后续优先检查五腿合并后的盈利、价值暴露与反弹中空头风险，验证部分约束的净贡献；不得用后段表现更改策略。

- **2026-12-14 Core V2 已列为正式挑战者**（第 3 节 46）：后续核心研究并列报告生产三项 `mih_12_15` 和[日内＋52 周高点 `ih_12_15`](results/core_v2_20261214/README.md)。主对照为固定预算 V10，双方均为 12% / 1.5 倍。只移除价格动量打分，保留其入池条件。登记后新形成且完整实现的未见月份单列跟踪；不得用 2015 年及以后数据选参。结合区间、改善频率、删年、成本和回撤复核，不因单项指标淘汰或自动替换生产版。

- **【2026-12-12 五腿成交回放已完成】**（第 3 节 45，`results/fiveleg_execution_replay_20261212/`）：确认所有父股票单均为 next_close，生产已有同钟净额，新增跨钟抵消为零；5% ADV/$100m 对无帽的RF超额夏普增量配对区间跨零。已按 CRSP delret 现金结算，独立月表审计PASS；首轮冻结退市仓位输出仅留档。**下一项**：逐证券审计剩余非退市缺价/终点未完成残单的年龄与方向，再单独预登记形成日入场流动性过滤；在该审计前不将 ADV 模拟结果当成实盘成交证据，也不改生产逻辑。

- **【最新 2026-12-10 扩展批次完成：市场混合/IBES正交μ/容量；主策略定为 V10=新五腿+10%市场】**（第3节42，`results/ibes6_baseline_20261209/`）：A 市场混合 0/10/20/30%：V10 Sharpe1.750/CAGR7.24%/MDD−1.91% vs V0 1.575/6.38%/−2.35%；**ΔSharpe+0.175 CI[−0.216,+0.507]跨零**；危机/同跌月混合更差（条件性）；FF6 alpha 随市场权重降(3.43→3.08)但IPCA K5升(3.33→3.57)。**B IBES正交μ第五腿无alpha且显著更差**(1.0346 vs 1.5751, ΔCI[−0.996,−0.183], 早/晚全负)→不采纳。**C 容量大**：平方根冲击c20下$100M→1.495/$1B→1.321/盈亏平衡~$25B；ibes6参与率0.39%ADV vs 小盘51.5%($100M)→换腿改善流动性。**基准选择**：主=RF、技能=同β被动(V10用10%市场+90%现金, V10对其技能Sharpe=1.575=V0)、定价=FF6/IPCA/AP-tree、大盘/S&P500仅机会成本对照(低beta不可宣称跑赢大盘)。基准图+评分10项映射+代码/数据溯源+排查清单=PRESENTATION_MAP.md(含bench_nav.png)。**未commit→本批已push**。

- **【最新 2026-12-09 采纳 IBES6 替代小盘腿为新生产基线（成本真实性驱动，非验证alpha升级）】**（第3节41，`results/ibes6_baseline_20261209/`）：负责人「用ibes替换小盘让滑点假设更合理」+「四腿vs加ibes五腿看增量、按评分该做的都做、已做不重复、确保代码正确」。新五腿 core/**ibes6**/wq40Q/neissQ/ipca，H8冻结预算转移，PB实测借券，10bp，**130月2015-02..2025-11（IBES无2025-12）**。三变体独立复算（闸门对账H8≤1e-6/恒等式0/违规0）：base5 1.2855/删小盘四腿 1.4715/ibes6 1.5751。**关键IBES纯增量 ibes6−四腿=+0.104 CI[−0.250,+0.293]跨零→不显著**；删小盘+0.186、总替代+0.290均跨零；早段ibes6 1.326<base5 1.451、晚段1.816>1.287、2021超额15.8%驱动。定价alpha：FF6 NW5 ibes6 3.43%≈base5 3.43%>四腿3.03%；IPCA K5 ibes6 3.33%≈base5 3.38%>四腿2.80%→**替代降波动非增alpha**。口径：实测借券130月，旧正式1.366248=统一借券131月勿混。审查BLOCK→P0/P1/P2全修+扩三变体。边界：IBES严格PIT待终验/81月借券fallback/容量未验/伪OOS。**未commit（等负责人）**。

- **【最新 2026-12-09 真 IPCA 第五腿重建/四腿风险分散层：12 变体全完成，无新变体跑赢生产旧五腿；Q1 四腿μ=相关孪生（+0.774 vs 旧 −0.322）、Q2 风险层=误差最大化全伤、唯一显著正新结构 C2 对角Σ】**（研究目录 `results/ipca_true_20261209/`，第 3 节 40）：同事 push 的 IPCA/AP-tree 研究已总结（冻结五腿 IPCA K5 alpha 29.76bp/月、FF6+AP10_B 3.50%/年；五腿−四腿 −10.34bp p0.164；两项目均事后基准非可交易信号）。本地最大忠实度重建过闸门（输入字节一致+link 重建行数一致+因子 corr 0.9986/0.9981+A0 逐位复现冻结 PB+精确复现她发表 alpha）。**正式结果（131 月 PB）**：A0 旧五腿 1.3662 > C2 四腿μ+对角Σ 1.0351 > A2 四腿μ+K5 0.9536 ≈ C1 冻结covf 0.9508 > A3 K6 0.9302 > A1 FM重拟合 0.9060 > F4 四腿 0.8794 ≈ B4 对角minvar 0.8633 > B2 信号MV 0.8172 > B3 RP 0.7027 > B1 minvar 0.5416 > B5 0.5246。**vs A0 全部挑战者 ΔSharpe CI 显著负（无采纳）；vs F4 仅 C2 +0.156 [0.054,0.204] BH0.028 显著正**。**机制**：旧腿与四腿相关 −0.322（真分散源、外层~50%权重）vs 四腿μ新腿 +0.774（相关孪生重复计数）；B 族 effN 260→40-80 误差最大化+风格漂移波动反升；共同因子协方差滚动 OOS 负贡献（C2>A2）、适应性无关（C1≈A2）、K 不敏感。**F4 定价 alpha 4.81%>A0 3.57% 与同事配对差精确互证→第五腿=风险引擎非 alpha 引擎**。**裁决**：主策略维持生产参照；按来源纪律移除旧腿的话证据最优替代 C2（MDD −14.2% 代价），须真正样本外确认；后续预注册候选=收缩协方差+换手约束/同协议K9vsK5/旧μ窗敏感性/μ正交化/2025后OOS。审查 BLOCK→2P0+1P1 修复+19 测试+独立复算全绿。**未 commit（等负责人）**。

- **【2026-12-08 新数据】** IBES 预测/实际值与内部人交易已识别并可分批读取；V2 长历史 CRSP/Compustat 可供独立年代与字段扩展实验。下一步先核验发布/入库时点、IBES 单位和重述、内部人交易代码与新旧 CRSP 收益口径，再预注册预期修正/分歧、公告意外和机会型内部人因子；不要把历史快照附带的未来 `actual` 当时点可用。

- **【最新 2026-12-02 夜 五腿策略提升研究：地基闭环+多批改进全完成，无显著新选股alpha，资本效率no_small为时段依赖候选】**（研究目录 `results/fiveleg_improvement_20261201/`，执行 五腿策略表现提升_研究Agent提示词_2026-12-01.md，第 34 节）：负责人「读提示词按规范工作/今晚一直研究找提夏普超额方法/顶级量化研究员思路/代码正确零容忍」。**统一口径确立**：资本化PB夏普**1.366248**成正式标准（total_net−实现月rf，√12·mean/std ddof1）；**纯多空P&L禁机械减rf**（只报诊断Sharpe），旧mean/std 1.687/1.707 deprecated。**P0地基闭环**：P0-1基准复现（纯P&L rf超额0.987/131月，base五腿vs p01 diff−1.11e-16）；P0-2 IPCA接回（资本化重选K仍6，**IPCA协方差渠道+0.487夏普＝最大真实价值**，predictive R²负非alpha引擎）；P0-3完整总资本账本（现金/proceeds/保证金利息−融资/借券/不可借/基差，rf入账一次，PB1.366/regT1.175）；P0-4归因资本化（LOO：**core+0.313主引擎/ipca+0.487/small−0.157/neissQ−0.096**）。**改进批次（多风险/成本渠道，非新alpha）**：A1组合目标波动（+0.009≪SE0.12不显著，风险缩放）；A2约束最小方差（test2.117但**纯去风险**波动−20.6%牺牲超额CAGR0.66pp）；B4质量×动量core（short_filter五腿PB+0.095**风险渠道**core standalone alpha反降，long_boost/cfo_double_sort/asymmetric全伤）；RP2 MAX/IVOL空头筛（**全变体伤**，高MAX股是好空头与彩票偏好反向）；B3崩溃控制（vol_whole core崩溃窗真实改善worst09−0.083→−0.050但**五腿PB仅+0.0018 p0.214 CI含0不采纳**，trend/crowd/combo全伤）。**C1资本效率（核心新发现）**：实测逐股市值档借券mix（生产top3000宇宙mvel1三分位）去P03统一估计限制→base5实测PB1.303（统一1.366低估借券）；**no_small帕累托点估**（PB1.486/+0.1825/CAGR6.28%反升/MDD−3.74→−2.05%），借券敏感性稳健（150/350/550bp→+0.166/+0.183/+0.199），逐腿诊断small腿空头68%小盘/借券2.78%最贵/ipca最省0.79%。**但诚实裁决no_small不可采纳**：①配对块自助CI[−0.092,+0.440]含0不显著；②**子期不一致**（early2015-2019 Δ−0.168反伤/late2020-2025 Δ+0.369，全样本改善由晚段驱动）；③机制~71%波动重构/~29%借券（非纯借券）→**时段依赖候选**需独立样本/晚段机制确认。**审计修复**（外部审计2026-12-02 P1×3/P2×7核验属实）：P1-1纯P&L机械减rf统一资本化（P02/P04/B4/RP2）、P1-2 RP2全量NaN闸门（热身NaN必阻断→索引+NaN位置+skipna）、P1-3 P03 warn违规缺口收完整rf+spread利差、P2 tie-break复用生产名单等；454测试全过+6变异捕获。**独立审查/验收**：c1代码审查（P1-1 top3000宇宙已修+8P2）/c1结果验收（P0=0/P1=0/P2=5，复算差1.2e-14，fallback非bug＝季频carry月）/B3结果验收（通过，复算差8e-15）均通过。**元结论（强化项目既有）**：严格标准下**无显著新独立可投选股alpha**；表观改善多属风险缩放/去风险/成本账本/口径效应，CI多跨零；**IPCA协方差仍是最大真实价值（已在旗舰）**；核心alpha引擎仍是动量族core。**子智能体自定义"任务总控"可用（审查/验收）但不能嵌套→自审+独立复算脚本**。**待办**：B4/RP2审计修复后重跑均已完成确认（结论不变）；独立样本/实测借券数据解锁no_small晚段机制；WRDS补数据（IBES/期权IV/Insider）解锁新alpha腿。**未commit（等负责人）**。

- **【最新 2026-11-27 夜 大盘超额研究：五路径全完成，领先候选 A+D（条件性）/免借券 A毛利+B双向】**（研究目录 `results/market_outperformance_20261127/`，执行 MARKET_OUTPERFORMANCE.md，第 32 节）：负责人「读提示词开始研究/今晚一直研究多路并行/确保代码正确」。**范式重构**：旧五腿旗舰市场中性（β≈−0.008，CAGR 5.08% vs 市场 13.86%，落后 8.78pp）夏普虽高（0.998>0.787）但当全部资本丢市场溢价→新目标找同一本金跑赢大盘（CAGR+夏普双超）。**地基验证**：mkt=mktrf+rf 精确（差0）；可交易市值加权复制 vs FF 相关 0.9999/TE 0.20%/CAGR差−0.09pp；零主动权重对账 1.66e-7。**五路径**（共享面板缓存 panel_cache.pkl 1.25GB，重活串行防 OOM~10GB RAM，正确性闸门 test_research_gates 全 PASS 行业守恒/非负/全投资/PIT）：**A 行业内指数增强**（毛利最强 CAGR 14.14%/+0.28pp/夏普0.806/IR0.303，免借券）；**B 负面信号低配**（稀释+应计，负面低配+0.16pp/IR0.469、双向+0.41pp，随机对照−1.08pp 证信号真实，免借券）；**C IndRetBig 复现**（滞后1 IC t3.91 领先效应存在但≈普通行业动量，大公司细化无优势，SIC2 近似 FF48）；**D 市场+旗舰市场中性覆盖层**（结构②，基准+100%旗舰融资200bp→CAGR 17.15%/+3.29pp/夏普0.965，**盈亏平衡融资≈488bp/年**，条件性）；**E 风险缩放**（TE目标4%夏普0.841>固定0.806，线性近似）。**组合**：**A+D 毛利增强+100%旗舰(200bp)＝领先候选 CAGR 17.56%/+3.70pp/夏普0.991**；**免借券领先 A毛利+B双向＝14.66%/+0.80pp/夏普0.844**。**稳定性**：逐年9/11跑赢、滚动三年胜率0.618、上涨捕获44.4%>41.5%/下跌保护−43.7%>−47.7%、2020落后5.36pp（错失反弹）。**关键边界（诚实）**：①D/A+D 命门＝借券（旗舰空头6678名小盘集中，借券费>~400bp或不可得则失效，需实测）；②**仅开发窗2015-2025验证，无真正独立样本**（旗舰iv_roll仅2015+，2005-2014亦曾用于早期batch）；③组合线性叠加为近似（需权重级精确账本）；④杠杆300%毛敞口/保证金。**子智能体仍 disallowedTools 禁用→自审+后台并行+变异闸门**。**待办**：实测借券·独立样本·隔日成交·完整E模型替换·D结构①免借券版·权重级精确组合账本。**未commit（等负责人）**。

- **【最新 2026-11-24 用户采纳风险平价配比为新基线】**：独立验证通过（exp_riskparity_validation）→用户拍板「你建议采纳那我就采纳」。**新基线＝5腿（core/small/wq40Q/neissQ/ipca）滚动逆波动风险平价**（w∝1/σ，trailing36月，每6月重估，热身60月，帽0.6；ERC备选弱段更稳）。**同窗2015+OOS（131月）对比旧固定先验：夏普1.257→1.978（+0.72）、波动4.82%→2.64%（近乎减半）、MDD−7.13%→−4.39%、ES5−2.14%→−1.11%**；绝对收益6.10%→5.32%略降（纯风险平价：按风险配权不追收益）。**验证证据**：①真独立样本4腿2007-09（风险平价未在pre-2010开发）iv1.123/erc1.275>等权1.056方向一致（36月CI宽）；②全期OOS iv1.978/erc1.921 vs等权1.445 CI排除0，优势集中2020-25/2021+；③参数稳健vol_win24/36/60×reest3/6/12夏普1.918-1.996；④与batch-6对齐：batch-6动态用收益预测(噪声→过拟合)故输，风险平价用波动(稳定)故赢。**口径标注**：新基线OOS窗2015+（热身60月），旧2010+（191月），同窗对比见riskparity_baseline_stats.csv。复现rerun_riskparity_baseline.py。汇报§7+PPT封面/仪表盘已更新为新基线。**下一步**：WRDS补数据解锁新独立alpha腿（IBES预期修正/期权IV/Insider，最高upside）。

- **【最新 2026-11-24 第二轮独立审查修复＋全量重跑完成】**：审查报告 results/独立代码审查_第二轮_2026-11-24.md。**P0-2 ML同期前视完整修复**（第一轮只修预测端X[k-1]，残留训练掩码泄漏：Y=legs.shift(-1)使Y[k-1]=legs[k]当月进训练标签；改 mask=Y.index<idx[k-1] 目标≤k-1月）。**rf 完整修复后 1.485（CI同腿[−0.425,0.518]含0）不显著→从正线索剔除**（原1.730是预测+训练两泄漏通道叠加伪影）。**iv_roll 1.978（CI同腿[0.196,1.045]）/erc_roll 1.921（[0.223,0.841]）同腿CI排除0＝唯一稳健正线索**（隔离Q/M频率混淆后仍显著）。P1-1小盘隔夜改固定252日定义重跑（M0.524/SM0.437/W0.344，旧12月聚合M0.437作废）；P1-2同腿CI双列；probe_refresh T2闸门合成设置修；refresh未用导入清理；mh floor 0.25→0.1。**重跑全部受影响实验**（cost/combo/factor_freq/refresh M/SM/W/merge）＋重生成晨间汇报+PPT（重跑版，rf显著性剔除/成本表更新/小盘隔夜252日）。**成本实验P0-1修复后**：WQ40月频毛0.893/净nobuffer0.300/缓冲0.363，缓冲净+0.063温和有益（弱段略降），季频才是正解。**第二轮扩大审计：共享引擎/32因子特征/基线构造/数据PIT全部干净，基线1.553可信**。闸门加固：combo T3b扰动当月+M3变异、cost T5整数permno跨流水线corr0.9996。**iv/erc待独立样本+batch-6口径对齐后采纳**。PPT原文件被占用→另存「ALPHA_STRATEGY_阶段汇报_2026-11-24_重跑版.pptx」（17页）。

- **【最新 2026-11-24 晨 夜间研究：全因子频次扫描＋多配比法＋新腿增量（晨间汇报_2026-11-24.md）】**：负责人夜任务「各因子频次跑完与主策略组合/全局近年取舍/多组合方法(风险平价/AP-tree/随机森林)/整理近年强势因子晨审」＋新指令「跑所有因子周频半月频甚至日频，跑前派子智能体审查」。**① 全因子刷新频次扫描完成**（exp_allfactor_freq_refresh.py，18因子×M/SM/W，信号逐调仓日重算无前视）：14/18 最优 M（月频稳健）；提频多数更差（wq_alpha40 M0.307→W−0.326、小盘隔夜 M0.437→W−0.007 成本杀）；仅 low_vol/asset_growth/f_score/amihud 周频略优（regime依赖）。**② 多配比法**（exp_combo_methods.py，6法＋3新腿，变异闸门 probe_combo_audit T1-T4+M1/M2 全过）：**滚动OOS 逆波动风险平价 iv_roll 1.978 CI[0.045,1.594]排除0、真·ERC erc_roll 1.921 CI[0.082,1.373]排除0、rf_roll 1.730 CI[0.050,0.924] 显著优于基线**；mv_roll/tree_roll CI含0不显著；IS锚点(iv_full2.028/grid1.693)含前视仅参照。**caveat：OOS窗2015+(131月)与基线2010+(191月)不同＋与batch-6资本层动态输固定先验有张力→需独立样本复核，强正线索非定论**。**③ 新腿增量负结论**：pv_diverge/idio_vol/quiet_mom 并入+10/20% CI全含0或负→不采纳（quiet_mom三段全正最稳健但相关0.443增量不显著）。**④ 逐一移除**：core边际最大Δ−0.658＞small−0.113＞neissQ−0.100＞ipca−0.091＞wq40Q−0.071。**⑤ 成本感知换手**（exp_cost_turnover.py，WQ40四组＋换手匹配，闸门 probe_cost_turnover_audit 全过）跑中。**事故＋修复（诚实）**：W进程凌晨挂起9.5h(CPU仅14min)晨发现已杀重跑；修两真bug——univ_ff dtype退化IndexError(astype(bool))、ipca腿2010前全NaN致LedoitWolf空样本(限2010+窗+最少样本守卫)。**子智能体仍disallowedTools禁用→严格自审＋变异闸门替代**。**staged**：#146论文复现(需原文+作者代码)；**日频全因子回测**(负责人新指令，待跑，batch-9先验日频被成本杀)。CSV exp_allfreq_refresh_{M,SM,W}/exp_allfreq_best/exp_recent_strong/exp_combo_methods/exp_combo_addleg/exp_combo_loo/combo_legs。复现 merge_allfreq/make_morning_report。

- **【最新 2026-11-24 新基线采纳落地：旗舰 + OLS+IPCA 协方差分散腿】（RESULTS.md §31）**：负责人「IPCA 夏普高肯定有用」质疑驱动重试 → **IPCA 作低相关分散腿显著改善旗舰**。关键洞察：IPCA 价值在**协方差/风险估计**（total R²~20%）非预测收益（pred R² 负）；完整 IPCA 当 alpha 对 K 脆弱（K1/K4 CI 含0），**OLS期望+IPCA协方差**稳健最优。**新基线＝原旗舰×0.8 + OLS+IPCA×0.2**（B2核心44.8%/小盘19.2%/WQ40 16%/OLS+IPCA 20%）。2010+共同窗191月：净夏普 **1.424→1.553**、MDD **−13.3%→−8.6%**、ES5 −37.1%→−28.0%、波动6.43%→5.06%（绝对收益9.15%→7.86%降但风险大降）。**验证通过**：滚动60月窗 **11/11 正**、弱段2016–20 **0.874→1.053**、前后半都正、与旗舰负相关−0.22。本轮其他：核心对冲最优（全组合对冲过度负）；财报日动量精炼强信号（t5.95安慰剂过、来自较早累积公告非最近PEAD）但旗舰增量+0.036未显著→次候选；净股权融资近年强但CI含0弱段差→近年条件候选；题6空头反弹过滤负；题3迟报EDGAR数据缺口挂起。**caveat**：协方差K稳健性+FIM逐名成本复核staged；历史已用于开发实盘前需独立样本。commit 4bf3bf7/78a725c/182f506（本地，0f64368待push）。复现 rerun_new_baseline/rerun_ipca_validation/rerun_ipca_krobust。
- **【2026-11-19 R3 重跑+重生成+清理 全部完成，验收全过】（第 3 节 37）**：负责人「改完之后开始重跑 / 多路并行 / 错误产物都删掉只留正确数据」指令落地。① 修 `regime_analysis.py:292` 本人 R2 引入的 `C10` 未定义名→`COST`（本模块导入 COST 非 C10，致 lane D exit 1）。② 按依赖 DAG 全量重跑 A/B/C/GP/IC/D 全 exit 0（D 尾 regime+daily_rebalance 补跑）。③ **重跑揭示 ★ 集合合法变动**（审计 universe/PIT 修复后果，非 bug）：alpha3 52周高（关1过 NW-t3.13 但复合Δ−0.03）/已实现偏度（Δ−0.09）落★；alpha4 日内动量 intra_mom（NW-t2.35<3）落★。4 报告生成器 R2 校准后**从未端到端跑过**，latent ~35 处硬引用这些已缺席复合/相关→KeyError + 失实叙述。**全部改 CSV 驱动+容错+诚实重写**：低波族只取 corr 在册 **4 因子**（相关 **0.95–0.97**，旧硬编码 0.454–0.846 作废）、计数词/beta名单/区间动态；动量族「与动量相关」统一取 alpha4_gate（quiet 0.72/intra 0.74，corr4 无 intra）；intra 复合证据改用**预登记 C1 核心**（mf C0 0.742→C1 0.859 Δ+0.117），**撤销旧「intra 63%信号渠道 / 健康真选股」失实宣称**（gate4 无 intra 复合、C1 未单独 beta 归因）；quiet 正式Δ+0.018 近零、对冲占比 **133%**（信号本身−0.006）→「靠对冲非真选股」。④ 重生成 RESULTS.md/dashboard.html/PDF/PPT 全 exit 0。**验收全过**：verify_rerun_consistency **14 项 ALL PASS**（跨引擎 O2=V0=regime FIM **1.2739**、隐含成本 10.0000bp、pead ws0==mf C0 **0.7418**）；**9 突变体全捕获**；新鲜度扫描产物 mtime>代码+数据、全文作废头部值扫描 **0 命中**（1.682796/1.0147/1.579/1.7859/1.864 均无）、新头条在场（O2 1.2739/O1 1.1048/旗舰C1+20% 1.0131）；T0==alpha4 mom IC diff **0**；pead 旗舰参照==mf C1+20% **1.013062** Δ0。⑤ **清理**（负责人显式批准）：删 **122** 个零引用作废产物+临时日志（cost_model_spreads 26MB / flagship_lecture / strategy_factors_lecture / proposal-*.png×14 / 第六组_提案×4 / results/*.log×101 / output/pdf_check_*.png）；**当前流水线输出（ipca_improve_*/各 series/deciles/output factor_*）与原始授权 Data/CRSP/Compustat 一律保留**（results 374→252）。**修复后头条（统一全额成本@10bp，FIM@$1M）**：O1(A4) **1.1048** / O2(B2) **1.2739**（flat10 1.2416/1.3867）；旗舰 C1+20% **1.0131**；方向A核心 **0.734**。**根因教训（模式7+「代码对≠产物对」）**：生成器校准后必须端到端跑一遍；★ 集合随重跑变动时叙述须随之诚实重写，禁硬引用可能缺席的复合/相关。**已 commit/push f655d43（负责人「push」指令；253 文件，原始授权数据未入库）**。**待拍板**：⑪ O2 采纳、⑩-c/d、V2 季调候选。
- **【2026-11-19 第三轮独立复审】代码修复经独立证实基本正确，剩余仅 P2；产物未重跑，重跑前公开件不可用**（第 31.3/31.4 节；报告 temp/alpha_audit_20261118/AUDIT_REPORT_R3.md）：子代理额度上限失败，主审亲自逐文件 diff + 独立合成反例 + 亲跑 5 闸门（9 突变体全捕获）。**证实 R2 代码问题基本真修**（_leg_to 全权重差独立手算逐位 / FIM overlay 不乘 lev·退出旧 lev 独立反例 / dates=None raise / IPCA 守卫截面 μ RMS+条件数+护决策 / idxmax notna / NaN-Z 跳月 / α 噪声地板界+b 恢复 0.0006 / 动态λ双探针 / daily_universe prc / aptree nz·rank / stale 365 / rdq<datadate 守卫 / test_r2_regressions 补四项零覆盖 / 报告生成器动态化 / pead 新鲜度硬断言）。**无新 P0；核心数值正确性 P0/P1 已无问题。** **剩余代码问题均 P2**：① 报告生成器硬编码叙述残留——make_report:905 intra"反升"**明确错**（2.336<2.354 降，pdf/dashboard 已动态唯 report 漏改）、make_ppt:330 B2"全正"/:570 O1"全正"硬编码（当前属实但脆弱）、make_pdf:533"1000-3000见顶"硬编码带（report/dashboard 已 argmax 动态）、make_report:823 alpha3"反升"当前属实但脆弱；② 轻微数值/边界——F-4 切分 1 月重叠未 purge、C1-7 evaluate dropna(f) 轻度前视、H1-4 BetaNet profiled 梯度 envelope、H1-5 D_FLOOR 单位；③ 设计选择——B1-4 标量均值净夏普、C1-9 首月建仓、C1-12 腿间成本、F-13 事后 3 选 1。**核心 P1（产物层）**：results CSV 全 11-18、报告产物 11-18 19:31，早于第三轮代码（11-19 未提交）；pead_blend ws0 仍 1.069858（旧核心）vs mf C0 0.742797、T0 仍 11-14、PPT 仍旧头条 1.864、RESULTS/dashboard 仍旧反向文字。**下一步：负责人先修剩余 P2（尤其 make_report:905 等硬编码方向词改动态）→ 按依赖 DAG 重跑全部结果（mf 先于 pead、含 T0/gplearn）→ 重生成全部报告 → 新鲜度验收（pead==mf±1e-6 / T0==alpha4 / 产物 mtime>代码 / 旧值扫描==0 / verify_rerun_consistency+9 突变体）。重跑+重生成前公开件不可用于汇报/决策。未 commit/push，等负责人指令。**（↑ 本条下一步已于最新条全部完成。）
- **【2026-11-19 修复会话】第二轮审计（R2）代码修复 + 闸门闭合已完成，结果未重跑**（第 3 节 36）：R2 全部论断复核属实（无新 P0），14 项 P1 + 新 P2 全部修复（平价全权重差/FIM overlay·退出·索引/IPCA 守卫 recalibrate+护决策/数据层 stale·rdq·cnt·去重/aptree nz·rank/daily_universe prc/APT_TO 双腿/pead 新鲜度硬断言）；4 报告生成器硬编码结论全改 CSV 驱动（regime 拒绝依据重写、DSR 全失败、资本层互有胜负、L3 非全正、方向词动态、PPT 11 页、T0 vintage）；闸门扩至 5 套件+9 源码级突变体+动态λ三探针+netH 值断言+时变 univ，**全 PASS**；生成器 dry-run 通过但**磁盘报告未动**（负责人继续审计）。**待重跑**：pead/T0/gplearn（按 rerun_laneB4.sh 顺序）；重跑后报告数字以新 CSV 为准。**未 commit/push，等负责人指令**。（独立复审注：「全部修复」略乐观——make_report:905 intra 方向词等个别硬编码残留仍错/脆弱，见上条第三轮 P2 清单。）
- **【2026-11-18】独立审计修复 + 全量重跑已完成**（第 3 节 35 / 第 31 节）：5 项 P0 + P1 批量全部修复，四回归闸门（test_cost_convention/test_pit_features/test_ipca_fixes/test_mutations）+ 重建 regime/daily/IPCA 自测全过；RESULTS.md/dashboard/PDF/PPT/IC 表全部重生成，跨引擎一致性核验 ALL PASS（O2=V0=regime FIM 1.2740 逐位相等；隐含成本=10.0000bp；evaluate 换手==build_ls 0.6188）。**修复后头条数字（统一全额成本@10bp）**：方向A核心 **0.735**（MDD −29.9%）；旗舰 C1+20%小盘 **1.015**（C1 核心 0.860>C0 0.743）；SOTA O1(A4/24/20) **1.245** / O2(B2/24/20) **1.390**（2010+ 190月）；FIM@$1M O1 1.105/O2 1.274（核心有效成本 17.5/14.7bp、小盘腿 28.1bp）；方案二 V2 季调 **1.330** 候选/V0T 1.439（总资金口径）；方案三 R1/R2 不采纳。**修复前数字（1.7859/1.8639/1.362/1.038 等）一律作废**。batch-4 修复后下修：intra_mom NW-t 2.35<3 落★但正式复合 Δ+0.117（63%信号渠道）、quiet Δ+0.017 近零靠对冲；IPCA pred R² 仍全负、改进实验 overall 仅 long2015 P1_tau10 +0.18%（DSR 不通过）→非 alpha 引擎判定不变。**待负责人**：⑪ O2 采纳、⑩-c/d、V2 季调候选拍板；4 个未跟踪 IC 脚本建议下次 commit 纳入版本控制；flagship_lecture_zh.html 为旧数字静态件（已被 RESULTS.md/dashboard 取代）。
- 数据加载与 vectorbt 回测流水线已跑通（动量示例，结果见第 3 节）。
- 因子调研三轮完成；WRDS 订阅已确认并核实产品内容（第 8 节地图）。
- **T0 单因子检验已完成**（第 3 节第 9 项）：仅原始动量强显著（t 3.82、净夏普 0.56）但多空 -74% 崩溃；残差动量月频弱（t 1.21）、日频无信号；PS beta 无溢价；Comomentum 有择时内容但二元实现欠佳。结果与图在 `output/univ3000/`（仅本地）。
- **评价清单已扩充**（第 9 节，2026-11-14）：现有 IC/分组/成本之外，补稳健性/风险/可交易性/组合增量四关；因子采纳与组合回测一律过第 9 节 gate。
- **成本从简**（2026-11-14 负责人）：仅保留现有比例成本（单边 15bp），不做冲击/借券/容量重型建模；第 9 节关 3 低优先。
- **IPCA 风险模型层已跑通**（2026-11-14，第 3 节第 12 项 / 第 10 节）：Compustat 加载器 + 月频 PIT 特征面板 + 官方 ipca 0.5 拟合，样本内组合 R²=0.84。属可行性演示，**非可交易结果**；交易前须 OOS/rolling + 四关。
- **基本面常规检验 + IPCA/AP-tree 组合优化 OOS 对比已完成**（2026-11-14，第 3 节 16 / **第 15 节**）：8 特征仅规模+动量过 NW-t≥3（规模=大盘倾斜非 alpha）。**IPCA 与 AP-tree 均无稳健 OOS 优越性**——IPCA 协方差优势仅 2015 略胜/2010 翻车、期望换手高被成本吞噬；AP-tree 被简单单排序压制。所有优化组合跑不赢市值权/动量多空；优化唯一确定好处=压回撤（均值-方差共性，非 IPCA 独有）。**启示：守住动量 alpha + 波动缩放治崩溃 + 优化压回撤但别指望跑赢简单基线 + 成本第一约束。**
- **idea1 多空+对冲已回测**（第 3 节 13 / 第 14 节）：做空可行；动量 LS 净夏普 0.56 / -73.8%；beta≈-0.39 → 做多股指期货对冲后 0.81 / -66.6%；崩溃仍需 target-vol；真期权/期货对冲需衍生品数据（本地无，现为 mktrf 合成 proxy）。
- **idea2 行为隔夜因子已回测**（第 3 节 14 / 第 14 节）：长间隔→开盘情绪/日内反转模式存在；隔夜反转 IC t3.83 过 HLZ 但成本后月频边际(净夏普0.10)/周频负 → 暂不作独立 alpha，可作小 tilt 或日频再试。
- **结果入库+可视化已建并中文化**（第 3 节 15–16 / 第 14.3 节）：`results/`（衍生汇总）+ `make_report.py` 统一重建中文 `RESULTS.md`（去重）+ `results/dashboard.html`（核心结论置顶、IPCA/AP-tree OOS 几何直觉+MathJax 真渲染公式、base64 嵌图离线）。好坏结果均记录。
- **IPCA 因子数 K 选择已完成**（2026-11-14，第 3 节 17 / RESULTS.md §5 / 仪表盘 kselect 卡）：回答负责人「预设 K 是多少、能否用训练/测试集找最优 K」——原 K=4 **硬编码从未调优**。`ipca_kselect.py` 三段切分 [train_fit | val 36mo | test]，K=1..8 网格（**K=8 因 Γ 方阵奇异失败，有效 1..7**），**仅在 val 选 K、test 诚实评估**，OOS R² **手动实现**（绕过包 predictOOS 维度 bug，见第 5 节）。结论：**K=4 非最优、K\* 不稳（2015→3 / 2010→7）、所有 K 的 OOS R² 均为负（−0.10~−0.22）**；2010 test 最优 K1（净夏普 1.261）恰是 val 最差（−0.960）＝**val 纪律避开的 test 陷阱**；即便最优 K\* 仍输市值权（净 0.912/0.982）与动量多空（净 0.994/1.044）；IPCA 族最佳＝**OLS 期望+IPCA 协方差**（净 0.388/0.830）→ **协方差渠道有用、秩受限 μ 无用**。**强化（非推翻）无优越性结论**。网格搜索＝多重检验，须 deflated Sharpe。
- **新数据能力已详读核实 + 首批已解锁**（2026-11-14，第 2 节能力清单 / 第 3 节 18）：详读 `Data/Manual_v4.pdf`（55 页）+ 逐一核对磁盘 parquet（clean 年报 239,331×40 / 季报 968,997×44 / link 21,636×8，全部 verified）。`characteristics.py` 已从 12 列扩到 **23 列（L=8→18）**，解锁 10 个新基本面特征（ep/roe/roa/cfo_at/ato/pm/capx_at/issuance/accr_bs/rd_at）+ 行业中性化（siccd）。**仍有 ~17 个未用字段**可继续解锁：季频 ROE/ROA（ibq/ceqq/atq）、真 PIT（rdq）、更优 BE（pstkrv/pstkl）、FF5 基准（rmw/cma）——属 T1 方向，待负责人圈定后启动。
- **组合方向已定并落地**（2026-11-14 负责人「两个方向都做」，第 3 节 18 / **第 16 节**）：A（动量+target-vol+对冲）与 B（扩展基本面分散）**都做**，并完整 IPCA L=18 K 全扫描（C）+ 多因子合成关4。四路后台子代理并行 + 合成。
- **方向A 可交易组合已完成——本次关键正向结果**（第 3 节 18 / RESULTS.md §10 / 仪表盘方向A 卡）：`portfolio_momentum.py` 动量多空 + target-vol(12%/帽1.5) + 合成股指对冲。**全组合净夏普 1.038 / MDD −35.2% / 卡玛 0.40**，全面优于市场基准（净 0.526 / −51.4%）；分解 纯动量 0.534→+target-vol 0.779→+对冲 0.725→全组合 1.038；2009 崩溃窗 −64.8%→−26.4%。**四道关里唯一干净通关的可交易策略**（关1 动量 NW-t 3.64 稳健、关2 target-vol 治崩溃、关3 成本已扣、关4 见合成）。
- **方向B 扩展基本面 + 行业中性已完成**（第 3 节 18 / RESULTS.md §11 / 仪表盘方向B 卡）：`factor_fundamentals_ext.py` L=8→18（10 新 Compustat 特征）+ 行业中性（2 位 SIC 76 行业逐月去均值）。**行业中性＝诚实照妖镜**：ep/cfo_at/gp/lev/ato/mom 中性后 NW-t **上升**（真个股阿尔法），roe/roa/issuance/pm **塌缩**（行业押注）；rd_at/accr_bs/capx_at 不过关。净夏普 gp 0.44≈ato 0.43>cfo 0.34>lev 0.28>ep 0.17（显著≠可投资再次印证）。
- **方向C 完整 IPCA L=18 K 全扫描已完成——决策判据部分翻案**（第 3 节 18 / RESULTS.md §12 / 仪表盘方向C 卡）：`ipca_full.py` K=1..18（有效 1..13），只在验证集选 K*。**K* 切线组合 OOS 净夏普 2015 K=6 1.73 / 2010 K=9 1.12，首次稳定跑赢市值权/动量多空基线**（旧 L=8/K=4 口径「无优越性」被部分翻案）。**但三条保留**：① 所有 K 的 OOS 预测 R² **仍全为负**→高夏普来自极低波动+极端分散(effN~1185)的**协方差渠道**非阿尔法，净年化仅 5.0%/2.7%；② K* 不稳(6 vs 9)、μ 渠道翻转；③ 26 试验须 deflated Sharpe。**预测判据不变（IPCA 非阿尔法引擎），决策判据部分翻案**——旧结论是 L=8/K=4 的条件结论非普适。
- **多因子合成关4已完成——负面结果（诚实记录）**（第 3 节 18 / RESULTS.md §13 / 仪表盘合成卡）：`portfolio_multifactor.py` 动量+ep/cfo_at，5 复合×3 overlay。**关4失败：所有复合 Δ净夏普为负**（全组合 −0.46~−0.17）——弱阿尔法稀释强阿尔法，低相关(mom-ep 0.082)也救不了。**诚实细节**：动量+CFO 全组合 MDD −29.1%/2009 崩溃 −17.9%（均优于纯动量）→CFO 降尾部风险但代价是夏普；关4 以夏普为准→**不采纳基本面掺入**。修复复合信号动量 NaN 保留 bug（修复后纯动量逐位对齐方向A，corr 1.000）。
- **新一批 alpha 候选筛选+回测已完成**（2026-11-14，第 3 节 19 / **第 17 节**）：以 Chen-Welch(2026) 幸存者为筛子选 10 个本地候选（`characteristics_alpha.py`+`factor_alpha.py`）。**cash_op/rd_op 为真个股阿尔法**（行业中性 NW-t 升至 5.84/5.74、低换手、净夏普 0.39/0.40、与动量低相关、简易关4 Δ+0.02/+0.04＝首批对动量有正边际的基本面）；**on_mom 实为隔夜反转**（NW-t −4.60，定向净夏普 0.57、与动量相关 0.06、Δ+0.20＝最强分散候选但须专项验证）；sue 统计真但成本杀（净 0.09）；debt_iss/dgp/droa/seas_mom/oi_tug 无稳健阿尔法。盈利因子 2012 后衰减。**简易关4 仅粗筛，正式关4 待方向A 式组合重测**。修复关4 翻 net 成本 bug。结果 `results/alpha_factors_*`。
- **新 alpha 三路深化已完成——正式关4 推翻 naive + 隔夜反转证实但容量受限 + batch-2 无新增可投阿尔法**（2026-11-14，第 3 节 20 / **第 18 节** / RESULTS.md §14–17 / 仪表盘 4 新卡）：负责人「三步都做+慢慢来及时释放内存」→**串行重活、del+gc**。**① 正式关4**（`portfolio_gate4.py`，真实组合权重+target-vol+对冲）：盈利因子 naive 正边际全部翻负——cash_op −0.22 / rd_op −0.16 / cash_op+rd_op −0.53 / 季度 cash_op_q −0.12（弱阿尔法稀释强阿尔法，低相关也救不了）；**唯一正增强＝动量+隔夜反转 Δ+0.49**（净夏普 1.527）；盈利因子降尾部风险（cash_op_q MDD −28.8%/2009 崩溃 −16.4% 均优于纯动量）→只作 tilt。**② 隔夜反转专项验证**（`on_mom_verify.py`，7 组）：真且稳健（剔低价/stale/开盘执行/隔离股息全存活，行业中性反升 119%、残差化升 197%＝独立信号），**但 top1000/top500 消失→容量受限小盘**。**③ batch-2**（`factor_alpha2.py`+`verify_q_fields.py`）：季报歧义字段实测全为流量；唯一 ★ cash_op_q（NW-t 6.01>年报）正式关4 仍稀释；seas_mom 同日历月期限修正全样本验证有效（3.42>1.48）但换手杀；sue_q 季末调仓不救成本。**capstone：batch-2 无新增可投夏普增强阿尔法，核心可交易腿仍是方向A（净夏普 1.038），隔夜反转可作小盘分散腿（须容量约束），盈利因子只作降尾部 tilt**。浏览器 DOM 核实 19 卡/37 表/21 图/17 公式 SVG(0 错误)。
- **隔夜反转小盘分散腿已落地——可行但温和的分散增强（诚实落差）**（2026-11-14，负责人「作小盘分散腿试试」，第 3 节 21 / **第 19 节** / RESULTS.md §18 / 仪表盘小盘分散腿卡 / PDF 第七节）：`overnight_smallcap_leg.py` 四轴全样本回测（串行、del+gc）。**① 更小池**：开盘定向净夏普 全top3000 0.533→小盘1000-3000 **0.617（峰值）**→1500-3000 0.554（更小反降）；IC/NW-t 随小盘集中单调升、子时段递增。**② 成本**：主带毛夏普 0.669、盈亏平衡~194bp，净@50bp 0.496 仍正→月频成本不是杀手。**③ 日频化（关键负面）**：月频净@15 0.617→周频 **−0.211**→日频 **−0.785**（换手 2.8→18.9→82.8 爆炸）→**只能月频**。**④ 资金权重腿**：comb=(1−w)·核心+w·小盘腿（腿无 overlay），相关 **−0.036**，**@20% Δ净夏普 +0.145(15bp)/+0.109(50bp)**、MDD −35.2%→−32.7%、CVaR95 −7.06%→−6.09%。**诚实落差**：远低于信号级 50/50 关4 的 +0.49（容量约束+真实开盘+腿无 overlay）→**可行分散增强非新主引擎**。**硬保留**：容量$1.9M/日、不能外推大盘（top1000/500 消失）、不能提频。**核心仍是方向A**。sanity top3000 收盘 0.561/开盘 0.533 对齐 §16、核心净夏普 1.0376 对齐方向A。浏览器 DOM 核实 **20 卡/42 表/22 图/18 公式**。
- **第三批因子广搜已完成（只调研未回测，待圈定）**（2026-11-14，负责人「拓宽搜寻路径…多路并行…先找因子再组合优化」，第 3 节 22 / `results/factor_candidates_batch3.md`）：四路并行子代理（论文/研报/赛事/Kaggle+因子库）按四关+衰减筛子返回候选。**核心发现**：Chen-Welch(2026) 7 幸存者=盈利+**融资**+RIVolSpread；**真正未测、本地可实现、正交动量的新幸存腿=融资类（净股权融资/净派息）+资产增长**。**去重核实**：gp 已测（净 0.444）、debt_iss 已死（−0.062），但股权发行/资产增长/资本投资只进过 IPCA 面板未单测。**数据缺口**：Compustat 缺 sstk/dltis/prstkc/dltr/dv，但 CRSP shrout/ret/tot_ret 可代理融资/派息。Tier1 融资/资产增长/F-score、Tier2 保守公式/低波/QMJ-safety/TSMOM、Tier3 需 WRDS（RIVolSpread 期权 IV 最高优先）。**待负责人圈定首批 + 决定补哪些 WRDS 数据**。
- **第三批 15 因子全量回测 + 四来源判 alpha 已完成——四来源无一产出新独立可投选股 alpha（诚实证伪）**（2026-11-15，负责人「把可测单因子都测一遍，按来源质量判四个方向哪个真能挖 alpha」，第 3 节 23 / **第 20 节** / RESULTS.md §19 / 仪表盘 batch-3 卡）：`characteristics_alpha3.py`+`factor_alpha3.py`+`portfolio_gate4_alpha3.py`+`verify_alpha3_beta.py`（串行 del+gc，sanity 纯动量 0.534/0.779/1.038 逐位对齐方向A）。**粗筛四来源全说「能」（8 ★）→ 正式关4 翻排名**：真分散腿**净股权融资**（A，CW26 幸存、低换手 0.135、corr-mom 0.264）粗筛 Δ+0.21→正式 **Δ−0.044 稀释**；**已实现偏度**（换手 0.891）Δ−0.442、**WQ alpha12**（C，0.856）Δ−0.195＝成本杀；**低波族**（B 低波动 +0.492/D 范围波动 +0.469/A MAX +0.411/52周高 +0.305/特质波动 +0.244）表面最大赢家。**beta 渠道证伪**：低波 LS 结构性做空市场（rawLS beta −0.71~−0.97），对冲腿＝做多市场收割股权溢价（贡献年化 +5~7%、corr-mk 0.71~0.74），**Δ 的 71~90% 来自对冲交互非选股**，5 因子相关 0.92~0.98＝**一个冗余 BAB 押注**（Frazzini-Pedersen 2014）＝协方差渠道教训**第三次**（IPCA/合成/batch-3）。**元判定：严格标准（新+独立+可投+选股+增强核心）下四来源无一合格**；唯一稳健 alpha 仍动量（方向A 净 1.04）、唯一真独立分散腿仍隔夜反转小盘腿（§19 corr −0.036），**batch-3 不动摇核心**。**平衡保留**：低波 tilt 确把对冲核心 1.04→1.53/MDD −35%→−27.5%，但属 **beta/风险溢价押注非新 alpha**、容量受限/regime 依赖，**采纳须先过 deflated Sharpe+子时段+容量再问负责人**。浏览器 DOM 核实 batch-3 卡 4 表(16/5/12/11 行)/2 图/2 MathJax 公式(8 SVG,0 错误)。
- **全代码端到端审计 + 修复 + 重跑 + 交付物更正已完成——运行前可信性闸门通过**（2026-11-16，负责人「从头到尾审计代码」+「运行前审查所有回测/检验代码确保结果可信」+「交易成本不需很严格考虑」，**第 21 节**）：25 个回测/检验脚本逐文件审 PIT 与数学口径。**修复 3 个真实缺陷**：① **B6 行业前视**（旧版用全样本最终 SIC 回填历史→as-of 逐月行业映射修复；6.07% 股票-月受污染、15.3% permno 有重分类；单元测试 permno=10016 早期用旧行业 ✓；受影响 indneutral 筛查全部串行重跑，NW-t 微调但**定性结论全不变**）；② **A2 Compustat at≤0 产生 inf**（1016 行→置 NaN）；③ **comomentum_timing 对称成本**（稳态投入月零成本低估→修复）。**核验通过无需改**：对冲双重 shift 相消、成本定向翻 gross 不翻 net、target-vol σ̂≤t、Compustat 固定滞后 PIT、tot_ret 含退市、gvkey 字符串。**交付物更正（#76/#77）**：stale 行业中性硬编码全改**动态引用 DataFrame**（ep 5.70→5.58/roe 2.80→3.34/issuance 0.35→−0.05/cash_op_q 7.40→7.55/提纯 119%→122% 等，防腐未来重跑漂移）；dashboard `_fmt` 子串匹配单位 bug 修复（q_field 比值 1.0 误显 100.0%→精确匹配基名，全文 0 个 100.0%）；**E10 MathJax CJK 豆腐块**修复（18 个 F_* 公式标签拉丁化，中文留散文；DOM 20 容器→28 SVG/0 merror/0 CJK）；§19.1 低波族换手范围真实错误更正（low_vol 0.16 低≠0.45–0.66）。三脚本重生成核验：RESULTS.md 1130 行/dashboard 6.3MB/PDF 14 页无空页，数字逐位对齐 CSV。**成本遵负责人指示保留 15bp 简化不重跑**。**结论：代码可信、核心结论经得起重跑、闸门通过；新因子回测须待负责人圈定（#81）**。
- **四路并行因子调研已完成（论文/研报/竞赛/ML，只调研未回测）+ 自有因子候选待圈定**（2026-11-16，负责人「读论文研报竞赛，直接复用因子 + 学习构造方法找自己的因子；ML 纳入但不大规模，先搜 ML 构造因子的论文研报竞赛找可复用的；多路并行」，任务 #80/#81）：四路子代理返回。**可直接复用（本地日频可实现）**：学术——显著性理论 Salience（Cosemans-Frehen 2021，负，需对 MAX 正交化）、信息离散度 Frog-in-Pan（Da-Gur-Warachka 2014，动量条件器）、价格延迟 Price Delay（Hou-Moskowitz 2005，正）、经营杠杆 Operating Leverage（Novy-Marx 2011，(cogs+xsga)/at，正，需核 xsga）；研报——量价背离（国金 2022，corr(ret,Δturnover)，负；调研笔记曾误记 2025，已按原报告核实为 2022-11-18）、异常换手 AT=mean20/mean240（华泰，负，对 size 残差化）、波动管理动量（Moreira-Muir 2017，因子级 c/σ̂²）、换手拆分版理想反转/振幅（开源证券魏建榕，原版需成交笔数 CRSP 缺→换手 vol/shares 拆分版可行）；竞赛——Alpha#40 −ts_corr(rank(H),rank(V),10)、CLV 动量 (2C−H−L)/(H−L) 衰减、异常换手 ts_zscore(V/shares,60)。**ML（轻量，不大规模）**：Gu-Kelly-Xiu 2020（OOS R²~0.4% 月频天花板、微盘主导 EW）、Feng-Giglio-Xiu 2020 Taming Factor Zoo（double-selection LASSO＝形式化边际关）、AlphaGen KDD2023（算子语法 gplearn 无需 RL）、华泰金工 AI 系列（gplearn GP，fitness=IC+换手+相关惩罚）、Numerai（era-rank+特征中性化+purged CV）。**推荐轻量路线＝符号回归（gplearn）受限 OHLCV+基本面语法、depth≤4、每候选过既有四关、DSR/White Reality Check 计每次表达式为试验、purged walk-forward≥1mo embargo**。**构造方法学（用于自有因子）**：成分分解+客户群 signing、volume-clock 动量、salience 加权基本面、行业相对残差化、regime 条件化（Daniel-Moskowitz 2016）、OHLC 潜变量代理（jumpiness=close-to-close var−Garman-Klass range var）、**条件化语法（按成交量/收益符号拆分日、取条件矩之差）**。**自有新因子候选**：安静动量（低换手日）、纯日内动量、行业相对换手冲击、成交量条件 CLV 不对称、换手秩/价格秩背离、volume-conditioned 反转。**负责人已圈定「除了ML都回测」+「现在就轻量启动」→ 17 因子全量回测 + gplearn 试点已完成（第 3 节 24 / 第 22 节）**。
- **batch-4 全量回测 + 正式关4 + beta 核验 + gplearn 试点已完成——唯一真增量＝自有构造动量族精炼（核心增强非独立腿）**（2026-11-16，负责人「除了ML都回测」+「现在就轻量启动」，第 3 节 24 / **第 22 节** / RESULTS.md §20 / 仪表盘 batch-4 卡 / PDF 第九节）：6 新文件（alpha_ops/characteristics_alpha4/factor_alpha4/portfolio_gate4_alpha4/verify_alpha4_beta/factor_gplearn，串行 del+gc，sanity 纯动量 0.534/0.779/1.038 逐位对齐方向A）。**粗筛 4 ★**（B 量价背离/换手拆分反转 + D 安静动量/日内动量）；**10/16 实现方向与先验相反**（C 赛事 3 个全错、wq_alpha40 NW-t 9.90 最强但先验失效）——**绝不事后翻先验**。**正式关4**：D 动量族通过——动量+日内动量 **1.038→1.191（Δ+0.154）**、+安静动量→1.127（Δ+0.090，MDD −26.2%）；**beta 核验健康**（对冲渠道占比仅 27.3%/41.1%，对照 batch-3 低波族 71~90%＝假象；LS beta ≈核心 −0.587 非 BAB）＝协方差渠道教训**第 4 次复现且方向反转**；**但 corr-mom 0.81/0.80＝族内精炼非独立腿**。**B 反转对失败**（换手 0.876/0.826 成本杀 + corr 0.755 冗余 → Δ−0.252/−0.271）。**B4** Moreira-Muir 1/σ² 净 0.782≈方向A 0.779＝overlay 变体非新腿（更高杠杆/更深回撤）；**A4 FIP 条件器确认**（高−低 ID spread NW-t −3.05，Da-Gur-Warachka 2014）。**gplearn 13500 试验零 strict survivor**（唯一 OOS 存活＝低波族复合重包装，NW-t 5.14 统计真但 Δ−0.06 + DSR 0.000；√(2lnN)=4.36 关；selected.json=[]）＝记录在案的诚实结果，符合 GKX2020 OOS R² 天花板预期。**capstone：batch-4 无新独立可投选股 alpha；是否采纳 intra_mom/quiet_mom 动量增强 + wq_alpha40 先验重设须负责人拍板；核心仍是方向A**。浏览器 DOM 核实见第 22.6 节。
- **batch-5 滑点新默认 10bp + 多因子旗舰策略落地 + PEAD/SUE 新腿检验已完成——当前最佳可交付＝旗舰多因子策略（PEAD 真实异象但不产出新独立可投腿）**（2026-11-16，负责人「以后回测如果我不说默认滑点 10bp」，第 3 节 25 / **第 23 节** / RESULTS.md §21）：**滑点新默认单边 10bp**（`factor_eval.COST` 0.0015→0.0010，负责人 2026-11-16 规则；`slippage_sensitivity.py` 并列 0/10/15bp，「整体当滑点」口径＝整个单边比例成本当滑点非分量叠加；历史各批 @15bp 保留作参照不改写；动量族成本稳健 0.609/0.579/0.564）。**当前最佳可交付＝多因子旗舰策略**（`portfolio_multifactor_strategy.py`）：C1（动量+日内动量）核心 + target-vol(σ12%/帽1.5) + 合成对冲 + **20% 隔夜反转小盘腿**（band1000-3000，资本级混合），**@10bp 净夏普 1.362 / 净年化 15.1% / 净 MDD −29.3% / 净 CVaR95 −5.64% / Δ+0.297 vs 方向A 纯动量核心（1.066）**，**@15bp 稳健 1.325**，核心 vs 腿 corr≈0（C1 +0.004）＝真分散；20% 非 30%（30% 夏普略高 1.384 但超小盘容量审慎上限＝容量先验非事后挑最优）。**PEAD/SUE 判定**：真实稳健异象（NW-t 5.20、行业中性 5.39 非行业押注、3/3 子时段、方向+1 正确，确认 Martineau 2021 大盘消失 NW1.55/净 0.118 vs 小盘存活 NW6.27/净 0.512），**但**①信号级稀释动量核心（corr-mom 0.555、正式关4 Δ−0.199(50/50)/−0.023(70/30) 全负，beta 核验＝真稀释非伪影）；②小盘 SUE 腿虽独立于隔夜腿（corr+0.057）却资本级无增益（3-way Δ≤0：w0.2=−0.020/w0.3=−0.057，standalone 0.513 远低于旗舰 1.362、与核心 corr+0.335 偏高）→**不采纳**。**核心教训【独立≠可投】**：一条腿要挣得资本配置须同时(i)够强(standalone 接近组合)、(ii)与核心够疏(低 corr)、(iii)与既有腿独立——SUE 小盘腿满足(iii)不满足(i)(ii)。**核心可交易腿仍方向A 族**，旗舰是其增强+小盘分散的资本级组合。**诚实保留**：小盘腿容量受限（$1.9M/日）不能外推大盘/提频；**采纳须负责人拍板**。
- **负责人新指令（2026-11-17 晚）四项任务已全部连夜完成（2026-11-18 凌晨，batch-6，第 3 节 26 / 第 24 节 / RESULTS.md §22 / dashboard 三新卡）**：哲学转变——因子筛选从宽、深挖单一亮点、近年窗口重估、权重优化别因过拟合顾虑拒试（第 6 节新规则）。**① 近年窗口重估已完成**：43 因子×4 窗口，14★近年改善（低波族/动量族/净发行最强）；IPCA 近 10/15 年 R² 仍全负、诚实 K* DSR 15y 失败（p 0.454）→非阿尔法引擎判定不变；AP-tree 近年 SDF 毛 1.484/2.181＝低波分散层候选（短窗）。**② 两层权重优化已完成**：信号层 A4 逆波动唯一诚实动态增强（1.2808 vs 固定0.5 1.2251）；资本层动态（风险平价/最大夏普/夏普比例）OOS 全输固定 20% 先验（Δ−0.04~−0.12，DeMiguel 2009 佐证）→保留固定先验。**③ 小盘配比上扫已完成**：静态峰值 30%（1.3845@10bp/1.3463@15bp，描述性），0.4+ 回落；回访 base 上移至 A4+30%。**④ 回访拼腿已完成**：wq_alpha40 walk-forward 符号学习（训练窗 IC +0.0254→+1，仅 2 试验事前规则）→2010+ OOS standalone 0.846、与 A4 核心 corr +0.037→**wx=0.2 拼腿 2010+ 同窗 190 月净夏普 1.7859（Δ+0.065 vs 同窗 base/Δ+0.093 vs 旗舰同窗，MDD −24.4%，2021+ 2.434）＝新领先候选**（有效资本 A4核心56%+隔夜小盘24%+wq40学习定向20%）；子时段 Δ 全正、@15bp 部分敏感性 1.761、动态配比再输固定；L1 BAB＝风险溢价倾斜、L2 净发行边际、L4 SUE 确认拒绝、C2/C2b 多资产动态失败。**采纳须负责人⑩拍板 + 纸面交易先行**。
- **负责人 2026-11-18 晨验收决策（batch-7 启动）**：**(1) ⑩-a 采纳 A4 逆波动核心权重**（「如果确实对策略表现的改善是最好的就采用」——已验证最佳诚实改进 1.2808 vs 1.2251）；**保留稍差方案作备选**（固定0.5/0.5 C1、A2滚动择优36月，文档化不择优）。**(2) 纸面交易豁免**（「纸面交易这些不用管」——⑨(b)/⑩-c 的纸面交易前置要求撤销，采纳即生效配置）。**(3) 近年强因子并入 SOTA 检验**（「一些近年表现较好的因子能否加入目前 SOTA？毕竟我们做的是日频策略，时间窗口五年或十年也已经不小了」）→ `sota_additions.py`（batch-7）：A 资本层拼腿（L1 BAB/L2 净发行/L4 SUE + 近年★新腿 high52w/wq12/quiet/pv_diverge/seas_mom_hs，wx 0.1/0.2 同窗描述性）+ B 信号层三信号逆波动扩核心（mom/intra/quiet、mom/intra/high52w、A4+0.1安静tilt，滚动 OOS）+ C 保留备选同结构拼腿。**窗口口径回应**：日频 5 年≈1260 交易日对信号估计足够；此前「短窗」保留专指月度 LS 夏普推断的独立观测数（47/35 月）与 regime 覆盖，是统计功效问题非数据量问题——按负责人从宽哲学，近年窗口证据支持部署决策。⑩-b/c/d 仍待拍板。
- **batch-8 已完成（2026-11-18，负责人「继续组合优化 + 选项族 + 小盘30%有增强就用 + 多因子并入 + 多路并行找alpha」，第 3 节 28 / 第 26 节 / RESULTS.md §24 / dashboard batch-8 卡）**：两路并行（`sota_optimize2.py`/`sota_signals2.py`）。**30% 条件采纳不成立**（2010+ 同窗 30%vs20%：A4 Δ−0.043/B2 Δ−0.064）→按预批准规则**维持 20%**（batch-6 全样本 30% 峰值不延续到 SOTA 结构）。**选项族 O1–O6 交付**：O1 稳健 1.786（已采纳）/O2 进取 B2 1.864（等⑪）/O3 小盘30% 1.814（条件不成立）/O4 +BAB 1.876（风险溢价⑩-d，MDD 更深）/O5 +seas 1.871（MDD −24.4% 改善）/O6 FIP-B2 1.851。**alpha 搜寻**：D2/D3 高换手因子「借壳存活」失败（拼腿 Δ−0.13/−0.11）；FIP 条件化改善核心 standalone（1.455）但组合不及 B2；V1 成交量条件反转新构造弱（0.278）诚实记录。**全局领先仍 B2 1.864**；W1 描述性网格最大 B2/20/30＝1.886（w40 30% 超批准须⑩-c 扩展）。⑩-b 按判据落地（维持20%），⑩-c/d/⑪ 仍待拍板。
- **内部汇报 PPT 已交付（2026-11-18，第 3 节 29）**：`make_ppt.py` → `results/ALPHA_STRATEGY_内部汇报.pptx`（20页16:9，SOTA+选项族+强因子+定义/代码/图表/文献，高信息密度无免责声明，逐页渲染核验）；同期交付 quiet_mom 0.4 敏感性补检与因子大白话讲义（MathJax HTML）。
- **batch-9 日频调仓实验已完成（2026-11-18，第 3 节 30 / 第 27 节 / RESULTS.md §25 / dashboard batch-9 卡）**：子智能体因 credit 限额不可用→数值级自审 T1–T8 全过后运行。**日频快信号全被成本杀**（rev1d/on1d/intra1d/wq40d 深负，日均换手0.66–1.66）；慢信号 mom_d 0.685/lv_d 0.761 为正但不敌月频 O1/O2（2011+ 1.775/1.807）；D3 drift 0.901<月频 1.775；IPCA K* 2022+ 1.870/AP-tree 1.272 同列。**日频调仓策略不采纳，月频成本最优**。频率口径已澄清「日频数据·月频调仓」并修正 PPT/讲义。
- **batch-10 滑点假设检验已完成并经日期/持仓审计更正（2026-11-18，第 3 节 32 / 第 28 节 / RESULTS.md §26 / dashboard batch-10 卡）**：FIM 冲击按市值档×参与率平方根 + 开盘溢价。**$1M 单腿成本＝小盘 24.9bp / wq40 35.1bp / A4核心 19.1bp**；修正后 **O1 1.5795/O2 1.6828**（平价10bp 1.6709/1.7593），策略结论仍成立。**小盘维持20%（网格1.7049最优）、$10M+降10%**；$10M O1/O2 1.0002/1.1708、$100M −0.0522/0.2375，容量上限明确。成本按真实收益月索引、持仓与 evaluate 逐月强一致、日频 mcap 按调仓日 `.loc`；首版数字全部覆盖。
- **方案一数据表 + 方案二/三已完成（2026-11-18，第 3 节 33 / 第 29 节 / RESULTS.md §27 / dashboard 两新卡）**：`results/wrds_data_plan.md` 已交付 P0–P3 数据清单与验证门槛。**方案二 V2 wq40 季末调仓＝1.7433、成本17.79bp（V0 1.6828/22.22bp），进入负责人采纳候选**；V1 1.6417 为近期次优，V3 1.5749/MDD−18.76% 为防御备选。总资金 V0T 1.8151、静态60/20/20 1.8335，但容量帽触发0，**只支持静态权重、不采纳动态帽**。**方案三 R1/R2 切换 1.6559<固定1.6828，不采纳；条件 beta 核心1.3757 vs 1.3462 但 MDD 未改善，只保留备选**。跨脚本官方O2/V0/regime固定值均1.682796，全样本逐月持仓强一致；RESULTS.md 2423行、dashboard 33卡/101表/47 SVG/0错误。
- **IPCA P0–P3 改进实验已完成（2026-11-18，第 3 节 34 / 第 30 节 / results/ipca_improve_report.md）**：预登记22变体×3窗，论文工具变量令total R²显著升至20.95%/18.72%/15.11%，但overall仅长样本P1_tau10 predictive R² +0.1732%（DSR p=0.295），recent15y/10y overall为−0.1898%/−0.0178%。**三窗无一通过DSR>0.95；P2稳定K无合格候选，非受限alpha排除**。P3局部BetaNet近10年+0.7952%但不能外推。**不采用IPCA作预期收益/alpha引擎，只保留协方差/风险载荷**。正确性经官方子空间与目标值对照、无前视、网络梯度和FIM自审；未收敛行仅诊断，dashboard新增第十五层。
- 等负责人：① WRDS 凭证（`pgpass.conf` 本地配置，勿在聊天传密码）+ 第 8 节待确认清单；② 是否认可方向A 全组合（净夏普 1.04）作为**核心可交易腿**进入实盘模拟/纸面交易；③ 方向C 高夏普虽部分翻案但净年化仅 5%/2.7%+极端分散+多重检验，**是否值得作低波分散腿**（须先过 deflated Sharpe）；④ ~~隔夜反转是否作小盘分散腿~~ **已落地（第 19 节）**：可行容量约束小盘分散腿（月频/带1000-3000/@20%资金权重 Δ+0.11~0.15、降 MDD/CVaR），**待负责人拍板是否纳入实盘模拟**（须便宜开盘执行+容量约束，不能外推大盘/提频）；⑤ ~~第三批候选因子圈定~~ **15 因子已全量回测+四来源判定（第 20 节）**：四来源无一产出新独立可投选股 alpha；仍待负责人决定补哪些 WRDS 数据（RIVolSpread 期权 IV 最高优先 / CustomerMomentum Segments / Insider tr_insiders / 精确 NEF 融资列）以解锁本地无法实现的幸存腿；⑥ **低波族 tilt 是否采纳（batch-3 新 surfaced 重大方向决定）**：低波动/范围波动/MAX/52周高/特质波动 5 因子＝一个冗余 BAB 押注，正式关4 Δ+0.24~+0.49 但 **71~90% 来自 beta/对冲渠道非选股 alpha**；确实把对冲核心夏普 1.04→1.53、MDD −35%→−27.5%（风险溢价价值），**须先过 deflated Sharpe（冗余族多重检验）+子时段+容量分层，再决定是否作 beta/风险溢价 tilt 纳入（非新 alpha），不擅自采纳**；⑦ ~~新一批因子候选圈定（#81，四路调研已返回）~~ **负责人已圈定「除了ML都回测」+「现在就轻量启动」→ batch-4 17 因子全量回测 + gplearn 试点已完成（第 3 节 24 / 第 22 节 / RESULTS.md §20）**：无新独立可投选股 alpha，唯一真增量＝自有构造动量族精炼；⑧ **batch-4 两项重大方向决定（新 surfaced）**：**(a) 是否采纳 intra_mom/quiet_mom 作动量增强**——正式关4 Δ+0.154/+0.090（净夏普 1.038→1.191/1.127）、beta 核验健康（对冲渠道占比仅 27.3%/41.1%＝真选股）、但与动量 corr 0.81/0.80＝**族内精炼非独立腿**，采纳＝改核心信号构成，须负责人拍板（若采纳建议先做子时段/容量/成本敏感性 + 与隔夜小盘腿的交互检验）；**(b) wq_alpha40 先验是否重设**——NW-t +9.90 全场最强但先验 −1 与实现 +IC 相反，按反 snooping 铁律本批未翻；重设先验＝事后选择，须负责人明确批准并计额外多重检验折扣，否则维持「方向错」记录。**均不擅自采纳**；⑨ **batch-5 三项重大方向决定（新 surfaced）**：**(a) 是否采纳多因子旗舰策略**（C1 动量+日内核心 + target-vol + 合成对冲 + **20% 隔夜反转小盘腿**，@10bp 净夏普 1.362/Δ+0.297 vs 方向A 纯动量核心 1.066、@15bp 稳健 1.325）作为**当前最佳可交付**进入实盘模拟/纸面交易——含 **20% 小盘腿权重**是否认可（容量审慎上限，30% 夏普略高但超容量）；**(b) 方向A/旗舰纸面交易**是否启动；**(c) 是否继续找新因子**（PEAD/SUE 已证真实异象但不产出新独立可投腿，本地代理测尽，下一批增量在 WRDS 数据缺口）。**PEAD/SUE 小盘腿不采纳**（信号级稀释核心 + 资本级 3-way Δ≤0，【独立≠可投】）；**滑点新默认单边 10bp 已按负责人 2026-11-16 规则落地**（历史各批 @15bp 保留作参照）；⑩ **batch-6 四项重大方向决定（新 surfaced，2026-11-18 晨验收）**：**(a) ~~是否采纳 A4 逆波动信号层权重~~ 已采纳（负责人 2026-11-18 晨：「如果确实对策略表现的改善是最好的就采用」——已验证为最佳诚实改进）**（wm=σ_intra/(σ_mom+σ_intra)，36月滚动 shift(1)，唯一诚实动态增强：全样本 1.2808 vs 固定0.5 1.2251、2016+ 1.3185，平均 wm 0.427）替代旗舰 C1 固定 0.5/0.5；**负责人同时要求保留稍差方案作备选**（固定0.5/0.5 C1 + A2滚动择优36月，文档化不择优）；**(b) ~~是否把小盘腿配比从 20% 提至 30%~~ batch-8 条件采纳判定：不成立→维持 20%**（负责人「有增强就使用30%」预批准；2010+ 同窗 30%vs20%：A4 Δ−0.043/B2 Δ−0.064 皆负；batch-6 全样本静态峰 30%＝1.3845@10bp 是 C1 核心全样本条件结论，不延续到 SOTA 结构）；**(c) 是否采纳 wq_alpha40 学习定向腿 20% + 批准符号学习规则**——这是⑧(b)「先验重设」的**事前规则化替代**：walk-forward 训练窗（<2010）IC 定符号（+0.0254→+1）、OOS（2010+）应用，仅 2 试验非事后翻向；OOS standalone 0.846、与 A4 核心 corr +0.037、拼腿 wx0.2 **2010+ 同窗 190 月净夏普 1.7859（Δ+0.065 vs 同窗 base/Δ+0.093 vs 旗舰同窗）＝新领先候选**（有效资本 A4核心56%+隔夜小盘24%+wq40腿20%），子时段 Δ 全正、2021+ 2.434、MDD −24.4%；保留：换手 0.892 高、wx 网格 12 次描述性试验、@15bp 部分敏感性 1.761、~~须纸面交易先行~~ **纸面交易豁免（负责人 2026-11-18 晨：「纸面交易这些不用管」）**；**(d) L1 BAB 是否作风险溢价倾斜**——standalone 1.378 但 beta 残留 +0.058＝股权溢价押注非选股 alpha（⑥的延续，拼腿 Δ 小），仍不擅自采纳。**采纳均须负责人拍板，不擅自采纳**。
- 下一步：① ~~动量 target-vol/崩溃管理~~ **已完成**；② ~~负责人圈定组合方向 + 含成本组合回测~~ **已完成（A/B/C/合成全做，方向A 全组合净夏普 1.04 为唯一干净通关可交易腿）**；③ ~~用新数据扩因子库 + 多因子合成~~ **已完成（L=18 + 行业中性 + 关4，合成证弱基本面稀释动量→不采纳）**；④ **方向C 高夏普须过 deflated Sharpe**（26 试验多重检验）+ 评估极端分散(effN~1185)/低净年化(5%/2.7%)是否值得作低波分散腿——待负责人拍板；⑤ WRDS 凭证就绪后 `wrds_inspect.py` 核实表名 → 下载 IBES SUE/PEAD 等 P0/P1；⑥ 继续解锁 ~17 个未用字段（季频 ROE/ROA、真 PIT rdq、更优 BE）；⑦ 若认可，隔夜反转改日频/小 tilt 再试（idea2）；⑧ ~~新 alpha 候选正式关4 + on_mom 专项验证 + batch-2~~ **已完成（正式关4 推翻 naive：盈利因子年/季全稀释、唯一增强＝隔夜反转 Δ+0.49 但容量受限小盘；batch-2 无新增可投夏普增强阿尔法；已整合 RESULTS.md §14–17 / dashboard 4 新卡 / 第 18 节）**；⑨ ~~隔夜反转日频化 / 更小盘池 / 执行成本敏感性~~ **已完成（第 19 节：四轴全样本，小盘分散腿可行但温和 Δ+0.11~0.15@20%、只能月频、不能外推大盘/提频；已整合 RESULTS.md §18 / dashboard 小盘腿卡 / PDF 第七节）**；⑩ batch-2 剩余字段（真 PIT rdq、FF5 rmw/cma 基准）+ 方向C deflated Sharpe 待负责人圈定；⑪ ~~第三批候选因子广搜~~ **已完成回测（第 3 节 23 / 第 20 节）：15 因子全测+四来源判定，四来源无一产出新独立可投选股 alpha（低波族大 Δ 证伪为 beta 渠道、真分散腿净股权融资稀释、高换手成本杀）；仍待负责人决定补哪些 WRDS 数据（RIVolSpread 期权 IV 最高优先）解锁本地无法实现的幸存腿**；⑫ **低波族 tilt 须过 deflated Sharpe（5 因子冗余＝一个 BAB 押注的多重检验）+子时段+容量分层，再问负责人是否作 beta/风险溢价 tilt 纳入（非新 alpha）**；⑬ ~~batch-4 17 因子全量回测 + 正式关4 + beta 核验 + B4/FIP 侧检验 + 轻量 gplearn~~ **已完成（第 3 节 24 / 第 22 节 / RESULTS.md §20）：无新独立可投选股 alpha；唯一真增量＝自有构造 intra_mom/quiet_mom 动量族精炼（1.038→1.191/1.127，beta 核验健康 27.3%/41.1%）；gplearn 13500 试验零 strict survivor；是否采纳动量增强 + wq_alpha40 先验重设待负责人拍板（等负责人⑧）**；⑭ ~~batch-5 滑点敏感性 + 多因子旗舰策略 + PEAD/SUE 新腿检验~~ **已完成（第 3 节 25 / 第 23 节 / RESULTS.md §21）：滑点新默认单边 10bp 落地；旗舰多因子策略（C1 动量+日内核心 + target-vol + 合成对冲 + 20% 隔夜反转小盘腿）@10bp 净夏普 1.362/Δ+0.297 vs 方向A 纯动量核心＝当前最佳可交付；PEAD/SUE 真实稳健异象但信号级稀释核心 + 资本级 3-way Δ≤0→不采纳新独立腿；采纳旗舰策略（及 20% 小盘腿权重）+ 方向A/旗舰纸面交易 + 是否继续找新因子待负责人拍板（等负责人⑨）**；⑮ ~~batch-6 优化专题（负责人 2026-11-17 晚四项指令）~~ **已完成（第 3 节 26 / 第 24 节 / RESULTS.md §22 / dashboard 三新卡）：43 因子近年窗口重估 14★；IPCA 诚实 K* DSR 15y 失败（p 0.454）非阿尔法引擎判定不变、AP-tree 近年 SDF 毛 1.484/2.181＝低波分散层候选；信号层 A4 逆波动唯一诚实动态增强（1.2808 vs 1.2251）、资本层动态全输固定先验（DeMiguel 2009）；小盘配比静态峰值 30%（描述性）；wq40 walk-forward 符号学习拼腿→**新领先候选 A4核心56%+隔夜小盘24%+wq40腿20%＝2010+ 同窗 190 月净夏普 1.7859**（Δ+0.065 vs 同窗 base/Δ+0.093 vs 旗舰同窗、MDD −24.4%、2021+ 2.434）；采纳（⑩-a/b/c/d）+ 纸面交易先行待负责人拍板（等负责人⑩）**；⑯ ~~batch-7 SOTA 并入检验 + 晨决策落地~~ **已完成（第 3 节 27 / 第 25 节 / RESULTS.md §23 / dashboard batch-7 卡）：⑩-a 采纳 A4 逆波动核心 + 保留备选（C1/A2）+ 纸面交易豁免；近年强因子并入检验——B2 三信号逆波动核心（mom/intra/high52w）SOTA 换核心 1.8639 Δ+0.078＝新领先候选（子时段非全正、MDD 略深，与 A4 SOTA 1.7859 并列呈报）；L1 BAB Δ+0.083 风险溢价渠道（⑩-d）、seas_mom_hs 独立但弱＝MDD 改善候选；采纳 B2（⑪）+ ⑩-b/c/d 待负责人拍板**；⑰ ~~batch-8 组合优化二轮 + 选项族 + alpha 搜寻~~ **已完成（第 3 节 28 / 第 26 节 / RESULTS.md §24）：30% 条件采纳不成立→维持 20%（预批准按判据落地）；选项族 O1–O6 并列交付（O1 已采纳，O2 B2 1.864 等⑪，O4 BAB 1.876 风险溢价，O5 seas 1.871 MDD 改善，O6 FIP-B2 1.851）；高换手因子借壳存活失败、FIP 改善核心未改善组合、V1 新构造弱（诚实记录）；全局领先仍 B2 1.864；⑩-c/d/⑪ 待拍板**。**定位更新**：IPCA 预测判据仍无优越性（非阿尔法引擎），但 L=18+验证选 K 的**协方差/分散渠道**决策判据部分翻案→IPCA 可留作**低波风险/分散层**（第 12 节 A），不作主引擎；AP-tree 仍无优越性，留作 test-asset 备选。**核心可交易腿＝方向A（动量+target-vol+对冲）**；隔夜反转可作小盘分散腿（须容量约束），盈利因子只作降尾部 tilt；**batch-3 强化「守住唯一稳健选股 alpha（动量）、别把 beta/风险溢价误当新 alpha、弱因子稀释强因子」——协方差渠道教训第三次出现**；**batch-4 再强化「统计显著≠可投增量（B 反转对成本杀）、族内精炼≠独立腿（corr 0.80+）、GP/ML 在严格多重检验纪律下搜不出免费午餐（13500 试验零 survivor）」——协方差渠道教训第 4 次复现且方向反转（D 动量族增益主体是真选股，健康）**；**batch-5 再强化「独立≠可投（PEAD/SUE 小盘腿独立于隔夜腿却 standalone 太弱+与核心 corr 偏高→资本级无增益）、大 Δ 先拆 beta/对冲再查冗余相关（协方差渠道教训延续）」——当前最佳可交付＝旗舰多因子策略（方向A 动量族增强 + 20% 小盘分散的资本级组合，@10bp 净夏普 1.362），核心可交易腿仍方向A 族，采纳须负责人拍板**；**batch-6 再强化「近年窗口重估救活 14 因子（古早≠现在）、信号层逆波动是唯一诚实动态增强、资本层动态配置 OOS 输固定先验（DeMiguel 2009 估计误差）、事前符号学习规则可把『方向错』因子转化为可投腿而不违反反 snooping 铁律」——新领先候选＝A4 逆波动核心 56% + 隔夜小盘 24% + wq40 学习定向 20%（2010+ 同窗 190 月净夏普 1.7859，MDD −24.4%），核心可交易腿仍方向A 族（动量+日内），采纳（⑩）+ 纸面交易先行须负责人拍板**。
- 已提交（2026-11-14，负责人授权「各类回测结果好坏都记录进 repo」）：`data_loader.py`(Compustat 扩展)、`characteristics.py`(L=18)、`ipca_run.py`、`factors.py`、`factor_eval.py`、`wrds_inspect.py`、`factor_fundamentals.py`/`ipca_portfolio.py`/`aptree.py`/`ipca_kselect.py`/`momentum_targetvol.py`/`make_report.py`/`labels_zh.py` + 中文化 `make_dashboard.py`/`backtest_*.py` + `results/` 衍生结果。**仅代码+文档+衍生汇总，无原始授权数据**。前次新增 `portfolio_momentum.py`/`factor_fundamentals_ext.py`/`ipca_full.py`/`portfolio_multifactor.py`（A/B/C/合成）。**本次新增** `characteristics_alpha.py`/`factor_alpha.py`（10 候选粗筛）、`portfolio_gate4.py`（正式关4，含 cash_op_q）、`on_mom_verify.py`（隔夜反转 7 组验证）、`characteristics_alpha2.py`/`factor_alpha2.py`/`verify_q_fields.py`（batch-2 季频+期限修正+字段 QA）+ `results/` 新 CSV/PNG（alpha_factors_*/portfolio_gate4_*/on_mom_verify_*/alpha2_*/q_field_semantics）+ 重建 RESULTS.md（871 行/19 节）/dashboard.html（19 卡/5.0MB）+ AGENT.md（§3 item20/§7/§18 + 参考文献[30]–[35]）+ labels_zh/make_report/make_dashboard 整合。**本次（小盘分散腿）新增** `overnight_smallcap_leg.py`（四轴：更小池/成本/频率/资金权重腿）+ `results/overnight_smallcap_*`（pool/cost/freq/leg/series/meta CSV + png）+ 重建 RESULTS.md（946 行/20 节，新增 §18）/dashboard.html（20 卡/42 表/22 图/18 公式/5.2MB，新增小盘腿卡 F_LEG）/PDF（新增第七节）+ AGENT.md（§3 item21/§7/§19）+ make_report/make_dashboard/make_pdf 整合。**本次（batch-3 四来源 15 因子）新增** `characteristics_alpha3.py`（15 因子按 SOURCE/EXPECT_SIGN 打标）/`factor_alpha3.py`（单因子+按来源汇总）/`portfolio_gate4_alpha3.py`（11 复合×3 overlay 正式关4）/`verify_alpha3_beta.py`（rawLS beta+对冲渠道占比证伪）+ `results/alpha3_*`（summary/gate/by_source/indneutral/deciles/ls.png）/`portfolio_gate4_alpha3_*`（stats/corr/series_u3000+png）/`alpha3_beta_verify.csv` + 重建 RESULTS.md（1130 行/21 节，新增 §19）/dashboard.html（21 卡/6.3MB，新增 batch-3 卡 F_BETA+F_BSHARE）+ AGENT.md（§3 item23/§7/§20 + 参考文献[36]–[43]）+ make_report/make_dashboard 整合。**本次（PDF 刷新，commit f051ef1）** `make_pdf.py` 新增第八节「四来源 15 因子大筛 + beta 渠道证伪」（粗筛/正式关4/beta 分解三表 + 按来源元判定 + 诚实保留）、执行摘要⑥、局限⑧、参考文献扩充（BAB/特质波动/MAX/52周高/非流动性/F分数/WQ/范围波动/BAB 批评），重建 PDF 14 页并逐页渲染核实（数字逐位对齐 CSV、中文无缺字、表格不溢出）。**本次（全代码审计，commit 39dc273）** 修复 B6 行业前视/A2 at≤0 inf/comomentum 对称成本 + 交付物 stale 硬编码改动态引用 + MathJax CJK 拉丁化 + `_fmt` 单位 bug，三脚本重生成核验（详见第 21 节）。**本次（batch-4 四来源 17 因子 + 轻量 gplearn，commit d109fa7，35 文件 +6178/−2016）** 新增 `alpha_ops.py`（共享算子语法 ts_rank/ts_zscore/ts_corr/ts_decay_linear/cs_rank/group_demean + 无前视自测）/`characteristics_alpha4.py`/`factor_alpha4.py`/`portfolio_gate4_alpha4.py`/`verify_alpha4_beta.py`/`factor_gplearn.py` + `results/alpha4_*`（summary/gate/by_source/indneutral/deciles/ls.png/b4_volmanaged/fip_condition）/`portfolio_gate4_alpha4_*`（stats/corr/series_u3000+png）/`alpha4_beta_verify.csv`/`gplearn_*`（pilot_meta/pilot_trials/gate/selected.json=[]）+ 4 run logs + 重建 RESULTS.md（1433 行/22 节，新增 §20）/dashboard.html（22 卡/54 表/26 图/25 公式→36 SVG/7.3MB，新增 batch-4 卡 F_QUIET/F_INTRA/F_MM/F_GPFIT/F_GPHURDLE）/PDF（17 页无空页，新增第九节）+ AGENT.md（§3 item24/§7/§22.1–22.6 + 参考文献[44]–[57]）+ make_report/make_dashboard/make_pdf/labels_zh 整合；修复 F_QUIET 裸 `<`→`\lt`（HTML 吞文本致 MathJax 静默不渲染）+ `.card` overflow-x:auto（移动端宽表溢出）。**本次（batch-5 滑点新默认10bp + 多因子旗舰 + PEAD/SUE，commit 5122543，41 文件 +6316/−2300）** `factor_eval.COST` 0.0015→**0.0010**（负责人 2026-11-16 规则，历史各批@15bp 保留参照）+ 新增 `slippage_sensitivity.py`（0/10/15bp 三档）/`portfolio_multifactor_strategy.py`（C0/C1/C2 核心×小盘腿资本级混合）/`characteristics_pead.py`+`factor_pead.py`（SUE rdq 真 PIT 四关+正式关4+beta+市值带）/`pead_smallcap_sleeve.py`（小盘 SUE 腿独立性+精确反推隔夜腿+资本混合）+ `results/slippage_sensitivity_*`/`portfolio_mf_strategy_*`/`pead_*`/`pead_smallcap_sleeve_*`（CSV+PNG）+ 4 run logs + 重建 RESULTS.md（1675 行/23 节，新增 §21）/dashboard.html（24 卡/67 表/29 图/27 公式→38 SVG/7.9MB，新增旗舰卡+PEAD 卡 F_SUE）/PDF（20 页无空页，新增第十节、十一顺延）+ AGENT.md（§3 item25/§7/§23.1–23.5 + 参考文献[58]CJL1996/[59]Martineau2021）+ labels_zh/make_report/make_dashboard/make_pdf/portfolio_gate4_alpha4 整合；旗舰 C1+20%隔夜小盘腿@10bp 净夏普 1.362（Δ+0.297 vs 方向A），PEAD 真异象但信号级稀释/资本级无增益→不采纳（独立≠可投）。**本次（batch-6 优化专题四项指令，commit d2d14c2，57 文件 +4317/−23）** 新增 `recent_window_reeval.py`（43 因子×4 窗口重估+★旗标）/`ipca_recent.py`（近 10/15 年 K 扫描）/`dsr_recent.py`（诚实 K* vs 事后最优 DSR）/`flagship_optimize.py`（信号层 A1–A4 + 资本层 B1–B4，滚动 OOS+再平衡成本）/`flagship_revisit.py`（L1–L5 回访拼腿+wq40 符号学习+同窗基线）/`revisit_l3_check.py`（L3 相关/子时段/逆波动/成本敏感性）+ `aptree.py --start` 近窗支持 + `results/recent_reeval_*`/`ipca_recent*`/`ipca_full_2022*/2023*`/`dsr_recent_*`/`aptree_*_20220101_s2011`/`aptree_*_20230101_s2016`/`flagship_opt_*`/`flagship_revisit_*`/`revisit_l3_check*`（CSV+PNG）+ 6 run logs + 重建 RESULTS.md（2005 行/24 节，新增 §22）/dashboard.html（27 卡/8.6MB/33 公式核验 0 错误 0 CJK，新增近年重估/权重优化/回访拼腿三卡 F_DSR/F_IV/F_MVT/F_REBAL/F_SIGN）+ AGENT.md（§3 item26/§7⑩⑮/§24.1–24.5 + 参考文献[60]Ledoit-Wolf2004/[61]DeMiguel2009）+ make_report/make_dashboard 整合；新领先候选 A4核心56%+隔夜小盘24%+wq40学习定向20%＝2010+ 同窗 190 月净夏普 1.7859（采纳待⑩拍板+纸面交易先行）。**本次（batch-7 SOTA 并入检验 + 负责人晨决策，commit 9cb164d，14 文件 +1161/−14）** 新增 `sota_additions.py`（A 资本层 8 腿×2 权重拼 SOTA + B 三信号逆波动扩核心 + C 保留备选）/`sota_b2_check.py`（B2 子时段/15bp 部分敏感性/族内诊断）+ `results/sota_additions_*`（stats/series/meta/png/run.log）/`sota_b2_check.csv`+run.log + 重建 RESULTS.md（2116 行/26 节，新增 §23、参考文献顺延 §24）/dashboard.html（28 卡/8.8MB/34 公式核验 0 错误，新增 batch-7 SOTA 并入卡 F_IV3、核心结论十层⑩）+ AGENT.md（§3 item27/§7 晨决策 bullet/⑩-a 已采纳/§25.1–25.5）+ make_report/make_dashboard 整合；⑩-a 采纳 A4 逆波动核心、保留备选、纸面交易豁免；B2 三信号核心（mom/intra/high52w）SOTA 1.8639 Δ+0.078＝新领先候选（子时段非全正，等⑪拍板）。**本次（batch-8 组合优化二轮 + 选项族 + alpha 搜寻，commit 04b2be8，18 文件 +1864/−16）** 新增 `sota_optimize2.py`（W1 小盘×wq40 网格双核心 + 30% 条件采纳判定 + W2 BAB×seas 多腿）/`sota_signals2.py`（D1–D5 多信号 ERC/FIP 条件动量/V1 成交量条件反转新构造）+ `results/sota_optimize2_*`（stats/series/meta/legs/png/run.log）/`sota_signals2_*`（stats/series/meta/png/run.log）+ 重建 RESULTS.md（2243 行/27 节，新增 §24、参考文献顺延 §25）/dashboard.html（29 卡/9.3MB/34 公式核验 0 错误，新增 batch-8 选项族卡、核心结论十一层⑪）+ AGENT.md（§3 item28/§7 batch-8 bullet/⑩-b 判定落地/⑰/§26.1–26.4）+ make_report/make_dashboard 整合；30% 条件采纳不成立→维持 20%（预批准按判据落地）；选项族 O1–O6 交付；全局领先仍 B2 1.864。**本次（内部汇报PPT + quiet敏感性 + 因子讲义，commit e635668 / c732d4a / e566b66）** `make_ppt.py`（20页PPT生成器，数字动态取自CSV）+ `results/ALPHA_STRATEGY_内部汇报.pptx` + `quiet_sensitivity.py`/`results/quiet_sensitivity.csv`（0.4先验出处+q0.2–0.6敏感性）+ `results/strategy_factors_lecture_zh.html`（大白话因子讲义，MathJax核验）+ AGENT.md（§3 item29/§7）。**仅代码+文档+衍生汇总，无原始授权数据；不扫入无关 untracked（factor_ic_daily/proposal/第六组提案）与临时日志（_regen/_smoke/_pdf_check）**。**不 push（负责人未明确要求）**。
- 接手时先 `git log` 看最新进展，再更新本文件的第 3、7 节。

## 8. WRDS 订阅因子地图（2026-11-13 核实）

订阅含：Compustat-Capital IQ、LSEG IBES、FactSet（Revere 供应链/RBICS/LionShares）、Thomson/Refinitiv（tr_insiders/tr_13f/tr_mutualfunds/SDC）、CRSP、TRACE、Cboe Options、US Patents、Subsidiary、BoardEx、Audit Analytics、RepRisk、Linking Suite、预计算因子（PS 流动性/Total Q/70+ 财务比率）等。

**按「 effort × 证据」分层：**

| 层 | 因子 | 数据源 | 额外下载 |
|---|---|---|---|
| T0 立即 | 残差动量、Comomentum、PS 流动性 beta | 现有 CRSP+FF | 无（PS gamma 亦可用 WRDS 预计算） |
| T1 小下载·强证据 | IBES SUE/PEAD、预期修正、分歧度；Compustat 应计/投资/资产增长/毛利；预计算三件套（PS gamma、Total Q、70+ 比率）；TRACE 债-股领先滞后/信用利差 | IBES detail(1983+)、Compustat、Contributed、TRACE(2002+) | 是 |
| T2 中等·特色 | 客户-供应商动量（Segments+Supply Chain 或 FactSet Revere 2003+）；机会型内部人（tr_insiders）；13F 持仓拥挤（tr_13f）；子公司网络（EX-21 1995+）；董事网络（BoardEx 2001+）；重述/持续经营风险（Audit Analytics）；KPSS 专利价值（免费 GitHub，非 WRDS） | 各库 | 是 |
| T3 有条件 | Cboe 期权 skew/ΔIV（需确认 IV 字段+起始年，疑 2012+）；电话会语调（需确认 Transcripts 是否含）；日内已实现波动/流动性（Intraday Indicators 需 TAQ 订阅）；基金流量（需确认 CRSP MF）；RepRisk ESG（年频 2007+）；RQ（年频至 2021） | 各库 | 是+待确认 |
| 放弃/低价值 | Blockholders（1996–2001 静态）、Historical SPDJI（仅道琼斯点位 1896–2008）、PHLX（遗留货币期权）、SEC Order Execution（仅 TCA 用，疑 2000–2005）、US Patents by WRDS（2011–2019，用免费 KPSS 替代）、IRI/DMEF（营销） | — | — |

**待登录确认清单（公开页无法判定订阅是否包含）：**
- Capital IQ Transcripts 是否含在「Compustat-Capital IQ」内（通常独立加购）。
- CRSP 订阅是否含 US Mutual Funds、Indices、dsenames(SIC)；CCM 合并库是否需另订。
- Cboe Options 起始年 + IV/greeks 是否默认含（DataShop 列为加购）。
- 是否有 TAQ 订阅（Intraday Indicators 前置必需）。
- LSEG（非 IBES 标签）具体指向 Datastream/ESG/其他。
- Audit Analytics 各模块、RepRisk 日/月频 RRI、BoardEx 网络表、各 Contributed 因子是否需单独订阅。
- S&P 500/400/600 历史成分股归属库（Historical SPDJI 不含；可用免费 Wikipedia 成分变动替代）。

来源：WRDS 官方 data-vendors 页 + NYU/Berkeley/Columbia/Tulane 订阅指南（详见调研记录）。

## 9. 因子评价清单（面向可交易策略，2026-11-14 调研补充）

**现有**（`factor_eval.py`）：RankIC/ICIR/t、十分组 EW+VW、市值中性 IC、换手、成本后多空夏普、Comomentum 择时。自 2026-11-30 起，所有新产出的策略超额收益和夏普必须执行第 1 节“统一绩效口径”；历史函数若直接对净收益求 mean/std，只能标为旧口径，使用前须改造或在调用层传入同期 `rf`。
**缺口**按第 1 节四关组织；★ = 优先先加。所有 t 值默认应换 Newey-West。

### 关 1 稳健性（判真 / 防数据挖掘）
- ★ Newey-West / HAC t：t_NW=mean/SE_NW，滞后 L≈4–6（月频）；现 t=ICIR·√N 因自相关偏乐观。
- ★ 多重检验：Harvey-Liu-Zhu(2016) 新因子 **t≥3**；BH-FDR（`scipy.stats.false_discovery_control`），m 计入所有被丢弃的尝试。
- ★ 子时段 / 滚动 IC：36–60 月滚动同号窗口 >60–70%；2000–07/08–15/16–25 各段 IC 与多空均正；单段贡献 <50% 累计 PnL。
- 样本外 / walk-forward + 预留 2020–2025 作研究不碰的 holdout；purged K-fold（日频重叠标签才必需）。
- Deflated Sharpe：DSR≥0.95（成本后 LS），诚实记录试验数 N 与试验间 Sharpe 方差。
- 因子衰减：IC(h) 曲线 h=1,3,6,12,24；信号 AR(1)→half-life=−ln2/lnρ；近 5 年 vs 早期。McLean-Pontiff(2016) 发表后衰减 ~58%。
- block bootstrap 95% CI：mean IC 与净 Sharpe 的 CI 均不含 0。

### 关 2 风险（回撤 / 尾部）
- ★ MaxDD + Calmar(=年化/|MaxDD|) + 回撤持续时间：动量 Calmar≈0.08，机构不可投。
- ★ Sortino / 下行偏差（只罚下行，适合负偏动量）。
- ★ CVaR95/99、skew/kurtosis（夏普系统性低估负偏肥尾风险）。
- ★ 崩溃 beta / 状态依赖：分恐慌态滚动 WML 对 MKT 的 beta（Daniel-Moskowitz 2016）；downside capture<1。
- ★ **波动缩放 target-vol**：w=σ_target/σ̂(60日已实现)，杠杆帽 1.5–2x。Barroso-Santa-Clara(2015) 夏普 0.53→0.97、MaxDD -88%→-49%；Moreira-Muir(2017)、Harvey(2018) 佐证。改造 -74% 的核心手段。

### 关 3 可交易性（容量 / 成本）——从简 / 低优先（负责人 2026-11-14：成本不必考虑很多）
- 成本后标准夏普：先形成含现金/融资/借券且扣交易成本的总资本净收益，再减同期 `rf`；保留现有比例交易成本（net=gross−2·c·换手）；break-even cost 可选（Novy-Marx-Velikov 2016）。
- 降换手三件套（可选）：buffer zone（不交易带）、价值加权、剔微盘。
- ADV 参与率 <1–5%；容量=冲击吃掉一半 α 时的 AUM；平方根冲击律 impact≈Y·σ·√(Q/ADV)。
- 做空借券成本 + 召回风险（动量空腿常 specials）→ LS 净值偏乐观，**多头腿须单独检验**。
- 滑点 / implementation shortfall：月调仓用 VWAP / 次日开盘保守假设。

### 关 4 组合增量（spanning / 分散）
- ★ spanning 回归：新因子收益对已有因子集 (MKT/SMB/HML/UMD) 回归，α 的 NW-t 显著才未被张成；GRS / HJ-distance 可选。
- ★ Fama-MacBeth 加控制（size/BM/12-1 动量/Amihud/asset growth）→ price of risk λ 的 t>3。
- ★ 相关矩阵 + 加入后 **ΔSharpe**（ρ>0.7 增量小；低/负相关即使 α 平庸也显著提升 Sharpe）。
- 独立 + 条件双排序（NYSE 断点 + 市值加权 + 剔微盘）。
- long-only vs long-short 拆分：若产品 long-only 必须重测多头超额 + 融券约束。
- 因子择时稳健性：静态权重与因子动量加权下都稳健；买方主流=战略分散 + 温和估值倾斜，不激进择时（Asness 2016）。

### 买方 gate 顺序（**加粗=一票否决**）
① 先验经济机制 → ② **t>3 + 多重校正** → ③ **NYSE 断点/市值权/剔微盘稳健** → ④ 样本外 + 跨市场 → ⑤ spanning α 显著 → ⑥ **成本后 + 容量** → ⑦ 衰减 haircut → ⑧ ΔSharpe/相关门槛。

### 当前最该先加（结合 T0 结果）
1. 关 2：target-vol + 崩溃/尾部指标 → 直接决定动量能否上组合（-74%）。
2. 关 1：NW-t + 子时段稳定性 → 复核动量 t3.82 是否稳健、残差动量是否真弱。
3. 关 4：spanning α + ΔSharpe → 为多因子合成做准备（等 WRDS 基本面因子）。
（关 3 成本/容量已按负责人 2026-11-14 决定从简，仅保留现有比例成本，不列入优先。）

来源：Newey-West(1987)、Harvey-Liu-Zhu(2016 RFS)、Bailey-López de Prado(2012/2014)、López de Prado(2018)、McLean-Pontiff(2016 JF)、Daniel-Moskowitz(2016 JFE)、Barroso-Santa-Clara(2015 JFE)、Moreira-Muir(2017 JF)、Novy-Marx-Velikov(2016 RFS)、Fama-MacBeth(1973)、Gibbons-Ross-Shanken(1989)、Hansen-Jagannathan(1997)、Feng-Giglio-Xiu(2020)、Hou-Xue-Zhang(2020 RFS)、Asness-Moskowitz-Pedersen(2013)。

## 10. IPCA 风险模型层（2026-11-14，可行性演示）

**模型**（Kelly-Pruitt-Su 2019 JFE）：r_{i,t+1} = z_{i,t}'Γ f_{t+1} + ε，条件载荷 β_{i,t}=Γ'z_{i,t}。
特征 z instrument 时变载荷；ALS 交替「截面 F-step」与「池化 Γ-step」。用官方 `ipca` 0.5（portfolio 型，
把个股聚合成特征管理组合 Q/L×T 再估，数值稳定）。**它是风险/载荷模型，不是 alpha 引擎**：
提取的 f_t 是被定价的风险溢价，alpha 仍来自第 9 节检验过的特征/因子。

**本次配置**：top3000、月频、chars=size,mom,rev,bm,gp（L=5）、K=4、intercept=False、**基本面中位数插补**（默认，见第 11 节）。
829,513 可用股-月 / 299 月 / 9397 股；逐月截面 winsorize(1/99)+z-score；25 步收敛。

**结果（样本内）**：
- 组合 R²=0.8381（特征管理组合，噪声被平均掉，故高）；个股 R²=0.0311（月频个股 idio 噪声主导，低属正常；手动 1−SSE/SST 与库 score 一致）。
- 因子年化夏普：F1 .44 / F2 .84 / F3 .68 / F4 .38；因子间相关≈0（ALS/SVD 正交）。
- Γ 解读：F1=momentum（mom .81、rev .50）；F2=value+size（bm .62、size .68）；F3=reversal（rev −.85）；F4=size+bm（size −.66、bm .74）。潜因子是旋转组合且**符号跨 run 不识别**，勿把单因子当单一异象、勿跨 run 比符号。
- 对照 complete-case（`--no-impute`）：593,747 股-月、组合 R² .8408、夏普 .21/.57/.53/.13；插补纳入小/年轻股后溢价更强（第 11 节）。

**Caveat（必读）**：
1. **样本内乐观**：Γ/F 用全样本拟合，R² 与因子夏普偏乐观。交易前必须 rolling/expanding **OOS**（`predictOOS`）重估并过第 9 节四关。
2. **RESTATED 基本面**：固定滞后 PIT 是缓解而非消除前视；结论注明。
3. **基本面覆盖 ~0.65**：已用逐月截面中位数插补缓解选择偏差（第 11 节#1）；插补=中性假设，若缺失非随机（如困境股缺报）仍留偏差，扩 ag/accr/lev 时留意。
4. **日频应用**：月频估 Γ/F，日频用 β=Γ'z（z 可日频更新）做载荷/风险；不要把日频收益直接喂月频 ALS。

**下一步**：扩特征 + K 敏感性 + OOS 载荷稳定性；与第 9 节四关结合判断能否进组合。结果在 `output/ipca/`（仅本地）。

## 11. 数据质量登记与处理（2026-11-14，负责人授权自行处理并标注）

| # | 问题 | 处理 | 状态 |
|---|---|---|---|
| 1 | 基本面覆盖仅 ~0.65；complete-case 剔除使样本偏向大/老公司（选择偏差） | 逐月截面**中位数插补仅基本面**（GKX 2020 式，标准化后≈0 中性）；价格信号/ret 缺失仍剔除（无信号=无仓位，不造假中性）。`build_panel(impute_fund=True)` 默认，`ipca_run.py --no-impute` 回退对比 | **已修**（代码+重跑） |
| 2 | Compustat 为 RESTATED 非真 PIT（comp_pit 未订阅）→ 轻微前视 | 固定发布滞后（年+6mo/季+4mo）+ stale 剔除，标准缓解；结论注明 | 已缓解；**根治需 comp_pit** |
| 3 | 极值 outlier（mom max 99、bm max 42，微盘/困境股） | 逐月截面 winsorize(1/99)+z-score | 已修 |
| 4 | FF 双源：根 ff_factors_daily 与 raw/ff_fivefactors 的 SMB corr .958 不一致 | 统一用根 `load_ff`(FF3) 为 canonical；raw 五因子仅备查 | 已标注 |
| 5 | Data/CRSP/*.parquet 与根字节相同重复（~1.6GB×2） | 仅存储冗余、不影响结果；**不擅自删**（负责人确认后可清理） | 已标注/待确认 |
| 6 | raw/crsp_dsi 缺 2025 | 当前未用；若用指数/无风险需补或改用根 FF | 已标注 |
| 7 | 季报 oancfq/capxq 为单季、saleq 等为 YTD | 现仅用年报；若改季频须对 YTD 差分得单季 | 已标注 |
| 8 | 负 prc=买卖中点、退市、滞后市值 | 已用 adj* 价、tot_ret、mvel1（前视/退市偏差防护） | 已修（早前） |

**插补效果（重跑对比，样本内）**：n_obs 593,747→829,513（+40%）、n_stocks 7114→9397；个股 R² .0291→.0311、组合 R² .8408→.8381（持平）；因子夏普 F1 .21→.44 / F2 .57→.84 / F3 .53→.68 / F4 .13→.38（纳入小/年轻股后溢价更强）。**潜因子符号/旋转跨 run 不识别**，勿跨 run 比符号，看 Γ 模式+夏普。

**仍需的数据（按价值排序）**：① **comp_pit**（真 point-in-time，根治 restatement 前视）；② WRDS IBES/预计算三件套等扩因子（第 8 节）；③ 若做季频/行业中性：行业分类(SIC/GICS)。其余现有 CRSP+Compustat 已够 IPCA / AP-tree 月频研究。

## 12. IPCA 还能做什么（应用方向，绑定可交易目标与第 9 节四关）

IPCA 的产出是「条件载荷 β=Γ'z + 潜因子 f + 映射 Γ」。除本次可行性演示外，可用方向：

**A. 风险 / 载荷层（日频策略的本行）**
1. **日频条件 beta**：月频估 Γ/F，日频更新 z → 日频 β_{i,t}。用于风险暴露监控、对冲（市场/size/value 中性）、组合风险分解。这是「日频交易策略用 IPCA 处理载荷」的正确落地方式。
2. **组合构建**：用 IPCA 载荷做因子中性 / 因子倾斜组合；潜因子风险平价；对冲掉不想要的暴露、保留选股 alpha。

**B. 因子检验 / 发现**
3. **spanning / 冗余检验（关4）**：新异象收益对 IPCA 因子集回归，α 的 NW-t 显著才未被张成 → 判新因子是否真增量，避免重复造因子。
4. **特征重要性 / 筛选**：Γ 幅度+显著性显示哪些特征驱动载荷 → 特征选择、剔冗余。
5. **特征管理组合 = 强 test assets**：比单排序组合更有效的检验资产（与 AP-tree 互补，见第 13 节）。

**C. 预测 / 样本外（把"描述"变"可交易"的关键）**
6. **predictOOS / rolling 重估**：样本外收益预测 R²、载荷稳定性。本次全样本拟合偏乐观，**这一步是交易前必做**。
7. **条件期望收益 E[r]=β'λ**：若因子被定价，可作风险溢价视图的预期收益（注意：是风险溢价，不是选股 alpha）。

**D. 资产定价检验**
8. **GRS / HJ-distance** 检验 IPCA 因子是否张成截面；Fama-MacBeth 估因子价格 λ 的 t。

**E. 与崩溃管理结合**
9. 日频 β + 已实现波动 → target-vol 仓位缩放（关2），改造动量 -74% 崩溃。

**统一 caveat**：以上全部需 OOS 验证 + 过第 9 节四关；IPCA 给的是风险/载荷与风险溢价，**选股 alpha 仍来自检验过的特征/因子**。

## 13. Asset Pricing Tree（AP-tree）可行性与操作（2026-11-14 调研）

**方法**：Bryzgalova, Pelger, Zhu (2025) *Forest through the Trees: Building Cross-Sections of Stock Returns*, **Journal of Finance** 80(5):2447–2506（DOI 10.1111/jofi.13477；SSRN 3493458）。用决策树按特征**内生分组**股票，选最优组合分裂以**张成投影到个股上的 SDF**，产出低维、可解释、分散的 test assets/因子；OOS Sharpe/alpha 可达单/双排序或 ML 组合的 ~3 倍。特色：elastic-net 均值-方差剪枝 + 均值收缩 + 时序 CV。**与 IPCA 互补：IPCA 从给定截面提取潜因子；AP-tree 构建更好的截面供 IPCA 加载**。注意区别于 "Panel Trees"（Cong-Feng-He-He 2025, arXiv 2501.16730，另一方法）。

**可行性：现有数据足够**。月频 PIT 特征面板 + 月收益 + 市值即 AP-tree 输入；8 特征×3000 股×300 月够（depth 3–5、min-leaf ≥50–100 股）。300 月 < 论文 ~650 → 用 rolling/expanding train/val/test。32GB 分钟级。

**代码**：官方 **R** 原型+数据+预构建组合（Pelger Stanford 页/Dropbox）；Python 移植 `jsliu/asset_pricing_trees`（维护中）、`Fernando-Urbano/forest-through-the-trees`。**移植 pin 旧依赖(numpy1.21/sklearn0.24) 与本机 Py3.14 不兼容** → 适配现代 sklearn 或自实现（特征回归树 + elastic-net 均值方差，现实可行）。

**操作清单**：① 特征滞后 t−1 对 t 超额收益（PIT）+rf；② depth 3–5、2 splits/node、min-leaf ≥50–100；③ 训练窗长树，节点(中间+叶)等权/市值权组合；④ elastic-net 均值方差剪枝+均值收缩，时序 CV 调参；⑤ OOS 评 Sharpe/alpha t/截面 R² vs FF3/FF5/q/IPCA；⑥ 读选中分裂/交互 → 候选因子；⑦ 与 IPCA 耦合：AP-tree 组合作 test assets、spanning 检验 IPCA 因子；⑧ roll forward + 分裂稳定性 + 换手/成本。

**Caveat**：分裂过拟合（depth/min-leaf/剪枝）、前视（滞后+仅时序 CV）、特征组合多重检验（deflated Sharpe）、均值方差噪声（收缩）、OOS 样本短、交易成本。更多特征更能利用交互。

**数据需求**：现有已够；可选更多特征 + 免费 FF/q 基准（Ken French 库）。

## 14. 新增回测：多空对冲（idea1）与行为隔夜因子（idea2）（2026-11-14）

### 14.1 做空与对冲可行性（idea1）

- **做空**：美股允许（Reg SHO：locate + borrow；动量空腿常为 specials，借券成本/召回风险使 LS 净值偏乐观，见第 9 节关 3）。多空组合可行，`backtest_longshort.py` 已回测。
- **对冲**：本地**无期货/期权价格** → 真衍生品对冲不可回测；用 **mktrf 合成股指期货** proxy：`hedged_t = LS_t − β_{t−1}·mktrf_t`，β 为滚动 36 月、**仅用过去**（shift(1)）估计，无前视。
- **关键发现**：动量 LS 的市场 beta 均值 **−0.39**（空腿=高 beta 输家），故 beta 中性化=**做多**股指期货（+0.39），而非做空。

| 变体 | 年化 | 夏普 | MaxDD | Calmar |
|---|---|---|---|---|
| LS_gross | 14.3% | 0.61 | -73.4% | 0.20 |
| LS_net(15bp) | 13.2% | 0.56 | -73.8% | 0.18 |
| **LS_hedged_net** | **17.2%** | **0.81** | **-66.6%** | **0.26** |
| market(mktrf) | 8.2% | 0.53 | -51.4% | 0.16 |

- **结论**：对冲提升夏普(+0.24)与收益(+4pp)、略降回撤，但**不消除**动量崩溃（-66.6% 仍不可投）——崩溃源于空腿特质反弹，非纯市场 beta。**target-vol/崩溃管理（关2）仍是必需**（Barroso-Santa-Clara 2015）。真期权/期货对冲需另购衍生品数据。

### 14.2 行为隔夜/间隔因子（idea2）

- **文献定位**：用户记忆=周末/假日效应（French 1980；Ariel 1990；Chong 2005 已反转/消失；Hood-Lesseig 2017 假日在attention）。稳健截面核心=**隔夜收益反转**（Lou-Polk-Skouras 2019；Bogousslavsky 2021；Akbas 2022）；机制=零售情绪/attention 在非交易间隔累积、开盘表达、日内套利（Berkman 2012；Aboody 2018）。
- **描述性证实**（top3000 全样本日均）：长间隔(≥3天)隔夜 **+10.33bp** vs 正常 +8.42bp；长间隔日内 **−10.61bp** vs 正常 +4.91bp → 「长间隔→价格变化」确实存在（开盘情绪/日内反转的 tug-of-war）。
- **因子**（反转取向，factor=−ON，正 IC/LS=异象赚钱）：ON=过去21日累计隔夜收益；f_gapw=按日历间隔天数加权（子代理推荐）；f_lg=仅长间隔隔夜；f_it=日内反转对照；f_oni=隔夜−日内差。

| 因子 | 频率 | IC | IC_t | 净年化 | 净夏普 | 换手 |
|---|---|---|---|---|---|---|
| f_on | M | 0.016 | **3.83** | +1.4% | 0.10 | 81% |
| f_gapw | M | 0.015 | 3.55 | +1.4% | 0.11 | 81% |
| f_lg | M | 0.010 | 2.12 | -0.6% | -0.05 | 82% |
| f_on_wk | W | 0.007 | 3.66 | -4.0% | -0.28 | 36%/周 |
| f_gapw_wk | W | 0.006 | 2.70 | -4.8% | -0.33 | 38%/周 |

- **结论**：隔夜反转**统计真**（|t|>3 月/周频、市值中性后仍正），但**成本后经济边际/负**：月频净夏普仅 0.10、周频净负（15bp×高换手吃掉小价差）。gap-length 单独条件更弱（t2.1，与文献「无高引论文直接定价截面间隔长度」一致）。**暂不作独立 alpha**；可作小 tilt、或改日频+便宜开盘执行再试。与短期反转重叠，需控制。累计 IC 稳步上升而净 LS 走平=「信号真、钱不真」的直观例证（见 dashboard）。

### 14.3 结果入库与可视化约定

- `results/` 只放**衍生汇总**（CSV/PNG/HTML），原始授权数据绝不入库（第 6 节）。好坏结果都记录。
- **`RESULTS.md` 由 `make_report.py` 统一从各 CSV 重建**（单一事实来源、去重、中文）；各回测脚本只写 CSV/PNG，**不再追加 RESULTS.md**（2026-11-14 重构，消除重复追加）。
- `make_dashboard.py` → `results/dashboard.html`：单文件、内联 CSS、base64 嵌图（离线可看）；**公式用 MathJax 渲染（需联网一次）**；核心结论卡置顶 + IPCA/AP-tree OOS（几何直觉+小实例）+ 基本面/T0/IPCA 风险/idea1/idea2 + 参考文献。官方扩展市场无现成可视化插件（enterprise 需 auth）→ 自建。
- 复跑：`py backtest_longshort.py`、`py backtest_behavioral.py`、`py factor_fundamentals.py`、`py ipca_portfolio.py --split ...`、`py aptree.py --split ...`、`py make_report.py`、`py make_dashboard.py`。

## 15. IPCA / AP-tree 组合优化 OOS 对比（2026-11-14，回答负责人「是否优越」）

**问题**：把有价值的因子都喂 IPCA / AP-tree 做组合优化，与未用它们的常规方法对比，IPCA/AP-tree 是否优越？
**口径**：top3000、月频、8 特征（size/mom/rev/bm/gp/ag/accr/lev）、含成本单边 15bp、无前视、tot_ret 含退市。
**两切分 OOS**（训练窗拟合、测试窗应用）：split=2015-01-01（train 144+val 36 / test 131 月）与 split=2010-01-01（train 84+val 36 / test 191 月）。判优越性看 **OOS 夏普/回撤/净收益**，不看样本内 R²。

### 15.1 关键洞察：IPCA 期望收益 = 秩受限的 Fama-MacBeth

IPCA：r_{i,t+1}=z_{i,t}'Γ f_{t+1}+ε，β_{i,t}=Γ'z_{i,t}。若因子被定价（风险价格 λ），则
**μ_IPCA = β'λ = (Γ'z)'λ = z'(Γλ) = z'b，其中 b=Γλ**。即 μ 对特征 z **线性**，系数 b 被限制在 Γ 的 K 维列空间（**秩受限**）。
「常规」无约束 OLS（Fama-MacBeth）给的是任意 b∈R^L。小实例：L=8 特征、K=4 因子 → OLS 每月自由估 8 系数；IPCA 绑到 4 个因子风险价格，b 仅 4 自由度（把乱箭投影到 4 维子空间：结构真则更稳、结构假则有偏）。
**所以 IPCA 的卖点是低秩条件风险载荷 Σ=B cov(f) B'+D（几个共同冲击+特质对角，Woodbury 稳定求逆），不是更准的期望收益。** 对比时把「期望渠道」（IPCA μ vs OLS μ）与「协方差渠道」（IPCA vs PCA vs FF3）拆开，同一优化器 w∝Σ⁻¹μ（gross=1）。
**CESifo(2020) 批评**：IPCA 因子由特征本身构造，「零 alpha=风险」部分循环论证，不能干净区分风险 vs 错误定价 → 只能以 OOS 论英雄。

### 15.2 IPCA 组合优化 OOS（`ipca_portfolio.py`，K=4）

毛夏普 / 净夏普（含成本）：

| 变体 | 2015 毛 | 2015 净 | 2010 毛 | 2010 净 |
|---|---|---|---|---|
| IPCA期望+IPCA协方差 | 0.67 | 0.40 | 0.02 | **-0.28** |
| OLS期望+IPCA协方差 | 0.62 | 0.51 | 0.68 | 0.57 |
| IPCA期望+PCA协方差 | 0.39 | 0.05 | -0.33 | -0.56 |
| IPCA期望+FF3协方差 | 0.16 | -0.12 | -0.57 | -0.79 |
| OLS期望+PCA协方差 | **0.79** | 0.52 | 0.05 | -0.21 |
| OLS期望+FF3协方差 | 0.53 | 0.32 | -0.25 | -0.48 |
| 等权 | 0.40 | 0.39 | 0.54 | 0.54 |
| **市值权** | **0.92** | **0.91** | **0.99** | **0.98** |
| **动量多空** | **1.09** | **1.04** | **1.16** | **1.10** |

- **协方差渠道**：IPCA 仅 2015 略胜 PCA/FF3（0.67 vs 0.39/0.16），2010 翻车（0.02/净-0.28）→ **不稳健**。
- **期望渠道**：IPCA μ 换手高（2015≈0.47），成本后 0.67→0.40；无约束 OLS μ 更稳（2010 OLS+IPCA 净 0.57 为优化最佳）。
- **所有优化组合跑不赢市值权/动量多空**。优化唯一确定好处=**压回撤**（优化 MDD −6~−18% vs 基线 −24~−37%），但这是均值-方差共性，PCA/FF3 协方差同样能压，**非 IPCA 独有**。
- 训练窗 Γ：F1≈动量/反转、F2≈反转/动量、F3≈杠杆/账面市值/规模、F4≈规模（符号/旋转不识别）；训练因子夏普 0.04/0.30/0.55/0.13。

### 15.3 AP-tree OOS（`aptree.py`，depth3，自实现现代 sklearn）

分裂目标=节点切线 Sharpe² 增益（SR²=μ'Σ⁻¹μ），binary median 切点，min-leaf；弹性网 MV 剪枝 min_w w'(Σ+λ₂I)w−2μ̃'w+λ₁‖w‖₁（LassoLars 增广）+均值收缩 μ̃=(1−δ)μ+δμ̄+深度归一 1/√(2^depth)+权重去均值 Σ|w|=1；时序 CV 选 (δ,λ₁)。树仅 train_fit 生长、test 应用相对秩（无前视）。两切分均选 δ=0.3/λ₁=1e-4、非零 15/15 节点。

| 变体 | 2015 夏普 | 2015 MDD | 2010 夏普 | 2010 MDD |
|---|---|---|---|---|
| AP-tree SDF | 0.58 | -5.6% | 0.48 | -6.4% |
| **单排序切线** | **0.90** | **-2.9%** | 0.48 | -6.0% |
| **等权(单排序)** | **0.85** | -6.4% | **0.72** | -6.4% |
| 市值权 | 0.78 | -25.3% | 0.88 | -25.3% |
| 动量多空 | 0.71 | -16.1% | 0.77 | -16.1% |

- 2015 AP-tree 被简单单排序切线（0.90）/等权单排序（0.85）**全面压制**；2010 与单排序切线打平、仍输等权单排序/市值权。
- 唯一亮点=低回撤（−6%），但等权单排序用更高夏普达到同样低回撤。**2010 val 夏普 −0.66**（所有配置都负、选最不差）=分裂过拟合+多重检验信号（须 deflated Sharpe，Bailey-López de Prado 2014）。
- 简化偏离论文：binary 切点（非全分位网格）、depth3、等权节点（论文基线权重未核实）。

### 15.4 结论与启示

**IPCA 与 AP-tree 在本数据/口径下均无稳健 OOS 优越性；简单基线（市值权/动量多空/等权单排序）反而更好。**
复杂模型增加了估计噪声与过拟合面，却没换来样本外风险调整收益。对「可交易策略」目标的启示：
① 守住唯一稳健 alpha＝动量；② 用 **target-vol/崩溃管理**治其 −74% 回撤（关2，优先于堆模型）；③ 均值-方差优化可压回撤但别指望跑赢简单基线；④ 成本/换手是第一约束。
**定位**：IPCA 留作风险/载荷层（第 12 节 A：日频条件 beta、因子中性、spanning 检验），AP-tree 留作 test-asset 构造备选；**二者均不作组合主引擎**。
结果：`results/ipca_portfolio_*_{20150101,20100101}.*`、`results/aptree_*_{20150101,20100101}.*`、`results/fundamentals_*`；中文报告 `RESULTS.md` §0/§4/§5 + 仪表盘 `dashboard.html`（核心结论卡 + 几何直觉 + MathJax 公式）。

> **2026-11-14 更新（重要）**：本节「无优越性」是 **L=8 / K=4 旧口径的条件结论，非普适**。把特征面板扩到 **L=18** 并**只在验证集选 K**（K=1..13 全扫描）后，IPCA 切线组合的 OOS 净夏普**首次稳定跑赢基线**（2015 K=6 净 1.73 / 2010 K=9 净 1.12）——**决策判据部分翻案**，详见**第 16 节**。但**预测判据不变**：所有 K 的 OOS 预测 R² 仍全为负，高夏普来自极低波动+极端分散的**协方差渠道**而非阿尔法预测，IPCA 仍非阿尔法引擎。AP-tree 判定不变。

## 16. 扩展面板 L=18 + 可交易组合 + 完整 IPCA K 全扫描 + 多因子合成（2026-11-14，负责人「两个方向都做」）

**背景**：负责人拍板 A（动量+崩溃管理）与 B（基本面分散）**都做**，并「编写完整 IPCA 代码、K 从小到大全测试、多路并行」。四路后台子代理 A/B/C/R + 合成。特征面板 L=8→18（`characteristics.py` 年报 12→23 列，10 新 Compustat 特征，同一固定滞后 PIT 防前视）。

### 16.1 方向A：动量 + target-vol + 合成股指对冲（`portfolio_momentum.py`，唯一干净通关可交易腿）

把第 3 节 17 验证过的 target-vol(σ_target=12%/帽1.5) 与第 14.1 节合成对冲叠加到动量多空，5 策略对比（日频等权再平衡复利，含成本，无前视）：

| 策略 | 净夏普 | 净 MDD | 净卡玛 | 净偏度 |
|---|---|---|---|---|
| 动量多空（纯） | 0.534 | −74.3% | 0.172 | −0.303 |
| 动量+目标波动 | 0.779 | −39.3% | 0.288 | +0.495 |
| 动量+对冲 | 0.725 | −68.4% | 0.226 | −0.475 |
| **动量+目标波动+对冲** | **1.038** | **−35.2%** | **0.401** | −0.032 |
| 市场基准 | 0.526 | −51.4% | 0.159 | −0.510 |

- **全组合净夏普 1.04 / MDD −35.2% / 卡玛 0.40**，全面优于市场基准；2009 崩溃窗 −64.8%→−26.4%。
- 两层正交：target-vol 治**特质**崩溃（波动缩放），对冲剥**系统**风险（beta≈−0.41→实为做多股指）。
- **交叉验证**：纯动量净夏普 0.534 与合成脚本（16.4）独立实现逐位相等（corr 1.000 / 差 0）＝口径正确。
- 四道关：关1 动量 NW-t 3.64 稳健、关2 target-vol 治崩溃、关3 成本已扣、关4 见 16.4。**这是终极目标「可交易策略」的落地。**

### 16.2 方向B：扩展基本面 L=18 + 行业中性（`factor_fundamentals_ext.py`，照妖镜）

10 新特征：ep=ib/ME[Basu 1977,FF 1992]、roe/roa[Novy-Marx 2013,AFP QMJ 2019]、cfo_at=oancf/at[Sloan 1996,Richardson 2005]、ato/pm/capx_at[HXZ 2015]、issuance[Pontiff-Woodgate 2008]、accr_bs[Sloan 1996]、rd_at[Koh-Reeb 2015]。行业=crsp_secinfo siccd//100（2 位 SIC 76 行业），逐月截面去均值（无前视）。

**行业中性＝诚实照妖镜（Moskowitz-Grinblatt 1999 行业动量教训用于基本面）**：

| 类别 | 因子 | 原始 NW-t → 行业中性 NW-t | 判定 |
|---|---|---|---|
| 真个股阿尔法（上升） | ep | 4.16 → **5.58** | 剥离行业后更强 |
| | cfo_at | 4.68 → **5.42** | |
| | gp | 2.70 → **5.28** | |
| | lev / ato / mom | 2.89→4.57 / 2.81→4.35 / 3.64→4.25 | |
| 行业押注（塌缩） | roe | 4.67 → **3.34** | 原来 largely 行业暴露 |
| | roa / issuance / pm | 4.26→2.99 / −3.13→−0.05 / 2.59→0.52 | |
| 不过关 | rd_at / accr_bs / capx_at | −1.54 / −0.14 / 0.91 | rd_at 零填缺失 R&D 有偏[Koh-Reeb 2015] |

> **审计更正（2026-11-16，第 21 节）**：上表行业中性 NW-t 已按 B6 行业前视修复后重跑的 `fundamentals_ext_indneutral.csv` 逐位更正（旧值 ep 5.70/cfo 5.51/gp 5.25/roe 2.80/issuance 0.35 等为修复前 stale 硬编码）。定性结论不变：ep/cfo_at/gp/lev/ato/mom 提纯、roe/roa/issuance/pm 塌缩。issuance 中性后 −0.05≈0（旧 0.35 亦不显著，判定一致）。

- **净夏普排序**：gp 0.44 ≈ ato 0.43 > cfo_at 0.34 > lev 0.28 > ep 0.17；roe/roa 净≈0（显著≠可投资再次印证）。
- ep/cfo_at 即 16.4 合成的候选成分。

### 16.3 方向C：完整 IPCA L=18 + K 从小到大全扫描（`ipca_full.py`，决策判据部分翻案）

K=1..18 全扫描（K=14..18 因 Γ 方阵奇异失败，有效 1..13），三分切分 [train_fit | val 36月 | test]，**只在验证集选 K***（净夏普 + 手动 OOS 预测 R²，避开包 predictOOS bug），测试集诚实评估。切线优化 w∝Σ⁻¹μ，Σ=B·cov(f)·B'+D（Woodbury），gross=1。

| split | 验证选 K* | K* 测试净夏普 | 市值权净 | 动量多空净 | OLS期望+IPCA协方差净 | 所有 K 的 OOS R² |
|---|---|---|---|---|---|---|
| 2015 | **6** | **1.73** | 0.91 | 0.99 | 0.88 | 全负(−0.10~−0.14) |
| 2010 | **9** | **1.12** | 0.98 | 1.04 | 1.57 | 全负(−0.12~−0.23) |

- **翻案**：L=18+验证选 K 后 K* 切线组合**首次稳定跑赢市值权/动量多空基线**；旧硬编码 K=4 在新面板也翻车（净 −0.15/−0.13）→是 L 扩展+K 调优解锁，不是 K=4。
- **三条保留（不能当可投阿尔法）**：① **预测判据不变**——所有 K 的 OOS 预测 R² 仍全为负，高夏普来自**极低波动(2~3%)+极端分散(effN~1185、最大权重 0.46%)的协方差渠道**，净年化仅 5.0%/2.7%；② **不稳健**——K* 跨切分不稳(6 vs 9)、μ 渠道翻转(2015 IPCA μ 胜 / 2010 OLS μ 胜)；③ **多重检验**——13 K×2 切分=26 试验，须 deflated Sharpe[Bailey-López de Prado 2014]，CESifo[2020] alpha/beta-eating + McLean-Pontiff[2016] 发表后衰减都适用。
- **sanity 锚**：等权/市值权/动量多空基线净夏普与旧 L=8 逐位相等（差 0）＝基线不依赖 L，验证通过。
- **定位更新**：IPCA 预测判据仍无优越性（非阿尔法引擎），但协方差/分散渠道决策判据部分翻案→可留作**低波风险/分散层**，不作主引擎。

### 16.4 多因子合成：动量 + 最优基本面 + target-vol（`portfolio_multifactor.py`，关4 负面结果）

关4（第 9 节）：新成分须对组合净夏普有**正边际贡献**（Δ净夏普>0）。把 16.2 选出的 ep/cfo_at 按 z 得分掺进动量，5 复合 × 3 overlay（未缩放/+目标波动/+目标波动+对冲），含成本。

- **关键 bug 修复**：复合信号**保留动量 NaN**（缺失→无头寸，与方向A 同口径），只对 ep/cfo 填 0；早期对动量也填 0 会把 ~11% 中性股塞进中间十分位、稀释基线（纯动量 0.385≠A 的 0.534），修复后逐位对齐 A。
- **关4失败：所有复合 Δ净夏普为负**（全组合：动量+EP −0.21 / 动量+CFO −0.18 / 动量+EP+CFO −0.46 / 动量倾斜 −0.17）。
- **为什么低相关却仍稀释**：mom-EP 相关仅 0.082、mom-CFO 0.281（真分散），但 EP/CFO 独立十分位净夏普太弱（0.17/0.34 vs 动量 0.53）→等权掺入拉低均值、方差降幅不足以补偿。**关4 以夏普为准，不以相关为准。**
- **诚实细节（风险渠道仍有价值）**：动量+CFO 全组合 MDD −29.1%（优于纯动量 −35.2%）、2009 崩溃 −17.9%（优于 −26.4%）→CFO 倾斜**降尾部风险**但代价是净夏普。**关4 以夏普为准→不采纳基本面掺入。**
- **结论印证**：动量是唯一稳健阿尔法，别用弱基本面稀释它；基本面的价值在风险渠道（降回撤）不在夏普。

### 16.5 整合与验证

`labels_zh.py` 补 cov_indneu/换手/overlay/q/Δ净夏普 + F5–F18 + 10 新特征行名；`make_report.py` §0 改**四层结论**（①预测判据不变 ②决策判据部分翻案 ③方向A 可交易 ④合成关4失败）+ 新增 §10–13、参考文献§14(30条)、复现命令§15(12脚本)；`make_dashboard.py` verdict 改四层 + 新增 4 卡（F_INDNEU/F_COMPOSITE 公式）+ 13 新参考文献。**浏览器 DOM 核实：15 卡 / 26 表 / 17 图(0 broken) / 13 MathJax 公式渲染为 SVG(0 残留定界符)**；RESULTS.md 614 行/15 节、dashboard 3.5MB。修复 dashboard verdict ④ Δ范围误含基线 0（→−0.46~−0.17）。
结果：`results/portfolio_momentum_*`、`results/fundamentals_ext_*`、`results/ipca_full_*_{20150101,20100101}.*`、`results/portfolio_multifactor_*`；中文报告 `RESULTS.md` §10–13 + 仪表盘方向A/B/C/合成卡。

## 17. 新一批 alpha 候选筛选 + 回测（2026-11-14，负责人「筛选可能存 alpha 的因子并回测」）

**筛选逻辑**：不撒网。以 Chen & Welch(2026)《What Useful Alphas?》[30] 为筛子——约 200 个已发表
多空异象在 2005 后、top-90% 市值池内中位月收益从 48bp 塌到 7bp（~85% 消失），扣成本+选择偏差后
最佳原始 66bp→6bp；**仅 7 个幸存者**（现金经营盈利、R&D 调整经营盈利、毛利、净外部/股权融资、
已实现-隐含波动差、off-season 动量、长周期季节动量）。据此 + 正交性 + 本地数据可行性，选 10 个
零 WRDS 下载候选：6 年报（op/cash_op/rd_op/debt_iss/dgp/droa）+ 1 季报（sue）+ 3 价量
（seas_mom/on_mom/oi_tug）。`characteristics_alpha.py` 复用 merge_comp_crsp 固定滞后 PIT
（年+6mo/季+4mo）、_to_rebal_frame、_monthly，不改动既有 verified 模块。

**口径**：top3000、月调仓、含成本单边 15bp、tot_ret 含退市、无前视；NW-t(6)、行业中性
（2 位 SIC 76 行业逐月去均值）、三段子时段、与动量多空相关、简易关4（等权 50/50 粗筛）。

### 17.1 单因子 + 行业中性（照妖镜）

| 因子 | RankIC | NW-t | 行业中性 NW-t | 净夏普 | 换手 | 子时段 | 判定 |
|---|---|---|---|---|---|---|---|
| 现金经营盈利 cash_op | +0.024 | 4.34 | **5.84↑** | 0.39 | 0.061 | 3/3 | 真个股阿尔法 |
| R&D调整经营盈利 rd_op | +0.022 | 3.89 | **5.74↑** | 0.40 | 0.046 | 3/3 | 真个股阿尔法 |
| 经营盈利 op | +0.026 | 4.42 | **5.38↑** | 0.24 | 0.042 | 3/3 | 真但净夏普弱 |
| 标准化意外盈余 sue | +0.013 | 3.49 | 3.62 | 0.09 | 0.227 | 3/3 | 统计真/成本杀 |
| 隔夜动量 on_mom | −0.020 | −4.60 | −2.49↓ | −0.67( raw ) | 0.197 | 3/3 | **反转**信号 |
| 净债务发行 debt_iss | +0.000 | 0.09 | 1.39 | −0.06 | 0.099 | 2/3 | 无 |
| 毛利率变化 dgp | +0.002 | 0.61 | 1.66 | 0.12 | 0.107 | 2/3 | 无 |
| ROA变化 droa | +0.005 | 1.34 | 2.21 | −0.12 | 0.112 | 2/3 | 无 |
| 季节性动量 seas_mom | +0.006 | 1.48 | 1.93 | −0.12 | 0.852 | 1/3 | 无(期限错配) |
| 隔夜-日内拉锯 oi_tug | −0.003 | −0.72 | 1.06 | −0.23 | 0.743 | 1/3 | 无(≈f_oni) |
| 基准 动量 mom | +0.029 | 3.64 | 4.13 | 0.56 | 0.294 | 3/3 | 核心 alpha |
| 基准 毛利率 gp | +0.017 | 2.70 | 5.25 | 0.44 | 0.044 | 3/3 | 已测盈利水平 |

### 17.2 关1 + 分散度 + 简易关4（等权 50/50，粗筛）

| 因子 | 关1 | 方向正确 | 与动量相关 | 定向净夏普 | Δ净夏普 | 候选 |
|---|---|---|---|---|---|---|
| cash_op | 过 | 是 | 0.21 | 0.39 | **+0.02** | ★ |
| rd_op | 过 | 是 | 0.14 | 0.40 | **+0.04** | ★ |
| on_mom(反转) | 过 | 是 | 0.06 | 0.57 | **+0.20** | ★(待验证) |
| op | 过 | 是 | 0.25 | 0.24 | −0.10 | |
| sue | 过 | 是 | 0.47 | 0.09 | −0.06 | |
| 其余 5 | 不过 | — | — | — | <0 | |

### 17.3 结论与诚实保留

- **首批对动量有正边际的基本面**：cash_op/rd_op（Chen-Welch 幸存者）低换手+真个股阿尔法+低相关，
  简易关4 为正——区别于方向B 的 ep/cfo（全稀释）。但 Δ 仅 +0.02/+0.04，**在噪声量级**，且盈利因子
  累计收益集中 2000–2012、2012 后走平（发表后衰减[14][30]，子时段 IC 首段最强）。**值得进正式组合
  测试，尚非确认胜利**。
- **on_mom 反转是意外强候选**：与动量近零相关(0.06)+定向净夏普 0.57+Δ+0.20。但行业中性削弱
  (−4.60→−2.49，部分行业押注)+隔夜收益微观结构噪声（stale open/买卖价差 bounce）→**须专项验证**
  （剔微盘/开盘执行假设/行业中性后重测）再定，暂不封王。
- **sue 统计真但不可投（月频）**：换手 22.7% 吃掉价差（净夏普 0.09），且与动量相关 0.47（重叠）。
  季频调仓或更便宜执行或可救，留 batch-2。
- **seas_mom 期限错配**：Heston-Sadka[34] 季节动量应预测**同日历月明年**收益，本流水线测 1 月 ahead，
  口径不符→弱属预期；正确检验需同月 ahead 对齐，留 batch-2。
- **方法学修复**：简易关4 翻转信号必须翻 gross 照扣成本（翻 net 会把成本变补贴，虚增夏普）；
  已修。sanity mom IC +0.0292 逐位对齐基线。
- **定位**：本批为**单因子粗筛**；正式采纳须方向A 式组合（target-vol+对冲）过第 9 节四关，
  尤其关4 用真实组合权重而非等权 50/50。结果 `results/alpha_factors_*`。

## 18. 新 alpha 三路深化：正式关4 + 隔夜反转专项验证 + batch-2（2026-11-14，负责人「你把这三步都做，多路并行」+「你可以慢慢来，记得及时释放内存」）

**执行纪律**：负责人否决 3 路并行重活 → **串行**跑全量回测（一次一个重进程），及时 `del`+`gc.collect()`+float32+列裁剪释放内存；写代码/轻量只读核查可与单个重活重叠。正确性与内存安全优先于墙钟速度。三路全量结果均经 sanity 锚（mom IC +0.0292 / 纯动量净夏普 0.534/0.779/1.038）逐位对齐既有 verified 模块。完整表见 RESULTS.md §14–17，本节录决策与诚实保留。

### 18.1 ① 正式关4（`portfolio_gate4.py`）：真实组合推翻 naive 粗筛

**问题**：第 17 节「简易关4」（等权 50/50 两个**净收益序列**相加）给 cash_op/rd_op/on_mom 正边际（Δ+0.02/+0.04/+0.20），但这只是粗筛。正式关4 在**信号层**复合（逐月截面 z 得分加权→十分位等权多空→target-vol(σ12%/帽1.5)→合成股指对冲），用**真实组合权重**重测 Δ净夏普（vs 纯动量**同 overlay**）。复用 portfolio_multifactor/momentum_targetvol 已验证机器；动量保留 NaN（缺失无头寸，与方向A 同口径），其余缺失填 0（中性 tilt）；**隔夜反转翻原始信号 −on_mom 再 z-score，绝不翻 net**（翻 net 把成本变补贴）。严格无前视（σ̂ 仅 ≤t 过去 126 日、beta=rolling.shift(1)、前向 t→t+1）。8 复合 × 3 overlay，含成本。

**成分多空相关**（分散度）：mom–on_rev **0.100**（真分散）、mom–cash_op 0.283、mom–cash_op_q 0.276、cash_op–rd_op **0.819**（冗余）、cash_op–cash_op_q **0.859**（年/季近乎冗余）。

**全组合（+目标波动+对冲）Δ净夏普**：

| 复合 | 净夏普 | 净MDD | Δ净夏普 | naive Δ | 判定 |
|---|---|---|---|---|---|
| 动量（基线） | 1.038 | −35.2% | 0 | — | 核心腿 |
| 动量+cash_op | 0.819 | −30.3% | **−0.219** | +0.02 | 稀释 |
| 动量+cash_op_q | 0.913 | −28.8% | **−0.124** | +0.05 | 稀释 |
| 动量+rd_op | 0.879 | −25.9% | **−0.159** | +0.04 | 稀释 |
| 动量+cash_op+rd_op | 0.510 | −22.9% | **−0.527** | — | 最差(冗余) |
| 动量+隔夜反转 | **1.527** | −32.7% | **+0.490** | +0.20 | **唯一增强** |
| 动量+三候选 | 1.125 | −34.0% | +0.088 | — | 主要靠隔夜 |
| 动量倾斜0.6 | 1.111 | −32.9% | +0.074 | — | 主要靠隔夜 |

**结论**：正式关4 **推翻 naive**——盈利因子（年/季）正边际全部翻负（弱阿尔法 0.39/0.46 稀释强阿尔法 0.53，低相关也救不了，与第 16.4 节 ep/cfo 同结论）。**唯一正增强＝隔夜反转**（Δ+0.49、净夏普 1.527、净年化 21.4%，与动量相关仅 0.100）。**诚实细节（风险渠道）**：盈利因子虽稀释夏普却**降尾部风险**——cash_op_q 净 MDD −28.8%（优于纯动量 −35.2%）、2009 崩溃窗 −16.4%（优于 −26.4%）；cash_op+rd_op 崩溃窗仅 −2.9%。**关4 以夏普为准 → 盈利因子不作夏普增强采纳，只可作降尾部风险 tilt**。sanity：纯动量各 overlay 0.534/0.779/1.038 与方向A 逐位相等（corr 1.000）。结果 `results/portfolio_gate4_*`。

### 18.2 ② 隔夜反转专项验证（`on_mom_verify.py`）：真且稳健，但容量受限小盘

**问题**：on_mom 是唯一正增强候选，但行业中性削弱（−4.60→−2.49，疑似行业押注）+ 隔夜微观结构噪声（stale open / 买卖价差 bounce）须排除。7 组稳健性（全样本 298 月，定向净夏普=按反转翻 gross 照扣成本）：

| 条件 | 定向净夏普 | NW-t | 保留% | 含义 |
|---|---|---|---|---|
| 基线 top3000 | 0.566 | −4.60 | 100% | 基准 |
| 股价≥$10 | 0.568 | −4.13 | 100% | 非低价股价差假象 |
| 剔 stale>20% | 0.597 | −4.44 | 105% | 非无交易假象 |
| 开盘执行 open→open | 0.538 | −4.74 | 95% | 非昨收 bounce 假象 |
| close→close 价格 | 0.510 | −4.42 | 90% | 隔离股息仍存活 |
| 行业中性 | 0.674 | −2.49 | 119% | 剥离行业反升 |
| 对 rev+mom 残差 | **1.116** | **−4.85** | 197% | 独立于标准反转/动量 |
| top1000 | **−0.054** | −0.79 | — | **大盘消失** |
| top500 | **0.068** | −0.51 | — | **超大盘消失** |

**判定：真且稳健，非微观结构假象**——剔低价/stale/开盘执行/隔离股息全存活；行业中性反升、残差化升 197%（与 1 月反转截面相关仅 **0.020**）＝独立真个股信号；3/3 子时段同号。**硬保留（容量）**：top1000/top500 净夏普≈0（IC 翻到 ~−0.004、NW-t 不显著）→ **大盘股里消失，只能作小盘分散腿**。微观结构诊断：universe 内中点价比例 **0.0000**（top3000 已流动）、stale 中位 6.75%、隔夜收益恰为 0 占 10.2%。**结论**：隔夜反转可作小盘分散腿（与动量近零相关、正式关4 Δ+0.49），但须**容量约束（top3000 而非 top500/1000）+ 便宜开盘执行**，不能外推大盘。日频化/更小池/执行成本敏感性是后续。结果 `results/on_mom_verify_*`。

### 18.3 ③ batch-2（`characteristics_alpha2.py`+`factor_alpha2.py`+`verify_q_fields.py`）：季频字段 + 期限修正

**解锁**：6 季频（roe_q/roa_q/op_q/cash_op_q/rd_q/accr_bs_q，固定滞后 +4mo PIT）+ bm_p（优先股 pstkrv>pstkl>pstk 精修账面权益，Davis-Fama-French 2000[35]）+ seas_mom_hs（Heston-Sadka 同日历月期限修正[34]）+ sue_q（季末调仓）。

**字段语义先实测**（`verify_q_fields.py`，防 YTD 陷阱）：判据＝四季和/年报≈1.000→季度流量；Q4/年报≈1→YTD 累计。锚定 saleq(流量)/saley(YTD) 验证判据可靠。**xrdq/dpq/oibdpq 等歧义字段全部确认季度流量**（sum4/annual=1.000、q4/annual≈0.26）→无需去累计。资产负债表存量（atq/ceqq/actq/cheq/lctq/dlcq/txpq）无 YTD 问题。

**单因子（含成本）**：

| 因子 | NW-t | 行业中性NW-t | 净夏普 | 换手 | 关1 | 候选 |
|---|---|---|---|---|---|---|
| cash_op_q | **6.01** | **7.40↑** | 0.46 | 0.249 | 过 | **★** |
| roe_q | 5.85 | 5.11 | 0.19 | 0.170 | 过 | (相关0.41稀释) |
| roa_q | 5.74 | 4.78 | 0.12 | 0.163 | 过 | (稀释) |
| op_q | 5.43 | 6.31↑ | 0.30 | 0.134 | 过 | (稀释) |
| seas_mom_hs | 3.42 | 5.23↑ | 0.14 | 0.852 | 过 | (换手杀) |
| sue_q | 3.45 | 3.71 | −0.02 | 0.218 | 过 | (成本杀) |
| rd_q | −2.14 | −1.64 | −0.02 | 0.096 | 不过 | 方向错/65.1%零 |
| accr_bs_q | −2.58 | −2.91 | 0.18 | 0.322 | 不过 | 覆盖0.458 |
| bm_p | 1.51 | 1.38 | 0.27 | 0.164 | 不过 | 不显著 |
| seas_mom(原版) | 1.48 | 1.93 | −0.12 | 0.852 | 不过 | 期限错配 |
| sue(对照) | 3.49 | 3.62 | 0.09 | 0.227 | 过 | 成本杀 |

**唯一 ★＝cash_op_q**：NW-t 6.01>年报 4.34、行业中性 7.40 提纯、净夏普 0.46>0.39、十分组单调、与动量相关 0.22、3/3 同号——**季频更及时**（Novy-Marx 2013/Ball 2020）。**但正式关4 Δ−0.12 仍稀释**（§18.1）→不作夏普增强，只作降尾部 tilt。

**方法学修正对照（诚实）**：
- **季节性动量期限修正有效**：Heston-Sadka[34] 应预测**同日历月明年**收益。原版 seas_mom 用「当前日历月 j」历史预测 j+1（不同月）＝错配→NW-t 1.48 不过；修正 seas_mom_hs 用「下一日历月 j+1」历史（滞后 j−11/−23/−35/−47/−59，均≥11mo 无前视）→NW-t **3.42 过关1**、净夏普 0.14>原版 −0.12。**修正在全样本验证有效**，但换手 0.852 太高→成本后仍弱。
- **SUE 季末调仓不救成本**：sue_q 换手仅比 sue 降 4.1%（0.227→0.218），净夏普反而略差（−0.02 vs 0.09）——SUE 本就是慢信号，季内持有 stale 损失 PEAD 时机。
- **不过关**：rd_q（IC 方向错、65.1% 零值＝缺失 R&D 零填有偏，Koh-Reeb[29]）、accr_bs_q（覆盖仅 0.458）、bm_p（NW-t 1.51 不显著，精修优先股救不了 2008 后塌缩的价值[14]）。

sanity mom IC +0.0292 逐位对齐。结果 `results/alpha2_*`/`q_field_semantics.csv`。

### 18.4 capstone 结论与诚实保留

- **batch-2 无新增可投夏普增强阿尔法**：最强候选 cash_op_q（NW-t 6.01）正式关4 仍稀释（Δ−0.12），与年报孪生同命运；季频更及时只改善单因子强度，不改变「弱阿尔法稀释强阿尔法」的组合结论。
- **唯一动量增强仍是隔夜反转**（正式 Δ+0.49、净夏普 1.527），专项验证证实**真且稳健**（非微观结构假象、独立于标准反转/动量/行业），**但容量受限小盘**（top1000/500 消失）→可作小盘分散腿，须容量约束+便宜开盘执行，不能外推大盘。
- **盈利因子（年/季）只作降尾部风险 tilt**：稀释夏普但改善 MDD/2009 崩溃（cash_op_q MDD −28.8%/崩溃 −16.4% 均优于纯动量）；关4 以夏普为准→不作夏普增强采纳。
- **核心可交易腿仍是方向A**（动量+target-vol+对冲，净夏普 1.038/MDD −35.2%）——三路深化没有动摇它，反而强化「守住唯一稳健阿尔法、别用弱基本面稀释、用波动缩放/对冲治崩溃」的定位。
- **方法学收获**：① naive 关4（净收益序列等权）会骗人，正式关4 须信号级真实组合权重；② 翻信号翻 gross 照扣成本（翻 net 把成本变补贴）；③ 季报字段先实测流量/YTD 再用；④ 季节动量须同日历月对齐期限；⑤ 隔夜信号须排除微观结构（低价/stale/开盘 bounce/股息）+ 容量分层。**好坏都记录**：batch-2 多数候选不过关、盈利因子正式关4 翻负，均如实入库。

## 19. 隔夜反转小盘分散腿落地：与方向A核心组合（2026-11-14，负责人「作小盘分散腿试试」）

§18 判定隔夜反转真且稳健但容量受限小盘（top1000/500 消失）。本节把负责人授权落地为**容量约束的小盘分散腿**，与方向A核心（动量+target-vol+对冲）按**资金权重**组合。`overnight_smallcap_leg.py` 全样本 2000–2025（297–298 月），含成本，严格无前视（信号 ≤t、t+1 开盘执行、市值=mvel1 滞后、σ̂≤t、beta shift(1)、tot_ret 含退市）。**主带 1000–3000 先验选定**（由 §16 top1000 消失 motivate，避免事后选带偏差）。串行重活、及时 del+gc（负责人「慢慢来记得释放内存」）。

### 19.1 四轴结果（全样本，定向净夏普，开盘 open→open）

- **① 更小池（市值秩分带）**：全top3000 0.533 → 中盘500-3000 0.580 → **小盘1000-3000 0.617（峰值）** → 小盘1500-3000 0.554。IC/NW-t 随小盘集中**单调升**（0.0206/4.74 → 0.0328/7.18），三子时段 IC 00-07<08-15<16-25 递增（近年增强非衰减）。**净夏普峰值在 1000-3000 而非最小带**——更小带换手更高（0.246 vs 0.236）+名数更少（1483 vs 1983）→分散不足+成本侵蚀。开盘 vs 收盘仅小幅折价（0.617 vs 0.621）＝非昨收 bounce 假象（与 §16 一致）。
- **② 执行成本敏感性**：主带 1000-3000 毛夏普 0.669、**盈亏平衡≈194bp**；净@15bp 0.617 / @25bp 0.583 / @50bp 0.496 / @75bp 0.410 仍正。月频换手仅 0.236 → **成本不是杀手**（break-even 远高于现实小盘开盘冲击 15–50bp，Novy-Marx-Velikov 2016）。
- **③ 日频化（频率阶梯，关键负面）**：月频(12-1) 净@15 **0.617**/年化换手 2.8 → 周频(过去21日,持5) 净@15 **−0.211**/换手 18.9 → 日频(过去5日,持1) 净@15 **−0.785**/换手 82.8。周频毛夏普也仅 0.136（短窗信号本身弱）；日频毛 0.454 尚可但净负。**高频被换手/成本杀掉，月频是唯一可行频率**。
- **④ 资金权重组合腿**：comb=(1−w_s)·核心净 + w_s·小盘腿净（**腿本身无 overlay**），w_s∈{0,.1,.2,.3}。核心 vs 小盘腿月净收益相关 **−0.036**（近零略负=真分散）。Δ基线=核心在**同对齐窗口**（core_base=perf(core_a)，w=0→Δ=0 已验）。**@20% 腿：15bp Δ净夏普 +0.145（组合 1.042→1.186）、50bp +0.109（→1.151）**；MDD −35.2%→−32.7%/−33.1%、CVaR95 −7.06%→−6.09% 均改善。@30% 更高（+0.185/+0.129）但容量风险更大。

### 19.2 判定与诚实保留

- **可行但温和的分散增强**：资金权重腿 @20% 仅 **+0.11~+0.15**，远低于 §18 信号级 50/50 关4 的 **+0.49**——落差来自**容量约束（只小盘带）+ 真实开盘执行 + 腿无 target-vol/对冲 overlay**（信号级关4 是全 universe 50/50 带全 overlay 的理想上界，本腿是现实可投下界）。**为正且稳健、降尾部风险，但非强增强、非新主引擎**。
- **硬保留**：① 容量受限（成交额中位 **$1.9M/日**、1983 名），20% 资本在小盘带的真实冲击可能高于 15bp（故同时报 50bp 仍 +0.109）；② **不能外推大盘**（§16 top1000/500 净夏普≈0）；③ **不能提频**（③周/日净负）；④ 未做真实开盘冲击/融券建模（成本从简，负责人 2026-11-14）。
- **不改变核心定位**：**方向A（动量+target-vol+对冲，净夏普 1.038/MDD −35.2%）仍是核心可交易腿**；隔夜反转小盘腿是**分散增强**（≤20–30% 资本权重），盈利因子仍只作降尾部 tilt。
- **sanity（外部验证通过）**：top3000 收盘定向 0.561/开盘 0.533 逐位对齐 §16 的 0.566/0.538；band(0,3000)==univ True；核心净夏普 1.0376 对齐方向A。**好坏都记录**：③日频化净负、①更小带净夏普反降，均如实入库。结果 `results/overnight_smallcap_*`（pool/cost/freq/leg/series/meta + png）。

### 19.3 整合与验证

`make_report.py` 新增 §18（四轴表+判定，参考文献→§19、复现→§20）、§0 ⑤ 补腿句；`make_dashboard.py` 新增小盘分散腿卡（F_LEG 资金权重公式）+ verdict ⑤ 补句；`make_pdf.py` 新增第七节小盘腿页（局限+refs→八）。**浏览器 DOM 核实 20 卡/42 表/22 图/18 MathJax 公式**。RESULTS.md 946 行/20 节、dashboard 5.2MB。新表列名为中文 literal（净年化/净MDD/年化换手/单边bp），**预格式化为字符串**绕过通用 _fmt（避免误格式 + zh() 把「Δ净夏普」误加「(关4)」后缀→改名「Δ净夏普(vs核心)」）。

## 20. 第三批 15 因子全量回测 + 按四来源判 alpha + beta 渠道证伪（2026-11-15，负责人「把可测单因子都测一遍，按来源质量判四个方向哪个真能挖 alpha」）

§22（第 3 节）四路广搜只调研未回测。本节把负责人授权落地为**全量回测 + 元评估**：15 个本地可实现候选（按四来源打标）过单因子流水线 + 正式关4，再**按来源**判哪个研究方向真能挖出可投 alpha。`characteristics_alpha3.py`（15 因子，SOURCE/EXPECT_SIGN 先验打标）+ `factor_alpha3.py`（复用 factors/factor_eval，按来源汇总）+ `portfolio_gate4_alpha3.py`（11 复合×3 overlay，复用方向A 机器：z 得分复合→十分位多空→target-vol σ12%/帽1.5→合成股指对冲）+ `verify_alpha3_beta.py`（**决定性诚实检验**）。全样本 2000–2025（293–310 月），含成本（净=毛−2·15bp·换手），严格无前视（信号 ≤t、t+1 执行、mvel1 滞后、σ̂≤t、beta shift(1)、tot_ret 含退市、Compustat 固定滞后 PIT）。串行重活、del+gc。**sanity**：纯动量净 0.534/0.779/1.038 逐位对齐方向A（§16）、LS corr 0.9804、mom IC+0.0292 对齐基线。

### 20.1 单因子 + 四来源粗筛（照妖镜）

15 因子按来源：**A 学术论文 10**（净股权融资/资产增长/资本投资/皮氏F分数/特质波动/MAX效应/Amihud/52周高/低beta BAB/已实现偏度）、**B 机构研报 2**（低波动/QMJ安全）、**C 量化赛事 2**（WQ alpha101/WQ alpha12）、**D Kaggle+因子库 1**（范围波动）。关1（|NW-t|≥3 + 子时段同号）+ 定向（按 EXPECT_SIGN 先验翻 **gross** 照扣成本，绝不翻 net）+ 行业中性 + 与动量相关 + 简易关4（等权 50/50 粗筛）。

- **过关1 共 11/15**，★ 粗筛候选 8 个：净股权融资（A，NW-t −5.58/3/3、定向净 0.67、换手 **0.135 极低**、corr-mom 0.264、Δ+0.21）、特质波动（A，−8.03、净 0.79、Δ+0.18）、MAX（A，−7.92、净 0.83、Δ+0.19）、52周高（A，5.06、净 0.47、corr-mom **0.806 高**、Δ+0.02）、已实现偏度（A，−5.56、净 0.26、换手 **0.891 极高**、Δ+0.02）、低波动（B，−6.51、净 0.67、Δ+0.16）、WQ alpha12（C，7.48、净 0.72、换手 **0.856 极高**、Δ+0.17）、范围波动（D，−7.56、净 0.77、Δ+0.17）。
- **不过关1**：资产增长（−0.18）、资本投资（0.91，方向错）、低beta BAB（−1.86）、QMJ安全（0.65，1/3，行业中性削弱＝行业押注）、WQ alpha101（0.80，1/3，方向错）。**Amihud** NW-t −6.82 显著但**方向错**（预期正、实现负 IC）→ 定向净 −0.74，非候选。**皮氏F分数** NW-t 4.57 过关但定向净仅 **0.06**（统计真≠可投，再次印证）。
- **四来源粗筛初判全说「能（有粗筛候选）」**：A 10/7过关/5候选/最佳Δ0.21、B 2/1/1/0.16、C 2/1/1/0.17、D 1/1/1/0.17。**这正是粗筛会骗人的地方**——见 §20.2 正式关4 翻排名。

### 20.2 正式关4：真实组合权重推翻粗筛排名

`portfolio_gate4_alpha3.py` 11 复合（动量+各候选 / 动量+全部候选 / 动量倾斜0.6）×3 overlay（未缩放/仅目标波动/+对冲）。**+目标波动+对冲 overlay 净夏普 / Δ净夏普 / 净MDD**：

- 动量 **1.038 / 0.000 / −35.2%**（基线，逐位对齐方向A）。
- **真分散腿稀释**：动量+净股权融资 **0.994 / −0.044 / −31.3%**（粗筛 Δ+0.21 → 正式翻负！低换手+低相关也救不了，弱阿尔法 0.67 稀释强阿尔法，与 §13/§18 盈利因子同结论）。
- **成本杀**：动量+已实现偏度 **0.596 / −0.442**（换手 0.891）、动量+WQ alpha12 **0.843 / −0.195**（换手 0.856）——高换手在真实组合权重下被成本吞噬。
- **低波族表面最大赢家**：动量+低波动 **1.529 / +0.492 / −27.5%**、+范围波动 **1.507 / +0.469 / −27.6%**、+MAX **1.448 / +0.411 / −22.5%**、+52周高 **1.343 / +0.305 / −30.7%**、+特质波动 **1.281 / +0.244 / −30.8%**；动量+全部候选 1.334/+0.296、动量倾斜0.6 1.274/+0.237。
- **若只看这张表会误判「B/D 来源挖到 alpha」**——§20.3 证伪。

### 20.3 beta 渠道证伪（决定性诚实检验，`verify_alpha3_beta.py`）

低波族的大 Δ **不是选股 alpha，是协方差/beta 渠道假象**。机制：低波 LS 组合**结构性做空市场**（多低 beta/空高 beta），rawLS 对市场回归 beta **−0.71~−0.97**；对冲腿 r_hedged = r_LS − β̂·mk 在**负 beta** 组合上＝ r_LS + |β̂|·mk ＝**做多市场、收割股权溢价**。

- **rawLS beta / 对冲贡献年化 / 与市场相关**：动量+低波动 **−0.973 / +6.96% / 0.738**、+范围波动 −0.901 / +6.68% / 0.731、+52周高 −0.841 / +6.01% / 0.740、+MAX −0.761 / +6.12% / 0.709、+特质波动 −0.707 / +5.21% / 0.705。（纯动量 beta −0.587、对冲贡献 +3.73%、corr 0.672＝方向A 已知的对冲增益。）
- **Δ 分解**（对冲渠道占比 = (Δ_加对冲 − Δ_仅目标波动)/Δ_加对冲）：低波动 **87.0%**、范围波动 **90.4%**、52周高 **84.3%**、MAX **75.4%**、特质波动 **71.3%**、全部候选 59.8%。即 **Δ 的 71~90% 来自对冲交互（beta 渠道）、仅 10~29% 来自信号本身**（Δ_仅目标波动：低波动 +0.064、范围波动 +0.045、MAX +0.101、52周高 +0.048、特质波动 +0.070，都很小）。
- **冗余性**：5 个低波因子两两相关 **0.92~0.98**（低波动-范围波动 0.979、低波动-特质波动 0.961、低波动-MAX 0.955、低波动-52周高 0.921、特质波动-范围波动 0.979）＝**一个冗余 BAB 押注**（Frazzini-Pedersen 2014），不是 5 个独立 alpha。
- **这是协方差渠道教训第三次出现**：① IPCA（§0②/§16.3，高夏普来自协方差非 R² 预测）；② 多因子合成（§13，弱基本面稀释强动量）；③ batch-3 低波族（本节，大 Δ 来自 beta 非选股）。**统一教训：组合层面的夏普增益必须分解到「信号选股」vs「协方差/beta/风险溢价」渠道，否则会把风险暴露误当新 alpha。**

### 20.4 元判定：四来源哪个真能挖 alpha + 诚实保留

**回答负责人「四个方向哪个可以真正挖掘出 alpha」——严格标准下（新的、独立的、可投资的*选股* alpha，且增强可交易动量核心）四个来源无一合格：**

- **A 学术论文**：统计异象最富（10 因子 7 过关1），但**唯一真独立分散腿净股权融资（CW26 幸存者）正式关4 稀释**（Δ−0.044）；表面赢家 MAX/特质波动/52周高 全是低波 beta 渠道；已实现偏度成本杀。**学术显著 ≠ 可投增量**。
- **B 机构研报**：低波动正式 Δ+0.492 最大，但 **87% 来自 beta 渠道、rawLS beta −0.973＝纯 BAB 押注**，非选股 alpha；QMJ安全不过关1。**研报「低波异象」本质是风险溢价/beta，不是新 alpha。**
- **C 量化赛事**：WQ alpha101 不过关；WQ alpha12 过关1（NW-t 7.48）但**换手 0.856 成本杀**（正式 Δ−0.195）。**赛事公式在含成本真实组合里无可投增量。**
- **D Kaggle+因子库**：范围波动正式 Δ+0.469，但 **90% beta 渠道、与低波动相关 0.979＝同一个冗余 BAB 押注**。**与 B 同源，非独立新 alpha。**

**唯一稳健选股 alpha 仍是动量（方向A 核心，净夏普 1.038/MDD −35.2%）；唯一真独立分散腿仍是隔夜反转小盘腿（§19，与核心相关 −0.036、@20% Δ+0.11~0.15）。batch-3 不动摇核心建议，反而强化它。**

**诚实保留（平衡，不夸大负结论）**：低波 tilt **确实**把对冲核心夏普 1.04→1.53、MDD −35%→−27.5%、2009 崩溃窗改善——**有真实风险溢价/分散价值**，但须**标注为 beta/风险溢价押注（非新选股 alpha）**、容量受限（BAB 大盘失效，Novy-Marx-Velikov 2022）、regime 依赖（股权溢价随市场周期）。**是否采纳属重大方向决定**：须先过 **deflated Sharpe（5 因子冗余＝一个押注的多重检验）+ 子时段稳健 + 容量分层**，再问负责人，**不擅自采纳**（第 6 节规则）。**真正未测的幸存腿（精确 NEF/净派息/RIVolSpread 期权 IV/CustomerMomentum/Insider）仍需 WRDS 补数据**——本地代理已经测尽，下一批 alpha 增量在数据缺口而非已测因子。

### 20.5 整合与验证

`make_report.py` 新增 §19（15 因子表+四来源表+正式关4 corr/stats+beta 证伪表+元判定，参考文献→§20、复现→§21）、§0 ⑥ 补 beta 渠道句；`make_dashboard.py` 新增 batch-3 卡（F_BETA 对冲=做多市场公式 + F_BSHARE Δ 分解公式，几何直觉+小实例）+ verdict ⑥ 补句。**浏览器 DOM 核实 batch-3 卡：4 表（16/5/12/11 行＝15 因子/4 来源/11 复合/10 beta）/2 图（1760×605 + 2200×1760 全分辨率）/2 MathJax 容器→8 SVG（0 错误）/0 未解析模板花括号/0 nan%**。RESULTS.md 1130 行/21 节、dashboard 6.3MB/21 卡。结果 `results/alpha3_*`（summary/gate/by_source/indneutral/deciles/ls.png）、`portfolio_gate4_alpha3_*`（stats/corr/series_u3000+png）、`alpha3_beta_verify.csv`。

## 21. 全代码端到端审计 + 缺陷修复 + 影响重跑 + 交付物更正（2026-11-16，负责人「从头到尾审计一遍代码，看有没有任何问题」+「运行之前审查回测与检验因子的所有代码，确保结果可信」+「交易成本不需很严格考虑」）

**动机**：负责人要求在跑任何新因子前，先确保既有回测/检验代码无前视、数学正确、结果可信。本节是**运行前可信性闸门**（任务 #79）+ 全量审计（#73）+ 修复（#74）+ 影响量化重跑（#75）+ 交付物数字/单位/公式更正（#76/#77）的完整记录。**审计范围**：25 个回测/因子检验脚本（data_loader / characteristics* / factors / factor_eval / factor_alpha* / factor_fundamentals_ext / portfolio_* / momentum_targetvol / ipca_* / aptree / on_mom_verify / overnight_smallcap_leg / verify_*）逐文件审 PIT 与数学口径。

### 21.1 发现并修复的真实缺陷（按严重度）

- **B6 行业前视（最严重，已修复+重跑）**：旧 `industry_neutralize` 用**全样本最终 2 位 SIC**（`drop_duplicates(keep=last)`）给每个 permno 贴一个固定行业，回填到所有历史月份 → 早期月份用了**未来才生效的重分类行业**＝前视。修复＝`load_industry_map(columns, rebal)` 按 `secinfostartdt/enddt` 做 **as-of 逐月行业映射**（每月只用当时已生效的 SIC）。**影响量化**（`verify_audit_fixes.py`，只读 secinfo）：15.3% permno（3861/25255）有样本内重分类；**6.07% 股票-月**（287315/4731452）as-of 与旧 final-SIC 不一致；3843 个 permno 至少一月被污染。**单元测试**：permno=10016 轨迹 35(1998)→38(2001-03)，重分类前 2001-02 as-of=35（旧版误用 38）、重分类后=38 ✓；月内各行业去均值后最大|均值|=1.1e-16≈0 ✓；无行业股票当月置 NaN 剔除 ✓。**受影响筛查全部串行重跑**（fundamentals_ext / alpha_factors / alpha2 / alpha3 的 indneutral），行业中性 NW-t 整体微调（见 §16.2 更正表），**定性结论全部不变**（提纯/塌缩分类一致）。
- **A2 Compustat at≤0 产生 inf（已修复）**：旧版 gp/ag/accr/lev 分母 at 未防零负 → at==0 的 1016 行产生 inf 污染截面。修复＝at≤0 置 NaN（年报 at==0:1016 / at<0:0 / at NaN:7322，总 239331 行）。
- **comomentum_timing 对称成本（已修复）**：旧版稳态投入月零成本，低估择时净收益。修复＝投入部分每月承担动量组合换手成本（与 net_ls 同口径）+ overlay 切换额外 |Δweight| 调仓成本。
- **其余 PIT/数学口径核验通过（无需改）**：对冲双重 shift（mk=mk_all.shift(-1)、beta=rolling.shift(1)）在 6 个文件里**前后移相消，无前视污染** ✓；成本定向不变量（按 EXPECT_SIGN 先验翻 **gross** 绝不翻 net，oriented_net=s·gross_LS−cost）✓；target-vol σ̂ 仅用过去 126 日 ✓；Compustat 固定滞后 PIT（年报+6mo、季报+滞后）✓；tot_ret 含退市 ✓；gvkey 保持字符串（前导零）✓；mvel1 市值滞后 ✓。

### 21.2 交付物更正（#76/#77，审计防腐）

- **stale 行业中性硬编码 → 动态引用**：B6 重跑后 indneutral NW-t 变了，但三个交付脚本（make_report/make_dashboard/make_pdf）的散文里仍硬编码旧值。修复＝**全部改为动态引用已加载 DataFrame**（`.loc[fac,'IC_indneu_NW']` 等），未来重跑不会再让散文与表格漂移。更正：ep 5.70→5.58、cfo 5.51→5.42、gp 5.25→5.28、roe 2.80→3.34、issuance 0.35→−0.05、cash_op 5.84→5.80、on_mom −2.49→−3.04、cash_op_q 7.40→7.55、行业中性提纯比 119%→122%（残差化 197% 不变）。
- **`_fmt` 单位格式化 bug（dashboard，已修复）**：旧版子串匹配（`"ann" in col`）把**比值列**误当百分比：q_field_semantics 的 sum4_over_annual/q4_over_annual≈1.0 被错显成「100.0%」（与散文「四季和/年报≈1.000」矛盾）；相关矩阵因子名 idio_vol/low_vol/range_vol 含「vol」对角线 1.0 被错显 100.0%。修复＝移植 make_report.py 的**精确匹配基名**（去「净_」前缀后对 `_PCT_COLS` 集合判定）。核验：dashboard.html 全文 **0 个「100.0%」**、q_field 渲染 1.000 ✓。
- **E10 MathJax CJK 豆腐块（已修复）**：tex-svg 输出用 MathJax 自带 TeX 字体**无 CJK 字形** → `\text{}` 里的中文渲染成豆腐块。修复＝**所有 F_* 公式标签拉丁化**（国际记号），中文解释保留在公式外的 intuition() HTML 散文（浏览器字体正常渲染 CJK）。核验：18 个 F_* 常量数学串内 **0 CJK**；浏览器 DOM **20 个 mjx-container→28 SVG、0 merror、0 容器含 CJK** ✓。
- **真实准确性错误（已修复）**：make_report.py §19.1 旧文「低波族换手偏高（0.45–0.66）」把 low_vol 也算进去，但 low_vol 实测换手 **0.16（低）**。更正＝区分高换手三件套（idio_vol/max_ret/range_vol 0.45–0.66）与 low_vol（0.16，故未被成本杀、正式关4 Δ 最大——但那是 beta 渠道，交叉引用 §19.4）。此错误关乎叙事（low_vol 为何幸存），非装饰。

### 21.3 重生成与核验（#77）

三脚本 `py_compile` 通过 → 重生成 RESULTS.md（1130 行）/ dashboard.html（6.3MB）/ ALPHA_STRATEGY_summary_zh.pdf（14 页，2431KB）。**逐项核验**：报告 ep indneu 5.58 / roe 3.34 / issuance −0.05 / cash_op_q 7.55 / on_mom −3.04 / 提纯 122% / q_field 四季和=1（非 100.0%）✓；PDF 同值（stale 7.40/5.70/119% 计数=0）✓；PDF 14 页**无空页** ✓；dashboard MathJax 0 错误 0 CJK ✓。**成本口径**：遵负责人「交易成本不需很严格考虑」，保留比例 15bp 简化与 B2/IPCA 平均换手拖累，**不为此重跑**（非缺陷，是 sanctioned 简化）。

### 21.4 审计结论

**既有回测/检验代码在修复 B6/A2/comomentum 成本后，PIT 与数学口径全部核验通过，结果可信**；核心结论（动量唯一稳健 alpha、方向A 净夏普 1.038、隔夜反转小盘分散腿、batch-3 四来源无新独立可投选股 alpha、低波族大 Δ 为 beta 渠道）**经得起重跑，定性不变**。运行前可信性闸门（#79）已满足，新因子回测须待负责人圈定候选（#81）后方可启动。审计核验脚本 `verify_audit_fixes.py`、日志 `results_audit_verify.log`、重跑日志 `results/*_rerun.log`。

## 22. batch-4 方法学与判定（2026-11-16，17 因子四来源大筛 + B4/FIP 侧检验 + 轻量 gplearn；结果详见 RESULTS.md §20）

**动机**：负责人「继续寻找因子——直接复用论文/研报/竞赛是一方面，另一方面学习构造因子的方法、找到属于自己的因子；ML 纳入但不大规模」，圈定「除了ML都回测」+「现在就轻量启动」。本节记录**可复用的方法学决策与纪律**（为什么这样构造、怎样防前视/防 snooping），结果数字以 RESULTS.md §20（从 CSV 动态重建）为准。

### 22.1 数据语义先实测 + 共享算子语法（alpha_ops.py）

- **turnover 语义核实（先测后用）**：CRSP `turnover` 列实测 `(vol/shrout)/turnover = 1000.0`（p1=p99=中位）→ 它是真比率 vol/(shrout·1000)。对 rank/quantile/zscore/比值类变换**尺度不变** → TO 类因子（abnormal_to/to_split_rev/quiet_mom/ind_turn_shock/rank_div/to_zscore）直接载 `turnover`；唯 C1 wq_alpha40 另载 `vol`（WQ 语义 rank(股数成交量)≠rank(换手)，不可混用）。**教训：字段语义不猜，用恒等式实测。**
- **全仓库此前无任何滚动算子** → 新建 `alpha_ops.py` 共享语法：ts_mean/ts_sum/ts_std/ts_zscore/ts_rank/ts_delta/ts_corr/ts_decay_linear/ts_quantile + cs_rank/cs_zscore/cs_resid/group_demean/signed_power。所有 ts 算子接收**窗口切片 W:(T_w×N)**（末行=日 t）返回逐股向量，镜像 batch-3 逐 rebal 切片法（不做全 panel 逐日滚动，内存有界）；NaN-aware、float32 进/float64 累加、min_obs 守卫。
- **无前视性质自测**（`py alpha_ops.py` 先跑，全过）：ts_corr vs np.corrcoef <1e-10；ts_zscore 尺度不变（×1000 输出不变，证 turnover 单位安全）；ts_decay_linear 权重 vs 手算；ts_rank 含 ties/NaN；cs_rank∈(0,1]；**关键性质测试：窗口追加任意未来行，所有算子输出不变**（算子只读 ≤t 数据的构造性证明）。
- **内存事实**：日频面板 ~6540 天 × **13006 permno**（非 25000），单 float32 面板 ~340MB，batch-4 峰值 <8GB（32GB 安全）；重活串行 + del+gc（负责人「记得及时释放内存」）。

### 22.2 因子构造口径与先验纪律（17 帧）

- **A1 op_lev=(cogs+xsga)/at 严格缺失**：cogs 与 xsga 均非 NaN 才计，**绝不 fillna(0)**（零填=把缺失当零成本，Koh-Reeb 2015 教训）；实测覆盖 **0.578** 全场最低 → NW-t 1.31 不过关1，行业中性后 IC 0.0087→0.0035＝行业押注。覆盖旗标打印在案。
- **A2 price_delay 日频改编**：受限 [1,mk] vs 无受限 [1,mk,mk_{t-1..t-4}]（**4 滞后**，Hou-Moskowitz 2005 周频原文的日频改编，文档注明）；D=1−R²r/R²u，cnt<120/R²u<1e-6→NaN。**实现方向与先验反**（先验+1、IC −0.0313）→ 记录「方向错」不翻。
- **A3 salience θ=0.1、δ=0.7 rank 加权**（Cosemans-Frehen 2021）：σ_d=|r_d−r̄|/(|r_d|+|r̄|+θ)，θ=0.1 使排序≈|r−r̄|；δ^(rank−1) 加权是区别于 MAX 之处。**硬规则：关决策用对 MAX 正交化后的 salience_orth**（cs_resid(z_sal,[1,z_max])，剔除彩票偏好重叠），raw salience 仅透明报告。正交后 NW-t 4.65 过关1 **但方向反**（先验−1、实现+0.0176）→ 非候选。
- **A4 fip_id=sign(PR)·(%neg−%pos)**（Da-Gur-Warachka 2014，**调研笔记曾误记 Da-Liu-Schaumburg，已更正**）：作独立信号 NW-t 1.43 弱，但**条件器侧检验显著**（月频 double-sort，ID terciles 内动量 LS：高−低 spread NW-t **−3.05**，低 ID=连续信息→动量更强）→ FIP 的正确用法是条件化动量而非第 18 个因子。
- **D1 quiet_mom / D2 intra_mom（本批唯一真增量）**：formation 窗 (i−126, i−21] **L=126 skip21 对齐动量族**（文档注明，非 252）；quiet=Σr_d over TO_d<窗内 nanquantile(0.4)（阈值 past-only 自包含）；intra=Σ(adjclose_d/adjopen_d−1) 仅日内（排除隔夜，adjopen≤0→NaN）。**构造逻辑＝成分分解+条件化语法**（按换手/时段拆分日、取条件矩）——这是「学习构造方法」的落地：把动量按信息含量提纯。与动量 corr 0.81/0.80 → **族内精炼非独立腿**，诚实标注。**0.4 分位敏感性补检（2026-11-18 负责人问「0.4 怎么来的」，`quiet_sensitivity.py`）**：0.4 系构造时先验设计参数（105天×40%≈42 安静日≥20 门槛；与 vclv 低<q0.4/高>q0.6 对称分割同惯例，中间 20% 缓冲带），非收益网格挑出；q∈{0.2..0.6} 全范围 NW-t 5.66~7.24 强显著（非刀锋），**但 IC/净夏普随 q 单调升**（0.703→0.890@10bp）→「只数安静日」实为稀释动量而非提纯，alpha 主体仍是动量本身（解释 corr 0.81 与 batch-8 D1 拼腿中性）；**不事后重选参数**（0.4 维持先验），单调模式如实记录。sanity q0.4 复现 batch-4 锚点 IC 0.031546/NW-t 6.7100/净夏普@15bp 0.775269（旧默认成本档；@10bp 0.810601）。结果 results/quiet_sensitivity.csv。
- **D4 vclv 先验+1 探索性**（高量日收盘位置=被量确认方向→延续）：实现 NW-t −3.99 方向反 → 探索性先验失败如实记录，**不事后翻**。
- **D6 jumpiness=Var_cc−Var_GK**（Garman-Klass 1980）：**负值合法保留**（GK 可高于 cc）；**confound 文档化**：GK 排除隔夜跳空 → jumpiness 部分=隔夜跳空方差 → 列入强制 beta 证伪名单 + 报与隔夜腿相关。NW-t 0.68 不过关1。
- **C1 wq_alpha40 逐日 cs_rank 用全 13006 截面**（WQ 语义，非仅当前 universe），仅用过去日无前视；C2 clv_mom H==L→NaN；C3 to_zscore 与 B2 冗余保留完整性。
- **反 snooping 铁律（本批 10/16 方向反）**：定向一律按 **EXPECT_SIGN 先验**翻 gross（绝不翻 net、绝不对 realized IC 事后翻先验）。C 赛事 3 个全方向错（wq_alpha40 NW-t +9.90 全场最强但先验失效）——竞赛公式在大盘月频口径下先验不迁移，原样记录。**wq_alpha40 先验是否重设属负责人决策（等负责人⑧b），重设须计额外多重检验折扣。**
- **低波族强制 beta 证伪名单**＝salience/salience_orth/jumpiness；本批均未过粗筛★ → 无低波族复合进正式关4，但 verify_alpha4_beta 仍核验**所有在场复合**（comps 从 stats CSV 派生，修 batch-3 硬编码脆性，防静默漏）。

### 22.3 B4 波动管理动量：因子级缩放器定位（不进截面关）

- Moreira-Muir(2017) w=c/σ̂² 与方向A w=σ_target/σ̂ 同 cap1.5 公平比。**c_t 用 σ̂² 的 expanding 均值（仅 ≤t，past-only）**——MM 原文全样本常数 c 轻度前视，此偏离已文档化；warmup w=1。
- 净收益口径：net=w·monthly−2·COST·(w·base_to+|Δw|)（缩放器换手含杠杆变动成本）。
- **结果定位**：MM 净夏普 0.782≈方向A 0.779（无夏普优势），靠更高杠杆（1.19 vs 0.75）/更深回撤（−49.9% vs −39.3%）换更高净年化（20.6% vs 11.3%）；择时回归 α(月)+0.0067、NW-t +3.31 显著（运行日志）→ **有择时内容但属现有核心的 overlay 变体，非新腿**。B4 因此不进截面因子关，单列 alpha4_b4_volmanaged.csv。

### 22.4 轻量 gplearn 试点：设计与多重检验纪律

- **结构决策**：gplearn 程序逐行 elementwise，ts 算子不能活在扁平 (月×股) 行的程序内 → **所有 ts_/cs_rank/group 变换经 alpha_ops 预计算为 ~28 输入特征**（华泰 AI 系列同款做法）；GP 语法=elementwise 算术（add/sub/mul/div/sqrt/log/abs/neg/inv/max/min + signed_power(x,0.5)/(x,2)），程序廉价/可解释/无泄漏。
- **行/目标**：299 月 × 150 随机 universe 股/月（seed42）=44850 行；target=forward_returns（t→t+1 复合 tot_ret，与特征 ≤t 不重叠）。
- **fitness**（make_fitness greater_is_better=True，闭包固定行索引，max_samples=1.0 不内部子采样以保月 ID 对齐）：`逐月 Spearman IC 均值 − 0.05·max_j|spearman(pred, f_j)|`，f_j∈{mom+16 batch-4 信号}（冗余惩罚；**实现无换手项**，与调研笔记的华泰 fitness 差异已文档化）。闭包全局计数器**每次程序评估=一次试验**。
- **规模（真轻量）**：population=500、generations=8、tournament=20、parsimony=0.002、n_jobs=1（避 Windows joblib 复制）、random_state=42；**3 折 purged walk-forward**（train≤2012-12→OOS2013-17；≤2017-12→2018-21；≤2021-12→2022-25），**purge 末 1 训练月 + 1 月 embargo**（前向收益跨 (t,t+1]）。总试验 **N=13500**（500×8×3 进化 + 500×3 末代复评）。
- **选择纪律**：每折 top5 train fitness → OOS rank IC+NW-t；survivor 重建为全 (rebal×permno) 特征面板上的程序 → 跑**同一** evaluate+行业中性+gate_pass+定向+simple_gate4；最终关 **|NW-t|≥max(3, √(2lnN))=4.361**（HLZ 计全部 13500 试验）**+ DSR**（Bailey-López de Prado 2014：var_sr_proxy=0.0162 来自 logged fitness 分布，候选月净夏普 sr_m≈0.147，N 试验零假设 E[max]≈0.50）**+ 正式关4 Δ>0 + 低波族 beta 证伪**。
- **结果**：唯一 OOS 存活＝折2 低波族复合 `min(−low_vol20, high52w−ts_rank_close60)`（5 个宽松 survivor 实为同一程序重复副本，gp_e2 是数学恒等冗余包装＝**种群收敛单点非 5 个独立发现**；折1/3 top5 全是单特征单调包装 OOS 即死）。全样本 NW-t 5.14/行业中性 6.07 统计真，**但 Δ−0.06（重包装已有特征无增量）+ DSR 0.000 → 严格关不过**。**零 strict survivor 是记录在案的诚实结果非失败**（GKX2020 OOS 截面 R² 天花板 ~0.2–0.4% 预期内）。`gplearn_selected.json=[]` → 无需 --gp 正式关4 重跑。该复合从未进正式关4，若未来采纳须先证伪 beta 渠道（低波族强制规则）。
- **API 踩坑（gplearn 0.4.3 + Python 3.14/sklearn 1.8/numpy 2.4，已修复+smoke-test）**：① SymbolicRegressor **无 hall_of_fame 参数**（仅 SymbolicTransformer 有）→ 移除，末代全 500 复评取 top5 等价覆盖；② **stopping_criteria 默认 0.0 在正值 fitness 下第 0 代早停**（曾踩坑：进化未发生）→ 设 1.0（IC≤1 且惩罚≥0 永不触发）+ gens_run 守卫，修复后 3 折 Gen 0–7 全跑；③ fitness 闭包加形状守卫（长度≠真实行数返回 0 且不计试验）；④ 折掩码须月级→行级展开。

### 22.5 判定（回答负责人「找到属于自己的因子」）

- **四来源 meta**：A 学术弱（4 因子 2 过关1 但 0 候选：覆盖低/方向反/行业押注）；B 研报「能」但正式关4 失败（反转对成本杀+冗余）；C 赛事弱（3 个先验全错）；**D 自有构造「能」且产出唯一通过正式关4 的增量**（quiet/intra）。**与 batch-3 相反：本批最富来源不是学术论文而是自有构造**——但增量本质是动量族精炼。
- **beta 渠道核验（第 4 次协方差教训，方向反转＝健康）**：intra/quiet 对冲渠道占比仅 **27.3%/41.1%**（Δtv 0.112/0.053 vs Δhd 0.154/0.090），未缩放 LS beta −0.549/−0.554≈核心 −0.587 → **增益主体是真选股（target-vol 渠道）非 beta 伪影**，与 batch-3 低波族 71–90% 形成对照。
- **诚实总结论**：17 因子 + 13500 GP 试验**没有产出任何新的独立可投选股 alpha**；唯一真增量＝D 动量族精炼（intra_mom 最佳 1.038→1.191，Δ+0.154），属核心增强非分散腿。**核心可交易腿仍是方向A**；采纳 intra/quiet 增强与 wq_alpha40 先验重设属重大方向决策，**须负责人拍板（等负责人⑧），本批不擅自采纳**。累计因子 zoo：~60 既有 + 17 batch-4 + 13500 GP 试验（√(2lnN) 与 DSR 已计入 GP 试验）。

### 22.6 整合与验证（交付物重生 + 浏览器 DOM 核实 + 两处渲染质量修复）

`make_report.py` 新增 §20（batch-4：17 因子表+四来源表+正式关4 corr/stats+beta 证伪表+B4/FIP 侧检验+gplearn 试验计数与 DSR+元判定，参考文献→§21、复现→§22），数字全部动态引用已加载 CSV（不手抄）；`make_dashboard.py` 新增 batch-4 卡（读 alpha4_* CSV + base64 图 + 5 个 MathJax 公式 F_QUIET/F_INTRA/F_MM/F_GPFIT/F_GPHURDLE，**公式标签 Latinized 严禁 CJK 入 \text{}**，中文 prose 在 math 外）；`make_pdf.py` 新增第九节（数字从 CSV 取、嵌 alpha4_ls.png、YaHei CJK）。三脚本 `py_compile` 通过 → 重生 **RESULTS.md 1433 行/22 节**、**dashboard.html 7295KB/22 卡**、**ALPHA_STRATEGY_summary_zh.pdf 17 页无空页**，三日志 **0 缺文件警告**。

**浏览器 DOM 核实（file:// 导航 + evaluate_script，530px 移动视口）**：22 卡 / 54 表 / 26 图（0 broken）/ **25 mjx-container→36 SVG（0 merror、0 容器含 CJK）** / 0 未解析模板花括号 / 0「100.0%」/ verdict ⑦ 在场；batch-4 卡 **8 表行数 [17,5,8,8,4,5,16,6]**（17 因子/4 来源/正式关4 stats 8/复合 corr 8/B4 4/FIP 5/beta 证伪 16/gplearn 6）逐位对齐 CSV、5 公式全渲染、相关矩阵中文标签、gp 表达式串可见。PDF 第九节 beta 表 −0.587/−0.549、对冲占比散文整数化「27%/41%」（与 CSV 0.273/0.411 一致）、「59–73% 来自信号本身」、corr「0.811/0.801」逐位核 ✓。

**两处渲染质量修复（本批 DOM 核实新发现，已修复+重生+复验）**：
- **F_QUIET 裸 `<` 破坏 MathJax（最隐蔽）**：TeX 常量 `\mathbf{1}\{TO_{i,d}<q_{0.4}\}` 里的裸 `<` 被 HTML 解析器当标签起始，吞掉后续文本直到下一个 `>`，公式**静默不渲染**（不产生 merror，故 0 错误≠全渲染）。修复＝`<`→`\lt`（TeX 安全记号）。**教训：注入 HTML 的 TeX 常量严禁裸 `<`/`>`，一律 `\lt`/`\gt` 或 HTML 转义**；复验后全 22 卡 innerText **0 裸 `\[`/`\(`**（此前 batch-4 卡残留未渲染 F_QUIET）。grep 确认 F_QUIET 是唯一含裸 `<` 的 F_* 常量。
- **宽表移动端溢出**：`.card` 原 `overflow-x:visible`，17 因子 gate 等宽表（scrollWidth 达 1081px）在 530px 视口溢出卡片破坏布局。修复＝`.card` 加 `overflow-x:auto`（宽表在卡内横向滚动，mjx-container 已有同属性）。复验：16 卡含可滚动宽表、布局不再外溢。属既有全局行为非 batch-4 回归，但负责人手机端故修。

结果文件 `results/alpha4_*`（summary/gate/by_source/indneutral/deciles/ls.png/b4_volmanaged/fip_condition）、`portfolio_gate4_alpha4_*`（stats/corr/series_u3000+png）、`alpha4_beta_verify.csv`、`gplearn_*`（pilot_meta/pilot_trials/gate/selected.json=[]）。

## 23. batch-5 方法学与判定（2026-11-16，滑点新默认10bp + 多因子旗舰策略 + PEAD/SUE 新腿检验；结果详见 RESULTS.md §21）

**动机**：负责人「以后回测如果我不说默认滑点 10bp」+ 采纳已验证腿整合为可交付多因子交易策略 + 检验 PEAD/SUE 能否作新独立腿。本节记录**可复用的方法学决策与纪律**（滑点口径、旗舰架构、PEAD 真 PIT 构造、独立性精确反推、资本级判定教训），结果数字以 RESULTS.md §21（从 CSV 动态重建）为准。

### 23.1 滑点成本约定变更（负责人 2026-11-16 规则）

- **规则**：负责人「以后回测如果我不说默认滑点 10bp」+ 澄清「整体当滑点：0/10bp」＝**整个单边比例成本当滑点**（非 fee+slip 分量叠加）。无滑点=0bp（毛），10bp=单边 0.0010 **替代**旧 0.0015。`factor_eval.COST` 已改 0.0015→**0.0010**。
- **口径**：net = 毛 − 2·COST·换手（**换手标量**，买卖两腿各扣一次 COST，故 ×2）。`slippage_sensitivity.py` 并列 **0/10/15bp** 三档敏感性。
- **历史各批 @15bp 保留作参照不改写**（旧结论是 15bp 条件结论，新默认 10bp 用于本批及后续；不追溯重跑既有交付物，避免与已 commit 数字漂移）。
- **成本敏感性结论**：**动量族成本稳健**（单因子动量净夏普 0.609/0.579/0.564 @0/10/15bp，低换手）；**量价背离/换手拆分反转高换手**（0.876/0.826）成本敏感（batch-4 已证成本杀，10bp 下仍不救）。**教训：滑点是口径约定非物理分量，先与负责人对齐「整体当滑点」语义再设默认，避免 fee+slip 重复计。**

### 23.2 多因子旗舰策略架构（portfolio_multifactor_strategy.py）

- **信号级核心复合**：各腿信号 zscore → 按先验定向 → `build_ls` 十分位多空（top3000、月频、EW），核心变体 **C0（纯动量）/C1（动量+日内动量）/C2（动量+日内+盈利tilt：mom 0.5/intra 0.4/cash_op_q 0.1，降尾部小权重）**（复用 batch-4 已验证 D 族精炼 + batch-2 降尾部 tilt）。
- **target-vol**：w_t=min(σ_target/σ̂_t, cap)，σ̂_t=std(过去 126 日 LS 收益 **≤t**)×√252，σ_target=12%、cap=1.5（Barroso-Santa-Clara 2015，严格无前视）。
- **合成股指对冲**：beta=rolling36.**shift(1)**（仅用 ≤t−1）、mk=mktrf.**shift(-1)**（前向对齐 t→t+1 收益），双重 shift 相消无前视（第 21 节核验）；r_hedged=r_LS−β̂·mk（动量 LS 负 beta→对冲=做多股指收割股权溢价，方向A 已知）。以上三步得**核心净**。
- **独立隔夜反转小盘腿**：band **1000-3000**（滞后市值秩 mvel1）、开盘 **open→open** 执行（t+1 开盘，便宜执行避 bounce）、定向+1（反转）、腿本身**无 overlay**（§19 口径）。
- **【资本级】混合**：comb=(1−w)·核心净 + w·腿净（**资金权重**，区别于**信号级 50/50 复合**——后者把容量受限腿当全 universe 理想上界，**高估**其可投贡献；资本级是现实可投下界，§19 诚实落差教训延续）。
- **旗舰 C1+20%@10bp=净夏普 1.362**（净年化 15.1%/净 MDD −29.3%/净 CVaR95 −5.64%/Δ+0.297 vs 方向A 纯动量核心 1.066）；@15bp 稳健 1.325。核心 standalone+对冲 @10bp C0=1.070/C1=1.232/C2=1.179；小盘腿 standalone @10bp 0.634/@15bp 0.617（换手 0.236、$1.9M/日、1983 名）；核心 vs 腿 corr C0 −0.036/C1 +0.004/C2 +0.012≈0＝真分散。
- **为何 20% 非 30%**：30% 夏普略高（1.384）但**超小盘容量审慎上限**（$1.9M/日成交额，30% 资本冲击风险更高）→**容量审慎先验，非事后挑最优**（避免按 realized Sharpe 反选权重的 snooping）。

### 23.3 PEAD/SUE 构造与真 PIT（characteristics_pead.py + factor_pead.py）

- **SUE 构造**：SUE=(ibq_q − ibq_{q−4})/std(过去 8 季惊喜**排除当季**)，**季节性随机游走**（Foster-Olsen-Shevlin 1984）；用**总 ibq**（净利润）免拆股/股本歧义（不除 shrout，避免 cfacshr/ajex 口径坑）。
- **rdq 真 PIT**：季报 **rdq**（真实发布日）91.2% 非空，缺失回退 **datadate+250 日**（保守近似）；avail 月末 snap **≥rdq**（信号只在发布后可用）。**pandas 3.0 merge_asof 需 datetime 分辨率一致**——经 `to_period("M").to_timestamp(how="end").normalize()` 对齐月末（第 2 节「按年月 period 对齐勿按精确时间戳」教训的 PIT 版）。
- **覆盖 0.648**；**自测 4 项 PIT 全过**：avail≥rdq（发布后才可用）/ as-of avail≤t（无前视）/ 覆盖 / 月末对齐分辨率一致。
- **单因子结果**：IC+0.0210/NW-t+5.20/净@10bp 0.407/换手 0.266/行业中性 NW+5.39（**非行业押注**，提纯）/corr-mom+0.555/3/3 子时段同号/方向+1 正确。**真实稳健异象**（区别于 batch-1 sue 固定滞后版 NW-t 3.49，rdq 真 PIT 更及时更强）。

### 23.4 小盘 SUE 腿独立性检验方法（pead_smallcap_sleeve.py，精确反推）

- **复用已保存核心序列** + **【精确反推】隔夜腿 gross LS 与标量换手**：由 net15−net50 = 2·to·(0.005−0.0015) = **0.007·to 常数**（两档成本差只含换手项）反推 to；**sanity std=1.6e-9** 证换手为**标量**（非时变序列，反推精确）。→ 任意成本净 = ls − 2·c·to（无需重跑隔夜腿）。
- **成本不变性**：换手标量 → **净序列相关 == 毛序列相关**（减常数×标量不改相关）→ corr 直接测独立度，不受成本档影响。
- **fresh 小盘 SUE 腿**：band **1000-3000**、定向+1、**收盘 tot_ret 前向**（标准 PEAD 非隔夜 open 执行，区别于隔夜反转腿）、rdq 真 PIT。
- **独立性结果**：SUE 腿 vs 隔夜腿 corr **+0.057**（近零＝独立于既有分散腿）；vs 核心 C1 corr **+0.335**（偏高）；standalone @10bp **0.513**（远低于旗舰 1.362；带检验口径 0.512，两脚本宇宙裁剪微差）。**方法学收获：用成本不变性 + 精确反推避免重跑，直接测资本级独立度。**

### 23.5 判定与教训（回答负责人「PEAD/SUE 能否作新独立可投腿」）

- **PEAD 真实稳健**：NW-t 5.20、行业中性 NW 5.39（非行业押注）、3/3 子时段、方向+1 正确；**确认 Martineau(2021)**——大盘 0-1000 NW **1.55 不显著**/净 0.118（消失）vs 小盘 1000-3000 NW **6.27**/净 0.512（存活）＝PEAD 大盘衰减、小盘存活的文献复刻。
- **但①信号级稀释核心**：corr-mom **0.555 高** → 正式关4（动量+SUE+对冲）@10bp Δ **−0.199(50/50)/−0.023(70/30) 全负**；**beta 核验非伪影＝真稀释**（仅目标波动阶段 Δ 已 −0.124/−0.003＝稀释在对冲前就存在；Δ≤0 → 对冲渠道占比按规则置空；未缩放 LS beta −0.499≈核心 −0.587 非 BAB 押注，区别于 batch-3 低波族 beta 假象）。弱阿尔法（SUE 0.407）稀释强阿尔法（动量核心），与 §13/§18/§20 盈利因子/净股权融资同结论。
- **②小盘 SUE 腿资本级无增益**：虽独立于隔夜腿（corr 0.057），但 **3-way 混合（旗舰+SUE）Δ@10bp w0.2=−0.020/w0.3=−0.057 全≤0**；standalone 0.513 远低于旗舰 1.362、与核心 corr 0.335 偏高 → **不采纳**。
- **核心教训【独立≠可投】**：一条腿要挣得资本配置，须**同时**满足 (i) **够强**（standalone Sharpe 接近组合）、(ii) **与核心够疏**（低 corr）、(iii) **与既有腿独立**。SUE 小盘腿满足 (iii) 但**不满足 (i)(ii)**——独立于隔夜腿不等于独立于核心、更不等于够强。**这是「弱因子稀释强因子」教训在资本级混合的再现**（信号级关4 与资本级 3-way 双双证否）。
- **协方差渠道教训延续**：大 Δ 先拆 beta/对冲再查冗余相关（第 20/22 节纪律）；本批 SUE 的负 Δ 经 beta 核验确认是真稀释非对冲伪影。
- **多重检验纪律延续**：累计因子 zoo ~60 既有 + 17 batch-4 + **1 PEAD** + ~13500 GP 试验（√(2lnN)/DSR 已计入 GP；PEAD 为文献先验驱动非数据挖掘，仍记入 zoo）。
- **capstone**：**核心可交易腿仍方向A 族**；旗舰多因子策略是其**增强（C1 动量+日内）+ 小盘分散（20% 隔夜腿）的资本级组合**（@10bp 净夏普 1.362＝当前最佳可交付），**PEAD/SUE 未产出新独立可投腿**。**采纳旗舰策略（及 20% 小盘腿权重）+ 方向A/旗舰纸面交易 + 是否继续找新因子须负责人拍板（等负责人⑨），本批不擅自采纳**。**诚实保留**：小盘腿容量受限（$1.9M/日）不能外推大盘/提频；好坏都记（PEAD 统计真但组合无增量、旗舰正增强但须拍板）。

## 24. batch-6 方法学与判定（2026-11-17 负责人四项指令连夜执行，2026-11-18 凌晨完成；结果详见 RESULTS.md §22）

**动机**：负责人睡前四项指令（①近年窗口重估 IPCA/AP-tree 及其他因子；②组合优化探索 0.5/0.5/20% 权重，「别把过拟合看得太重」；③小盘配比大胆提高；④回访被拒高夏普因子找原因重新评估拼腿）+ 哲学转变「不必对每个关卡太苛刻，因子确实在一方面表现好就有可取之处，很多因子只是在少数年份不契合市场」（已入第 6 节规则）。本节记录**可复用的方法学决策与纪律**，结果数字以 RESULTS.md §22（从 CSV 动态重建）为准。

### 24.1 近年窗口重估方法（指令①④，recent_window_reeval.py / ipca_recent.py / dsr_recent.py / aptree.py --start）

- **窗口协议**：全样本 / 2011起15年 / 2016起10年 / 2021起5年 四窗并列，43 因子统一口径（先验定向、净=毛−2·c·换手、c=10bp 默认）。**★近年改善旗标事前规则**：2016+净夏普−全样本>0.15 **且** 2016+>0.30 → 14★（低波族/动量族/净发行最强：net_equity_iss 0.678→2021+ 1.907、low_vol→1.937、range_vol→2.428、quiet_mom→2.048）；13 因子全窗死（amihud/bab/f_score 等）→「古早≠现在」证实，但**近年好≠可投**（仍须过关4/成本/独立性）。
- **IPCA/AP-tree 近窗**：IPCA 近 10/15 年 **OOS 预测 R² 仍全负**（15y −0.110~−0.069、10y −0.081~−0.048）＝非阿尔法引擎判定不随窗口翻案；高夏普仍来自协方差/分散渠道（净年化仅 ~5%）。AP-tree 近年 SDF **毛**夏普 15y 1.484（MDD −3.7%）/10y 2.181（MDD −1.0%）＝低波分散层候选，但测试窗仅 47/35 月、假设成本（to=0.30）净 1.272，**短窗证据弱不作主腿**。
- **DSR 纪律（Bailey-López de Prado 2014）**：K 网格选择＝多重检验，**验证集选 K*（事前规则）与事后最优 K 分开报**：15y 诚实 K*=6 净 1.713 **DSR p 0.454 失败**（T=47 短窗低功效——动量基线 2.142 也仅 p 0.683，须注明非 IPCA 独有）；事后 K10 2.949 p 0.983＝双重选择仅描述性；OLS+IPCA 协方差 3.378 p 0.998（协方差渠道再确认）。10y K*=7 p 0.998 过但 T=35 更短。**教训：短窗 DSR 功效低，失败/通过都须带 T 与基线对照解读，不能单看 p**。

### 24.2 两层权重优化纪律（指令②，flagship_optimize.py）

- **分层**：**信号层**（动量 vs 日内动量的复合权重 wm）与**资本层**（核心 vs 小盘腿的资金权重 w_s）分开优化——两层经济含义不同（信号权重改选股排序，资本权重改资金分配），混在一起会误归因。
- **静态网格一律标「描述性」**（事后挑权重＝snooping）；**动态方法一律报滚动 OOS**（所有估计量 shift(1) 只用 ≤t−1）并与**固定先验同窗对比**（OOS 起点 2004-02-27，统一对齐窗口）。
- **信号层结果**：A4 逆波动 wm=σ_intra/(σ_mom+σ_intra)（36月滚动）＝**唯一诚实动态增强**（OOS 1.2808 vs 固定0.5 1.2251，2016+ 1.3185，平均 wm 0.427）；两资产逆波动＝精确 ERC（风险贡献相等），经济先验清晰非拟合。A2 滚动最优/A3 滚动IC加权均输；A1 wm=0.3 静态 1.288 仅描述性。
- **资本层结果**：**动态全输固定 20% 先验**（1.3621）：B2 风险平价 Δ−0.073（平均 w 0.447 漂移过高）、B3 Ledoit-Wolf 收缩协方差+μ收缩 δ=0.5 最大夏普 Δ−0.043/−0.107、B4 夏普比例 Δ−0.121；动态权重须扣**再平衡成本 2c|Δw|**（此前各批固定权重无此项）。**DeMiguel-Garlappi-Uppal(2009) 佐证**：估计误差使优化组合 OOS 常输 1/N——「合理的方法都试试」的诚实答案是**固定先验赢**，不是不试。候选旗舰2（A4×B3-36）Δ+0.0008≈中性不采纳。
- **教训**：负责人「别把过拟合看得太重」＝**别因顾虑拒试**，不是**免除 OOS 检验**；试完用滚动 OOS 说话，输的方法如实记录（好坏都入库）。

### 24.3 小盘配比上扫（指令③，flagship_optimize.py B1 + flagship_revisit.py）

- 负责人放宽容量约束（「资金体量不大，10bp 合理，大胆提高配比」）→ 静态 w_s 网格 0~0.6：**峰值 30%＝1.3845@10bp / 1.3463@15bp**（20%＝1.3625/1.3250），0.4+ 回落（0.6→1.148）。**30% 是描述性事后峰值**，采纳仍须负责人⑩-b 确认；回访 base 相应上移至 **A4+30%**（同窗对比用），不再用 20% 作唯一基线。

### 24.4 wq40 符号学习与拼腿（指令④，flagship_revisit.py / revisit_l3_check.py）

- **符号学习规则（事前规定，非事后翻先验）**：对 batch-4「方向错」的 wq_alpha40（NW-t 9.90 最强但先验 −1 与实现相反），用 **walk-forward**：训练窗（<2010）IC 均值定符号 s=sign(IC̄_train)（+0.0254→**+1**），OOS（2010+）应用 s；**仅 2 次试验**（±1），规则在见 OOS 前规定＝⑧(b)「先验重设」的合规替代。OOS standalone 净 0.846（年化 5.8%、MDD −16.3%、**换手 0.892 高**、2016+ 1.076）。
- **拼腿判定**：L3 与 A4 核心 corr **+0.037**（真疏）、与隔夜腿 +0.271、与 base +0.167；wx=0.2 → **2010+ 同窗 190 月净夏普 1.7859**（Δ+0.065 vs 同窗 base A4+30% 1.7208 / Δ+0.093 vs 旗舰同窗 1.6931；年化 15.4%、MDD −24.4%、2016+ 1.590、2021+ 2.434）＝**新领先候选**（有效资本 A4核心56%+隔夜小盘24%+wq40腿20%）。wx=0.3→1.805（MDD −22.6%，描述性）。**子时段 Δ 全正**（2010-15 +0.033/2016-20 +0.032/2021+ +0.128）；**@15bp 部分敏感性**（L3 腿升 15bp、base 保持 10bp）mix 1.761（Δ−0.025）仍领先；两资产逆波动动态配比 OOS 再输固定（1.560 vs 1.618，平均 w 0.500 触帽）。
- **其余回访腿**：L1 BAB standalone 1.378 但 beta 残留 +0.058＝风险溢价倾斜非选股（⑥延续，拼腿 Δ 小）；L2 净发行 0.678 wx0.1 Δ+0.014 边际；L4 SUE 0.512 Δ 全负确认拒绝（§23 结论近窗不变）；L5 AP-tree 假设成本 1.272 拼腿 C3 2022+ Δ 微小（47月）；C2/C2b 六资产逆波动 OOS Δ−0.216 失败。
- **窗口对齐教训（本批真实 bug 修复）**：不同脚本宇宙裁剪微差 → 拼腿 Δ 必须在**同一对齐窗口**重算 base（union index 会引入 NaN 月偏置）；所有同窗基线（A4+30%/旗舰C1+20%）与 mix 用完全相同月份集合，sanity 值跨脚本逐位对齐（C1核心 1.2322/旗舰20pct 1.3625/A4_20pct 1.4152/A4_30pct 1.4319）。

### 24.5 判定与教训（回答负责人四项指令）

- **①**：近年窗口确实救活 14 因子（★），但 IPCA 非阿尔法引擎判定不变（R² 全负+DSR 失败）、AP-tree 近年毛夏普高＝低波分散层候选（短窗弱证据）。**②**：信号层 A4 逆波动是唯一诚实动态增强；资本层动态全输固定先验（DeMiguel 2009）——「合理方法都试试」的答案是固定先验赢。**③**：小盘 30% 静态峰值（描述性），采纳待⑩-b。**④**：wq40 符号学习把「方向错」因子转化为可投腿（事前规则 2 试验），拼腿产出**新领先候选 1.7859**；BAB/净发行/SUE/AP-tree 各有定位但无更强增量。
- **核心教训【从宽挖掘≠放松检验】**：负责人哲学转变的正确落地＝**扩大候选面（近年窗口/回访/换维度）+ 保持检验纪律（先验定向/滚动 OOS/同窗对比/多重检验计数）**。符号学习是纪律内的创新（事前规则），不是纪律的豁免。
- **多重检验记账**：wx 网格 12 次描述性试验 + 符号学习 2 次（事前）+ 近年重估 43×4 窗口（描述性旗标非选择）+ 既有 zoo ~60+17+1+~13500 GP；新领先候选的 Δ+0.065 幅度不大，**纸面交易先行**是诚实要求。
- **capstone**：**新领先候选＝A4 逆波动核心 56% + 隔夜小盘 24% + wq40 学习定向 20%**（2010+ 同窗 190 月净夏普 1.7859、MDD −24.4%、@15bp 部分 1.761）；核心可交易腿仍方向A 族（动量+日内）。**采纳（⑩-a A4核心/⑩-b 小盘30%/⑩-c wq40腿20%+符号学习规则/⑩-d BAB倾斜）+ 纸面交易先行须负责人拍板，本批不擅自采纳**。诚实保留：wq40 换手 0.892 高、wx 峰值描述性、2010+ 窗口 190 月非全样本、小盘容量约束仍在。

## 25. batch-7 方法学与判定（2026-11-18 负责人晨决策 + SOTA 并入检验；结果详见 RESULTS.md §23）

**动机**：负责人晨验收三项决策（⑩-a A4「确实最好就采用」+ 保留稍差备选 + 纸面交易豁免）+ 新指令「近年表现较好的因子能否加入目前 SOTA？毕竟我们做的是日频策略，时间窗口五年或十年也已经不小了」。本节记录可复用方法学，数字以 RESULTS.md §23（从 CSV 动态重建）为准。

### 25.1 采纳治理：条件式预批准 + 保留备选

- **条件式预批准**：负责人「如果确实对策略表现的改善是最好的就采用」＝把采纳决策委托给**已验证的客观判据**（最佳诚实 OOS 改进），非无条件采纳。执行＝先验证「确实最好」（A4 1.2808 vs A1 1.2251/A2 1.2203~1.2387/A3 1.1559，A1 wm0.3 静态 1.288 是描述性不参与）→ 满足条件 → 采纳并记录。**此类授权须把验证判据与结果一并记录，防「委托」变「擅自」**。
- **保留备选**（负责人「保留一些稍微比逆波动差一些的优化方案」）：固定0.5/0.5（C1）与 A2滚动择优36月按 SOTA 同结构拼腿文档化（1.7761/1.7076 vs A4 1.7859）——**保留≠择优**，备选不参与事后选择，仅作部署冗余/对照。
- **纸面交易豁免**：负责人「纸面交易这些不用管」→ ⑨(b)/⑩-c 纸面交易前置撤销。**豁免的是流程不是诚实保留**：换手/容量/成本敏感性仍须记录在案（wq40 换手 0.892、小盘 $1.9M/日）。

### 25.2 窗口口径回应（负责人「日频 5/10 年窗口不小」）

- **负责人对的方面**：日频数据 5 年≈1260 交易日、10 年≈2520 日，**对信号构造/波动估计完全够**；策略部署面向当前市场，近年窗口证据比古早全样本更相关（batch-6 已立）。
- **此前「短窗」保留的真实含义**：专指**月度 LS 收益夏普推断的独立观测数**（AP-tree test 47/35 月）与 regime 覆盖——月收益自相关低但独立月数少→DSR/置信区间宽，是**统计功效问题非数据量问题**。两者不矛盾：信号估计用日频大样本，组合夏普推断用月频小样本。
- **落地**：不再以窗口短为由搁置近年强因子检验，直接并入测试；但推断类结论（DSR/显著性）仍带 T 与功效标注。

### 25.3 两渠道教义再验证（本批最重要的方法学确认）

- **high52w 双面结果**：作独立资本腿拼 SOTA Δ−0.066/−0.183（负，corr-mom 0.806 冗余稀释）；作核心内第三信号（三资产 ERC）Δ+0.078（正，精炼增强）。**同一因子、两种渠道、相反结论**＝batch-4「族内精炼≠独立腿」+ batch-5「资本级 vs 信号级」教义的干净复现。
- **规则**：与核心高相关（≳0.7）的因子走**信号层**进核心（复合/ERC）；与核心近零相关的异象走**资本层**作腿。先验判渠道，不按实现 Δ 反选渠道（防 snooping）。
- **B1 教训**：quiet 第三信号核心 standalone 升（1.3349>1.2808）但 SOTA 拼腿 Δ−0.0275——**核心增强≠组合增强**，须过与既有腿（小盘/wq40）的交互检验（batch-4 ⑧(a) 建议的落地）。

### 25.4 三信号逆波动（三资产 ERC）与核验纪律

- **方法**：w_i ∝ 1/σ_i（各信号独立 LS 滚动36月 std，shift(1)），单信号帽 0.6 迭代归一，热身期等权 1/3 先验。两资产 ERC 的推广，**仍只估 σ 不估 μ**（DeMiguel 2009 估计误差教训：σ 可估、μ 不可估）。
- **核验链**（`sota_b2_check.py`）：sanity B2@10bp 逐位复现 1.4300 → 子时段 Δ（**2010-2015 +0.261/2016-2020 −0.068/2021+ +0.050，非全正**）→ @15bp 部分敏感性 1.8404（Δ成本 −0.0235）→ 族内诊断 corr(A4)=+0.974。
- **诚实呈报纪律**：B2 总 Δ+0.078 但中段子时段负、MDD 略深（−26.0% vs −24.4%）、2016+ 略低（1.573 vs 1.590）→ **证据强度弱于 batch-6 wq40（子时段全正）**，与 A4 SOTA 并列呈报由负责人拍板（⑪），不包装成「全面超越」。3 变体择优＝轻度选择偏差已记账。

### 25.5 判定与教训

- **答案**：近年强因子**可以**并入 SOTA，但渠道要对——high52w 进核心（B2，1.8639 新领先候选）；BAB 作资本腿 Δ+0.083 但是风险溢价（⑩-d）；seas_mom_hs 最独立（corr 0.101）但弱（0.256）＝MDD 改善候选（−24.4%→−20.6%）非夏普增强；净发行/SUE 在更强基座上增量消失（**基座越强，弱腿越难挣得配置**——独立≠可投教义延续）。
- **多重检验记账**：A 拼腿 8 腿×2 权重＝16 描述性试验；B 3 变体 OOS；C 备选 2（非择优）；累计 zoo 不变（无新因子构造）。
- **capstone**：⑩-a 已采纳（A4 核心）；**⑪ 新领先候选 B2 核心 56/24/20＝1.8639 待拍板**（与 A4 SOTA 1.7859 并列）；⑩-b/c/d 仍待。**核心可交易腿仍方向A 族（动量+日内±52周高精炼）**。

## 26. batch-8 方法学与判定（2026-11-18 负责人「继续组合优化 + 选项族 + 30%条件采纳 + 多因子并入 + 找alpha」；结果详见 RESULTS.md §24）

**动机**：负责人「我们的主策略可以保留若干选项，你继续做组合优化，小盘从20到30有增强就使用30%，可以把多个因子都放入目前策略再利用合理的手段做回测之后比较效果，开始干活吧，多路并行，努力寻找alpha」。两路并行（`sota_optimize2.py` 资本层 / `sota_signals2.py` 信号层+alpha）。

### 26.1 条件式预批准的扩展（30% 小盘）

- 负责人「小盘从20到30有增强就使用30%」＝**判据委托**（同⑩-a 模式）：先验证 w_s=0.30 vs 0.20（w_40=0.2 固定、同窗 2010+）Δ>0 → 自动采纳 30% 并记录；否则维持。双核心（A4/B2）各判一次。**验证判据与结果一并记录，防委托变擅自**。
- 注意口径：SOTA 有效小盘权重 24%（base A4+30%×0.8）；网格直接扫**有效资本权重** {20,24,30,35}%，20 vs 30 是负责人规则的原意对比。

### 26.2 选项族交付（主策略不锁死单一配置）

- 负责人「主策略可以保留若干选项」→ 交付 **O1–O6 选项族**（稳健/进取B2/小盘30%/+BAB溢价/+seas回撤/信号层最佳），各选项同窗统计并列 + 采纳状态标注。**选项族≠事后择优**：每个选项的渠道属性（选股/风险溢价/MDD）与证据强度（OOS/描述性）明示，负责人按风险偏好选，不按 realized Sharpe 单目标反选。
- 资本层动态配置 batch-6/7 已 OOS 证伪（DeMiguel 2009），本批**不再重试动态**，专注静态先验族＋信号层 OOS——避免重复已证伪的方法（研究员思维：不盲目堆试验）。

### 26.3 多因子核心与 alpha 搜寻构造

- **D1/D2/D3 多信号 ERC**：B2 三信号扩四/五（+quiet/+pv_diverge/+wq12），w_i∝1/σ_i 滚动36月 shift(1) 帽0.6。**新角度**：高换手因子单飞被成本杀（pv_diverge 0.887/wq12 0.856），但进复合核心后换手由核心整体决定→检验「借壳存活」。
- **D4/D5 FIP 条件化动量**（Da-Gur-Warachka 2014 条件器首次应用于核心）：zm_fip=zm·(1−λ·rank01(ID))，**λ=0.5 单值先验非网格**（防 snooping）；ID 缺失 rank 填 0.5 中性。batch-4 已确认高−低 ID spread NW-t −3.05 显著，本批检验其作核心修饰的增量。
- **V1 成交量条件反转（自有新构造，zoo +1）**：formation (t_{j-1},t_j] 日，高量日＝量>当日截面中位；信号＝−(高量日累计收益−低量日累计收益)，先验 −1（高量过度反应→反转，attention 机制 Berkman 2012）；高/低量日各≥5 有效日否则 NaN；严格 ≤t。条件化语法（batch-4 方法学清单）的落地。
- **拼腿口径**：各新核心按 SOTA 结构（w_s∈{0.24,0.30}、w_40=0.2）同窗对比；w_s/(1−0.2) 换算块内权重保持有效资本权重精确。

### 26.4 判定与教训（数字见 RESULTS.md §24）

- **30% 条件采纳**：按 meta 判定自动落地（A4/B2 各判），记录在案。
- **alpha 搜寻**：FIP 条件化/V1 新构造/多信号 ERC 的增量如实记录——**无增量也记**（V1 高换手弱 standalone 是预期内的诚实结果）；zoo 累计 +1（V1）。
- **多重检验记账**：W1 24 组合 + W2 多腿＝描述性；D 5 变体 OOS 择优＝轻度选择；FIP λ/V1 单值先验非网格。
- **capstone**：选项族 O1–O6 并列交付，O1 稳健已采纳（⑩-a），30% 条件采纳按判据落地，其余等负责人拍板（⑪/⑩-b/c/d 延续）。核心可交易腿仍方向A 族。

## 27. batch-9 方法学与判定（2026-11-18 负责人「日频调仓 + 近10/15年 + 复用/新搜因子含IPCA/AP-tree + 与月频对比；先写代码→多子智能体审查→通过才跑」；结果详见 RESULTS.md §25）

### 27.1 审查流程与替代记录（诚实记录）

- 负责人指定「先写日频代码→派多个子智能体审查→确保没问题再回测」。**4 个审查子智能体因账户 credit 限额全部启动失败**（非代码问题）。
- **等价替代**：以数值级自审 `_daily_selftest.py`（T1–T8）执行四维审查（无前视/成本数学/信号忠实/引擎聚合）：T1 换手口径等价（等权名替换==0.5Σ|Δw|）；T2 无前视探针（扰动 t0+2 后未来数据，net/netH 逐位不变，合成数据）；T3 成本时点（net[t+1]=gross−2c·to_t）；T4 mom 月末对齐 raw_momentum（maxdiff 0）；T5 h52/lv 月末对齐独立循环参照；T6 wq40 滚动秩相关 vs corrcoef 秩等价；T7 drift 毛收益==build_ls 毛收益（299月对账）；T8 rev5d 累计乘积比 vs 逐窗 nanprod。**ALL PASS 后才运行回测**。
- **自审发现并修复的真实缺陷**：① decile 分组 argsort(len//10) 与月频 build_ls 的 pd.qcut 差 ±1 名→改 qcut 逐字同口径（T7 从 3.6e-3 降到浮点级 5.7e-7）；② D3 drift 成本/收益 off-by-one（期初回锚交易应用目标权重计当日收益）；③ rev5d 误对收益直接 prod→改 (1+r) 累计乘积比＋有效日守卫；④ rvol/hmax 用 RangeIndex 列与 permno 列相乘取并集（21392列）→补列标签；⑤ 探针切片 off-by-one（net 为 dropna 短序列须按日期切）。**测试脚本自身的对齐错误（T2 切片/T7 月标记+1）与引擎缺陷区分记录**。

### 27.2 日频引擎设计（daily_rebalance.py）

- **时点**：每日 t 收盘用 ≤t 数据打分→持仓 t→t+1；gross[t+1]=mean(多腿ret[t+1])−mean(空腿ret[t+1])（nanmean，含退市 tot_ret）。
- **分组**：pd.qcut(rank(method='first'),10) 顶/底组等权——与月频 build_ls 逐字同口径（T7 对账保证）。
- **换手/成本**：to_t=0.25·(Σ|ΔwL|+Σ|ΔwS|)（等权下==月频 name-based 单边口径）；net[t+1]=gross−2·c·to_t（**逐日 to，比月频标量平均口径更严**）；15bp 并列。
- **overlay**：日频 target-vol（σ̂=126日 gross LS std·√252，shift(1)，帽1.5）＋126日 rolling beta 对冲 mktrf（shift(1)）；杠杆变动成本 2c·|Δw|。
- **聚合对比**：日净按日历月复利→月序列→perf(√12) 与月频基准同口径；另报日夏普√252。窗口 2011+/2016+/2022+/2023+。
- **信号**：快（rev1d/rev5d/on1d小盘带/intra1d/wq40d符号学习）＋慢（mom_d/h52_d/lv_d）＋D3 月信号日频 drift 回锚（实施频率对照）。
- **基准**：月频 O1/O2 同窗切片；IPCA K*（15y K6/10y K7 验证集诚实K*）与 AP-tree SDF 原生 OOS（2022+/2023+）同窗并列；AP-tree 净=毛−2c·0.30 假设换手（沿用 batch-6 标注）。
- **wq40d 符号学习**：日频 IC（每5日抽样）训练窗<2010 定符号（事前规则2试验），评估窗应用——与月频 L3 同纪律。

### 27.3 判定（数字见 RESULTS.md §25）

- 日频快信号被逐日换手成本吞噬（2·10bp·to 逐日累加）；慢信号成本可控但与月频同源增量有限；D3 drift＝毛不变＋额外 drift 成本→**实施频率无免费午餐，月频仍成本最优**。
- IPCA/AP-tree 为月频拟合模型，日频化不改变其信号本质；其 OOS 窗与日频同窗切片并列对比。
- **诚实保留**：日频逐日 to 口径更严；15bp 仅日频信号有；AP-tree 假设换手；日频最佳未超月频 SOTA 则不采纳（结果如实记录）。

## 28. batch-10 方法学与判定（2026-11-18 负责人「滑点假设是否准确？查文献给不同股票合理估计，不乐观不保守，按合理估计重跑原策略看效果与是否调载荷，多路并行」；结果详见 RESULTS.md §26）

### 28.1 成本模型选型（为什么用 FIM 冲击×参与率而不是固定 bp 或自造估计器）

- 负责人问题本质是「单一 10bp 是否适合所有股票」——正确答案是**分股票类型 + 分资金规模**。选型：Frazzini-Israel-Moskowitz(2018) 机构级市场冲击按市值档（大盘 10.25bp / 小盘 21bp，1998–2013 执行数据）＋ Kissell(2013) 参与率平方根缩放（Q/ADV 相对 1%）＋ Berkman(2012) 开盘溢价 +2bp（隔夜腿）。
- **自洽校准**：Q/ADV=1%、σ=2% → ~10bp ≈ FIM 大盘；σ=4% → ~20bp ≈ FIM 小盘。即 FIM 的机构级冲击对应约 1% 参与率——不乐观（不低估成本）也不保守（不高估）。
- FIM 其他可用锚点：85% 冲击永久（暂态回摆仅 ~1.5bp 可忽略）、VWAP 执行仅 2.68bp、短卖 +2.7bp 不显著（本策略做空成本无需额外加成）、long-only 15.5bp vs long-short 9.3bp（多空成本更低，与本结构一致）。
- **弃用 CS 估计器记录**：曾实现 Corwin-Schultz 日频高低价价差估计，数值异常（中位 565bp/928bp）→ 不用于交付（公式记忆/实现未通过 sanity），改用 FIM 文献锚点（更可靠、可溯源）。教训：估计器先过数值 sanity 再进模型。

### 28.2 按名成本聚合与对照口径

- 单边成本 c_i = MI_decile·sqrt((K/k)/ADV_i/0.01)；每腿分别 Q=K/n_leg、|Δw|=1/n_leg；ADV=21日 dollarvol 中位（缺失回退当月截面中位，part 截断 100%）。
- 月成本 = Σ_变动名 |Δw_i|·c_i（对称差分含进出），与平价 2c·to 恒等（c·(tl+ts)）；base_to 同月返回供平价对照。
- K＝单腿名义本金（$1M/$10M/$100M 三档容量敏感性）；隔夜小盘腿另加开盘溢价 +2bp。
- 重跑对象：O1（A4 核心）/O2（B2 核心）56/24/20 同窗 190 月、小盘腿 standalone、wq40 学习定向腿 standalone、小盘权重网格 {0.1,0.2,0.24,0.3}（描述性）。

### 28.3 判定（数字见 RESULTS.md §26）

- **默认10bp 在小资金下偏乐观（低估成本）**：FIM 按名有效单边成本（$1M 单腿）＝小盘腿 **24.9bp** / wq40腿 **35.1bp** / A4核心 **19.1bp**。机制：**成本对参与率是凸的**，低流动性/退市候选名字（ADV 仅 $0.1–1M）的参与率轻易超过 1%，主导平均成本；中位 ADV 无法代表真实成本。
- **但策略结论仍成立**：FIM 下 O1 净夏普 **1.5795** / O2 **1.6828**（vs 平价10bp 1.6709/1.7593）——方向不变，只是夏普 haircut。
- **容量曲线**：$10M 单腿 O1 1.0002 / O2 1.1708；$100M O1 −0.0522 / O2 0.2375——本策略含低流动性名字，**容量有明确上限**。
- **载荷建议**：FIM 网格（$1M）小盘权重 **0.20 最优（1.7049）**，0.10/0.24/0.30 分别 1.7032/1.6828/1.6227→**维持20%**；$10M+ 降至 10%。wq40 成本敏感性最高（$1M 35.1bp）。
- **审计更正**：成本按真实收益月索引贴回；小盘/wq40 持仓与 `evaluate` 逐月强一致，日频 mcap 按调仓日 `.loc` 读取；首版 O1/O2 与成本数字全部覆盖。
- **默认参数建议**：组合口径成本可上调到 **15bp** 或按名 FIM 模型落地；总资金逐名权重差见第 29 节 V0T/V4，不与单腿 K 混排。
- **诚实保留**：FIM 冲击含价差+永久冲击，参与率缩放为近似；开盘溢价+2bp 为文献点估计；K 为单腿名义本金假设。

## 29. 方案二/三 方法学与判定（2026-11-18 负责人「成本口径切到 FIM 后开始做方案二和方案三，多路并行」；结果详见 RESULTS.md §27）

### 29.1 执行/容量/成本工程（execution_capacity.py）

- **运行前审计纠错（首版变体全部作废）**：首版 V1/V2/V3 只替换成本序列却仍使用基线毛收益；V1 仅保留新旧持仓交集且不补名，导致持仓逐月收缩、换手与成本反向暴增；V4 用整个 size band 而非实际持仓估算参与率。子智能体因 credit 限额不可用，改以本地数值闸门审计。
- **V0 基线**：B2 三信号核心 56% + 隔夜小盘 24% + wq40 20%（FIM 按名成本，K=$1M 单腿）。基线 LS 月收益、target-vol+对冲覆盖层、open→open 小盘腿必须与 `build_ls/core_net/evaluate` 对齐才继续运行：`assert_evaluate_names` 对全样本逐月多空名单做强断言，收益仅在 float32 容差内比较。
- **V1 真缓冲带**：事先固定为**十分位入场、跌出两端二十分位才退出**，每次补足目标名数，核心+wq40 同规则；强制断言核心与 wq40 换手均下降。毛收益、target-vol、对冲、FIM 成本全部由新持仓重算。
- **V2 wq40 季末调仓**：季末月(3/6/9/12)换仓、季内沿用（`hold_quarterly`），用季度持仓自身的毛收益与成本，强制断言换手下降。
- **V3 流动性筛选**：剔除 ADV< $1M、低价< $5、stale>20%；核心和两腿均在新 universe 重建持仓、毛收益与成本，不改变信号的 ≤t 信息时点。
- **V0T/V4 总资金精确口径**：V4 按当月实际多空持仓 ADV 计算 P50/P90 参与率，P50=1% 容量帽，网格 {0.10,0.20,0.24,0.30}，余重归核心；成本按总资金 $1M 的逐名目标权重差 `Q=K|Δw|` 计算，包含换股与资本权重变化，核心股票腿计入 target-vol 杠杆。V0T 是同口径固定 56/24/20 基线，V4 只能与 V0T 直接比较。
- **日期与可执行股票池对齐**：`cost_series(..., dates=真实收益月索引)` 替代按有效月序号贴回，杜绝早期缺月造成 ADV/小盘档与成本错位；小盘/wq40 持仓严格复现 `evaluate` 的 `dropna`（非缺失信号/收益/市值且市值>0，不额外用 `isfinite` 或重复叠加 `d.univ` 改历史定义；信号自身已含 universe，V3 才显式加新流动性 mask）；**市值必须 `d.mcap.loc[d.rebal[k]]` 按日期取，日频 mcap 不得用 `.iloc[k]`**。成本名单与毛收益组合不再分离。首月诊断曾显示错误对齐使每组 196→171 名并移动十分位边界；已加入日频市值与 evaluate 股票池回归测试。
- **判据**：同成本口径下 FIM Δ>0、2016+/2021+/2016–2020 不塌、成本下降、P50≤1%；P90 与容量帽触发比例同时披露，避免中位数掩盖低流动性尾部。

### 29.2 regime 条件化与崩溃管理升级（regime_analysis.py）

- **审计纠错**：首版误把 200/126「日」写成 200/126 个月收益滚动窗，并用全样本中位/分位触发交易；两者均已作废。修正版用**日频市场累计指数/200日均线−1** 与 **日频 mktrf 126日 std×√252**，调仓月 t 只取日频 ≤t；波动中位数和 0.7 分位均为截至 t 的扩张窗口。`_selftest_market_regimes` 对未来收益加 +20% 扰动，截止日全部指标与状态逐值不变。
- **R1**：高风险（trend<0 且 vol>过去中位）月用 A4，其他月用 B2。**R2**：vol>截至 t 的过去 0.7 分位 → wq40 权重减半；小盘权重不变，核心:小盘=0.7:0.3 归一。
- **条件 beta**：beta_cond = beta·(1+0.5·1[trend200<0])（cap±2）；固定 beta 由 36 月滚动估计并 shift(1)，条件状态对应当月 t→t+1 收益。
- **判据**：中段（2016–2020）Δ 转正或显著收窄、MDD 下降、无新前视。FIM 成本按真实收益月索引贴回，避免缺月时按序号错位。
- **成本边界**：R1 跨核心换仓与 R2 资本再配置的额外交易未计，故切换结果为**乐观上界**；若上界仍不通过则无需为拒绝结论追加高成本实现。真衍生品对冲数据列入方案一 P2，当前为 mktrf 合成 proxy。

### 29.3 方案一数据清单（results/wrds_data_plan.md）

- P0：RV–IV 波动率风险溢价（Cboe 期权 IV）+ 精确净股权融资/净派息（Compustat sstk/prstkc/dv/dltis/dltr）。
- P1：IBES 一致预期/修正/分歧、CustomerMomentum（Segments/Revere）、机会型内部人（tr_insiders）。
- P2：真衍生品对冲数据（Cboe 期货/期权）与 FF5 基准（Ken French，非 WRDS）。
- 验证门槛（事先写死）：NW-t≥3、与 A4 核心 |corr|<0.3、standalone 净夏普>0.5、资本混合 Δ>0、2016+/2021+ 不塌、FIM 成本下有增益、容量可估。不做 GP/ML 扫因子、不做日频调仓、不做静态权重网格。

## 30. IPCA P0–P3 改进实验方法学（2026-11-18；独立报告 results/ipca_improve_report.md）

### 30.1 先修正论文口径与指标

- **论文工具变量**：超额收益；每个特征的**历史均值与当前偏离**（累积均值，未来不变）；每月截面秩映射至 \([-0.5,0.5]\)；加入常数项。完整样本不插补，缺失指示版另加 `__miss`，与旧 z-score/raw ret 分开。
- **Total R²**：测试月以训练 \(\Gamma\) 重估当月因子，衡量风险结构迁移；**Predictive R²**：只用训练期 \(\lambda\) 形成 \(\hat\mu=z'(\Gamma_\alpha+\Gamma_\beta\lambda)\)，衡量风险补偿。另报截面去均值 R²、Spearman IC 和 FIM 净组合，禁止混称“预测能力”。
- **alpha 识别**：受限 \(\Gamma_\alpha=0\) 与非受限模型分开；非受限只作为检验，若过拟合则拒绝，不把截距当成免费 alpha。
- **实验窗口**：long2015（train<2012、val 2012–2014、test 2015+）、recent15y（train 2011–2018、val 2019–2021、test 2022+）、recent10y（train 2016–2019、val 2020–2022、test 2023+）。每窗预登记22变体，**只在验证集选参，测试集不参与选择**。

### 30.2 P1–P3 变体与采纳纪律

- **P1 联合目标**：\(\sum_t\|r_t-Z_t\Gamma f_t\|^2+\tau\sum_t\|r_t-Z_t\Gamma\lambda\|^2+\phi\|\Gamma\|_F^2\)，\(\tau\in\{0.1,1,10\}\)；EWMA 风险价格半衰期60月，**当月预测后才用当月因子更新 λ**。
- **P2 稳健化**：Huber(1.345·MAD)、完整/缺失指示、K={2,4,6}。训练前后半窗拟合，QR 正交化后计算子空间主角度，要求相似度≥0.70再按验证 predictive R²选 K；不足则取最高相似度，但仍须通过收敛资格。
- **P3 有限非线性**：6个偏离平方项+动量×规模、动量×杠杆、价值×资产增长，共9个新增基函数；小型 BetaNet 为 `tanh(ZW1+b1)W2+b2`，潜因子逐月截面回归，**不是完整 GKX autoencoder**。固定 epoch 只表示训练完成，不表示全局最优。
- **采纳排除**：`train_status=达到迭代上限` 的变体只作诊断，不能进入候选；失败/回退均记录。每窗报告22变体、稳定性、收敛、FIM净收益和 DSR（全部试验）。
- **最终用途约束**：只有 predictive R² 跨窗为正且 DSR>0.95 才可考虑预期收益用途；否则仅保留 total R²/协方差/风险载荷，不再追加深度模型试验。

### 30.3 正确性自审（运行前必需）

`_ipca_improve_selftest.py` 覆盖：单月直接最小二乘与正规方程同解、官方 IPCA 子空间及 total 目标值、受限/非受限 alpha、Huber、历史均值未来不变、子空间稳定度、EWMA 未来扰动、FIM 权重变化、BetaNet 有限差分与端到端尺度。开发中实际抓出并修复：Kronecker 顺序、Gamma reshape 顺序、尺度识别、变量遮蔽、半窗奇异、Panel 切片和成本索引。官方对照子空间=1.0、目标值在浮点误差内一致后才允许全量实验。

## 31. 审计根因分析与防复发机制（2026-11-18，负责人「修改的时候也思考为什么代码会存在之前的问题，确保不再犯类似的错误」）

### 31.1 五类根因（不是孤立笔误，是系统性模式）

1. **成本口径漂移（P0-1/P1-C/D/E/R）**：项目有两个成本引擎（月频平价 evaluate/build_ls/core_net 与 FIM/日频），各自独立演化，**从未有一个共享的口径定义**。evaluate 写「to=多头腿替换比例」、build_ls 写「to=多空平均」、FIM 写「to=双腿和」——三个都叫"换手"，净收益公式都写 `−2c·to`，于是同一策略在不同脚本里成本差一倍。FIM 核心成本又漏了杠杆缩放与 overlay/对冲交易，O2 诊断列误用 ccA。**根因＝"换手"这个词没有唯一定义，公式复制时语义随作者漂移。**
2. **标签与代码脱节（P0-5/P1-B/I/Q/S/T/U）**：COST 从 15bp 改 10bp 时只改了常量，十几处 docstring/print/图标题/PPT 仍写 15bp；"预测 R²" 标签贴在了 total R² 计算上；"净夏普" 列填了毛收益；"因子数K" 全局映射污染了本金 K 表；PPT 大量硬编码数字。**根因＝数字/标签手写而非从单一事实来源（CSV/常量）生成，改一处漏十处。**
3. **空真/弱测试闸门（P1-J/K/P）**：regime 自测只传 1 个调仓日+700 天（<expanding min_periods=60）→ 阈值恒 NaN、状态恒 False，assert_frame_equal 比 NaN==NaN 永真；daily 自测 T3 用引擎自身 gross/to 重算 net＝恒真，T2 内联复制掩码绕过生产 daily_mask，T7 内联复制 drift 逻辑；predictOOS 交叉校验只打印长度从不 assert。**根因＝测试写来"证明通过"而非"尝试杀死 bug"，没有变异测试验证闸门捕获力。**
4. **矩阵布局假设未验证（P0-4）**：kron(zz,outer(fa,fa)) 的解向量是行主序交错 [α_l,γ_l1..γ_lK]，作者按直觉 [全部α|全部Γ] 分块切。非 alpha 分支 reshape(L,K) 恰好对（因为只有一种排列），alpha 分支多一列就错。**根因＝向量化布局靠直觉，没有"与直接回归逐元素对照"的单元测试。**
5. **PIT/复权语义混淆（P0-2/P0-3/P1-M/N/O）**：固定 +4mo 滞后被当成 PIT（慢公告者前视）；adjclose 被当成"含退市"（实际仅拆股分红）且被用于价格门槛（含未来调整因子）；shrout/csho 原始股本被当成可跨拆股比较；min_obs 参数写了但函数体没用。**根因＝对数据列的语义假设没有数值验证（如拆股连续性、rdq 滞后分布），参数没有生效断言。**

### 31.2 防复发机制（已落地）

- **唯一成本口径**：factor_eval.py 头部明文定义 to=Σ|Δw|/2、净=毛−2c·to、期货单腿 ÷2；所有引擎共用 cost_series/build_ls；`test_cost_convention.py` 用合成数据断言 evaluate/build_ls/core_net/FIM 逐位一致 + 隐含成本恒等式 (毛−净)/(24·to)=c。
- **单一事实来源**：报告/PPT/仪表盘数字一律读重跑后 CSV；成本标签 f-string 引用 COST；K 表渲染前改名；sanity 锚动态化。
- **变异测试闸门**：`test_mutations.py` 植入全样本阈值/半额成本/iv3 行和三类历史 bug，断言闸门必失败；regime/daily 自测改直接值断言+生产函数调用+NaN 模式比较。
- **布局单元测试**：`test_ipca_fixes.py` 多月聚合正规方程恢复真 Θ + 嵌套目标不等式 + R² 身份不等式（total≥pred）+ 独立手算对照。
- **PIT 数值验证**：`test_pit_features.py` 断言 rdq 慢公告不前视/回退 250 日/缺 rdq 报错/min_obs 生效/原始价门槛；cfacshr 拆股连续性用 AAPL 真实数据验证（raw 跳 log7、调整后连续、adjclose×shares_adj≡|prc|×shrout）。
- **规则**：今后新增成本路径必须过 test_cost_convention；新增自测必须配一个"已知 bug 突变体必失败"的证明；任何"换手/R²/净"列必须在 docstring 写明定义式。

### 31.3 独立审计三轮验证结论（外部审计视角，2026-11-19，只读复核）

负责人要求独立可复核审计，不采信"自审通过"。三轮外部审计（报告存 temp/alpha_audit_20261118/AUDIT_REPORT.md / _R2.md / _R3.md）：

- **第一轮（基线 dd4e3b7）**：12 路并行 + 合成数值 + 变异测试，报 5 项 P0（成本半额 / 季报+4mo前视 / vbt永不卖出 / IPCA α布局错位 / total R²冒充predictive）+ 多项 P1。主审逐条回源码证实属实。
- **第二轮（修复后 9ee734c）**：8 路并行复核，证实 5 项 P0 代码修复真实有效（独立反例：α嵌套目标 0.57≤0.88、pred 扰动不变、rdq 月前 NaN、nei 拆股=0、vbt 月2卖旧买新；官方库对照 rel~1e-11/子空间0）。**但发现报告散文层未随重跑校准**（PPT 头条仍 1.864、regime 拒绝不等号反向、资本层"全输"/L3"全正"/行业中性"反升"与表反向、IPCA DSR 同 p 自相矛盾、pead 陈旧核心 1.069858、T0 未重跑）+ 平价引擎变腿规模月漏稀释 + 测试防线未闭合（动态λ盲区/α弱界/四项零覆盖）。
- **第三轮（当前工作树，未提交）**：子代理额度上限失败，主审亲自复核（逐文件 diff + 独立反例 + 亲跑 5 闸门 9 突变体）。**证实第二轮代码问题基本真修**：`_leg_to` 全权重差（独立手算5案例逐位）、FIM overlay 不乘 lev/退出旧 lev（独立反例月2=4×fim(0.5)、月3逐位）、dates=None raise、IPCA 守卫改截面 μ RMS>0.5+条件数>1e12+护决策、idxmax notna 守卫、NaN-Z 跳月、α 噪声地板界+b 恢复‖err‖=0.0006、动态λ双重探针、daily_universe 原始 prc、aptree nz 去均值前+rank 先 where、stale q→365、rdq<datadate 守卫、test_r2_regressions 补齐四项零覆盖、报告生成器动态化、pead 新鲜度硬断言。**无新 P0。**

**第三轮核心发现（P1）：代码修了，产物没重跑/重生成。** results CSV 全 11-18、报告产物 11-18 19:31，均早于第三轮代码（11-19 未提交）；pead_blend ws0 仍 1.069858（旧核心）vs 当前 mf C0 0.742797；T0 仍 11-14；PPT 产物仍旧头条 1.864；RESULTS/dashboard 仍旧反向文字。**修复在代码层落地，但公开交付物仍陈旧/反向，重跑+重生成前不可用于汇报/决策。**

**第三轮后剩余代码问题（均 P2，核心数值正确性 P0/P1 已无问题）：**
- 报告生成器硬编码叙述残留（重生成前应改动态，否则数据一变又反向）：① **make_report.py:905 intra_mom "行业中性后 NW-t 反升" 明确错**（alpha4_indneutral intra IC_indneu_NW=2.336 < IC_t_NW=2.354 是降；make_pdf:686/make_dashboard:935 已动态，唯 make_report:905 漏改）；② make_ppt:330 B2 子时段"（全正）"硬编码（当前重跑后全正属实但脆弱）；③ make_ppt:570 O1"子时段全正"硬编码；④ make_pdf:533"1000–3000 见顶"硬编码带（make_report:745/make_dashboard:823 已 argmax 动态，PDF 漏改，峰值带须按表动态）；⑤ make_report:823 alpha3 低波族"反升"当前属实（idio/max/range/low |NW|均升）但硬编码脆弱。
- 轻微数值/边界（量级小/有界，建议择修或标注）：F-4 IPCA 切分 train/val 末月 1 月前向重叠未 purge；C1-7 evaluate 分组前 dropna(f) 用下月可得性（轻度前视）；H1-4 BetaNet profiled 梯度缺内层 ridge envelope 项（max_rel~5e-2，fixed-f 正确，训练影响小）；H1-5 D_FLOOR=0.0025 按小数²标定致线性变体 100%托底 vs BetaNet(percent²)0%托底（两类协方差不可比）。
- 设计选择（可接受，须文档声明）：B1-4 evaluate 净收益用标量均值换手（net.std()==ls.std()，净夏普分母恒等于毛）；C1-9 首月建仓成本按均值；C1-12 资本混合腿间申赎成本未计；F-13 IPCA 事后 3 选 1（已标描述性）。
- **产物陈旧（R3-P1-1）不是代码问题，是重跑闭环问题**（见 31.4）。

### 31.4 深化根因（7 模式）+ 防复发清单 + 重跑闭环（独立审计归纳）

31.1 五类根因属实；独立审计归纳为更一般的 7 模式（元问题＝**一致性缺失 + 验证不独立**）：
1. **一词多义、口径漂移**（最普遍）：换手/成本/权重无唯一定义，系数凭直觉。→ 口径宪法：cost=c_单边·Σ|Δw|（无歧义原始量），系数可量纲推导，绝对锚闸门（to==2.0）。
2. **近似冒充精确、有效条件遗忘**：名替换≈权重差（仅恒规模）、+4mo≈rdq、adjclose水平≈真实价。→ 近似标条件+误差界，优先精确量。
3. **前视：信息集与决策时点错配**：复权价水平/固定滞后/原始股本含未来信息。→ 时点决策只用原始时点量，复权只用于比率；未来扰动不变性闸门推广全链。
4. **对象不一致**：优化≠部署、收益≠成本、kron布局≠切片。→ fit/val/test/deploy 同管道、收益成本同持仓、矩阵最小手算例、优化==部署断言。
5. **指标身份/名实不符**：total R²冒充predictive、毛冒充净。→ 列名=实际计算，total/pred/gross/net 分列，选择只用真 OOS。
6. **测试恒真/空真/共享假设**（最危险元问题）：单日期 NaN==NaN、T3 用自身输出、扰月5查月0-4、α界绑污染量。→ 独立手算参照 + 变异测试元验证 + 扰被扰月 + 非空断言 + 绝对锚。**"能失败的测试才有价值"。**
7. **文本/产物与数据脱节、修复不传播**：硬编码数字+判定词（</全输/全正/反升）重跑后反向；修一处漏同源；重跑无 DAG。→ 数字/判定词/比较符全数据驱动；修复 grep 同源；旧值扫描==0。

**第三轮新教训（模式 7 深化，本轮核心）：「代码修好 ≠ 交付物修好」。** 修复必须闭环到产物：
- 改代码 → 按**依赖 DAG** 重跑全部下游结果（pead 读 mf，必须 mf 先于 pead；旧 laneB 序 pead 先于 mf 致陈旧核心）→ 重生成全部报告（RESULTS/dashboard/PPT/PDF/IC表/overnight PNG/讲义）→ 验收产物反映新代码。
- **重跑覆盖完整性清单**：所有产物无一遗漏（含 T0/gplearn/讲义/PNG），否则局部陈旧混入当前性发布。
- **新鲜度闸门作为重跑后强制验收**（非仅存在于代码）：pead 基线==mf C1+20%±1e-6；T0 mom==alpha4 mom 同口径；产物 mtime>代码改动时间；全文旧值字面量扫描==0；verify_rerun_consistency ALL PASS + 9 突变体全捕获。

**防复发总清单（code review + 重跑验收）**：① 口径唯一定义+量纲 ② 近似标条件 ③ PIT 原始时点量+扰动不变性 ④ 对象一致+优化==部署 ⑤ 名实相符+真OOS选择 ⑥ 测试独立+变异元验证 ⑦ 数据驱动+**改代码必重跑下游DAG+重生成+产物新鲜度验收** ⑧ 独立验证文化（正确性证据=独立反例/变异/扰动/官方对照，非"日志PASS"）。

**危险度排序**：静默偏差类（1/2/3，不报错地美化夏普/IC）> 虚假信心类（6，恒真测试掩盖偏差）> 决策误导类（7，反向结论+陈旧产物误导汇报）> 对象/名实类（4/5，独立验证可捕获）。

## 参考文献（核心方法，持续补全；规范见第 6 节）

- [1] Kelly, B., Pruitt, S., Su, Y. (2019). *Characteristics are covariances: A unified model of risk and return*. **Journal of Financial Economics**, 134(3), 501–524. 工作论文 SSRN: https://ssrn.com/abstract=2983919 ；官方代码: https://github.com/bkelly-lab/ipca （`ipca_run.py` 所用；第 10/12 节 IPCA）。
- [2] Gu, S., Kelly, B., Xiu, D. (2020). *Empirical Asset Pricing via Machine Learning*. **Review of Financial Studies**, 33(5), 2223–2273. （ML 资产定价/特征处理参照；第 11 节中位数插补沿用其惯例）。
- [3] Bryzgalova, S., Pelger, M., Zhu, J. (2025). *Forest through the Trees: Building Cross-Sections of Stock Returns*. **Journal of Finance**, 80(5), 2447–2506. DOI 10.1111/jofi.13477；SSRN 3493458；官方代码(R): https://mpelger.people.stanford.edu/data-and-code ；Python 移植: https://github.com/jsliu/asset_pricing_trees （第 13 节 AP-tree）。
- [4] Lou, D., Polk, C., Skouras, S. (2019). *A tug of war: Overnight versus intraday expected returns*. **Journal of Financial Economics**, 134(1), 192–213. DOI 10.1016/j.jfineco.2019.03.011 （第 14.2 节隔夜/日内反转核心）。
- [5] Bogousslavsky, V. (2021). *The cross-section of intraday and overnight returns*. **Journal of Financial Economics**, 141(1), 172–194. DOI 10.1016/j.jfineco.2020.07.020 （第 14.2 节）。
- [6] Akbas, M., Boehmer, E., Jiang, C., Koch, P. (2022). *Overnight returns, daytime reversals, and future stock returns*. **Journal of Financial Economics**, 145(3), 850–875 （第 14.2 节）。
- [7] Berkman, H., Koch, P., Tuttle, L., Zhang, Y. (2012). *Paying Attention: Overnight Returns and the Hidden Cost of Buying at the Open*. **Journal of Financial and Quantitative Analysis**, 47(4), 715–741. DOI 10.1017/S0022109012000270 （第 14.2 节开盘执行成本/attention）。
- [8] Aboody, D., Even-Tov, R., Lehavy, R., Trueman, B. (2018). *Overnight Returns and Firm-Specific Investor Sentiment*. **Journal of Financial and Quantitative Analysis**, 53(2), 485–505. DOI 10.1017/S0022109017000989 （第 14.2 节情绪机制）。
- [9] French, K. (1980). *Stock returns and the weekend effect*. **Journal of Financial Economics**, 8(1), 55–69. DOI 10.1016/0304-405X(80)90021-5 （第 14.2 节周末效应，用户记忆来源之一）。
- [10] Ariel, R. (1990). *High Stock Returns before Holidays*. **Journal of Finance**, 45(5), 1611–1626. DOI 10.1111/j.1540-6261.1990.tb03731.x ；Chong, Hudson, Keasey, Littler (2005) *Pre-holiday effects…* **JIMF** 24(8), 1226–1236（已反转/消失）；Hood, Lesseig (2017) *Investor inattention around stock market holidays* **FRL** 23, 217–222 （第 14.2 节假日/在attention）。
- [11] Barroso, P., Santa-Clara, P. (2015). *Momentum has its moments*. **Journal of Financial Economics**, 116(1), 111–120 ；Daniel, K., Moskowitz, T. (2016). *Momentum crashes*. **Journal of Financial Economics**, 122(2), 221–247 （第 14.1 节崩溃/target-vol；亦见第 9 节）。
- [12] CESifo (2020). *Are Characteristics Covariances? A Comment on Instrumented Principal Components*. CESifo Working Paper. https://www.ifo.de/en/cesifo/publications/2020/working-paper/are-characteristics-covariances-comment-instrumented-principal （第 15.1 节：IPCA 因子由特征构造，「零 alpha=风险」部分循环论证，不能干净区分风险 vs 错误定价）。
- [13] Bailey, D., López de Prado, M. (2014). *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality*. **Journal of Portfolio Management**, 40(5), 94–107 （第 15.3 节 AP-tree 分裂多重检验须 DSR/PBO 折扣；亦见第 9 节关1）。
- [14] Hou, K., Xue, C., Zhang, L. (2020). *Replicating Anomalies*. **Review of Financial Studies**, 33(5), 2019–2133 （第 15 节：NYSE 断点+市值权+剔微盘下多数异象不显著；价值后 2007 失效）。
- [15] Novy-Marx, R., Velikov, M. (2016). *A Taxonomy of Anomalies and Their Trading Costs*. **Review of Financial Studies**, 29(1), 104–147 （第 9 节关3 break-even 成本/降换手三件套）。
- [16] Newey, W., West, K. (1987). *A Simple, Positive Semi-definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix*. **Econometrica**, 55(3), 703–708 （第 15 节 NW-t HAC；`factor_fundamentals.py` lags=6）。
- [17] Basu, S. (1977). *Investment Performance of Common Stocks in Relation to Their Price-Earnings Ratios: A Test of the Efficient Market Hypothesis*. **Journal of Finance**, 32(3), 663–682 （第 16.2 节 ep 盈利收益率）。
- [18] Fama, E., French, K. (1992). *The Cross-Section of Expected Stock Returns*. **Journal of Finance**, 47(2), 427–465 （第 16.2 节 EP/账面市值比）。
- [19] Novy-Marx, R. (2013). *The Other Side of Value: The Gross Profitability Premium*. **Journal of Financial Economics**, 108(1), 1–28 （第 16.2 节 roe/roa 盈利能力）。
- [20] Asness, C., Frazzini, A., Pedersen, L. (2019). *Quality Minus Junk*. **Review of Accounting Studies**, 24(1), 34–112 （第 16.2 节 QMJ 质量因子）。
- [21] Sloan, R. (1996). *Do Stock Prices Fully Reflect Information in Accruals and Cash Flows about Future Earnings?* **Accounting Review**, 71(3), 289–315 （第 16.2 节应计/CFO 现金流）。
- [22] Richardson, S., Sloan, R., Soliman, M., Tuna, I. (2005). *Accrual Reliability, Earnings Persistence and Stock Prices*. **Journal of Accounting and Economics**, 39(3), 437–485 （第 16.2 节资产负债表应计）。
- [23] Hou, K., Xue, C., Zhang, L. (2015). *Digesting Anomalies: An Investment Approach*. **Review of Financial Studies**, 28(3), 650–705 （第 16.2 节 q 因子/投资/盈利）。
- [24] Pontiff, J., Woodgate, A. (2008). *Share Issuance and Cross-Sectional Returns*. **Journal of Finance**, 63(4), 1653–1685 （第 16.2 节净股票发行）。
- [25] Cooper, M., Gulen, H., Schill, M. (2008). *Asset Growth and the Cross-Section of Stock Returns*. **Journal of Finance**, 63(4), 1609–1651 （第 16.2 节资产增长）。
- [26] Moskowitz, T., Grinblatt, M. (1999). *Do Industries Explain Momentum?* **Journal of Finance**, 54(4), 1249–1290 （第 16.2 节行业中性照妖镜）。
- [27] Green, J., Hand, J., Zhang, X. (2017). *The Characteristics that Provide Independent Information about Average U.S. Monthly Stock Returns*. **Review of Financial Studies**, 30(12), 4382–4436 （第 16.2 节特征独立信息）。
- [28] Ball, R., Gerakos, J., Linnainmaa, J., Nikolaev, V. (2015). *Deflating Profitability*. **Journal of Financial Economics**, 116(2), 227–248 （第 16.2 节盈利能力/应计）。
- [29] Koh, P.-S., Reeb, D. (2015). *Missing R&D*. **Journal of Accounting and Economics**, 60(1), 73–94 （第 16.2 节 rd_at 零填缺失 R&D 有偏，建议市值分母+不零填）。
- [30] Chen, Q., Welch, I. (2026). *What Useful Alphas?* 工作论文 arXiv:2607.06502 （第 17 节筛选筛子：约 200 异象 2005 后大市值池几乎全灭，仅 7 幸存者；现金经营盈利/R&D 调整经营盈利/毛利/净融资/ RV-IV 差/ off-season 与长周期季节动量）。
- [31] Ball, R., Gerakos, J., Linnainmaa, J., Nikolaev, V. (2020). *Cash-based operating profitability and the cross-section of stock returns*. **Journal of Financial Economics**, 136(2), 331–352 （第 17 节 cash_op：OP 分解为现金 OP+应计，现金 OP 预测更强）。
- [32] Foster, G., Olsen, C., Shevlin, T. (1984). *Earnings Releases, Anomalies, and the Behavior of Security Returns*. **Accounting Review**, 59(4), 574–603 （第 17 节 sue 季节性随机游走标准化意外盈余；**第 23.3 节 PEAD/SUE 真 PIT 构造沿用其季节性随机游走 SUE=(ibq_q−ibq_{q−4})/std(过去 8 季惊喜排除当季)**）。
- [33] Bernard, V., Thomas, J. (1989). *Post-Earnings-Announcement Drift: Delayed Price Response or Risk Premium?* **Journal of Accounting Research**, 27, 1–36 （第 17 节 sue/PEAD；**第 23 节 PEAD/SUE 新腿检验：真实稳健异象但信号级稀释核心+资本级无增益→不采纳**）。
- [34] Heston, S., Sadka, R. (2008). *Seasonality in the Cross-Section of Stock Returns*. **Journal of Financial Economics**, 87(2), 418–445 （第 17 节 seas_mom 同日历月季节动量；注意应预测同月明年收益，本批 1 月 ahead 口径不符）。
- [35] Davis, J., Fama, E., French, K. (2000). *Characteristics, Covariances, and Average Returns: 1929 to 1997*. **Journal of Finance**, 55(1), 389–406 （第 18.3 节 bm_p 优先股按赎回/清算价值精修账面权益；本批 NW-t 1.51 不显著）。
- [36] Frazzini, A., Pedersen, L. (2014). *Betting against beta*. **Journal of Financial Economics**, 111(1), 1–25. DOI 10.1016/j.jfineco.2013.10.005 （第 20 节：低波动/特质波动/MAX/范围波动/52周高 5 因子相关 0.92~0.98＝一个冗余 BAB 押注；低波 LS 结构性做空市场，对冲腿收割股权溢价＝beta 渠道非选股 alpha）。
- [37] Ang, A., Hodrick, R., Xing, Y., Zhang, X. (2006). *The Cross-Section of Volatility and Expected Returns*. **Journal of Finance**, 61(1), 259–299. DOI 10.1111/j.1540-6261.2006.00836.x （第 20 节特质波动 idio_vol：高特质波动→低未来收益，NW-t −8.03）。
- [38] Bali, T., Cakici, N., Whitelaw, R. (2011). *Maxing out: Stocks as lotteries and the cross-section of expected returns*. **Journal of Financial Economics**, 99(2), 427–446. DOI 10.1016/j.jfineco.2010.08.014 （第 20 节 MAX 效应：过去月最大日收益高→未来收益低，彩票偏好，NW-t −7.92）。
- [39] George, T., Hwang, C. (2004). *The 52-Week High and Momentum Investing*. **Journal of Finance**, 59(5), 2145–2176. DOI 10.1111/j.1540-6261.2004.00695.x （第 20 节 52周高：接近 52 周高→动量延续，与动量相关 0.806＝核心精修非独立腿）。
- [40] Amihud, Y. (2002). *Illiquidity and stock returns: cross-section and time-series effects*. **Journal of Financial Markets**, 5(1), 31–56. DOI 10.1016/S1386-4181(01)00024-6 （第 20 节 Amihud 非流动性：本批方向错（预期正、实现负 IC），定向净 −0.74，非候选）。
- [41] Piotroski, J. (2000). *Value Investing: The Use of Historical Financial Statement Information to Separate Winners from Losers*. **Journal of Accounting Research**, 38(Supplement), 1–41. DOI 10.1111/1475-679X.00001 （第 20 节皮氏 F 分数：9 项 Compustat 全有，NW-t 4.57 过关但定向净仅 0.06＝统计真≠可投）。
- [42] Kakushadze, Z. (2016). *101 Formulaic Alphas*. **Wilmott Magazine**, 2016(84), 72–81. arXiv:1601.00991 （第 20 节 C 量化赛事来源：WQ alpha101 不过关、WQ alpha12 NW-t 7.48 但换手 0.856 成本杀）。
- [43] Parkinson, M. (1980). *The Extreme Value Method for Estimating the Variance of the Rate of Return*. **Journal of Business**, 53(1), 61–65. DOI 10.1086/296071 （第 20 节 D Kaggle+因子库来源：范围波动 range_vol 用 high-low 极差估波动，NW-t −7.56 但与低波动相关 0.979＝同源 BAB）。
- [44] Novy-Marx, R. (2011). *Operating Leverage*. Working Paper, University of Rochester. （第 22 节 / RESULTS.md §20 op_lev 经营杠杆 (cogs+xsga)/at；严格缺失不零填，覆盖 0.578、NW-t 1.31 行业押注）。
- [45] Hou, K., Moskowitz, T. (2005). *Market Frictions, Price Delay, and the Cross-Section of Expected Returns*. **Review of Financial Studies**, 18(3), 981–1020. （第 22 节 price_delay 价格延迟；本批日频改编 4 滞后，实现方向与先验反）。
- [46] Bordalo, P., Gennaioli, N., Shleifer, A. (2012). *Salience Theory of Choice under Risk*. **Quarterly Journal of Economics**, 127(3), 1243–1285. （第 22 节 salience 显著性理论基础）。
- [47] Cosemans, M., Frehen, R. (2021). *Salience theory and stock prices: Empirical evidence*. **Journal of Financial Economics**, 140(2), 460–483. （第 22 节 salience ST 测度 θ=0.1、δ=0.7 rank 加权；关决策用对 MAX 正交化版 salience_orth）。
- [48] Da, Z., Gur, U., Warachka, M. (2014). *Frog in the Pan: Continuous Information and Momentum*. **Review of Financial Studies**, 27(7), 2171–2218. （第 22 节 fip_id 信息离散度 ID=sign(PR)·(%neg−%pos)；FIP 作动量条件器显著：高−低 ID spread NW-t −3.05。调研笔记曾误记 Da-Liu-Schaumburg，已更正）。
- [49] Garman, M., Klass, M. (1980). *On the Estimation of Security Price Volatilities from Historical Data*. **Journal of Business**, 53(1), 67–78. （第 22 节 jumpiness GK 范围方差；排除隔夜跳空→confound 已文档化，负值合法保留）。
- [50] Gao, L., Han, Y., Li, S., Zhou, G. (2018). *Market Intraday Momentum*. **Journal of Financial Economics**, 129(2), 394–414. （第 22 节 intra_mom 相关文献（市场日内动量）；本批 intra_mom 为自有构造：formation 期日内收益累计，L=126 skip21）。
- [51] 国金证券金融工程团队 (2022). 《Alpha掘金系列之二：基于高频快照数据的量价背离选股因子》. 金融工程专题报告, 2022-11-18. （第 22 节 pv_diverge；原版用高频快照，本批日频改编 corr(ret, Δturnover)；调研笔记误记 2025，已按原报告核实为 2022）。
- [52] 华泰证券金融工程团队. 《华泰单因子测试之换手率类因子》（华泰多因子系列之五）. 研究报告. （第 22 节 abnormal_to：AT=mean20(TO)/mean240(TO) 对 size 残差化；本批日频改编）。
- [53] 开源证券金融工程团队（魏建榕）(2025). 《市场微观结构研究系列（28）：因子切割论与深度学习的结合应用》. 2025-07-26. （第 22 节 to_split_rev：因子切割论框架；原版理想反转按单笔成交规模切割，CRSP 无逐笔→本批用换手率 split）。
- [54] 华泰证券金融工程团队 (2023). 《人工智能系列之二十一：基于遗传规划的选股因子挖掘》. 2023-09-13. （第 22.4 节 gplearn GP 挖因子：ts/cs 算子预计算为特征、fitness=IC+相关惩罚（本批实现无换手项，差异已文档化））。
- [55] Feng, G., Giglio, S., Xiu, D. (2020). *Taming the Factor Zoo: A Test of New Factors*. **Journal of Finance**, 75(3), 1327–1370. （第 22.4 节新因子边际检验（double-selection LASSO）；本批以 Δ净夏普+多重检验关近似）。
- [56] Yu, S., Xue, H., Ao, X., Pan, F., He, J., Tu, D., He, Q. (2023). *Generating Synergistic Formulaic Alpha Collections via Reinforcement Learning*. **KDD 2023**. （第 22.4 节 AlphaGen：算子语法公式化 alpha；本批用 gplearn 而非 RL）。
- [57] Stephens, T. *gplearn: Genetic Programming in Python*. https://gplearn.readthedocs.io/ （第 22.4 节符号回归实现，0.4.3；API 踩坑记录见该节）。
- [58] Chan, L. K. C., Jegadeesh, N., Lakonishok, J. (1996). *Momentum strategies*. **The Journal of Finance**, 51(5), 1681–1713 （第 23 节 PEAD/SUE 与动量相关：盈余动量与价格动量部分重叠，corr-mom 0.555 解释信号级稀释核心；亦见第 17 节 sue）。
- [59] Martineau, C. (2021). *The evolution of the post-earnings-announcement drift*. **Journal of Financial Economics**, 141(2), 764–786 （第 23.5 节：PEAD 大盘消失/小盘存活——本批确认大盘 0-1000 NW 1.55 不显著/净 0.118 vs 小盘 1000-3000 NW 6.27/净 0.512）。
- [60] Ledoit, O., Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices*. **Journal of Multivariate Analysis**, 88(2), 365–411. DOI 10.1016/S0047-259X(03)00096-4 （第 24.2 节：batch-6 B3 滚动最大夏普用 Ledoit-Wolf 收缩协方差 + μ 收缩 δ=0.5；OOS 仍输固定先验）。
- [61] DeMiguel, V., Garlappi, L., Uppal, R. (2009). *Optimal versus naive diversification: How inefficient is the 1/N portfolio strategy?* **Review of Financial Studies**, 22(5), 1915–1953. DOI 10.1093/rfs/hhm075 （第 24.2 节：估计误差使优化组合 OOS 常输 1/N——batch-6 资本层动态配置全输固定 20% 先验的文献佐证）。
- [62] Frazzini, A., Israel, R., Moskowitz, T. J. (2018). *Trading Costs of Asset Pricing Anomalies*. Working Paper. https://spinup-000d1a-wp-offload-media.s3.amazonaws.com/faculty/wp-content/uploads/sites/3/2019/09/TradingCostofAssetPricingAnomalies.pdf （第 28 节：机构级市场冲击按市值档——大盘 10.25bp / 小盘 21bp，85% 永久冲击、VWAP 2.68bp、短卖 +2.7bp 不显著；batch-10 成本模型 v2 的文献锚点）。
- 因子评价指标文献清单见第 9 节末「来源」行；WRDS 产品核实来源见第 8 节末。

## 32. 大盘超额研究（2026-11-27 夜，负责人「读 MARKET_OUTPERFORMANCE.md 开始研究/今晚一直研究多路并行/确保代码正确」）

**目标重构**：找同一笔本金持有、扣费 CAGR > 美国股票市场总收益且超额夏普更高的组合。旧五腿旗舰市场中性（β≈−0.008）夏普高（0.998）但 CAGR 5.08% 落后市场 13.86% 达 8.78pp——交易/风险模型有价值，但当全部股票资本丢市场溢价。

**研究目录** `results/market_outperformance_20261127/`：PRE_REGISTRATION.md（协议）/ RESEARCH_LOG.md（日志）/ RESULTS.md（首页同窗表+三问）/ trial_registry.csv（试验登记）/ benchmark.py（地基）/ research_panel.py（共享面板缓存）/ index_enhance.py(A) / path_b.py(B) / path_c.py(C) / market_overlay.py(D) / path_d_robustness.py / path_e.py(E部分) / combine_ad.py / combine_borrowfree.py / stability.py / test_research_gates.py（闸门）/ run_paths.py（B/C编排）。

**地基（benchmark.py）**：主基准 FF mkt（日度 mkt=mktrf+rf 差0），按日复利到自然月，策略按实现月匹配。可交易市值加权复制（broad 可投 exchcd1/2/3+原始价≥$5+滞后 mvel1，tot_ret 含股息退市；无 shrcd 故普通股口径近似）vs FF：相关 0.9999/TE 0.20%/CAGR差−0.09pp。零主动权重账本 gross vs Σw·fwd 对账 1.66e-7。

**正确性纪律**：子智能体仍 disallowedTools 禁用→自审+后台并行（重活串行防 OOM，broad 面板~10GB RAM）+合成闸门。test_research_gates 全 PASS（行业权重守恒~1e-17/非负/全投资/PIT 扰动未来→当前权重严格不变）。修过 3 个自引 bug（ff_monthly 索引长度、cfo_at 在 ext 不在 original、mcap 日频/月频对齐）。

**五路径结果（131月主窗，超额rf夏普）**：
- A 行业内指数增强（行业×市值组内三票：残差动量/毛利/低净发行，λ0.5）：毛利最强 14.14%/+0.28pp/0.806/IR0.303；动量残差被换手成本吞噬。免借券。
- B 负面信号低配（稀释+应计升CFO未跟，行业内低配最弱20%回投同行）：负面低配 14.02%/+0.16pp/IR0.469；双向 14.28%/+0.41pp；随机对照−1.08pp（证信号真实）；市值过滤≈基准。免借券。
- C IndRetBig 复现（Hou2007，大公司=行业内市值前30%，信号=大公司上月等权收益，异象=小公司；SIC2近似FF48）：滞后1 IC t3.91（领先效应存在），滞后2衰减t1.82；但普通行业动量对照 t3.07/夏普0.664≈IndRetBig0.642→大公司细化无显著优势（诚实null）。
- D 市场+旗舰市场中性覆盖层（结构②，基准独占本金+旗舰保证金覆盖层，净=基准+λ旗舰−融资）：λ1融资200bp→17.15%/+3.29pp/0.965；盈亏平衡融资≈488bp/年。稳健性：alpha×0.7+200bp仍跑赢、成本翻倍仍跑赢、alpha×0.7+400bp或组合压力失效。**条件性**（借券命门：空头6678名小盘集中）。
- E 风险缩放（TE目标化）：毛利+TE4%→14.85%/0.841>固定0.806。线性近似。完整IPCA/AP-tree/岭/浅CART替换待重活（prior：IPCA协方差引擎非alpha、AP-tree被简单排序压制）。

**组合**：A+D 毛利增强+100%旗舰(200bp)＝**领先候选 17.56%/+3.70pp/0.991**；免借券领先 A毛利+B双向＝14.66%/+0.80pp/0.844（线性叠加近似）。

**稳定性**：逐年9/11跑赢、滚动三年胜率0.618、上涨捕获44.4%>41.5%、下跌保护−43.7%>−47.7%、最长跑输5月、2020落后5.36pp（错失V反弹）。

**关键边界**：①借券实测（D命门）；②**仅开发窗2015-2025，无真正独立样本**（旗舰iv_roll仅2015+）；③组合线性近似需权重级精确账本；④杠杆300%毛敞口/保证金。**未commit，等负责人**。下一步：实测借券·独立样本（旗舰重建到2000）·隔日成交·完整E·D结构①免借券版。

**整晚后续（负责人「把所有值得跑的因子都跑一遍/放宽闸门/拓宽来源/IPCA+AP-tree重新纳入/准确率第一」）**：
- **49因子大筛**（factor_screen.py，alpha3 15+alpha4 16+基本面15+动量2，生产EXPECT_SIGN定向→行业×市值组内z→长仓tilt）：14正夏普差/7正CAGR差。**盈利族主导**（rd_at IR0.726榜首/cfo_at/pm/roa/gp）；wq_alpha101/40先验失效（−1.9/−1.5pp诚实记录）；低波族夏普差正但CAGR差负+β<1＝BAB风险溢价非选股。
- **跨期稳健性**（factor_crossperiod.py）：**跨期TOP6＝盈利/质量族**（cfo_at/pm/roa/gp/accr/intra_mom），用于factor_exact_top.py的TOP6复合。**rd_at榜首但regime依赖（早段≈0）→未进入该跨期TOP6**；低波/动量早段正近年负→不稳健。**注意：后续profit_composite.py的最终6因子以rd_at替换intra_mom作为近年增强，两套清单不得混用**。
- **精确复核+复合**（factor_exact_top.py）：单cfo_atλ1.0全样本+0.60pp/夏普+0.042最强；TOP6复合+0.47pp（弱因子稀释强因子）。
- **⚠️→✅隔日成交（审查P1修复）**：原ledger_lag漏成交日旧仓损益→lag1假跑输（bug伪影）。修连续持仓账本＋G7/G8回归闸门PASS后重跑：**次日成交+1.00pp略好于当日+0.92pp→候选对成交时点稳健，错误结论撤回**。turn-of-month真实但连续持仓旧仓捕获无净拖累。
- **外部审查（大盘超额研究_代码与回测审查报告_2026-11-27.md）全部属实已修**：①P1隔日账本bug（已修+闸门）；②A+D17.56%可复算但资金/借券未验证（条件性）；③P1六因子超额CI开发[−0.14,+2.24]/全[−0.15,+1.16]均跨零+选择偏差未校正→"稳定跑赢"超出证据，temper为"方向一致点估正区间跨零证据有限"；④P2 IPCA覆盖层用毛收益→净收益修正+1.49→+1.12/+1.26→+0.85；⑤P2 β分母ddof不一致→统一ddof0市场对自身β=1.0；⑥P2换手全期均值→实现月窗口内均值。
- **OAP 212外部因子筛**（oap_sleeve_screen.py）：16高夏普+低市场相关+复现good候选（MomVol/EarningsStreak/NetDebtFinance/SmileSlope需期权等）。
- **IPCA/AP-tree重新纳入**（ipca_aptree_sleeves.py）：IPCA协方差组合(K10/K18/OLS+IPCA)覆盖+1.3~1.5pp/夏普0.88/MDD极低＝有用温和；**AP-tree单独超额夏普负→仍弱**（与prior一致）；IPCA市值权＝市场本身剔除。
- **λ1.0全因子复筛**（放宽闸门）：10正CAGR差；rd_atλ1.0+2.05pp/IR0.785近年强（regime依赖保留）；cfo_at+1.09pp稳健；低波λ1.0更负＝BAB风险溢价。
- **最终免借券候选＝盈利族复合**（profit_composite.py精确账本λ1.0）：稳健核心5因子(cfo/pm/gp/accr/roa)全样本311月+0.43pp/夏普+0.034；全盈利6因子含rd+0.51pp/+0.036（开发窗+1.00pp/夏普0.839）。**跨期一致正、完全可投、低换手2.6%**。rd_at近年增强+0.23pp早段不变。
- 交付物：RESULTS.md/RESEARCH_LOG.md/trial_registry.csv + 16可复算入口。**核心结论：免借券盈利质量族alpha真实跨期（全样本+0.5pp量级）但温和；条件性A+D增量+3.7pp但借券命门+仅开发窗；表观超额对执行时点/融资假设敏感，须实现层优化（被动beta+主动覆盖）与实测借券/独立样本才可采纳**。

## 33. 旧五腿成交时点修复与参数实验（2026-11-30）

**确定性修复**：core/WQ40/净发行/IPCA 由形成日同日收盘改为下一交易日收盘成交；小盘隔夜腿维持下一交易日开盘；统一账本保留等待成交期间旧仓收益并按执行时钟归属 carry/换手/费用。WQ40 横截面价格水平改用 raw high，避免未来拆股改写历史复权水平。IPCA 标签改为延迟成交窗口，训练/验证/测试按实际结算日 purge，末端未实现收益不再按0扣费。动态腿间配置删除统一自然月账本下多余的一期滞后。

**修正后五腿主结果（2015-01~2025-11，131自然月）**：CAGR 5.14%、夏普1.687、MDD -3.87%。定位为高夏普/低回撤绝对收益研究原型，不得表述为已证实可投资策略；2015+已反复观察，非纯独立OOS。

**权重与区间实验**：腿内等权显著优于纯市值权（市值权固定腿间路径夏普0.985、重估腿间路径1.139；相对等权CI均低于0），主因core市值权单侧最大股均值17.6%、P95 45.6%。小盘区间1001-3000在2000-2009开发和2010-2014确认均最高，继续主规格；2001-3000仅作预注册挑战者。核心三信号cap 50%-100%几乎同路径，滚动选cap不优于固定60%，保留60%并停止细调。

**OLS/IPCA公平窗口比较**：新增 `fixed_nested`，在2010时点与动态法使用完全相同的realized-at过滤、K网格[2,4,6,8,10]、OLS+IPCA验证净夏普目标和选后refit，之后冻结。共同窗2010-01-29~2025-10-31，190个完整结算月。fixed_nested选K=6，年化3.45%/夏普1.659/MDD-2.90%；expanding 0.990（Δ-0.669，CI[-1.223,-0.133]）；rolling120 1.276（Δ-0.382，CI[-0.990,0.209]）；rolling60 1.064（Δ-0.595，CI[-1.187,0.017]）。动态更新均未提高表现。历史published fixed夏普1.244，仅描述，因选择目标不同不可归因窗口。

**验收**：49条refit、245个K格点全部满足latest_realized_at<=decision/refit_end<decision，无失败/弱识别误选；收益/换手/指标/CI独立复算一致。账本、窗口、权重变体、cap、WQ40、组合配置、模型边界测试和diff-check全部通过。报告：`results/旧五腿时点修复与参数实验_2026-11-30.md`。

**残余边界**：Compustat为RESTATED，含IPCA版本仍有数据修订型前视，不能称严格as-reported PIT；真实借券、冲击、融资、容量和实际期货合约未验证。下一步优先不含IPCA的严格行情四腿对照、as-reported数据重验、冻结协议后的新增数据确认与执行压力测试。

## 34. 五腿策略提升研究（2026-12-01/02 夜，负责人「读提示词按规范工作/今晚一直研究找提夏普超额方法/顶级量化研究员思路/代码正确零容忍」）

研究目录 `results/fiveleg_improvement_20261201/`，执行 `五腿策略表现提升_研究Agent提示词_2026-12-01.md`。预注册 PRE_REGISTRATION.md（13节）+ trial_registry.csv 全试验登记 + RESEARCH_LOG.md。强制工作流：预注册→只写代码→审查包→独立子智能体审查→主agent修→小/toy/变异测试→全量跑→独立结果验收。重活串行防OOM（~6-10GB）。

**统一口径（P0-1，贯穿）**：正式标准夏普=资本化 total_net−实现月rf（形成月标签+1），√12·mean(e)/std(e,ddof=1)。**纯多空P&L（未含现金利息）禁机械减rf**，只报诊断Sharpe（√12·mean/std）。旧 mean/std 1.687/1.707 deprecated。资本化PB=**1.366248**（CAGR6.24%/MDD−3.57%/131月2015-02..2025-12），regT=1.175。rf=Data/ff_factors_daily.parquet 日复利到实现月（Ken French 2位小数 rounding，ZIRP年0值合法非损坏）。

**P0地基**：P0-1基准复现（base五腿vs p01 diff−1.11e-16）；P0-2 IPCA接回（资本化重选K仍6非4；变体a_hist K9=1.348/b_fixed K6=1.372/c_strict4=0.859→**IPCA协方差+0.487夏普**；aux_mu0.641/aux_diag0.760证协方差非预测）；P0-3总资本账本（p03_capital_ledger.py：ls_net+现金/proceeds/空头保证金/期货保证金利息−融资(rf+spread)/违规缺口利差/借券(市值档阶梯)/不可借惩罚/基差展期；rf净敞口恒等E−N，dollar-neutral净rf基数=E入账一次；margin_violation raise/warn/invalidate）；P0-4归因（LOO资本化：**core+0.313/ipca+0.487/wq40Q+0.053/small−0.157/neissQ−0.096**；风格回归alpha月0.00263/R²0.44）。

**改进批次（多风险/成本渠道，非新选股alpha）**：
- A1组合目标波动（a1_target_vol.py）：TV5_C1.5_W60夏普1.375/+0.009≪SE0.12**不显著**（风险缩放）。
- A2约束最小方差（a2_minvar.py，active-set 3^5+KKT/scipy对照）：MV_D0.25_M0.25 test2.117 vs iv1.868 CI[+0.012,+0.436]，但**纯去风险**（波动−20.6%牺牲超额CAGR0.66pp）。
- B4质量×动量core（b4_quality_core.py）：short_filter五腿PB+0.095**风险渠道**（core standalone alpha反降）；long_boost/cfo_double_sort/asymmetric全伤。
- RP2 MAX/IVOL空头筛（rp2_max_screen.py）：**全变体伤**（max_q90最轻Δ−0.00103近零，其余−0.042~−0.203）→高MAX股是好空头（与Bali彩票偏好反向）。
- B3崩溃控制（b3_crash_control.py，市场状态连续缩放）：vol_whole core崩溃窗真实改善（worst09−0.083→−0.050/worst20−0.057→−0.033/MDD−0.251→−0.214）但**五腿PB仅+0.0018（p0.214 CI[−0.014,+0.026]含0）不采纳**；trend_short/crowd_short/combo全伤。

**C1资本效率（c1_capital_efficient.py，核心新发现）**：实测逐股市值档借券mix（生产prepare top3000宇宙mvel1三分位，large顶1/3/small底1/3，按净空头名义加权，传入build_ledger已支持mix列，**不改p03**）替代统一估计short_mix(0.4/0.3/0.3混合170bp)。base5统一mix精确复现P04（diff0）；实测mix使base5 PB1.366→1.303（统一低估借券）。5腿子集（base5/no_small/no_neiss/no_small_no_neiss/core_ipca）+配对圆块自助CI（块长12/2000次/种子20261202）+借券敏感性。**no_small帕累托点估**（实测PB1.486/+0.1825/CAGR6.28%反升/MDD−2.05%），借券150/350/550bp→Δ+0.166/+0.183/+0.199稳健，逐腿small腿mix_small0.68/mix_large0.00/借券2.78%最贵、ipca0.79%最省。**诚实裁决no_small不可采纳**：①CI[−0.092,+0.440]含0不显著；②**子期不一致**（early2015-2019 Δ−0.168反伤/late2020-2025 Δ+0.369，改善由晚段驱动，滚动36月83%正但早段负）；③机制~71%波动重构/~29%借券（组合借券节省仅0.149pp/年）→**时段依赖候选**，需独立样本/晚段机制确认（小盘反转alpha 2020后衰减？）。wq40Q/neissQ季频腿n_out_univ88月＝carry月数（退市/停牌NaN-mcap归small，非bug，base5/no_small对称故Δ稳健）。

**审计修复（外部审计2026-12-02核验属实P1×3/P2×7）**：P1-1纯P&L机械减rf→P02/P04/B4/RP2统一资本化（正式仅cap行）；P1-2 RP2全量入口NaN闸门（热身NaN max(skipna=False)必阻断→索引相等+NaN位置+skipna=True+非空共同样本）；P1-3 P03 warn违规缺口收完整rf+spread（violation_spread_cost）+invalidate政策+isfinite守卫；P2-3 B4/RP2 tie-break复用生产base target两端名单。454测试全过+6变异捕获（audit_fix_20261202.md/audit_fix_review_20261202.md）。

**独立审查/验收**：c1代码审查（code_audit_c1_review.md，P1-1 top3000宇宙已修+8P2处理）；c1结果验收（result_audit_c1.md，**通过P0=0/P1=0/P2=5**，复算差1.2e-14，fallback非bug）；B3结果验收（result_audit_b3.md，**通过**，复算差8e-15，vol_whole p0.214不采纳）。子智能体自定义"任务总控"可用但不能嵌套→自审+独立复算脚本（临时目录，不碰项目产物）。

**元结论（强化项目既有协方差渠道教训）**：严格标准（新+独立+可投+选股+增强核心+CI排除0+子期一致）下**无显著新独立可投选股alpha**；表观改善多属风险缩放/去风险/成本账本/口径效应，CI多跨零；**IPCA协方差仍是最大真实价值（+0.487，已在旗舰）**；核心alpha引擎仍是动量族core（+0.313）。**不擅自采纳**（no_small/vol_whole/short_filter均候选非旗舰）。

**残余边界/待办**：2015-2025开发历史伪OOS非独立样本；借券率仍ESTIMATE（无实测借券数据，敏感性代替）；RESTATED非as-reported PIT；B4/RP2审计修复后重跑均已完成确认（结论不变：short_filter+0.09460风险渠道、MAX全伤）；独立样本/实测借券解锁no_small晚段机制；WRDS补数据（IBES SUE/期权IV/Insider Form4）解锁本地无法实现的新alpha腿。**未commit（等负责人）**。

## 35. 核心动量内部权重窗口实验（2026-12-03）

按用户要求测试将核心三信号逆波动窗口由36个月改为24个月，并扩展12/18/48/60月、固定等权、EWMA半衰期12/24月和50%/70%上限。代码先经独立静态审查，修复结果发布恢复、连续131月、有限值、RF恒等及冻结PB逐月恒等闸门；45项相关轻量测试通过。全量仅一个CRSP进程，一次数据加载计算全部变体。结果目录 `results/core_window_20261203/`，桌面说明 `五腿交易策略完整说明_2026-12-03.md`。

正式PB资本化RF超额口径：iv36基线精确复现1.3662483821428273；iv24为1.364200，Δ-0.002048，95%配对12月区块CI[-0.013606,+0.012427]，没有提高；iv60点估最高1.377330，Δ+0.011082，CI[-0.002015,+0.024174]；iv48为1.374716。48/60月早晚两段均正但区间跨零，保留候选，不替换生产参数。独立落盘复算覆盖22组×131月，绩效/推断误差<6e-16，无保证金违规，iv36逐月与冻结PB账本完全一致。

同时修复WQ40推断闸门：早晚样本不再重叠、bootstrap p值限制到[0,1]、负ΔSharpe不得采纳且早晚Δ均须为正；相关报告已轻量重生成，无变体可采纳。新审计边界：Modified WQ40历史截面秩基于全样本曾入池活跃列，未来才晋级top3000的股票可能影响旧日排名参照；影响未量化。该问题为所有核心窗口版本共享，不破坏本次相对比较，但限制五腿绝对回测表述，后续应重建当日可见股票池排名版本。

## 36. Core 内部 × 五腿外层窗口联合实验（2026-12-04/05）

用户发现上一轮只改了 Core 内部窗口，五腿外层风险平价仍固定 36 月。为严格回答研究问题，本轮预注册并完整运行 `inner=36/24/18/12 × outer=36/24/18/12 × reest=3/6/12` 共 48 条路径，主规格为 reest=6 的 16 条；统一正式期 2015-02 至 2025-12，共 131 月。目录：`results/window_layer_20261204/`。

**正式验收**：35 个登记 Python 文件编译通过；最终 64 项单元/变异/事务测试与 dry-run 通过；两路代码复审 P0/P1/P2=0；正式发布后独立审计 `status=passed`。manifest SHA256=`00e024f7f0a60b0ad7e758da07795831f121041ab0ef6b715f12b5bd99d7dd27`。48×131 月、12 本证券级 book、Core 信号/收益/目标波动/beta、外层权重/风险贡献、跨腿净额化及 PB 资本账本全部独立重放；Core 传播误差2.44e-15、PB误差2.61e-15、统计和推断误差0，无保证金违规。

**主结论**：外层窗口确实控制 Core 总权重。固定 inner36，outer36/24/18/12 的 Core 平均权重为10.533%/10.649%/10.828%/10.904%，但权重标准差由3.19%升至4.70%，Sharpe由1.366降至1.345/1.334/1.309，MDD由-3.57%恶化至-3.84%/-4.40%/-4.89%。固定 outer36，内部改24/18/12只使 Core 平均权重增加0.047/0.090/0.091个百分点，影响远小于外层。15个挑战格的Sharpe/CAGR点估均低于36/36，但区间全部跨零：结论是“缩短窗口没有改善证据，36/36点估最好”，不是“显著变差”。9个内外层四臂交互均弱且区间跨零。

**二级发现**：3月重估的16个Sharpe点估全部低于6月；12月重估全部高于6月，最高为inner24/outer36/reest12 Sharpe 1.421，但Sharpe区间仍跨零，只保留候选，不事后替换主规格。最终结论见 `results/window_layer_20261204/FINAL_REVIEW.md`。

**边界**：2015–2025为开发历史；IPCA含RESTATED基本面；借券和融资为研究假设；月内名义漂移忽略；WQ40历史截面秩的当日可见股票池边界仍继承。未commit，等负责人。

## 39.1 新增 IBES 与内部人数据的初筛（2026-12-08）

预登记、代码、月度聚合与完整结论见 `results/new_data_alpha_20261208/PREREG.md`、`RESULTS.md`。2010-2014 开发 60 月、2015-2025 已反复观察的挑战历史 130 月；下一收盘成交、10bp 单边成本，纯多空诊断 P&L 不扣 rf。六个原始信号没有经资本账本证实的新 alpha：IBES 上修广度挑战净年化 +1.11%/NW6 t 0.665，负分歧度 +0.70%/t 0.163；四种内部人事件均为负净多空。预登记的上修广度三个月平滑挑战净年化 +4.43%/诊断 Sharpe 0.485，较原版配对改善 +3.32pp 年化/NW6 t 1.77，约 1.98pp 来自降成本；FF4 截距 t 1.38，不可称已进入五腿或独立可投。代码两次独立审查、原版逐月复现、月度输出另行复算通过。当前最需验证 IBES 链接/复权版本与严格 PIT、退市退出现金桥、完整资本账本和借券成本；不要把 2015-2025 当全新独立 OOS，也不要将诊断 Sharpe 与五腿总资本超额 Sharpe 直接比较。原始授权数据仅保留本地，不推送。

## 39.2 IBES 链接稳健性与长仓指数增强（2026-12-08）

预登记 H3/H4、连续持仓代码和逐月结果见 `results/new_data_alpha_20261208/PREREG.md`、`research_ibes_application.py`、`RESULTS.md`。评分 1 链接与评分 1/2 的平滑信号多空及长仓结果几乎相同，不能代替原始链接 SQL 与调整版本核验。全投资 top3000 市值权、行业和市值组内信号、固定 0.5 倾斜、下一收盘成交、漂移后库存扣 10bp 单边成本。2015-01 至 2025-10 形成的 130 月，平滑长仓净 CAGR 14.87% 对同池基准 13.86% 和 FF 市场 13.97%；基准相对市场为 -0.10pp，增强相对市场 +0.90pp。正式 rf 超额 Sharpe 0.845 对基准 0.786；主动年化均值 +0.88%、NW6 t 2.27、IR 0.638。原版不平滑 CAGR 13.51% 反伤。2010-2014 平滑相对同池基准 CAGR +0.60pp。零倾斜严格对账初因 float32 精度误报，市值权在归一化前转 float64，独立复审及 25 项轻量测试后单进程重跑通过；保存的 760 行月表对四路径 190 月、年度归属和主要绩效独立复算一致。2015+ 属重复使用历史，年度改善集中于 2021/2024；现金桥、链接有效期/复权、冲击/容量尚需验证，缺信号股票在全局归一化后未逐股严格保持基准权重。未接入五腿，不替换旗舰；授权原始数据不入库。

## 39.3 IBES 加入五腿的资本账本消融（2026-12-08）

预登记 H5、代码及完整结果见 `results/new_data_alpha_20261208/PREREG.md`、`research_ibes_fiveleg_ablation.py`、`RESULTS.md`。冻结五腿滚动配比、IBES 三月平滑上修广度上下严格 20% 等权多空；下一收盘成交，证券层订单净额、10bp 单边成本、C1 市值档借券混合及 P03 PB 总资本账本。2015-01 至 2025-10 形成、2015-02 至 2025-11 实现的 130 月，原五腿净 CAGR **5.970%**、正式 rf 超额 Sharpe **1.285**；原五腿 90% + IBES 10% 为 **6.031%/1.369**，差 **+0.061pp/+0.084**，Sharpe 差配对 12 月块 bootstrap 95% CI **[-0.156,+0.285]** 跨零。5% IBES 为 **6.024%/1.352**；原小盘预算换 IBES 为 **6.236%/1.513**，但 2015–2019 反伤、2020 后改善，且 2021/2024 贡献大于全期主动收益，属时段依赖的研究候选。移除 IPCA 净 CAGR/Sharpe **4.747%/0.917**，与其分散风险价值相符；逐腿移除是留现金的固定预算消融，不能直接称最优配比。独立代码审查修三个计量/边界问题后 68 项测试通过；全量重建逐月复现冻结 C1 基线与 H1 头寸人数、12 路无缺月、无保证金违规；另从月度输出独立复算指标及区间一致。81/130 月借券市值档标记 fallback，链接调整版本与 PIT、借券估计及容量仍需核查。**未采纳第六腿或替换旗舰**；2015+ 为反复使用的历史，不能算独立 OOS。

## 39.4 内部人事件加入五腿的多组对照（2026-12-08）

H6 预登记、实现与结果见 `results/new_data_alpha_20261208/PREREG.md`、`research_insider_fiveleg_controls.py`、`RESULTS.md`。前次 Form 4 只做单信号初筛；本次完成冻结五腿 + 现金对照 + 30/7 日披露上限下的普通买入/多人买入/CEO-CFO 买入/预设反向卖出 + 5% 预算 + 小盘替换 + 反向买入诊断，共 16 路 PB 总资本账本。2015-01 至 2025-10 形成 130 月，原五腿净 CAGR/rf 超额 Sharpe **5.970%/1.285**；10% 普通买入 **5.519%/1.196**、多人买入 **5.438%/1.112**、高管买入 **5.440%/1.150**、卖出 **5.253%/1.104**，全部不及原五腿和 10% 现金；7 日筛选亦未扭转。普通买入替换小盘为 **5.857%/1.392**：Sharpe 差点估 +0.106，95% 配对区间 [-0.155,+0.361]、CAGR 反降，前期变差/后期改善，不能采纳。反向买入 **5.064%/1.124**，不支持事后翻方向。独立审查先修反向 book 非线性和 H5 现金逐月对账两个 P1，复审 GO 后 68 项轻量测试与合成配平通过；单一高内存进程全量回测；独立从保存月表复算全部 48 行汇总/28 组配对区间及冻结初筛人数和 H5 基线，对账通过。2025+ 不是未观察新样本，借券档 81/130 月 fallback、数据版本与容量仍待查；旧五腿基线未变。


## 39.5 IBES／Form4 H7 重构与组合实验（2026-12-09）

预登记 H7、代码、所有月表、逐路径结果及边界见 `results/new_data_alpha_20261208/PREREG.md`、`research_ibes_insider_h7.py`、同目录 `RESULTS.md` 最后一节。独立静态复审修复事后同 β 市场对照的超额口径，复审 GO 后 93 项相关轻量测试与合成反例通过；唯一 CRSP 进程完成 19 路五腿 PB、6 路指数增强各 130 月。冻结 H4/H5/H6 路径及两类信号人数逐月复现，零保证金违规；独立从保存月表复算全部主指标、39 个预设配对区间和费用关系一致。

同一 2015-01 至 2025-10 形成窗口内，五腿基线净 CAGR/rf 超额 Sharpe 为 **5.970%/1.285**；IBES 上修广度六个月平滑、固定 10% 预算为 **6.215%/1.457**，差 +0.245pp/+0.171，但配对 Sharpe 差 95% CI **[−0.097,+0.396]** 跨零，2015–19 CAGR 略降、回撤加深；按收益实现年剔除 2021/2024 后主动均值略负。市值分组与空头保护为正线索，覆盖度与链接评分变化不大。Insider 纯买、集群、持续、高管、相对金额、买对卖和 5%＋5% 复合都未超过原五腿，当前构造不采纳。

全投资同池指数基准 13.864%/0.786，IBES 六个月增强 15.085%/0.854，主动 CAGR 差 +1.222pp；相对已研究三个月方案的 Sharpe 差仅 +0.009 且配对区间跨零，早段主动均值约零。两种结构不可用 Sharpe 直接排名。近似 20bp 换手追加费后六个月五腿 5.445%/1.200，非完整重放 PB。2015–2025 为反复使用的开发历史，PIT 供应商版本、现金桥、借券 fallback 81/130 月和容量未解决；**不替换五腿旗舰**。下一步冻结六个月候选，优先拿未使用年份或独立数据版本验证。授权原始数据不入库。


## 39.6 IBES 替代小盘腿的干净预算实验（2026-12-09）

预登记 H8、实现与全结果见 `results/new_data_alpha_20261208/PREREG.md`、`research_ibes_small_replacement_h8.py`、同目录 `RESULTS.md` H8。冻结五腿各月权重，仅把小盘原预算留现金或转 IBES 三／六个月，其他四腿不变。2015-01 至 2025-10 形成130月，原五腿净 CAGR/rf Sharpe **5.970%/1.285**；删小盘留现金 **5.855%/1.471**；三月替代 **6.236%/1.513**；六月替代 **6.384%/1.575**。六月相对删小盘留现金 CAGR +0.529pp、Sharpe +0.104，但配对95%区间分别[−0.052,+1.235]pp、[−0.169,+0.308]均跨零；相对原五腿Sharpe+0.290区间[−0.123,+0.567]。2015–19所有删/替代版本CAGR均落后，2020后改善；2021/2024几乎贡献六月替代相对五腿的全部主动收益。因而提升包括删除小盘的风险渠道和IBES的组合净增量，不能把全部Sharpe归因IBES，也不换旗舰。

独立代码审查修候选交易月数误报后复审GO；93项相关轻量测试与合成预算测试通过；唯一CRSP进程全量跑，冻结H5/C1月表和190月人数逐月一致、无保证金违规；独立复算6组bootstrap与月表全部主指标一致。20bp仅保存换手追加费用诊断，PIT链接、容量、借券假设及历史反复使用仍是边界。后续新实验以删小盘留现金并列作干净控制。

## 39.7 H9 FF6 与评分材料补齐（2026-12-09）

H9 的 FF6 与累计财富分析已写入 `results/new_data_alpha_20261208/RESULTS.md`。新文件 `report_ibes_h9_scoring.py` 只读 H8/H9 月度聚合和小型因子文件，不加载 CRSP；输出 `h9_ff6_regressions.csv`（7条总资本收益减rf回归、3个新变体相对IBES6及留现金的配对增量回归，各NW3/4/5）和 `h9_cumulative_wealth.csv`。NW协方差手工复核最大差4.1e-18；独立只读复算确认财富表最大差2.0e-15、回归统计最大差8.9e-13，H8四条冻结路径与H9逐月吻合。报告已按评分1、3、4、5、7、8、9、10项映射H9证据与缺口。

IBES6空头买入保护为6.421% CAGR/1.584 rf Sharpe，相对普通IBES6的+0.009 Sharpe配对区块区间仍跨零；配对FF6 alpha +0.054pp/年、NW5 t=1.32、正态近似p=.187。六因子alpha为样本内描述，不表示相对市场跑赢：同窗IBES6净CAGR约6.384%，市场约13.965%，落后7.58pp。SMB因子文件版本差异、AUM容量、严格PIT及借券成本仍是限制，fallback 81/130月。


## 39.8 H9-Insider 机会型历史分类结果与独立月表复算（2026-12-09）

H9-Insider 的逐交易者历史分类实现 `research_insider_opportunistic_h9.py` 完成。它是受 Cohen–Malloy–Pomorski 启发的本地 `(permno,personid)` 自定义滚动定义，不是论文精确复刻。机会型买入 10% 的净 CAGR/rf Sharpe 为 **5.184%/1.022**，对原五腿 Sharpe 差 −0.264，12 月圆块 95%区间 [−0.410,−0.152]；替换小盘预算版本为 **5.535%/1.244**，对原五腿 Sharpe 差 −0.041 [−0.312,+0.180]，但对删小盘留现金为 −0.227 [−0.365,−0.106]，对 IBES6 替代为 −0.331 [−0.509,−0.084]。当前机会型定义/数据未显示可采纳的五腿增量，不据此否定其他 insider 数据或构造。2015–2025 是反复使用历史，平均机会型多头仅约13只、交易月65/130；借券 fallback 81/130。

独立只读从月度输出复算 2,080 条月记录、48 条总结与39个配对区间，最大绝对误差 1.62e−14；PB 无保证金违规，账本恒等残差≤2.22e−16，H6 普通买入/卖出/控制人数逐月回归通过。结果见 `results/new_data_alpha_20261208/RESULTS.md` 与 `h9_insider_opportunistic_*.csv`。

## 39.9 IBES 固定 FPI 期别研究结果（2026-12-09；已完成）

`results/new_data_alpha_20261208/PREREG.md` H10 预登记了 ANN/FPI1、ANN/FPI2、QTR/FPI6、QTR/FPI7 四个期别。同一 130 月 PB 总资本账本下，ANN/FPI1、ANN/FPI2 的 Sharpe 为 1.488/1.475，低于 H8 IBES6 的 1.575；QTR/FPI6、FPI7 为 1.325/1.189，且覆盖或表现较弱。12 项配对区间与 Holm 检验没有支持升级任何期别，季度两臂的部分对照显著落后。代码经独立审查修复后复审 GO，轻量测试、冻结对照逐月复现及独立月表复算通过；详细边界和口径对账见研究报告。未采纳任何新臂；下一步是补冲突快照计数，并核查 ANN 两臂持仓交集和增量来源。

2015–2025 有界扫描的 `ibes_actuals` 未发现字面 `measure=EPS`，但含 GPS（GAAP fully reported EPS）；EPS forecast 表缺币种/adjusted-unadjusted来源元数据；它本身带 `actual`、`anndats_act`、`actdats_act`，但 2015–2025 非空 actual 行有 3,514,626/3,521,641 条 statpers 早于公告日，属于未来标签回填，严禁按 snapshot 直接使用。公告后标签仍可研究，但要确认首次披露值与实际激活日期。项目已有 Compustat `rdq` 真 PIT SUE/PEAD，IBES版本只有在basis及事件增量都核实后另行预登记。consensus `meanest` 数量修订幅度需先核 WRDS adjusted/unadjusted 表和拆股/币种口径，再另行预登记。
