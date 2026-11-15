# 候选因子名单 · 第三批广搜(batch-3)

> 生成于 2026-11-14 · 四路并行调研(学术论文 / 机构研报 / 量化赛事公开策略 / Kaggle 获奖解+因子库)
> 目的:**先找因子,再组合优化**。本名单供负责人圈定,圈定后才进单因子流水线 + 正式关 4。
> 筛子 = 项目"四关"(①风险 ②可交易性:成本+容量 ③稳健性:OOS/子时段/deflated Sharpe ④对动量核心的边际贡献 ΔSharpe)**+ 衰减**(Chen & Welch 2026)。

---

## 0. 核心发现(四路收敛)

**Chen & Welch (2026)《What Useful Alphas?》**([arXiv:2607.06502](https://arxiv.org/abs/2607.06502))实测 ~200 个异象:2005 后大市值池中位 CAPM α 从 48bp→7bp/月,**仅 7 个幸存者**,集中在三类:

1. **盈利类**(profitability)—— 我们已测 `cash_op/rd_op/gp/cash_op_q`,统计真但**正式关 4 稀释动量**,只作降尾 tilt。
2. **融资类**(financing:net external / net equity financing / net payout)—— **我们从未单独测过股权侧**,这是本批头号新候选。
3. **已实现-隐含波动差**(RIVolSpread)—— 需期权数据(本地缺)。

动量/价值/无形资产类"基本已死"(中位 α 仅 9bp/月、t=0.64)。另:**Chen-Lopez-Lira-Zimmermann (2024)**([arXiv:2212.10317](https://arxiv.org/abs/2212.10317))发表后保留 ~53%,且**投资/应计(mispricing 类)比风险类(BAB)更抗衰减**。

**去重核实**(读 `results/*_summary.csv` + Compustat/CRSP 实际列名):
- `gp`(毛利盈利)**batch-1 已测**:净夏普 0.444、NW-t 2.70、换手 0.044 → 属盈利族,非新候选。
- `debt_iss`(**债务**发行)**已测死**:净夏普 −0.062、NW-t 0.09。
- 但 **股权发行 `issuance`(Δcsho·ajex)、资产增长 `ag`、资本投资 `capx_at` 只进过 IPCA 的 L=18 面板,从未过单因子 alpha 流水线** → 真正未测。
- **本地数据缺口(决定性)**:Compustat 年报 40 列**不含**融资现金流项 `sstk/dltis/prstkc/dltr/dv`。**CRSP 有 `shrout`(股本,100% 覆盖)、`ret`/`tot_ret`** → 股权发行可用 **CRSP `shrout` 立即实现**;但净派息的派息分量本地无字段。
- **⚠️ 数据实测纠错(2026-11-14,真数据核验)**:调研子智能体曾称「派息≈`tot_ret−ret`」——**实测证伪**。`tot_ret−ret` 非零仅占 **0.0223%** 行,且 **100% 与 `delret` 相关** → 它是**退市收益调整**(delisting),**不是分红**(CRSP `ret` 本已含分红)。故 **净派息(net payout)本地不可实现**,派息分量须 Compustat `dv`(WRDS 补列)→ 已从 Tier 1 降级到 Tier 3。

---

## 1. Tier 1 —— 本地可实现 + 未测 + 幸存者/强证据 + 与动量低相关(头号)

| # | 因子(EN + 中) | 出处 | 精确构造 | 数据字段(本地) | 衰减/证据 | 换手·容量 | 动量相关 | ★ |
|---|---|---|---|---|---|---|---|---|
| 1 | **Net Equity Financing / Composite Issuance** 净股权融资·复合发行 | Daniel-Titman (2006,[doi](https://doi.org/10.1111/j.1540-6261.2006.00864.x));Pontiff-Woodgate (2008,[doi](https://doi.org/10.1111/j.1540-6261.2008.01368.x));CW26 幸存 | CI = Δlog(市值,12mo) − Σlog(1+ret);或 log(shrout_t/shrout_{t−12}) 市场调整。**高发行→空** | CRSP `shrout/mvel1/ret`(全有);Compustat `csho·ajex`(已有 `issuance` 特征) | CW26 顶部幸存者;发表后保留 ~53% | 年频低换手·大盘容量好 | ~0.1 | ★★★ |
| 3 | **Asset Growth** 资产增长 | Cooper-Gulen-Petkova (2009,[doi](https://doi.org/10.1111/j.1540-6261.2009.01477.x)) | AG = (at_t − at_{t−1})/at_{t−1}。**高→空** | Compustat `at`(已有 `ag` 特征,未单测) | mispricing 类抗衰减;被 q-factor 部分吸收(HXZ [NBER w23394](https://www.nber.org/papers/w23394):447 异象 64% 不显著)→须关 4 | 年频低·大盘 | ~0.2 | ★★★ |
| 4 | **Piotroski F-Score** 皮氏 F 分数 | Piotroski (2000, JAR);[回测](https://www.quant-investing.com/blog/piotroski-f-score-back-test) | 9 项二值求和:ROA>0、ΔROA>0、CFO>0、CFO>ROA、Δ杠杆<0、Δ流动比率>0、无增发、Δ毛利率>0、Δ周转率>0。低 BM 股内多 F≥7/空 F≤2 | Compustat `ib/at/oancf/dltt/act/lct/csho/sale/cogs`(9 项全有) | 1976–96 高 F 超额 ~13.4%/年;发表后衰减 ~58%(McLean-Pontiff 2016) | 年频 ~10–20%·中小价值 | 低 | ★★ |

> **原 #2 Net Payout 已降级到 Tier 3**:实测 `tot_ret−ret` 是退市调整非分红,派息分量本地缺 → 需 Compustat `dv`(WRDS)。详见 §0 数据纠错 + §3 #15。

**Tier 1 一句话**:最高性价比、未测、扛住 2005 后衰减、正交动量的新分散腿 = **融资类(#1 股权发行)+ #3 资产增长**。#1/#3 用现有列**今天就能实现**。#4 作质量筛/降尾 tilt(鉴于盈利稀释教训,须过正式关 4)。

---

## 2. Tier 2 —— 本地可实现 + 未测 + 防御/分散(有衰减或重叠警告)

| # | 因子(EN + 中) | 出处 | 精确构造 | 数据字段 | 警告 | ★ |
|---|---|---|---|---|---|---|
| 5 | **Conservative Formula** 保守公式 | Robeco,Baltussen-van Vliet-van Vliet (JPM 2021);[实盘基金](https://www.robeco.com/en-sg/products/funds/isin-lu1058972941/robeco-qi-european-conservative-equities-b-usd) | top1000 内按①低波动(3yr 周收益 std)②高净派息③正动量(12-1)综合排名取 100 等权、季度再平衡 | CRSP `ret` + 净派息代理(全有) | 有实盘记录;含动量筛→中相关,防御核低 | ★★★ |
| 6 | **Low-Vol / Min-Variance** 低波动·最小方差 | Ang et al. (2006);Blitz-van Vliet (2007);实盘 USMV/S&P500 Low Vol | 过去 252 日 ret std 升序取低波分位;或协方差最小方差(行业/个股上限) | CRSP 日 `ret`(全有) | Novy-Marx (2016) 称部分由盈利解释;Man (2025) raw low-vol 极端 stress 失效→用 tail-risk-managed 版 | ★★★ |
| 7 | **QMJ — Safety 分量** 质量减垃圾·安全 | Asness-Frazzini-Pedersen (2019,[RAST](https://link.springer.com/article/10.1007/s11142-018-9470-2)) | 只取 safety:低 beta + 低杠杆(dltt/at)+ 低盈利波动,z-score 合成 | Compustat `dltt/at/ib` + CRSP beta(全有) | **只取 safety 避开盈利重叠**(盈利已证稀释动量) | ★★ |
| 8 | **Trend / TSMOM overlay** 趋势·时序动量 | Moskowitz-Ooi-Pedersen (2012);[Man AHL](https://www.man.com/insights/creating-portfolio-convexity) | 对 FF mkt 过去 12mo 收益符号做时序仓位调节,月频 | FF 日频 `mkt`(全有) | **不同收益源**(危机 alpha,非横截面);与横截面动量 ~0/负 | ★★ |
| 9 | **Capital Investment** 资本投资 | Titman-Wei-Xie (2004) | CI = capx/at。**高→空** | Compustat `capx/at`(已有 `capx_at`,未单测) | 与 #3 同族;被 q-factor 部分吸收 | ★★ |
| 10 | **Realized Skewness** 已实现偏度 | Amaya et al. (2015, JFE);[Optiver](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction) 测度族 | RSkew = √N·Σr³/(Σr²)^1.5(过去 21 日)。**高→空** | CRSP 日 `ret`(全有) | 小盘倾斜 + 2005 后衰减→先小盘带验 | ★★ |
| 11 | **PEAD 事件驱动版** 盈余公告漂移(rdq 进场) | Bernard-Thomas (1989, JAR) | SUE=(ibq/cshoq 季差)/σ(8 季),于 `rdq`+1 进场、持 ~60 交易日 | Compustat 季报 `ibq/cshoq/rdq`(rdq 缺 8.8%) | 日历版 SUE 已测(换手 22.7% 杀);**事件驱动版未测**,或改善成本 | ★★ |

---

## 3. Tier 3 —— 需 WRDS/外部数据(告诉负责人,按优先补)

| # | 因子(EN + 中) | 出处 | 所需数据 | 证据 | 优先 |
|---|---|---|---|---|---|
| 12 | **RIVolSpread** 已实现−隐含波动差 | CW26 幸存;Bali-Hovakimian (2009);[OAP](https://github.com/OpenSourceAP/CrossSection) | **期权 IV**(WRDS OptionMetrics/Cboe,T3 待确认起始年+IV 字段)+ CRSP `ret` | CW26 大市值 2005 后幸存,原始 ~59–66bp/月 | **最高**(唯一未测价量幸存者) |
| 13 | **CustomerMomentum** 客户动量 | Cohen-Frazzini (2008, JF);[OAP](https://github.com/OpenSourceAP/CrossSection) | **Compustat Segments / FactSet Revere**(WRDS 订阅已含,需下载) | 经济链接领先滞后,真分散 | 高 |
| 14 | **Opportunistic Insider** 机会型内部人 | Cohen-Malloy-Pomorski (2012, JF);[OAP](https://github.com/OpenSourceAP/CrossSection) | **tr_insiders**(WRDS 订阅已含,需下载) | 机会型净买入→正收益 | 中 |
| 15 | **精确 NEF / Net Payout** 净外部融资 | Fama-French (2008) Dissecting Anomalies | Compustat `sstk/dltis/prstkc/dltr/dv`(**本地缺**,WRDS 补列) | CW26 幸存族 | 中(#1/#2 CRSP 代理可先行) |

---

## 4. 已测 / 已死 / 降级(去重透明)

- **已测**:`gp`(净 0.444,盈利族)、`debt_iss`(净 −0.062,死)、`cash_op/rd_op/cash_op_q`(盈利族,关 4 稀释)、动量/隔夜反转/标准反转/应计/SUE/季节动量/ROA 变化。
- **降级(微盘伪影)**:**BAB**(Frazzini-Pedersen 2014)—— Novy-Marx & Velikov (2022, JFE,[RePEc](https://ideas.repec.org/a/eee/jfinec/v143y2022i1p80-106.html))证其 α 来自非标准等权 + 微盘($1.05 投在市值最小 1%),**大市值池基本失效**→只留 long-only 低 beta tilt,且被 #6/#7 覆盖。
- **降级(高动量相关,非分散)**:**52-Week High**(George-Hwang 2004,~0.6–0.7 相关)、**MomOffSeason**(CW26 幸存但 ~0.9 相关)→ 只作核心腿精修,不当新分散腿。
- **降级(容量/衰减)**:MAX(Bali 2011,小盘集中)、Amihud Illiquidity(2002,top3000 容量关难过)、Pairs Trading(Gatev 2006,2002 后衰减 + 高换手)。
- **方法非因子**:WorldQuant 101 Alphas([arXiv:1601.00991](https://arxiv.org/abs/1601.00991))、Numerai Signals、AlphaGen(KDD 2023)—— 思路库/多重检验风险,须 deflated Sharpe + 严格 OOS,不直接当 alpha。

---

## 5. ML 纪律迁移(改进现有核心,非新 alpha)

- **Optiver Yang-Zhang 范围波动**(用 OHLC,比 close-close 高效 5–8×)→ 改进现有 target-vol 的 σ̂ 估计(核心腿风险管理)。
- **Jane Street 冠军**([竞赛](https://www.kaggle.com/c/jane-street-market-prediction)):purged 5 折 CV(31 日 embargo)、剔前 85 日、utility 加权(resp×action)+ 近因加权 → 月频流水线纪律借鉴。

---

## 6. 下一步

1. **负责人圈定**:从 Tier 1/2 选首批进单因子流水线(`factors.py`+`factor_eval.py`),Tier 3 决定补哪些 WRDS 数据。
2. 圈定后:实现 → 含成本净收益 + 子时段 + deflated Sharpe → **正式关 4**(信号级真实组合权重,vs 动量核心 ΔSharpe)。
3. 过关者 → 组合优化(与方向 A 核心 + 隔夜反转小盘腿合成,看 ΔSharpe/MDD/CVaR)。

**诚实保留**:除 CW26 幸存者(#1/#2/#12)外,多数候选属发表后衰减族,一律先过 2000–2025 子时段 + deflated Sharpe + 正式关 4 再谈采纳;盈利/R&D 邻近候选(#4/#7/OrgCap)警惕重蹈 `cash_op` 稀释覆辙。