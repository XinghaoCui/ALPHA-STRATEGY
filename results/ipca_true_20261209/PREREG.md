# 预注册：真 IPCA（KPS 2019 同事验证口径）重建第五腿 / 风险分散层

日期：2026-12-09　目录：`results/ipca_true_20261209/`
负责人指示（2026-12-09）：同事补齐了原论文口径 IPCA 研究；五腿的 IPCA 腿必须依照真实成果改变。
三个问题：Q1 第五腿 OLS 期望收益能否用更准的替代（如其他四腿信号）；Q2 能否不做独立腿、
直接在四腿已选股票上用 IPCA 做风险分散；Q3 旧 IPCA（缺数据口径）只作对照、不进主策略。

## 1. 数据与来源忠实度闸门（2026-12-09 修订：最大忠实度路径）

- **独立调研实测**（output/colleague_research_digest.md A4）：`DAta.updated/CRSP/CRSP/crsp_clean_daily.parquet`、
  `DAta.updated/CRSP/CRSP/ff_factors_daily.parquet`、`DAta.updated/Compustat/clean/comp_funda.parquet`、
  `DAta.updated/Compustat/clean/comp_fundq.parquet` 四件 sha256 与同事冻结清单**逐字节一致**；
  `_legacy/_legacy/V2/Compustat/raw/` 全部 11 个 raw 文件亦逐字节一致。
  本地 `Data/` 为旧版小文件（仅 2000–2025），但两源 top3000 宇宙在 2015-01-30 与 2020-06-30
  实测**完全一致**（3000/3000、2750/2750 重合）→ 阶段2生产路径（Data/）与阶段1模型宇宙兼容。
- **link.parquet 重建**：同事原版 `02_build_link.py`（工具包）+ 逐字节一致 raw/clean 输入 →
  `data_prep/link.parquet`；目标哈希 `42ee788cd8ee306fede7b547805f090ae0bb0311e53f5f6846ca96696c6d991a`。
  重建哈希若不一致 → 披露并继续，闸门量化。
- **面板**：复制她的 phase2_panel.py 分年块口径（2001–2025，top3000/exchcd∈{1,2,3}/原始价≥5/
  滞后市值 rank(method=first)；基本面逐月中位数插补、价格不补；complete-case；1/99 缩尾 +
  总体 std z；constant 后置；逐月 |mean|<1e-5、|std−1|<1e-5 硬验收）。形成窗 2001-07-31..2025-11-30
  （她冻结到 2025-10-31；扩展一月仅供 2025-12 评价，训练窗不变）。
- **M1 gvkey 修复链未运行**（她的 Panel A 哈希 bf198bdb 不可直接复现）→ 披露；因子闸门量化总差异。
- **标签**：自然月（phase7_2 口径）= 下一自然月全交易日 tot_ret 复利 − 同月 FF rf 复利；
  接受 = 全程有限路径 + delret 仅在末日会话且 delret_imputed=False（DAta.updated 含该列）。
  外部退市事件 CSV 本地缺失 → 她的 SAME_MONTH_VERIFIED_TERMINATION 外部核验缺失，披露（Gate D 延续）。
- 代码同源核验：快照 characteristics.py / factors.py / holdings_ledger.py / ipca_portfolio.py /
  fiveleg_variant_utils.py 与根目录逐字节一致（除 CRLF）；data_loader/exp_combo_methods 仅新增函数；
  vendored ipca 包与本机安装版逐字节一致。L18 顺序与她的 NAMES（constant+18）逐项一致。
- **忠实度闸门（阶段1验收）**：用她的审计估计器（snapshot l18_core.fit，三初值/QR旋转/符号/N_t加权矩）
  重拟合 restricted K5/K6（训练窗=自然月标签 2001-08..2015-01），逐月实现因子
  f_t=(Γ'W_tΓ)⁻¹Γ'Q_t，与她归档 ipca_factor_returns.csv（2015-02..2025-11，130月）比对：
  - 主闸门：K5 与 K6 每个因子 Pearson corr ≥ 0.99 → 放行（K6 同闸门，严于主规格仅 K5 的措辞）；
  - 0.95 ≤ corr < 0.99 → 放行但披露，且 alpha 回归同时用她的归档因子做敏感性；
  - corr < 0.95 → 停，排查面板/标签/宇宙差异，不得继续。
  - 训练 SSE/股-月数与她的诊断（K5 SSE=5162.409206941794、K6=5138.023415532898、442,272 股-月、162月）
    并列报告差异；因 M1 修复缺失/标签接受近似，不作硬闸门，但差异须解释。
- 旧 `Data/` 输入哈希（阶段2生产路径用，2026-12-09 实测）：
  - Data/crsp_clean_daily.parquet 1,684,111,140 B `1b2441f20aee3e56ae9df6eb3170361964bfc7d8eaebda38d7b546ae58d7f7b9`
  - Data/ff_factors_daily.parquet 120,632 B `88f99bb0be283670e584445d715485ff9a9006132b0b90e9c9ac5da60b7024a7`
  - Data/Compustat/clean/comp_funda.parquet 22,068,002 B `62001667f636f72c49cb801aa2104b18d2998fe0dcd5cce53f84a6abc3645789`
  - Data/Compustat/link.parquet 338,086 B `34e2a45797a092b510516e10fc955763738d1a9491ff4a9ee68fbbcc78880d76`

## 2. 模型规格（全部事前冻结，不网格择优）

- Γ 两 regimes（均 restricted、K5 主 / K6 敏感性，seeds 0/101/202，tol 1e-8，max_iter 2000，
  接受判据=收敛+因子排序+因子均值非负+正交/非对角/识别误差≤1e-7，按 (SSE,seed) 选）：
  - warmup Γ_w：训练标签月 2001-08..2009-12（100月），用于形成月 2010-01..2014-12（热身期腿收益）。
  - formal Γ_f：训练标签月 2001-08..2015-01（162月，=同事训练窗），用于形成月 2015-01..2025-11。
  - 切换点形成日 2015-01-30：Γ_f 训练标签截至 2015-01（实现于 2015-01-30 收盘=形成日收盘），
    与生产「形成日收盘信息→次日收盘成交」一致，无前视。热身期绝不使用 Γ_f。
- 载荷 B_t = Z_t Γ（形成日已知）。实现因子 f_M = (Γ'W_MΓ)⁻¹Γ'Q_M（自然月标签月 M，形成月 M−1 工具）。
- 条件协方差（形成月 t，月末 M）：
  - cov_f(t) =  trailing 60 个已实现因子月（M−59..M，全部实现于 ≤t 收盘）样本协方差 ddof=1，min 36；
    cond>1e10 → +1e-8·I（沿用 ipca_full.covf_stable 口径）。
  - D_i(t) = trailing 60 月残差 ε_{i,m}=y_{i,m}−B_{i,m}'f_m 方差，min 24 obs；缺失→当月截面中位数；
    下限 0.0025（月方差，≈5% idio 波动，沿用旧口径）。
  - Σ_t = B_t cov_f(t) B_t' + diag(D_t)。
- μ 渠道：
  - FM（A1）：训练窗逐月截面 OLS y~[1,z18] 斜率均值 b_FM（自然月标签，与 Γ 同窗/regime），μ=Z b_FM。
  - 四腿复合（A2/A3）：μ_i = ¼[core_composite_i + z(small_i) + z(wq40_carry_i) + z(neiss_carry_i)]，
    缺失分量→0；core_composite=生产 iv3(36月,cap0.60) 加权 zm/zi/zh52（zi/zh52 缺失→0，zm 缺失→该分量0）；
    small=−12月累计隔夜（band 1001–3000 内 z，band 外→0）；wq40/neiss=最近季度形成日信号 z 前向携带
    （与腿的季度持有行为一致）；各 z 均逐月 1/99 缩尾+ddof0 标准化。
- 第五腿权重（A 族）：w = Σ⁻¹μ（Woodbury，同 ipca_portfolio.tangency_ls），归一 sum|w|=1（旧腿同口径）。
- 风险分散层（B 族）：四腿**选股不变**（十分位名单与方向不变），每腿每侧（多/空各自）用 Σ_side 重配权：
  - B1 minvar：w ∝ Σ_side⁻¹1，截负长仓代理 + 归一 sum=1（Σ PD ⇒ 必有正分量，EW 回退不可达）；
    侧名义=1，腿毛=2，与生产 decile 腿同。
  - B2 signalmv：w ∝ Σ_side⁻¹μ_side，μ_side = 侧方向×腿信号 z（多头 +z、空头 −z，做空低信号股获利），
    负权截 0 重归一；全截→EW 回退。
  - B3 rp：等风险贡献（Spinu 对数障碍，复用生产 erc_weights）。
  - B4 diag：Σ=diag(D) 的 B1（=逆方差加权），隔离共同因子协方差结构。
  - 无 Z 面板行的入选股：B=0、D=截面中位数（托底后），保留选股不强制剔除。
- 外层配置：生产 rolling iv（warmup 60、reest 6、vol_win 36），用**本变体自己的**腿净收益历史；
  四腿变体在 4 腿上重估。另报 frozen_outer（A0 生产外层权重冻结）诊断，隔离外层再配置效应。
  **frozen_outer 对齐规则（R1 审查后冻结）**：5 腿变体直接用 A0 权重；4 腿变体删 ipca 预算、
  其余腿逐行重归一到和 1（NaN 热身行保持 NaN）。
- B 族部署窗（≥2010-01）前的形成月保持生产 EW 原样（仅供 core 叠加层热身与外层 warmup 历史，
  评分窗不受影响）；风险工件只覆盖部署窗。

## 3. 变体登记（试验清单，多重检验计数用）

| # | 名称 | 结构 | μ | Σ | 外层 |
|---|---|---|---|---|---|
| 1 | A0_prod5 | 五腿（冻结 K9 旧持仓文件） | 旧 FM | 旧 K9（2001–2006 训练） | adaptive（锚） |
| 2 | F4_ew | 四腿 EW | — | — | adaptive |
| 3 | A1_fm_newK5 | 五腿 | FM 重拟合（regime 窗） | 新 K5 rolling | adaptive |
| 4 | A2_4leg_newK5 | 五腿 | 四腿复合 | 新 K5 rolling | adaptive |
| 5 | A3_4leg_newK6 | 五腿 | 四腿复合 | 新 K6 rolling | adaptive |
| 6 | B1_minvar_K5 | 四腿+侧内最小方差 | 无 | 新 K5 rolling | adaptive |
| 7 | B2_signalmv_K5 | 四腿+侧内信号MV | 腿信号 z | 新 K5 rolling | adaptive |
| 8 | B3_rp_K5 | 四腿+侧内风险平价 | 无 | 新 K5 rolling | adaptive |
| 9 | B4_diag_minvar | 四腿+侧内逆方差 | 无 | 仅 D | adaptive |
| 10 | B5_minvar_K6 | 四腿+侧内最小方差 | 无 | 新 K6 rolling | adaptive |
| 11 | C1_frozen_covf | 五腿（A2 的 cov_f 冻结于 regime 起点） | 四腿复合 | 新 K5 冻结 cov_f | adaptive |
| 12 | C2_diag_cov | 五腿（A2 的 Σ 仅对角） | 四腿复合 | 仅 D | adaptive |

frozen_outer 诊断：F4_ew / A2 / B1 / B2（+A0 自身）。主比较家族=12 变体 adaptive；
BH-FDR 在「vs A0」与「vs F4」两家族内分别校正。DSR 按 12 试验计。

## 4. 执行、成本、资本账本（与生产完全一致）

- 形成日收盘信号 → core/wq40Q/neissQ/ipca 次日收盘成交；small 次日开盘；跨腿同钟净额化；
  10bp×净订单额；carry 归下月；core target-vol(12%,cap1.5,126日)+36月 beta 合成对冲（期货独立工具）。
- PB 资本账本：p03_config_pb.json（m_L=m_S=15%、m_F=10%、融资 rf+50bp、借券 50/150/350bp×mix0.4/0.3/0.3、
  不可借 2%×200bp、基差展期 20bp、proceeds/空头保证金/期货保证金计息、violation=raise）。
  借券 mix 为估计值（与生产同口径保证可比）；入选顶级候选后另做实测 mix 敏感性（c1 口径）。
- rf：Data/ff_factors_daily.parquet 日度复利到**实现月**（形成月标签+1），excess=total_net−rf。
- 主窗：实现月 2015-02..2025-12（131月）；IPCA 定价 alpha 共同窗 2015-02..2025-11（130月，同事因子覆盖）。

## 5. 统计与验收闸门

1. **基线同一性硬闸门**：A0 adaptive 的逐月 total_net 与冻结 p03_pb/p03_ledger_monthly.csv
   max|Δ|≤1e-12，Sharpe=1.3662483821428273（±1e-10）。不过→全实验作废排查。
2. 每变体：p01.stats_block 全指标（标准夏普/CAGR/几何与算术超额/波动/MDD/CVaR95/99/最差月/偏度/最长水下）。
3. 配对 12 月区块 bootstrap 2000 次（seed 20261209）：ΔSharpe、ΔCAGR vs A0 与 vs F4，95% CI + 双侧 p；
   BH-FDR 家族内校正；早晚半样本、逐年、滚动 36 月方向稳定性。
4. FF6（mktrf/smb/hml/rmw/cma/umd，DAta.updated ff_fivefactors）NW3/4/5，131月，statsmodels+手动 NW 交叉校验。
5. IPCA 定价 alpha：对同事归档 K5/K6 实现因子（130月）OLS+HAC4/6/12（手动 NW 与 statsmodels 交叉校验），
   另用本地重拟合因子做敏感性；报告 alpha/t/p/CI/R²。AP10_B 若归档可得则加 FF6+AP10_B 联合基准。
6. 换手/成本/集中度（effN、max|w|）/腿级自然月收益/LOO（A2、B1）。
7. DSR（12 试验，excess=total_net−rf 口径，与 headline 夏普同基）；采纳判据沿用 AGENT.md：
   ΔSharpe CI>0 + 早晚同号 + 弱段不恶化 → 强证据；
   CI 含 0 → 候选不采纳；点估帕累托≠可靠升级。旧 IPCA 结果只作对照。
8. 独立复算：全量跑完后由独立脚本从落盘月度 CSV 复算夏普/CAGR/MDD/FF6/区块 CI 子集，max|Δ|≤1e-10；
   A0 对同事 K5 因子 alpha 外部锚容差 1e-6 bp（发表全精度 29.764561258808463）。
9. 月矩 min-50 过滤为本地近似（她无此过滤）；阶段1 panel_year_audit.csv 核实是否触发并披露。

## 6. 流程纪律

- 代码写完 → 独立会话审查（含「规格 vs 同事原始代码/论文」来源忠实度闸门）→ 修复确认有效的 P0/P1 →
  轻量合成测试 → 阶段1模型拟合+忠实度闸门 → 阶段2全量回测（严格串行，同一时间最多一个 CRSP 进程）→
  独立复算 → 更新 AGENT.md 第3/7节 → 交付。
- 审查未过不得跑全量；闸门失败不得静默放行。

## 7. 边界与披露

- 2015–2025 为反复使用的开发历史（伪 OOS）；本实验所有比较同窗同口径，相对结论有效，绝对可投资性受限。
- RESTATED 财报、估计借券 mix/费率、合成期货对冲、本地数据 vintage 与同事不同（忠实度闸门量化）。
- 同事的实现因子是事后风险基准；本实验的可交易 Σ 用滞后实现因子协方差，二者用途不同，不得混名。
- 她的「五腿−重新配资四腿=−10.34bp/月(p=0.164)」是定价 alpha 口径且混杂配置/费用变化；
  本实验 F4 vs A0 的夏普/CAGR 配对 CI 是资本口径总效应，两者并列解释。