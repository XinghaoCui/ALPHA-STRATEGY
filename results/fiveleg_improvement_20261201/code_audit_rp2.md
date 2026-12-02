# RP-2 代码审查包：MAX/IVOL 空头侧筛（回测前审查，未跑全量）

- 版本：`rp2-max-screen-v1`；基线 HEAD `7563246`；编写日 2026-12-02。
- 状态：**只写代码 + 编译 + 合成测试 + dry-run 已完成；全量未启动**（预注册§6：审查通过后才允许）。
- 登记：`trial_registry.csv` RP-2（风险溢价家族，Bali2011 彩票偏好，预注册/探索/待最小实验）。

## 1. 目的与预注册
- 假设：core 空头端含高 MAX（过去月最大日收益，彩票属性）/高 IVOL（特质波动）股，
  反弹期被彩票股暴力反弹损伤。空头剔除高 MAX/高 IVOL → 改善空头 alpha、降崩溃尾部。
  文献：Bali-Cakici-Whitelaw (2011) 低 MAX−高 MAX ≈ 1.03%/月；Ang-Hodrick-Xing-Zhang (2006) IVOL 异象。
- 依据：PRE_REGISTRATION.md §4 第三批「核心过滤」；统一口径§1（实现月 rf 超额、标准夏普）；
  审查流程§6；多重试验§8（阈值粗网格作为家族登记，不扫参择优）。
- 与 B4 互补：B4=盈利质量机制（应计/CFO/毛利），RP-2=彩票偏好/特质波动机制。
  机制重叠度（与现有低波腿相关）列为全量后检查项（trial_registry RP-2 备注）。

## 2. 新增文件（无任何生产文件修改）
| 文件 | 说明 |
|---|---|
| `results/fiveleg_improvement_20261201/rp2_max_screen.py` | 实验入口（--dry-run 合成玩具 / 全量） |
| `results/fiveleg_improvement_20261201/test_rp2.py` | 51 项单元测试（不加载 CRSP） |
| `results/fiveleg_improvement_20261201/code_audit_rp2.md` | 本审查包 |
| `results/fiveleg_improvement_20261201/dryrun_rp2/rp2_{variants,core_monthly,fiveleg}.csv, rp2_config.json` | 玩具产物（独立子目录，不覆盖正式产物） |

`git diff` 为空（只新增）；`git diff --check` 通过。全量落盘将为
`rp2_variants.csv / rp2_core_monthly.csv / rp2_fiveleg.csv / rp2_config.json`（本目录，
存在即拒绝覆盖，需 `--force`，预注册§9）。

## 3. 数据输入输出与收益语义（与 P0-1/2/3/4 一致，禁混用）
- 输入（仅全量）：CRSP 日频（`factors.prepare` + `load_crsp(adjopen)`，两次面板，串行防 OOM）；
  `characteristics_alpha3.all_chars_alpha3`（idio_vol/max_ret/high52w）；
  `Data/ff_factors_daily.parquet`（mktrf 对冲 + 日度 rf，config 记 sha256_16）；
  其余四腿生产 book 只读取自 `ecm.build_legs(books=True)`
  （= `build_leg_variants([("equal",1000)], books=True)`，注意不是直接解包 build_leg_variants）。
- 腿/combined_net = **纯多空 P&L**：自然月、形成月标签、含 10bp 费、carry 归下月、未含现金 rf。
- rf 按**实现月(label+1)** 严格匹配（`p01.align_realized`，缺 rf 直接报错）；
  标准夏普 = √12·mean(e)/std(e, ddof=1)；禁止 mean/std 冒充（测试显式断言两者不同）。
- p03 层 total_net = ls_net + 现金/proceeds/保证金利息 − 融资/借券/不可借/基差展期；rf 入账一次。
  regT/PB 两配置沿用 `p03_config_regt.json / p03_config_pb.json`；ESTIMATE 费率逐项标注
  （`p03._estimate_flags()` 写入 config）。
- 输出逐月表含 formation_date / realized_month / net / rf / excess + 反弹窗标记；
  变体表分 level：core_full / core_mainwin / fiveleg_iv_roll / fiveleg_freeze_base_W /
  fiveleg_cap_regT / fiveleg_cap_PB，全部附 Δvs base（同 level）。

## 4. 信号时间线（MAX/IVOL PIT）
- **MAX1（主定义）**：`max_ret_signal = d.ret.rolling(21, min_periods=15).max()` 取 rebal 行。
  t 行只用 ≤t 数据（含形成日 t 当日收盘收益）；非 NaN 观测 <15 → NaN。
  与生产 alpha3 的 21 日窗切片 [i−20, i] 同窗。测试覆盖：尖峰手算、t−20 窗内首日计入、
  t−21 窗外剔除、形成日尖峰计入、次日尖峰不计入、追加未来极端日不变过去 MAX、min_obs 边界。
- **定义差异（需裁决）**：生产 `characteristics_alpha3.max_ret` = 21 日 **top5 日收益均值（MAX5，
  BCW 原文定义）**，本实验主定义 MAX1=单最大（任务规格）。设 `max5_q80` 诊断变体直接复用生产帧。
  全量硬校验：universe 内 MAX1 ≥ MAX5（单最大 ≥ top5 均值，数学恒等式，违反 → P0 中止）。
- **IVOL**：直接复用生产 `g3["idio_vol"]`（21 日 FF3 残差 std，AHXZ 2006，min_obs=15），
  不另实现（避免第二实现分歧）；`.where(d.univ)` 掩码。非 252 日/FF5 定义（邻域是否补需裁决）。
- 分位：当月**全 eligible universe** 截面 `rank(pct=True)`（非空头十分位内部排名），与 B4 同约定；
  缺失/不在 universe → NaN，不插补。
- 决策/成交时间线：形成日收盘信号（MAX/IVOL/composite 均 ≤t）→ **次一交易日收盘成交**
  （`ecm._target_sleeve(..., "next_close")` → `target_book`，首收益形成日+2）。
  测试：t+2 收益手算；故意植入 t+1（同日成交口径）收益 → next_close 账本赚不到（必抓）。
- iv3 信号权重用基准成分收益计算一次全变体共享；target-vol σ̂ 过去 126 日（≤t）、
  β rolling36 past-only（`hedge_series`）——与生产同公式，`realized_vol_past` 只读复刻
  在全量对 base 与生产 `momentum_targetvol.realized_vol` 逐位交叉校验 <1e-12。

## 5. 筛逻辑（只改空头端）
- 变体（11）：`base`；`max_q70/80/90`（q_MAX1≥阈值剔除）；`ivol_q70/80/90`；
  `joint_q70/80/90`（**OR**：q_MAX≥q 或 q_IVOL≥q，同阈值）；`max5_q80`（定义诊断）。
- 空头候选 = 生产 base 空头十分位名单（名数取自生产目标，tie-break 与生产
  `qcut(rank(method="first"))` 一致；测试对 60/63 股合成与生产 `decile_target` 逐位一致，
  含非整除十分位）。**多头恒等不动**（逐变体断言）。
- **剔除后剩余股等权重新归一 −$1**（任务规格「筛后剩余股重新归一」）——与 B4 short_filter
  的「向次差端顺延补足名数」**不同**：名数减少、集中度上升，逐月上报
  n_short/n_dropped/有效名数（等权下=n_short）。
- 零存活 → 回退 base 空头端（`short_fallback` 计数上报；玩具 joint_q70/80 手算覆盖）。
- 缺失信号 = 保留（防覆盖偏差，与 B4 过滤变体同约定；测试覆盖）。
- 合法 no-op：坏股不在空头十分位时筛不改变目标（玩具 ivol_q90；如实上报 n_dropped=0，
  不与 no-op bug 混淆——变异测试要求 max_q*/ivol_q70/80/joint_q90/max5_q80 必 ≠ base）。

## 6. 总风险控制（隔离选股效应）
- 每侧名义恒 $1（含单股存活 −1.0 / 回退情形），美元中性；多头不变 → 筛只改空头名/权重。
- 同生产 target-vol（12%, cap1.5, 126 日）+ rolling36 β 期货对冲 + 共享 iv3 权重。
- 逐变体上报 mean σ̂/lev/β/空头名数；core 年化波动比 vs base，信息带 [0.80, 1.25]
  超出标记（不自动否决，风险可比性需审查者裁决）。
- 崩溃/CVaR：反弹窗（实现月）2009-03..12、2020-04..12，逐变体 core 最差月/CVaR95/均值；
  全样本 CVaR95/99/MDD 同报；不覆盖窗 → NaN 如实标注。
- 五腿：rolling iv(60/6/36) 自估 + `freeze_base_W` 诊断（隔离选股 vs 配比反馈）；
  base 五腿 vs p01 基准软校验；重构 base core vs 生产 core 自然月 net 硬校验 <1e-10（P0）。

## 7. 运行命令 / 内存 / 输出目录
```
# 编译（已通过，exit 0）
py -3.14 -B -m py_compile results/fiveleg_improvement_20261201/rp2_max_screen.py results/fiveleg_improvement_20261201/test_rp2.py
# 单元测试（已通过：51 tests OK，exit 0）
py -3.14 -B results/fiveleg_improvement_20261201/test_rp2.py
# 合成 dry-run（已通过：ALL PASS，exit 0；不加载 CRSP）
py -3.14 -B results/fiveleg_improvement_20261201/rp2_max_screen.py --dry-run
# 全量（重：两次 CRSP 面板 + alpha3 特征；审查通过后才允许，串行防 OOM，勿与其他重任务并行）
py -3.14 -B results/fiveleg_improvement_20261201/rp2_max_screen.py
```
- dry-run 输出 `dryrun_rp2/`；全量输出本目录（`--outdir` 可改；同名产物存在即拒绝，`--force` 显式覆盖）。
- 重导入（ecm/factors/alpha3/sklearn 链）全部在 `run_full` 分支；dry-run/测试仅 numpy/pandas +
  holdings_ledger/p01/p03/fiveleg_variant_utils 轻量链。
- 内存：逐变体构建后即 `del raw_v, daily_v; gc.collect()`；g3 取 idio_vol/max_ret/h52 后即释放。
  11 变体 ×（目标+账本+对冲+σ̂）串行；预计与 B4 全量同量级（B4 为 5 变体，本实验约 2 倍变体数）。

## 8. 单元测试（test_rp2.py，51 项，全过）
手算 MAX（尖峰/窗边界/min_obs）；手算分位（rank/8）；11 变体筛名单/归一手算（含零存活回退、
合法 no-op、单股 −1.0）；多头恒等；每侧 $1；base=生产 decile（60/63 股）；PIT（未来日收益/
信号/composite 扰动不变过去 MAX/目标；末月收益扰动不变过去 net）；MAX as-of（t 含/t+1 剔）；
σ̂ 封闭形式/past-only/min_obs；lev 公式/cap/NaN→1；scaled_core 手算（gross/carry/期货名义）；
next_close t+2 首收益 + 同日成交变异必抓；rf 实现月匹配/标准夏普 ddof=1 手算/CVaR 手算/
December 边界；崩溃窗手算 + 无覆盖 NaN；反弹月机制方向 sanity（合成，非采纳依据）；
combined_net 手算（t1=.0385）；p03 敞口 L/S/F（筛后空头名义不变）+ 账本恒等式/rf；
变异防护（no-op 必抓/筛方向剔高非低必抓/归一 −1.0 非 −0.5 必抓）；未知变体/缺分位/非法阈值报错。

## 9. 相对生产的变化
- **零生产文件修改**。只读复用：`ecm.build_legs/_targets/_target_sleeve/_delayed_market/rolling_alloc`、
  `holdings_ledger.target_book/scaled_core/combined_net`、`fiveleg_variant_utils.decile_target/daily_returns_from_targets`、
  `p01.align_realized/stats_block/rf_monthly/cvar`、`p03.exposure_from_books/build_ledger`、
  `characteristics_alpha3`（idio_vol/max_ret）、`momentum_targetvol.realized_vol`（交叉校验）。
- 唯一选股差异：core 空头端剔除高 MAX/IVOL + 剩余归一；其余（信号、权重、成交时点、费用、
  风险缩放、对冲、配比、账本）与生产完全同口径。
- `realized_vol_past/leverage_from_sigma` 为生产公式只读复刻（全量逐位交叉校验兜底）。

## 10. 与 B4 的区别（彩票 vs 质量）
| 维度 | B4 | RP-2 |
|---|---|---|
| 机制 | 盈利质量（应计/CFO/毛利），盈利恶化 junk 反弹 | 彩票偏好/特质波动（MAX/IVOL），高价彩票股反弹 |
| 数据 | Compustat RESTATED（+6mo 滞后 PIT，非严格 as-reported） | 纯 CRSP 日频 + FF3（无基本面数据依赖，PIT 更干净） |
| 作用端 | 多/空两端（4 种结构） | 仅空头端（多头恒等） |
| 剔后处理 | 向次差/次优端**顺延补足名数** | **剩余股重新归一**（名数减少，集中度上升） |
| 信号窗 | 年报 as-of | 21 日滚动（含 t） |

## 11. 需裁决项（config.NEEDS_ADJUDICATION 同步落盘）
1. **MAX 定义/窗**：MAX1（单最大，任务规格）vs 生产 MAX5（top5 均值，BCW 原文）；窗 21 日。
   已设 max5_q80 诊断；主定义需裁决。
2. **阈值网格**：q≥0.70/0.80/0.90 粗网格（家族登记，未扫参）；joint=OR 同阈值（AND 未实现）。
3. **筛后处理**：drop-and-renormalize（任务规格）vs B4 式 backfill；集中度上升是否可接受。
4. **IVOL 定义**：21 日 FF3（生产）；252 日/FF5 邻域是否补。
5. 缺失=保留、全 universe 分位、零存活回退 base、波动比信息带 [0.80,1.25]、p03 ESTIMATE 费率。

## 12. 已知限制（如实标注，不掩盖）
- 空头名数减少 → 单股集中度/借券可得性风险上升（p03 借券费按常数 mix ESTIMATE，未逐股实测）。
- 2015-2025 主窗为开发历史/伪 OOS（预注册§7）；反弹窗 2009 在 core 全窗内但主窗指标不含。
- MAX/IVOL 与现有低波/质量腿机制可能重叠 → 全量后需查相关与留一边际（不预先否决）。
- 玩具反弹月方向 sanity 为合成数据构造，不构成采纳证据。
- 全量 base 恒等校验依赖生产 book 可复现（数据版本随仓库 Data 目录；config 记 commit/ff hash）。

## 13. 审查闸门自查（预注册§6 最低闸门）
- [x] 编译导入（exit 0）；[x] 小样本 dry-run（ALL PASS，exit 0）；[x] 手算玩具持仓（11 变体名单+权重）；
- [x] 索引对齐（core 自然月指数逐变体硬校验）；[x] 未来扰动不变过去目标/MAX；
- [x] 同日成交变异必抓；[x] 收盘后信号下一可交易时点（next_close t+2）；
- [x] rf 实现月匹配/标准夏普 ddof=1/禁 mean/std 冒充；[x] CVaR/崩溃窗手算；
- [x] p03 现金/对冲/融资/借券逐项恒等对账（玩具）；[x] git diff --check（无生产改动）；
- [x] 缺失/退市桥接由生产 target_book 承担（未改成交/结算逻辑）；
- [ ] 独立子智能体审查（本包提交后由主 Agent 分派，≥1 名未参与编写者；建议两路：PIT/成交账本 + 筛逻辑/统计）；
- [ ] 全量回测（审查通过后）；[ ] 落盘后独立验收（result_audit_rp2.md）。